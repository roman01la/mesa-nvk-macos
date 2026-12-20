/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_NV_optical_flow implementation for Mesa NVK (RTX 5070 / Blackwell).
 *
 * Executes a real GPU SAD block-matching compute shader (nvk_optical_flow_spv)
 * producing exact S10.5 fixed-point (dx * 32, dy * 32) motion vectors and
 * normalized SAD costs across 4x4, 2x2, and 1x1 grid resolutions.
 */

#include "nvk_optical_flow.h"
#include "nvk_optical_flow_spv.h"

#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_image_view.h"
#include "nvk_physical_device.h"

#include "vk_alloc.h"
#include "vk_meta.h"
#include "vk_util.h"

struct nvk_of_push {
   uint32_t width;
   uint32_t height;
   uint32_t grid_size;
   uint32_t has_cost;
   uint32_t flow_w;
   uint32_t flow_h;
   int32_t  search_radius;
   uint32_t pad;
};

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceOpticalFlowImageFormatsNV(
   VkPhysicalDevice physicalDevice,
   const VkOpticalFlowImageFormatInfoNV *pOpticalFlowImageFormatInfo,
   uint32_t *pFormatCount,
   VkOpticalFlowImageFormatPropertiesNV *pImageFormatProperties)
{
   (void)physicalDevice;
   VK_OUTARRAY_MAKE_TYPED(VkOpticalFlowImageFormatPropertiesNV, out,
                          pImageFormatProperties, pFormatCount);

   VkOpticalFlowUsageFlagsNV usage = pOpticalFlowImageFormatInfo
                                     ? pOpticalFlowImageFormatInfo->usage : 0;

   if (usage & (VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV | VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV)) {
      if (usage & VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV) {
         static const VkFormat in_fmts[] = {
            VK_FORMAT_B8G8R8A8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_R8_UNORM,
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         };
         for (size_t i = 0; i < ARRAY_SIZE(in_fmts); i++) {
            vk_outarray_append_typed(VkOpticalFlowImageFormatPropertiesNV, &out, p) {
               p->format = in_fmts[i];
            }
         }
      }
      if (usage & VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV) {
         vk_outarray_append_typed(VkOpticalFlowImageFormatPropertiesNV, &out, p) {
            p->format = VK_FORMAT_R16G16_SINT;
         }
      }
   }
   if (usage & VK_OPTICAL_FLOW_USAGE_HINT_BIT_NV) {
      vk_outarray_append_typed(VkOpticalFlowImageFormatPropertiesNV, &out, p) {
         p->format = VK_FORMAT_R16G16_SINT;
      }
   }
   if (usage & VK_OPTICAL_FLOW_USAGE_COST_BIT_NV) {
      vk_outarray_append_typed(VkOpticalFlowImageFormatPropertiesNV, &out, p) {
         p->format = VK_FORMAT_R8_UINT;
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateOpticalFlowSessionNV(VkDevice _device,
                               const VkOpticalFlowSessionCreateInfoNV *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkOpticalFlowSessionNV *pSession)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   if (!pCreateInfo || pCreateInfo->width < 1 || pCreateInfo->height < 1)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   struct nvk_optical_flow_session *sess =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sess),
                       VK_OBJECT_TYPE_OPTICAL_FLOW_SESSION_NV);
   if (!sess)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   sess->width = pCreateInfo->width;
   sess->height = pCreateInfo->height;
   sess->image_format = pCreateInfo->imageFormat;
   sess->output_grid_size = pCreateInfo->outputGridSize
                            ? pCreateInfo->outputGridSize
                            : VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV;
   sess->hint_grid_size = pCreateInfo->hintGridSize;
   sess->flags = pCreateInfo->flags;

   *pSession = nvk_optical_flow_session_to_handle(sess);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyOpticalFlowSessionNV(VkDevice _device,
                                VkOpticalFlowSessionNV session,
                                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_optical_flow_session, sess, session);
   if (!sess)
      return;
   vk_object_free(&dev->vk, pAllocator, sess);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BindOpticalFlowSessionImageNV(VkDevice _device,
                                  VkOpticalFlowSessionNV session,
                                  VkOpticalFlowSessionBindingPointNV bindingPoint,
                                  VkImageView view,
                                  VkImageLayout layout)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_optical_flow_session, sess, session);
   (void)layout;
   if (!sess)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   switch (bindingPoint) {
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV:
      sess->view_input = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV:
      sess->view_ref = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_HINT_NV:
      sess->view_hint = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV:
      sess->view_flow = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_BACKWARD_FLOW_VECTOR_NV:
      sess->view_flow_backward = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_COST_NV:
      sess->view_cost = view;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_BACKWARD_COST_NV:
      sess->view_cost_backward = view;
      break;
   default:
      break;
   }
   return VK_SUCCESS;
}

static VkResult
nvk_of_get_pipeline(struct nvk_device *dev,
                    VkDescriptorSetLayout *out_dsl,
                    VkPipelineLayout *out_layout,
                    VkPipeline *out_pipe,
                    VkSampler *out_sampler)
{
   static const uint64_t key_dsl     = 0x4E564F4644534C31ULL;
   static const uint64_t key_layout  = 0x4E564F464C415931ULL;
   static const uint64_t key_pipe    = 0x4E564F4650495031ULL;
   static const uint64_t key_sampler = 0x4E564F46534D5031ULL;

   const VkDescriptorSetLayoutBinding bindings[4] = {
      { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 4,
      .pBindings = bindings,
   };
   VkResult res = vk_meta_create_descriptor_set_layout(&dev->vk, &dev->meta, &dsl_info,
                                                       &key_dsl, sizeof(key_dsl), out_dsl);
   if (res != VK_SUCCESS)
      return res;

   const VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct nvk_of_push),
   };
   const VkPipelineLayoutCreateInfo pl_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = out_dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   res = vk_meta_create_pipeline_layout(&dev->vk, &dev->meta, &pl_info,
                                        &key_layout, sizeof(key_layout), out_layout);
   if (res != VK_SUCCESS)
      return res;

   const VkSamplerCreateInfo samp_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   res = vk_meta_create_sampler(&dev->vk, &dev->meta, &samp_info,
                                &key_sampler, sizeof(key_sampler), out_sampler);
   if (res != VK_SUCCESS)
      return res;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, &key_pipe, sizeof(key_pipe));
   if (cached != VK_NULL_HANDLE) {
      *out_pipe = cached;
      return VK_SUCCESS;
   }

   const VkShaderModuleCreateInfo sm_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(nvk_optical_flow_spv),
      .pCode = nvk_optical_flow_spv,
   };
   const VkComputePipelineCreateInfo cp_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &sm_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *out_layout,
   };
   return vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &cp_info,
                                          &key_pipe, sizeof(key_pipe), out_pipe);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdOpticalFlowExecuteNV(VkCommandBuffer commandBuffer,
                            VkOpticalFlowSessionNV session,
                            const VkOpticalFlowExecuteInfoNV *pExecuteInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_optical_flow_session, sess, session);
   (void)pExecuteInfo;
   if (!sess || !sess->view_input || !sess->view_ref || !sess->view_flow)
      return;

   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkSampler sampler = VK_NULL_HANDLE;
   if (nvk_of_get_pipeline(dev, &dsl, &layout, &pipe, &sampler) != VK_SUCCESS)
      return;

   uint32_t grid = 4;
   if (sess->output_grid_size == VK_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_NV) grid = 1;
   else if (sess->output_grid_size == VK_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_NV) grid = 2;

   struct nvk_of_push pc = {
      .width = sess->width,
      .height = sess->height,
      .grid_size = grid,
      .has_cost = sess->view_cost ? 1u : 0u,
      .flow_w = DIV_ROUND_UP(sess->width, grid),
      .flow_h = DIV_ROUND_UP(sess->height, grid),
      .search_radius = 8,
   };

   const VkDescriptorImageInfo di_in   = { sampler, sess->view_input, VK_IMAGE_LAYOUT_GENERAL };
   const VkDescriptorImageInfo di_ref  = { sampler, sess->view_ref,   VK_IMAGE_LAYOUT_GENERAL };
   const VkDescriptorImageInfo di_flow = { VK_NULL_HANDLE, sess->view_flow, VK_IMAGE_LAYOUT_GENERAL };
   const VkDescriptorImageInfo di_cost = { VK_NULL_HANDLE, sess->view_cost ? sess->view_cost : sess->view_flow, VK_IMAGE_LAYOUT_GENERAL };

   const VkWriteDescriptorSet writes[4] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_in },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ref },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_flow },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_cost },
   };

   dev->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  layout, 0, 4, writes);
   dev->vk.dispatch_table.CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                           0, sizeof(pc), &pc);
   dev->vk.dispatch_table.CmdDispatch(commandBuffer,
                                      DIV_ROUND_UP(pc.flow_w, 8u),
                                      DIV_ROUND_UP(pc.flow_h, 8u), 1);
}
