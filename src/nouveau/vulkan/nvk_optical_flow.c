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
#include "nvk_descriptor_set.h"
#include "nv_push_cl90c0.h"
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
   uint32_t has_hint;
   uint32_t monochrome;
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

   static const VkFormat formats[] = {
      VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8_UNORM,
      VK_FORMAT_R16G16_SINT, VK_FORMAT_R8_UINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      if (!usage || (usage & ~nvk_optical_flow_usage(formats[i])))
         continue;
      vk_outarray_append_typed(VkOpticalFlowImageFormatPropertiesNV, &out, p) {
         p->format = formats[i];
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
   *pSession = VK_NULL_HANDLE;
   if (!pCreateInfo || pCreateInfo->width < 32 || pCreateInfo->height < 32 ||
       pCreateInfo->width > 4096 || pCreateInfo->height > 4096)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   const VkOpticalFlowSessionCreateFlagsNV flags = pCreateInfo->flags;
   if ((flags & ~(VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_HINT_BIT_NV |
                  VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV)) ||
       (pCreateInfo->outputGridSize != VK_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_NV &&
        pCreateInfo->outputGridSize != VK_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_NV &&
        pCreateInfo->outputGridSize != VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV) ||
       ((flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_HINT_BIT_NV) &&
        pCreateInfo->hintGridSize != VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   if (!(nvk_optical_flow_usage(pCreateInfo->imageFormat) & VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV) ||
       pCreateInfo->flowVectorFormat != VK_FORMAT_R16G16_SINT ||
       ((flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV) &&
        pCreateInfo->costFormat != VK_FORMAT_R8_UINT))
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);

   uint32_t radius;
   switch (pCreateInfo->performanceLevel) {
   case VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_FAST_NV: radius = 4; break;
   case VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_UNKNOWN_NV:
   case VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_MEDIUM_NV: radius = 8; break;
   case VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_SLOW_NV: radius = 16; break;
   default: return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   struct nvk_optical_flow_session *sess =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sess),
                       VK_OBJECT_TYPE_OPTICAL_FLOW_SESSION_NV);
   if (!sess)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   sess->width = pCreateInfo->width;
   sess->height = pCreateInfo->height;
   sess->image_format = pCreateInfo->imageFormat;
   /* The 1x1, 2x2 and 4x4 grid bit values equal their pixel spacing. */
   sess->grid = pCreateInfo->outputGridSize;
   sess->radius = radius;
   sess->flags = flags;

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
   if (!sess)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   unsigned binding;
   VkFormat format = VK_FORMAT_R16G16_SINT;
   uint32_t grid = sess->grid;
   switch (bindingPoint) {
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV:
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV:
      binding = bindingPoint == VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV ? 0 : 1;
      format = sess->image_format;
      grid = 1;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV:
      binding = 2;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_COST_NV:
      if (!(sess->flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV))
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      binding = 3;
      format = VK_FORMAT_R8_UINT;
      break;
   case VK_OPTICAL_FLOW_SESSION_BINDING_POINT_HINT_NV:
      if (!(sess->flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_HINT_BIT_NV))
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      binding = 4;
      grid = 4;
      break;
   default:
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   VK_FROM_HANDLE(nvk_image_view, iv, view);
   if (iv && (iv->vk.format != format || iv->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
              iv->vk.extent.width != DIV_ROUND_UP(sess->width, grid) ||
              iv->vk.extent.height != DIV_ROUND_UP(sess->height, grid) ||
              iv->vk.image->samples != VK_SAMPLE_COUNT_1_BIT ||
              !(iv->vk.usage & (binding < 2 ? VK_IMAGE_USAGE_SAMPLED_BIT :
                                               VK_IMAGE_USAGE_STORAGE_BIT))))
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);

   sess->bindings[binding] = (VkDescriptorImageInfo) {
      .imageView = view, .imageLayout = layout,
   };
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

   const VkDescriptorSetLayoutBinding bindings[5] = {
      { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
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
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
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
   /* This search has no hidden temporal state, so DISABLE_TEMPORAL_HINTS
    * is always respected. Explicit external hint images remain independent. */
   if (!sess || !pExecuteInfo || pExecuteInfo->regionCount ||
       (pExecuteInfo->flags & ~VK_OPTICAL_FLOW_EXECUTE_DISABLE_TEMPORAL_HINTS_BIT_NV)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   bool cost = sess->flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV;
   bool hint = sess->flags & VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_HINT_BIT_NV;
   if (!sess->bindings[0].imageView || !sess->bindings[1].imageView ||
       !sess->bindings[2].imageView || (cost && !sess->bindings[3].imageView) ||
       (hint && !sess->bindings[4].imageView)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_INITIALIZATION_FAILED);
      return;
   }

   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkSampler sampler = VK_NULL_HANDLE;
   VkResult result = nvk_of_get_pipeline(dev, &dsl, &layout, &pipe, &sampler);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct nvk_of_push pc = {
      .width = sess->width,
      .height = sess->height,
      .grid_size = sess->grid,
      .has_cost = cost,
      .flow_w = DIV_ROUND_UP(sess->width, sess->grid),
      .flow_h = DIV_ROUND_UP(sess->height, sess->grid),
      .search_radius = sess->radius,
      .has_hint = hint,
      .monochrome = sess->image_format == VK_FORMAT_R8_UNORM,
   };

   VkDescriptorImageInfo descriptors[5];
   memcpy(descriptors, sess->bindings, sizeof(descriptors));
   descriptors[0].sampler = descriptors[1].sampler = sampler;
   VkWriteDescriptorSet writes[ARRAY_SIZE(descriptors)];
   for (unsigned i = 0; i < ARRAY_SIZE(writes); i++) {
      writes[i] = (VkWriteDescriptorSet) {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
                                   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &descriptors[i],
      };
   }

   /* Preserve the application's compute pipeline and descriptor state as
    * for the other NVK meta dispatches. */
   assert(cmd->state.cs.descriptors.flush_root == NULL);
   struct nvk_compute_state saved = cmd->state.cs;
   nvk_cmd_invalidate_compute_state(cmd);
   struct nv_push *p = nvk_cmd_buffer_push(cmd, 1);
   P_IMMD_WORD(p, NV90C0, SET_RENDER_ENABLE_OVERRIDE, MODE_ALWAYS_RENDER);
   dev->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  layout, 0, ARRAY_SIZE(writes), writes);
   dev->vk.dispatch_table.CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                           0, sizeof(pc), &pc);
   dev->vk.dispatch_table.CmdDispatch(commandBuffer,
                                      DIV_ROUND_UP(pc.flow_w, 8u),
                                      DIV_ROUND_UP(pc.flow_h, 8u), 1);
   p = nvk_cmd_buffer_push(cmd, 1);
   P_IMMD_WORD(p, NV90C0, SET_RENDER_ENABLE_OVERRIDE, MODE_USE_RENDER_ENABLE);
   nvk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   cmd->state.cs = saved;
}
