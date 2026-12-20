/*
 * Copyright © 2023 Collabora, Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_video_session.h"

#include "vk_alloc.h"
#include "nvk_device.h"
#include "nvk_cmd_buffer.h"
#include "nvk_physical_device.h"
#include "nvk_rust.h"
#include "nvk_entrypoints.h"

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateVideoSessionKHR(VkDevice _device,
                          const VkVideoSessionCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);

   struct nvk_video_session *vid =
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*vid), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!vid)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_video_session_init(&dev->vk, &vid->vk, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, vid);
      return result;
   }

   assert(util_bitcount(vid->vk.op) == 1);
   switch (vid->vk.op) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: {
      uint64_t max_width_in_mb = vid->vk.max_coded.width / 16;
      uint64_t max_height_in_mb = vid->vk.max_coded.height / 16;
      uint64_t coloc_size = align(align(max_height_in_mb, 2) * (max_width_in_mb * 64) - 63, 0x100);
      coloc_size *= vid->vk.max_active_ref_pics + 1; /* Max number of references frames, plus current frame */
      uint64_t mbhist_size  = align(max_width_in_mb * 104, 0x100);
      uint64_t history_size = align(max_width_in_mb * 0x300, 0x200);

      vid->mems[0] = (struct nvk_vid_mem) {
         .size_B = coloc_size,
         .align_B = 256,
      };
      vid->mems[1] = (struct nvk_vid_mem) {
         .size_B = mbhist_size,
         .align_B = 256,
      };
      vid->mems[2] = (struct nvk_vid_mem) {
         .size_B = history_size,
         .align_B = 256,
      };
      nvk_video_create_video_session(vid);
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: {
      uint64_t w_ctb = DIV_ROUND_UP(vid->vk.max_coded.width, 16);
      uint64_t h_ctb = DIV_ROUND_UP(vid->vk.max_coded.height, 16);
      uint64_t coloc_size  = align64(MAX2(w_ctb * h_ctb * 64ULL, 4096ULL) * (vid->vk.max_dpb_slots + 1ULL), 256);
      uint64_t filter_size = align64(MAX2(w_ctb * h_ctb * 256ULL, 65536ULL), 256);
      uint64_t sao_size    = align64(MAX2(w_ctb * h_ctb * 128ULL, 65536ULL), 256);
      uint64_t hist_size   = align64(MAX2(w_ctb * 0x400ULL, 65536ULL), 256);
      vid->mems[0] = (struct nvk_vid_mem) { .size_B = coloc_size,  .align_B = 256 };
      vid->mems[1] = (struct nvk_vid_mem) { .size_B = filter_size, .align_B = 256 };
      vid->mems[2] = (struct nvk_vid_mem) { .size_B = sao_size,    .align_B = 256 };
      vid->mems[3] = (struct nvk_vid_mem) { .size_B = hist_size,   .align_B = 256 };
      vid->mems[4] = (struct nvk_vid_mem) { .size_B = 65536,       .align_B = 256 }; /* tile/scaling */
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: {
      uint64_t w_sb = DIV_ROUND_UP(vid->vk.max_coded.width, 64);
      uint64_t h_sb = DIV_ROUND_UP(vid->vk.max_coded.height, 64);
      uint64_t mv_size    = align64(MAX2(w_sb * h_sb * 1024ULL, 65536ULL) * (vid->vk.max_dpb_slots + 1ULL), 256);
      uint64_t seg_size   = align64(MAX2(w_sb * h_sb * 128ULL, 16384ULL), 256);
      uint64_t prob_size  = 65536;
      uint64_t filt_size  = align64(MAX2(w_sb * h_sb * 2048ULL, 131072ULL), 256);
      uint64_t fg_size    = 65536;
      vid->mems[0] = (struct nvk_vid_mem) { .size_B = mv_size,   .align_B = 256 };
      vid->mems[1] = (struct nvk_vid_mem) { .size_B = seg_size,  .align_B = 256 };
      vid->mems[2] = (struct nvk_vid_mem) { .size_B = prob_size, .align_B = 256 };
      vid->mems[3] = (struct nvk_vid_mem) { .size_B = filt_size, .align_B = 256 };
      vid->mems[4] = (struct nvk_vid_mem) { .size_B = fg_size,   .align_B = 256 };
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: {
      /* NVENC0 (0xCFB7) iohistory, pic setup, and status scratch buffers */
      vid->mems[0] = (struct nvk_vid_mem) { .size_B = 262144, .align_B = 256 }; /* iohistory */
      vid->mems[1] = (struct nvk_vid_mem) { .size_B = 65536,  .align_B = 256 }; /* pic setup */
      vid->mems[2] = (struct nvk_vid_mem) { .size_B = 4096,   .align_B = 256 }; /* status */
      break;
   }

   default:
      vk_video_session_finish(&vid->vk);
      vk_free2(&dev->vk.alloc, pAllocator, vid);
      return vk_error(dev, VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);
   }

   *pVideoSession = nvk_video_session_to_handle(vid);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyVideoSessionKHR(VkDevice _device, VkVideoSessionKHR videoSession,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_video_session, vid, videoSession);

   if (vid == NULL)
      return;

   if (vid->rust)
      nvk_video_destroy_video_session(vid);

   vk_video_session_finish(&vid->vk);
   vk_free2(&dev->vk.alloc, pAllocator, vid);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetVideoSessionMemoryRequirementsKHR(VkDevice _device,
   VkVideoSessionKHR videoSession,
   uint32_t *pMemoryRequirementsCount,
   VkVideoSessionMemoryRequirementsKHR *pMemoryRequirements)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_video_session, vid, videoSession);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const uint32_t memory_type_bits = BITFIELD_MASK(pdev->mem_type_count);

   VK_OUTARRAY_MAKE_TYPED(VkVideoSessionMemoryRequirementsKHR, out,
                          pMemoryRequirements, pMemoryRequirementsCount);

   for (unsigned i = 0; i < ARRAY_SIZE(vid->mems); i++) {
      if (vid->mems[i].size_B == 0)
         continue;

      vk_outarray_append_typed(VkVideoSessionMemoryRequirementsKHR, &out, m) {
         m->memoryBindIndex = i;
         m->memoryRequirements.size = vid->mems[i].size_B;
         m->memoryRequirements.alignment = vid->mems[i].align_B;
         m->memoryRequirements.memoryTypeBits = memory_type_bits;
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BindVideoSessionMemoryKHR(VkDevice _device,
   VkVideoSessionKHR videoSession,
   uint32_t videoSessionBindMemoryCount,
   const VkBindVideoSessionMemoryInfoKHR *pBindSessionMemoryInfos)
{
   VK_FROM_HANDLE(nvk_video_session, vid, videoSession);

   for (unsigned i = 0; i < videoSessionBindMemoryCount; i++) {
      const VkBindVideoSessionMemoryInfoKHR *info = &pBindSessionMemoryInfos[i];
      VK_FROM_HANDLE(nvk_device_memory, mem, info->memory);

      assert(info->memoryBindIndex < ARRAY_SIZE(vid->mems));
      if (info->memoryBindIndex >= ARRAY_SIZE(vid->mems))
         continue;

      vid->mems[info->memoryBindIndex].addr =
         mem->mem->va->addr + info->memoryOffset;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                          const VkVideoProfileInfoKHR *pVideoProfile,
                                          VkVideoCapabilitiesKHR *pCapabilities)
{
   pCapabilities->flags = 0;
   pCapabilities->minBitstreamBufferOffsetAlignment = 256;
   pCapabilities->minBitstreamBufferSizeAlignment = 256;
   pCapabilities->pictureAccessGranularity.width = VK_VIDEO_H264_MACROBLOCK_WIDTH;
   pCapabilities->pictureAccessGranularity.height = VK_VIDEO_H264_MACROBLOCK_HEIGHT;
   pCapabilities->minCodedExtent.width = 48;
   pCapabilities->minCodedExtent.height = VK_VIDEO_H264_MACROBLOCK_HEIGHT;
   pCapabilities->maxCodedExtent.width = 4096;
   pCapabilities->maxCodedExtent.height = 4096;

   struct VkVideoDecodeCapabilitiesKHR *dec_caps =
      vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_CAPABILITIES_KHR);
   if (dec_caps)
      dec_caps->flags = VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR;

   /* H264 allows different luma and chroma bit depths */
   if (pVideoProfile->lumaBitDepth != pVideoProfile->chromaBitDepth)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   if (pVideoProfile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   switch (pVideoProfile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: {
      const struct VkVideoDecodeH264ProfileInfoKHR *h264_profile =
         vk_find_struct_const(pVideoProfile->pNext,
                              VIDEO_DECODE_H264_PROFILE_INFO_KHR);
      struct VkVideoDecodeH264CapabilitiesKHR *ext =
         vk_find_struct(pCapabilities->pNext,
                        VIDEO_DECODE_H264_CAPABILITIES_KHR);

      if (h264_profile->stdProfileIdc != STD_VIDEO_H264_PROFILE_IDC_BASELINE &&
          h264_profile->stdProfileIdc != STD_VIDEO_H264_PROFILE_IDC_MAIN &&
          h264_profile->stdProfileIdc != STD_VIDEO_H264_PROFILE_IDC_HIGH)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

      if (pVideoProfile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

      pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;
      pCapabilities->maxDpbSlots = 17;
      pCapabilities->maxActiveReferencePictures = 16;
      ext->fieldOffsetGranularity.x = 0;
      ext->fieldOffsetGranularity.y = 0;
      ext->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_2;
      strcpy(pCapabilities->stdHeaderVersion.extensionName,
             VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION;
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: {
      struct VkVideoDecodeH265CapabilitiesKHR *ext =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_H265_CAPABILITIES_KHR);
      pCapabilities->maxCodedExtent.width = 8192;
      pCapabilities->maxCodedExtent.height = 8192;
      pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;
      pCapabilities->maxDpbSlots = 16;
      pCapabilities->maxActiveReferencePictures = 15;
      if (ext)
         ext->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_6_2;
      strcpy(pCapabilities->stdHeaderVersion.extensionName,
             VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION;
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: {
      struct VkVideoDecodeAV1CapabilitiesKHR *ext =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_AV1_CAPABILITIES_KHR);
      pCapabilities->maxCodedExtent.width = 8192;
      pCapabilities->maxCodedExtent.height = 8192;
      pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;
      pCapabilities->maxDpbSlots = 8;
      pCapabilities->maxActiveReferencePictures = 7;
      if (ext)
         ext->maxLevel = STD_VIDEO_AV1_LEVEL_6_3;
      strcpy(pCapabilities->stdHeaderVersion.extensionName,
             VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_EXTENSION_NAME);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_SPEC_VERSION;
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: {
      pCapabilities->maxCodedExtent.width = 8192;
      pCapabilities->maxCodedExtent.height = 8192;
      pCapabilities->maxDpbSlots = 8;
      pCapabilities->maxActiveReferencePictures = 4;
      struct VkVideoEncodeCapabilitiesKHR *enc =
         vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_CAPABILITIES_KHR);
      if (enc) {
         enc->flags = 0;
         enc->rateControlModes = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR |
                                 VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR |
                                 VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR |
                                 VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
         enc->maxRateControlLayers = 1;
         enc->maxBitrate = 400000000ULL;
         enc->maxQualityLevels = 3;
         enc->encodeInputPictureGranularity = (VkExtent2D){ 16, 16 };
         enc->supportedEncodeFeedbackFlags =
            VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
            VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR;
      }
      if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
         struct VkVideoEncodeH264CapabilitiesKHR *h264 =
            vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_H264_CAPABILITIES_KHR);
         if (h264) {
            h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_6_2;
            h264->maxSliceCount = 16;
            h264->maxPPictureL0ReferenceCount = 4;
            h264->maxBPictureL0ReferenceCount = 4;
            h264->maxL1ReferenceCount = 2;
         }
         strcpy(pCapabilities->stdHeaderVersion.extensionName,
                VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION;
      } else if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR) {
         struct VkVideoEncodeH265CapabilitiesKHR *h265 =
            vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_H265_CAPABILITIES_KHR);
         if (h265) {
            h265->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_6_2;
            h265->maxSliceSegmentCount = 16;
            h265->ctbSizes = VK_VIDEO_ENCODE_H265_CTB_SIZE_32_BIT_KHR | VK_VIDEO_ENCODE_H265_CTB_SIZE_64_BIT_KHR;
            h265->transformBlockSizes = VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_4_BIT_KHR |
                                        VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_32_BIT_KHR;
            h265->maxPPictureL0ReferenceCount = 4;
            h265->maxBPictureL0ReferenceCount = 4;
            h265->maxL1ReferenceCount = 2;
         }
         strcpy(pCapabilities->stdHeaderVersion.extensionName,
                VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION;
      } else {
         struct VkVideoEncodeAV1CapabilitiesKHR *av1 =
            vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_AV1_CAPABILITIES_KHR);
         if (av1) {
            av1->maxLevel = STD_VIDEO_AV1_LEVEL_6_3;
            av1->maxTiles = (VkExtent2D){ 8, 8 };
            av1->minTileSize = (VkExtent2D){ 64, 64 };
            av1->maxTileSize = (VkExtent2D){ 4096, 4096 };
            av1->superblockSizes = VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_64_BIT_KHR |
                                   VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_128_BIT_KHR;
            av1->maxSingleReferenceCount = 4;
            av1->maxUnidirectionalCompoundReferenceCount = 2;
            av1->maxBidirectionalCompoundReferenceCount = 2;
         }
         strcpy(pCapabilities->stdHeaderVersion.extensionName,
                VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_SPEC_VERSION;
      }
      break;
   }

   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceVideoFormatPropertiesKHR(VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoFormatInfoKHR *pVideoFormatInfo,
   uint32_t *pVideoFormatPropertyCount,
   VkVideoFormatPropertiesKHR *pVideoFormatProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkVideoFormatPropertiesKHR, out,
                          pVideoFormatProperties, pVideoFormatPropertyCount);

   const VkImageUsageFlags decode_usage =
      VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR;
   const VkImageUsageFlags encode_usage =
      VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
   const VkImageUsageFlags supported_usage = decode_usage | encode_usage;

   const VkImageUsageFlags video_usage = pVideoFormatInfo->imageUsage &
      (supported_usage |
       VK_IMAGE_USAGE_VIDEO_DECODE_SRC_BIT_KHR |
       VK_IMAGE_USAGE_VIDEO_ENCODE_DST_BIT_KHR);

   if (video_usage & ~supported_usage)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   if (video_usage == 0)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   static const VkFormat fmts[2] = {
      VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
   };
   for (size_t i = 0; i < ARRAY_SIZE(fmts); i++) {
      vk_outarray_append_typed(VkVideoFormatPropertiesKHR, &out, p) {
         p->format = fmts[i];
         p->imageType = VK_IMAGE_TYPE_2D;
         p->imageTiling = VK_IMAGE_TILING_OPTIMAL;
         p->imageCreateFlags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                               VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                               VK_IMAGE_CREATE_ALIAS_BIT;
         p->imageUsageFlags = pVideoFormatInfo->imageUsage |
                              ((video_usage & decode_usage) ? decode_usage : 0) |
                              ((video_usage & encode_usage) ? encode_usage : 0) |
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR *pQualityLevelInfo,
   VkVideoEncodeQualityLevelPropertiesKHR *pQualityLevelProperties)
{
   (void)physicalDevice;
   (void)pQualityLevelInfo;
   pQualityLevelProperties->preferredRateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
   pQualityLevelProperties->preferredRateControlLayerCount = 1;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetEncodedVideoSessionParametersKHR(
   VkDevice device,
   const VkVideoEncodeSessionParametersGetInfoKHR *pVideoSessionParametersInfo,
   VkVideoEncodeSessionParametersFeedbackInfoKHR *pFeedbackInfo,
   size_t *pDataSize,
   void *pData)
{
   (void)device;
   VK_FROM_HANDLE(vk_video_session_parameters, templ,
                  pVideoSessionParametersInfo->videoSessionParameters);
   size_t total_size = 0;
   size_t size_limit = pData ? *pDataSize : 0;
   VkBool32 has_overrides = VK_FALSE;

   switch (templ->op) {
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: {
      const struct VkVideoEncodeH264SessionParametersGetInfoKHR *h264_get =
         vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                              VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR);
      struct VkVideoEncodeH264SessionParametersFeedbackInfoKHR *h264_fb =
         pFeedbackInfo ? vk_find_struct(pFeedbackInfo->pNext,
                                        VIDEO_ENCODE_H264_SESSION_PARAMETERS_FEEDBACK_INFO_KHR)
                       : NULL;
      size_t sps_size = 0, pps_size = 0;
      if (h264_get && h264_get->writeStdSPS) {
         const StdVideoH264SequenceParameterSet *sps =
            vk_video_find_h264_enc_std_sps(templ, h264_get->stdSPSId);
         if (sps) {
            vk_video_encode_h264_sps(sps, size_limit, &sps_size, pData);
            size_limit = size_limit > sps_size ? size_limit - sps_size : 0;
         }
         if (h264_fb)
            h264_fb->hasStdSPSOverrides = VK_FALSE;
      }
      if (h264_get && h264_get->writeStdPPS) {
         const StdVideoH264PictureParameterSet *pps =
            vk_video_find_h264_enc_std_pps(templ, h264_get->stdPPSId);
         if (pps) {
            char *dst = pData ? (char *)pData + sps_size : NULL;
            vk_video_encode_h264_pps(
               pps, templ->h264_enc.profile_idc == STD_VIDEO_H264_PROFILE_IDC_HIGH,
               size_limit, &pps_size, dst);
         }
         if (h264_fb)
            h264_fb->hasStdPPSOverrides = VK_FALSE;
      }
      total_size = sps_size + pps_size;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: {
      const struct VkVideoEncodeH265SessionParametersGetInfoKHR *h265_get =
         vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                              VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR);
      struct VkVideoEncodeH265SessionParametersFeedbackInfoKHR *h265_fb =
         pFeedbackInfo ? vk_find_struct(pFeedbackInfo->pNext,
                                        VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR)
                       : NULL;
      size_t vps_size = 0, sps_size = 0, pps_size = 0;
      if (h265_get && h265_get->writeStdVPS) {
         const StdVideoH265VideoParameterSet *vps =
            vk_video_find_h265_enc_std_vps(templ, h265_get->stdVPSId);
         if (vps) {
            vk_video_encode_h265_vps(vps, size_limit, &vps_size, pData);
            size_limit = size_limit > vps_size ? size_limit - vps_size : 0;
         }
         if (h265_fb)
            h265_fb->hasStdVPSOverrides = VK_FALSE;
      }
      if (h265_get && h265_get->writeStdSPS) {
         const StdVideoH265SequenceParameterSet *sps =
            vk_video_find_h265_enc_std_sps(templ, h265_get->stdSPSId);
         if (sps) {
            char *dst = pData ? (char *)pData + vps_size : NULL;
            vk_video_encode_h265_sps(sps, size_limit, &sps_size, dst);
            size_limit = size_limit > sps_size ? size_limit - sps_size : 0;
         }
         if (h265_fb)
            h265_fb->hasStdSPSOverrides = VK_FALSE;
      }
      if (h265_get && h265_get->writeStdPPS) {
         const StdVideoH265PictureParameterSet *pps =
            vk_video_find_h265_enc_std_pps(templ, h265_get->stdPPSId);
         if (pps) {
            char *dst = pData ? (char *)pData + vps_size + sps_size : NULL;
            vk_video_encode_h265_pps(pps, size_limit, &pps_size, dst);
         }
         if (h265_fb)
            h265_fb->hasStdPPSOverrides = VK_FALSE;
      }
      total_size = vps_size + sps_size + pps_size;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: {
      vk_video_encode_av1_seq_hdr(templ, size_limit, &total_size, pData);
      break;
   }
   default:
      break;
   }

   if (pFeedbackInfo)
      pFeedbackInfo->hasOverrides = has_overrides;

   if (pData && *pDataSize < total_size) {
      *pDataSize = 0;
      return VK_INCOMPLETE;
   }

   *pDataSize = total_size;
   return VK_SUCCESS;
}
