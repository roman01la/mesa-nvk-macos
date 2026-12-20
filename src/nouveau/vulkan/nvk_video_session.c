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
#include "nvidia/video/nvdec_drv.h"

/* Profile, format and session queries must agree with device enumeration.
 * The current NVDEC/NVENC paths only support NV12 8-bit surfaces. */
static VkResult
nvk_video_validate_profile(const struct nvk_physical_device *pdev,
                           const VkVideoProfileInfoKHR *profile)
{
   if (!profile)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR ||
       profile->chromaBitDepth != profile->lumaBitDepth ||
       profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   switch (profile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: {
      const VkVideoDecodeH264ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_DECODE_H264_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_decode_h264 && p &&
          p->pictureLayout == VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR &&
          (p->stdProfileIdc == STD_VIDEO_H264_PROFILE_IDC_BASELINE ||
           p->stdProfileIdc == STD_VIDEO_H264_PROFILE_IDC_MAIN ||
           p->stdProfileIdc == STD_VIDEO_H264_PROFILE_IDC_HIGH))
         return VK_SUCCESS;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: {
      const VkVideoDecodeH265ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_DECODE_H265_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_decode_h265 && p && p->stdProfileIdc == STD_VIDEO_H265_PROFILE_IDC_MAIN)
         return VK_SUCCESS;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: {
      const VkVideoDecodeAV1ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_DECODE_AV1_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_decode_av1 && p && p->stdProfile == STD_VIDEO_AV1_PROFILE_MAIN &&
          !p->filmGrainSupport)
         return VK_SUCCESS;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: {
      const VkVideoEncodeH264ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_ENCODE_H264_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_encode_h264 && p &&
          (p->stdProfileIdc == STD_VIDEO_H264_PROFILE_IDC_MAIN ||
           p->stdProfileIdc == STD_VIDEO_H264_PROFILE_IDC_HIGH))
         return VK_SUCCESS;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: {
      const VkVideoEncodeH265ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_ENCODE_H265_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_encode_h265 && p && p->stdProfileIdc == STD_VIDEO_H265_PROFILE_IDC_MAIN)
         return VK_SUCCESS;
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: {
      const VkVideoEncodeAV1ProfileInfoKHR *p =
         vk_find_struct_const(profile->pNext, VIDEO_ENCODE_AV1_PROFILE_INFO_KHR);
      if (pdev->vk.supported_extensions.table.KHR_video_encode_av1 && p && p->stdProfile == STD_VIDEO_AV1_PROFILE_MAIN)
         return VK_SUCCESS;
      break;
   }
   default:
      break;
   }
   return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateVideoSessionKHR(VkDevice _device,
                          const VkVideoSessionCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);

   VkResult check = nvk_video_validate_profile(nvk_device_physical(dev),
                                               pCreateInfo->pVideoProfile);
   if (check != VK_SUCCESS)
      return check;
   if (pCreateInfo->pictureFormat != VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
       (pCreateInfo->maxDpbSlots &&
        pCreateInfo->referencePictureFormat != VK_FORMAT_G8_B8R8_2PLANE_420_UNORM))
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
   VkVideoCapabilitiesKHR caps = { .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR };
   check = nvk_GetPhysicalDeviceVideoCapabilitiesKHR(
      nvk_physical_device_to_handle(nvk_device_physical_mut(dev)),
      pCreateInfo->pVideoProfile, &caps);
   if (check != VK_SUCCESS)
      return check;
   if (pCreateInfo->maxCodedExtent.width < caps.minCodedExtent.width ||
       pCreateInfo->maxCodedExtent.height < caps.minCodedExtent.height ||
       pCreateInfo->maxCodedExtent.width > caps.maxCodedExtent.width ||
       pCreateInfo->maxCodedExtent.height > caps.maxCodedExtent.height ||
       pCreateInfo->maxDpbSlots > caps.maxDpbSlots ||
       pCreateInfo->maxActiveReferencePictures > caps.maxActiveReferencePictures)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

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
      uint64_t max_width_in_mb = DIV_ROUND_UP(vid->vk.max_coded.width, 16);
      uint64_t max_height_in_mb = DIV_ROUND_UP(vid->vk.max_coded.height, 16);
      uint64_t coloc_size = align(align(max_height_in_mb, 2) * (max_width_in_mb * 64) - 63, 0x100);
      coloc_size *= MAX2(vid->vk.max_dpb_slots, vid->vk.max_active_ref_pics + 1);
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
      uint64_t aw = align(vid->vk.max_coded.width, 64);
      uint64_t ah = align(vid->vk.max_coded.height, 64);
      uint64_t coloc_size = 17 * (aw * ah / 16);
      uint64_t filter_size = (480 + 3840 + 60) * ah;
      uint64_t sao_size = 3840 * ah;
      uint64_t hist_size = MAX2(256 * 1024, aw * 1024);
      vid->mems[0] = (struct nvk_vid_mem) { .size_B = coloc_size,  .align_B = 256 };
      vid->mems[1] = (struct nvk_vid_mem) { .size_B = filter_size, .align_B = 256 };
      vid->mems[2] = (struct nvk_vid_mem) { .size_B = sao_size,    .align_B = 256 };
      vid->mems[3] = (struct nvk_vid_mem) { .size_B = hist_size,   .align_B = 256 };
      vid->mems[4] = (struct nvk_vid_mem) { .size_B = hist_size,   .align_B = 256 }; /* intra */
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: {
      uint64_t w = vid->vk.max_coded.width, h = vid->vk.max_coded.height;
      uint64_t filter_size = AV1_DBLK_TOP_BUF_SIZE(w) + AV1_DBLK_LEFT_BUF_SIZE(h) +
                             AV1_CDEF_LEFT_BUF_SIZE(h) + AV1_LR_LEFT_BUF_SIZE(h) +
                             AV1_HUS_LEFT_BUF_SIZE(h) + AV1_FGS_LEFT_BUF_SIZE(h);
      /* One persistent set of prediction state per AV1 DPB slot. */
      uint64_t sizes[] = {
         8 * AV1_TEMPORAL_MV_BUF_SIZE(w, h),
         8 * AV1_SEGMENT_ID_BUF_SIZE(w, h),
         8 * 65536, filter_size,
         AV1_GLOBAL_MOTION_BUF_SIZE + AV1_FGS_BUF_SIZE,
         AV1_INTRA_TOP_BUF_SIZE, 65536, 4096,
      };
      STATIC_ASSERT(ARRAY_SIZE(sizes) == ARRAY_SIZE(vid->mems));
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
         vid->mems[i] = (struct nvk_vid_mem){ .size_B = sizes[i], .align_B = 256 };
      break;
   }

   case VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR:
   case VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: {
      /* Setup and status are command-local uploads. */
      vid->mems[0] = (struct nvk_vid_mem){ .size_B = 262144, .align_B = 256 };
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

   struct nvk_vid_mem proposed[ARRAY_SIZE(vid->mems)];
   memcpy(proposed, vid->mems, sizeof(proposed));
   for (unsigned i = 0; i < videoSessionBindMemoryCount; i++) {
      const VkBindVideoSessionMemoryInfoKHR *info = &pBindSessionMemoryInfos[i];
      VK_FROM_HANDLE(nvk_device_memory, mem, info->memory);
      if (info->memoryBindIndex >= ARRAY_SIZE(proposed) || !mem ||
          !mem->mem || !mem->mem->va)
         return VK_ERROR_INITIALIZATION_FAILED;
      struct nvk_vid_mem *m = &proposed[info->memoryBindIndex];
      if (!m->size_B || m->addr || info->memoryOffset % m->align_B ||
          info->memorySize < m->size_B || info->memoryOffset > mem->vk.size ||
          info->memorySize > mem->vk.size - info->memoryOffset)
         return VK_ERROR_INITIALIZATION_FAILED;
      if (!mem->mem->va->addr || info->memoryOffset > UINT64_MAX - mem->mem->va->addr)
         return VK_ERROR_INITIALIZATION_FAILED;
      m->addr = mem->mem->va->addr + info->memoryOffset;
      /* Video class methods pass addresses shifted right by eight. */
      if (!m->addr || (m->addr & 255) || m->addr >= (1ull << 40) ||
          m->size_B > (1ull << 40) - m->addr)
         return VK_ERROR_INITIALIZATION_FAILED;
   }
   memcpy(vid->mems, proposed, sizeof(proposed));
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                          const VkVideoProfileInfoKHR *pVideoProfile,
                                          VkVideoCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VkResult result = nvk_video_validate_profile(pdev, pVideoProfile);
   if (result != VK_SUCCESS)
      return result;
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

   switch (pVideoProfile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: {
      struct VkVideoDecodeH264CapabilitiesKHR *ext =
         vk_find_struct(pCapabilities->pNext,
                        VIDEO_DECODE_H264_CAPABILITIES_KHR);

      pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;
      pCapabilities->maxDpbSlots = 17;
      pCapabilities->maxActiveReferencePictures = 16;
      if (ext) {
         ext->fieldOffsetGranularity = (VkOffset2D){0, 0};
         ext->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_2;
      }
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
      pCapabilities->maxDpbSlots = 0;
      pCapabilities->maxActiveReferencePictures = 0;
      struct VkVideoEncodeCapabilitiesKHR *enc =
         vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_CAPABILITIES_KHR);
      if (enc) {
         enc->flags = 0;
         enc->rateControlModes = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
         enc->maxRateControlLayers = 0;
         enc->maxBitrate = 0;
         enc->maxQualityLevels = 1;
         enc->encodeInputPictureGranularity = (VkExtent2D){ 16, 16 };
         enc->supportedEncodeFeedbackFlags = 0;
      }
      if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
         struct VkVideoEncodeH264CapabilitiesKHR *h264 =
            vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_H264_CAPABILITIES_KHR);
         if (h264) {
            h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_6_2;
            h264->maxSliceCount = 1;
            h264->maxPPictureL0ReferenceCount = 0;
            h264->maxBPictureL0ReferenceCount = 0;
            h264->maxL1ReferenceCount = 0;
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
            h265->maxSliceSegmentCount = 1;
            h265->ctbSizes = VK_VIDEO_ENCODE_H265_CTB_SIZE_32_BIT_KHR | VK_VIDEO_ENCODE_H265_CTB_SIZE_64_BIT_KHR;
            h265->transformBlockSizes = VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_4_BIT_KHR |
                                        VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_32_BIT_KHR;
            h265->maxPPictureL0ReferenceCount = 0;
            h265->maxBPictureL0ReferenceCount = 0;
            h265->maxL1ReferenceCount = 0;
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
            av1->maxTiles = (VkExtent2D){ 1, 1 };
            av1->minTileSize = (VkExtent2D){ 64, 64 };
            av1->maxTileSize = (VkExtent2D){ 4096, 4096 };
            av1->superblockSizes = VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_64_BIT_KHR |
                                   VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_128_BIT_KHR;
            av1->maxSingleReferenceCount = 0;
            av1->maxUnidirectionalCompoundReferenceCount = 0;
            av1->maxBidirectionalCompoundReferenceCount = 0;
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
      VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;
   const VkImageUsageFlags supported_usage = decode_usage | encode_usage;

   const VkImageUsageFlags video_usage = pVideoFormatInfo->imageUsage &
      (supported_usage |
       VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR |
       VK_IMAGE_USAGE_VIDEO_DECODE_SRC_BIT_KHR |
       VK_IMAGE_USAGE_VIDEO_ENCODE_DST_BIT_KHR);

   if (video_usage & ~supported_usage)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   if (video_usage == 0)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pVideoFormatInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   if (!list || !list->profileCount || !list->pProfiles)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   VkImageUsageFlags supported = 0;
   for (uint32_t i = 0; i < list->profileCount; i++) {
      const VkVideoProfileInfoKHR *profile = &list->pProfiles[i];
      VkResult result = nvk_video_validate_profile(pdev, profile);
      if (result != VK_SUCCESS)
         return result;
      supported |= (profile->videoCodecOperation & (VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR |
                                                   VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR |
                                                   VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR))
                   ? decode_usage : encode_usage;
   }
   if (video_usage & ~supported)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;
   vk_outarray_append_typed(VkVideoFormatPropertiesKHR, &out, p) {
      p->format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      p->componentMapping = (VkComponentMapping){0};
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
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR *pQualityLevelInfo,
   VkVideoEncodeQualityLevelPropertiesKHR *pQualityLevelProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VkResult result = nvk_video_validate_profile(pdev, pQualityLevelInfo->pVideoProfile);
   if (result != VK_SUCCESS)
      return result;
   if (pQualityLevelInfo->qualityLevel != 0)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   pQualityLevelProperties->preferredRateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
   pQualityLevelProperties->preferredRateControlLayerCount = 0;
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
