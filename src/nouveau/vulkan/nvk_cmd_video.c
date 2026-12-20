/*
 * Copyright © 2023 Collabora, Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_cmd_buffer.h"

#include "nvk_buffer.h"
#include "nvk_entrypoints.h"
#include "nvk_image.h"
#include "nvk_image_view.h"
#include "nvk_rust.h"
#include "nvk_video_session.h"

#include "nv_push_cl906f.h"

#include "nvidia/classes/clc9b0.h"
#include "nvidia/classes/clc9b7.h"
#include "nvidia/video/nvdec_drv.h"
#include "nvidia/video/nvenc_drv.h"
#include "vk_util.h"

#ifndef NV_NVENC_DRV_MAGIC_VALUE
#define NV_NVENC_DRV_MAGIC_VALUE 0xC9B70006U
#endif

/* Every surface and bitstream offset method carries address bits 8..39.
 * Never substitute a setup or status allocation for a missing buffer. */
static bool
video_address(uint64_t va, uint64_t size)
{
   return va && !(va & 255) && va < (1ull << 40) && size &&
          size <= (1ull << 40) - va;
}

static bool
video_bitstream(VkBuffer handle, uint64_t offset, uint64_t size, uint64_t *va)
{
   VK_FROM_HANDLE(nvk_buffer, buf, handle);
   if (!buf || !buf->vk.device_address || offset > buf->vk.size ||
       size > buf->vk.size - offset || size > UINT32_MAX - 256 ||
       offset > UINT64_MAX - buf->vk.device_address)
      return false;
   *va = buf->vk.device_address + offset;
   return video_address(*va, size);
}

static bool
video_upload(struct nvk_cmd_buffer *cmd, uint32_t size, uint64_t *va, void **map)
{
   VkResult result = nvk_cmd_buffer_upload_alloc(cmd, size, 256, va, map);
   if (result != VK_SUCCESS || !*map || !video_address(*va, size)) {
      vk_command_buffer_set_error(&cmd->vk, result == VK_SUCCESS ?
                                  VK_ERROR_OUT_OF_DEVICE_MEMORY : result);
      return false;
   }
   memset(*map, 0, size);
   return true;
}

struct video_surface {
   uint64_t y, uv;
   uint32_t pitch, cpitch;
   uint32_t gob_height;
   VkExtent2D extent;
};

static bool
video_surface(const struct nvk_video_session *vid,
              const VkVideoPictureResourceInfoKHR *res,
              struct video_surface *surface)
{
   /* A non-zero origin in a block-linear image is not a linear byte offset. */
   if (!res || !res->imageViewBinding || res->codedOffset.x || res->codedOffset.y ||
       !res->codedExtent.width || !res->codedExtent.height ||
       res->codedExtent.width > vid->vk.max_coded.width ||
       res->codedExtent.height > vid->vk.max_coded.height)
      return false;
   VK_FROM_HANDLE(nvk_image_view, iv, res->imageViewBinding);
   if (!iv || !iv->vk.image || iv->vk.base_mip_level != 0 ||
       res->baseArrayLayer >= iv->vk.layer_count)
      return false;
   const struct nvk_image *img = container_of(iv->vk.image, struct nvk_image, vk);
   if (img->vk.format != VK_FORMAT_G8_B8R8_2PLANE_420_UNORM || img->plane_count != 2 ||
       res->codedExtent.width > img->vk.extent.width ||
       res->codedExtent.height > img->vk.extent.height)
      return false;
   const uint64_t layer = (uint64_t)iv->vk.base_array_layer + res->baseArrayLayer;
   if (layer >= img->vk.array_layers)
      return false;
   uint64_t vas[2];
   for (unsigned i = 0; i < 2; i++) {
      uint64_t base = nvk_image_base_address(img, i);
      uint64_t stride = img->planes[i].nil.array_stride_B;
      if (!base || !stride || layer > (UINT64_MAX - base) / stride)
         return false;
      vas[i] = base + layer * stride;
      if (!video_address(vas[i], stride))
         return false;
   }
   *surface = (struct video_surface){
      .y = vas[0], .uv = vas[1], .extent = res->codedExtent,
      .gob_height = img->planes[0].nil.levels[0].tiling.y_log2 - 1,
      .pitch = img->planes[0].nil.levels[0].row_stride_B,
      .cpitch = img->planes[1].nil.levels[0].row_stride_B,
   };
   return surface->gob_height <= 4 && surface->pitch >= res->codedExtent.width &&
          surface->cpitch >= res->codedExtent.width &&
          surface->pitch <= UINT16_MAX && surface->cpitch <= UINT16_MAX;
}

#define VIDEO_REQUIRE(cond) do { \
   if (unlikely(!(cond))) { \
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT); \
      return; \
   } \
} while (0)

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBeginVideoCodingKHR(VkCommandBuffer commandBuffer,
                           const VkVideoBeginCodingInfoKHR *pBeginInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VIDEO_REQUIRE(pBeginInfo && pBeginInfo->videoSession);
   VK_FROM_HANDLE(nvk_video_session, vid, pBeginInfo->videoSession);
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pBeginInfo->videoSessionParameters);
   for (unsigned i = 0; i < ARRAY_SIZE(vid->mems); i++) {
      if (vid->mems[i].size_B)
         VIDEO_REQUIRE(video_address(vid->mems[i].addr, vid->mems[i].size_B));
   }
   VIDEO_REQUIRE(!pBeginInfo->referenceSlotCount || pBeginInfo->pReferenceSlots);
   for (unsigned i = 0; i < pBeginInfo->referenceSlotCount; i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &pBeginInfo->pReferenceSlots[i];
      struct video_surface surface;
      if (slot->pPictureResource)
         VIDEO_REQUIRE(video_surface(vid, slot->pPictureResource, &surface));
   }
   cmd->state.video.vid = vid;
   cmd->state.video.params = params;

   if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) {
      VIDEO_REQUIRE(vid->rust);
      VkResult result = nvk_video_cmd_begin_video_coding_khr(cmd, pBeginInfo);
      if (unlikely(result != VK_SUCCESS))
         vk_command_buffer_set_error(&cmd->vk, result);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdControlVideoCodingKHR(VkCommandBuffer commandBuffer,
                             const VkVideoCodingControlInfoKHR *pCodingControlInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_video_session *vid = cmd->state.video.vid;
   VIDEO_REQUIRE(vid && pCodingControlInfo);
   const VkVideoCodingControlFlagsKHR flags = pCodingControlInfo->flags;
   VIDEO_REQUIRE(!(flags & ~(VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR |
                             VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR |
                             VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR)));
   if (flags & VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR) {
      const VkVideoEncodeRateControlInfoKHR *rate =
         vk_find_struct_const(pCodingControlInfo->pNext, VIDEO_ENCODE_RATE_CONTROL_INFO_KHR);
      VIDEO_REQUIRE(rate && rate->rateControlMode == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR &&
                    rate->layerCount == 0);
   }
   if (flags & VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR) {
      const VkVideoEncodeQualityLevelInfoKHR *quality =
         vk_find_struct_const(pCodingControlInfo->pNext, VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR);
      VIDEO_REQUIRE(quality && quality->qualityLevel == 0);
   }
   if ((flags & VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR) && vid->rust) {
      VkResult result = nvk_video_cmd_reset_video_coding_khr(cmd);
      if (result != VK_SUCCESS)
         vk_command_buffer_set_error(&cmd->vk, result);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdEndVideoCodingKHR(VkCommandBuffer commandBuffer,
                         const VkVideoEndCodingInfoKHR *pEndCodingInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   cmd->state.video.vid = NULL;
   cmd->state.video.params = NULL;
}

static bool
valid_slices(uint32_t count, const uint32_t *offsets, uint64_t size)
{
   if (!offsets || count == 0 || count >= 4096)
      return false;
   for (unsigned i = 0; i < count; i++) {
      if (offsets[i] >= size || (i && offsets[i] <= offsets[i - 1]))
         return false;
   }
   return true;
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoDecodeInfoKHR *frame_info)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_video_session *vid = cmd->state.video.vid;
   const struct vk_video_session_parameters *params = cmd->state.video.params;
   VIDEO_REQUIRE(vid && params && frame_info);
   uint64_t src_addr;
   VIDEO_REQUIRE(video_bitstream(frame_info->srcBuffer, frame_info->srcBufferOffset,
                                 frame_info->srcBufferRange, &src_addr));

   struct video_surface dst, surfaces[17] = {0};
   VIDEO_REQUIRE(video_surface(vid, &frame_info->dstPictureResource, &dst));
   VIDEO_REQUIRE(frame_info->referenceSlotCount <= vid->vk.max_active_ref_pics &&
                 (!frame_info->referenceSlotCount || frame_info->pReferenceSlots));
   uint32_t occupied = 0;
   for (unsigned i = 0; i < frame_info->referenceSlotCount; i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &frame_info->pReferenceSlots[i];
      uint32_t idx = slot->slotIndex;
      VIDEO_REQUIRE(idx < vid->vk.max_dpb_slots && idx < ARRAY_SIZE(surfaces) &&
                    !(occupied & BITFIELD_BIT(idx)) &&
                    video_surface(vid, slot->pPictureResource, &surfaces[idx]));
      occupied |= BITFIELD_BIT(idx);
      if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) {
         const VkVideoDecodeH264DpbSlotInfoKHR *ref =
            vk_find_struct_const(slot->pNext, VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);
         VIDEO_REQUIRE(ref && ref->pStdReferenceInfo);
      }
   }
   uint32_t curr = ffs(~occupied) - 1;
   if (frame_info->pSetupReferenceSlot) {
      struct video_surface setup;
      curr = frame_info->pSetupReferenceSlot->slotIndex;
      VIDEO_REQUIRE(curr < vid->vk.max_dpb_slots &&
                    video_surface(vid, frame_info->pSetupReferenceSlot->pPictureResource, &setup) &&
                    setup.y == dst.y && setup.uv == dst.uv);
   }
   VIDEO_REQUIRE(curr < ARRAY_SIZE(surfaces) && !(occupied & BITFIELD_BIT(curr)));
   surfaces[curr] = dst;

   if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) {
      const VkVideoDecodeH264PictureInfoKHR *pic =
         vk_find_struct_const(frame_info->pNext, VIDEO_DECODE_H264_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(vid->rust && pic && pic->pStdPictureInfo &&
                    valid_slices(pic->sliceCount, pic->pSliceOffsets, frame_info->srcBufferRange));
      VkResult result = nvk_video_cmd_decode_video_khr(cmd, frame_info);
      if (unlikely(result != VK_SUCCESS))
         vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const bool av1 = vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
   VIDEO_REQUIRE(av1 || vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR);
   uint64_t pic_va = 0, status_va = 0;
   void *pic_map = NULL, *status_map = NULL;
   uint32_t pic_sz = MAX2(4096, align(av1 ? sizeof(nvdec_av1_pic_s) :
                                            sizeof(nvdec_hevc_pic_s), 256));
   if (!video_upload(cmd, pic_sz, &pic_va, &pic_map) ||
       !video_upload(cmd, 4096, &status_va, &status_map))
      return;

   uint32_t luma_pitch = dst.pitch, chroma_pitch = dst.cpitch;
   uint32_t picture_index;
   uint64_t tiles_va = 0, extra_va = 0;
   uint32_t primary = curr;
   void *tiles = NULL, *extra = NULL;
   if (!av1) {
      nvdec_hevc_pic_s *h = (nvdec_hevc_pic_s *)pic_map;
      h->stream_len = (uint32_t)frame_info->srcBufferRange;
      h->sw_start_code_e = 1;
      h->framestride[0] = luma_pitch ? luma_pitch : align(frame_info->dstPictureResource.codedExtent.width, 64);
      h->framestride[1] = chroma_pitch ? chroma_pitch : h->framestride[0];
      h->pic_width_in_luma_samples = (unsigned short)frame_info->dstPictureResource.codedExtent.width;
      h->pic_height_in_luma_samples = (unsigned short)frame_info->dstPictureResource.codedExtent.height;
      h->chroma_format_idc = 1;
      h->bit_depth_luma = 8;
      h->bit_depth_chroma = 8;
      h->curr_pic_idx = frame_info->pSetupReferenceSlot ? (unsigned char)frame_info->pSetupReferenceSlot->slotIndex : 0;

      const VkVideoDecodeH265PictureInfoKHR *h265_pic =
         vk_find_struct_const(frame_info->pNext, VIDEO_DECODE_H265_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(h265_pic && h265_pic->pStdPictureInfo && curr < 16 &&
                    valid_slices(h265_pic->sliceSegmentCount, h265_pic->pSliceSegmentOffsets,
                                 frame_info->srcBufferRange));
      {
         const StdVideoDecodeH265PictureInfo *pi = h265_pic->pStdPictureInfo;
         h->IDR_picture_flag = pi->flags.IdrPicFlag ? 1 : 0;
         h->RAP_picture_flag = pi->flags.IrapPicFlag ? 1 : 0;
         if (params) {
            const StdVideoH265SequenceParameterSet *sps =
               vk_video_find_h265_dec_std_sps(params, pi->pps_seq_parameter_set_id);
            VIDEO_REQUIRE(sps && sps->pic_width_in_luma_samples <= dst.extent.width &&
                          sps->pic_height_in_luma_samples <= dst.extent.height &&
                          !sps->bit_depth_luma_minus8 && !sps->bit_depth_chroma_minus8 &&
                          sps->chroma_format_idc == STD_VIDEO_H265_CHROMA_FORMAT_IDC_420 &&
                          !sps->flags.scaling_list_enabled_flag);
            {
               h->pic_width_in_luma_samples = sps->pic_width_in_luma_samples;
               h->pic_height_in_luma_samples = sps->pic_height_in_luma_samples;
               h->chroma_format_idc = sps->chroma_format_idc;
               h->bit_depth_luma = sps->bit_depth_luma_minus8 + 8;
               h->bit_depth_chroma = sps->bit_depth_chroma_minus8 + 8;
               h->disp_output_mode = (sps->bit_depth_luma_minus8 > 0) ? 1 : 0;
               h->log2_min_luma_coding_block_size = sps->log2_min_luma_coding_block_size_minus3 + 3;
               h->log2_max_luma_coding_block_size =
                  h->log2_min_luma_coding_block_size + sps->log2_diff_max_min_luma_coding_block_size;
               h->log2_min_transform_block_size = sps->log2_min_luma_transform_block_size_minus2 + 2;
               h->log2_max_transform_block_size =
                  h->log2_min_transform_block_size + sps->log2_diff_max_min_luma_transform_block_size;
               h->max_transform_hierarchy_depth_inter = sps->max_transform_hierarchy_depth_inter;
               h->max_transform_hierarchy_depth_intra = sps->max_transform_hierarchy_depth_intra;
               h->scalingListEnable = sps->flags.scaling_list_enabled_flag;
               h->amp_enable_flag = sps->flags.amp_enabled_flag;
               h->sample_adaptive_offset_enabled_flag = sps->flags.sample_adaptive_offset_enabled_flag;
               h->pcm_enabled_flag = sps->flags.pcm_enabled_flag;
               h->sps_temporal_mvp_enabled_flag = sps->flags.sps_temporal_mvp_enabled_flag;
               h->strong_intra_smoothing_enabled_flag = sps->flags.strong_intra_smoothing_enabled_flag;
               h->log2_max_pic_order_cnt_lsb_minus4 = sps->log2_max_pic_order_cnt_lsb_minus4;
               h->num_short_term_ref_pic_sets = sps->num_short_term_ref_pic_sets;
               h->num_long_term_ref_pics_sps = sps->num_long_term_ref_pics_sps;
               h->long_term_ref_pics_present_flag = sps->flags.long_term_ref_pics_present_flag;
               h->separate_colour_plane_flag = sps->flags.separate_colour_plane_flag;
            }
            const StdVideoH265PictureParameterSet *pps =
               vk_video_find_h265_dec_std_pps(params, pi->pps_pic_parameter_set_id);
            VIDEO_REQUIRE(pps && !pps->flags.tiles_enabled_flag);
            {
               h->dependent_slice_segments_enabled_flag = pps->flags.dependent_slice_segments_enabled_flag;
               h->output_flag_present_flag = pps->flags.output_flag_present_flag;
               h->num_extra_slice_header_bits = pps->num_extra_slice_header_bits;
               h->sign_data_hiding_enabled_flag = pps->flags.sign_data_hiding_enabled_flag;
               h->cabac_init_present_flag = pps->flags.cabac_init_present_flag;
               h->num_ref_idx_l0_default_active = pps->num_ref_idx_l0_default_active_minus1 + 1;
               h->num_ref_idx_l1_default_active = pps->num_ref_idx_l1_default_active_minus1 + 1;
               h->init_qp = pps->init_qp_minus26 + 26;
               h->constrained_intra_pred_flag = pps->flags.constrained_intra_pred_flag;
               h->transform_skip_enabled_flag = pps->flags.transform_skip_enabled_flag;
               h->cu_qp_delta_enabled_flag = pps->flags.cu_qp_delta_enabled_flag;
               h->diff_cu_qp_delta_depth = pps->diff_cu_qp_delta_depth;
               h->pps_cb_qp_offset = (char)pps->pps_cb_qp_offset;
               h->pps_cr_qp_offset = (char)pps->pps_cr_qp_offset;
               h->pps_beta_offset = (char)(pps->pps_beta_offset_div2 * 2);
               h->pps_tc_offset = (char)(pps->pps_tc_offset_div2 * 2);
               h->pps_slice_chroma_qp_offsets_present_flag = pps->flags.pps_slice_chroma_qp_offsets_present_flag;
               h->weighted_pred_flag = pps->flags.weighted_pred_flag;
               h->weighted_bipred_flag = pps->flags.weighted_bipred_flag;
               h->transquant_bypass_enabled_flag = pps->flags.transquant_bypass_enabled_flag;
               h->tiles_enabled_flag = pps->flags.tiles_enabled_flag;
               h->entropy_coding_sync_enabled_flag = pps->flags.entropy_coding_sync_enabled_flag;
               h->num_tile_columns = pps->num_tile_columns_minus1 + 1;
               h->num_tile_rows = pps->num_tile_rows_minus1 + 1;
               h->loop_filter_across_tiles_enabled_flag = pps->flags.loop_filter_across_tiles_enabled_flag;
               h->loop_filter_across_slices_enabled_flag = pps->flags.pps_loop_filter_across_slices_enabled_flag;
               h->deblocking_filter_control_present_flag = pps->flags.deblocking_filter_control_present_flag;
               h->deblocking_filter_override_enabled_flag = pps->flags.deblocking_filter_override_enabled_flag;
               h->pps_deblocking_filter_disabled_flag = pps->flags.pps_deblocking_filter_disabled_flag;
               h->lists_modification_present_flag = pps->flags.lists_modification_present_flag;
               h->log2_parallel_merge_level = pps->log2_parallel_merge_level_minus2 + 2;
               h->slice_segment_header_extension_present_flag = pps->flags.slice_segment_header_extension_present_flag;
            }
         }
         picture_index = pi->PicOrderCntVal;
         h->gptimer_timeout_value = 81000000;
         h->pattern_id = 2;
         h->curr_pic_idx = curr;
         h->num_bits_short_term_ref_pics_in_slice = pi->NumBitsForSTRefPicSetInSlice;
         h->num_delta_pocs_of_rps_idx = pi->NumDeltaPocsOfRefRpsIdx;
         h->tileformat = 1;
         h->gob_height = dst.gob_height;
         const uint32_t aw = align(vid->vk.max_coded.width, 64);
         const uint32_t ah = align(vid->vk.max_coded.height, 64);
         h->colMvBuffersize = (aw * ah / 16) >> 8;
         h->HevcSaoBufferOffset = (480 * ah) >> 8;
         h->HevcBsdCtrlOffset = ((480 + 3840) * ah) >> 8;
         if (!video_upload(cmd, 0x900, &tiles_va, &tiles) ||
             !video_upload(cmd, 0x400, &extra_va, &extra))
            return;
         VIDEO_REQUIRE(h->log2_max_luma_coding_block_size <= 6);
         const uint32_t ctb = 1u << h->log2_max_luma_coding_block_size;
         ((uint16_t *)tiles)[0] = DIV_ROUND_UP(h->pic_width_in_luma_samples, ctb);
         ((uint16_t *)tiles)[1] = DIV_ROUND_UP(h->pic_height_in_luma_samples, ctb);

         for (unsigned r = 0; r < frame_info->referenceSlotCount; r++) {
            const VkVideoReferenceSlotInfoKHR *slot = &frame_info->pReferenceSlots[r];
            const VkVideoDecodeH265DpbSlotInfoKHR *rs =
               vk_find_struct_const(slot->pNext, VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);
            const unsigned idx = slot->slotIndex;
            VIDEO_REQUIRE(rs && rs->pStdReferenceInfo && idx < 16 &&
                          surfaces[idx].pitch == dst.pitch &&
                          surfaces[idx].cpitch == dst.cpitch);
            const StdVideoDecodeH265ReferenceInfo *ref = rs->pStdReferenceInfo;
            int64_t diff = (int64_t)pi->PicOrderCntVal - ref->PicOrderCntVal;
            h->RefDiffPicOrderCnts[idx] = CLAMP(diff, -128, 127);
            if (ref->flags.used_for_long_term_reference)
               h->longtermflag |= BITFIELD_BIT(15 - idx);
         }

         /* Slot indices, not positions in pReferenceSlots, are the keys.
          * L1 interchanges the two short-term sets before appending LT. */
         const uint8_t *sets[] = {pi->RefPicSetStCurrBefore,
                                  pi->RefPicSetStCurrAfter, pi->RefPicSetLtCurr};
         for (unsigned list = 0; list < 2; list++) {
            uint8_t *refs = list ? h->initreflistidxl1 : h->initreflistidxl0;
            unsigned n = 0;
            for (unsigned j = 0; j < 3; j++) {
               const uint8_t *set = sets[j < 2 ? j ^ list : j];
               for (unsigned k = 0; k < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; k++) {
                  if (set[k] == 0xff)
                     break;
                  VIDEO_REQUIRE(set[k] < 16 && (occupied & BITFIELD_BIT(set[k])) && n < 16);
                  refs[n++] = set[k];
               }
            }
            h->num_ref_frames = n;
            for (unsigned k = n; n && k < 16; k++)
               refs[k] = refs[k % n];
         }
      }
   } else {
      nvdec_av1_pic_s *a = (nvdec_av1_pic_s *)pic_map;
      a->stream_len = (uint32_t)frame_info->srcBufferRange;
      a->bit_depth = 8;
      a->chroma_format = 1;
      a->tile_cols = 1;
      a->tile_rows = 1;
      a->show_frame = 1;
      if (params) {
         const StdVideoAV1SequenceHeader *seq = &params->av1_dec.seq_hdr.base;
         const StdVideoAV1ColorConfig *cc = seq->pColorConfig
                                            ? seq->pColorConfig
                                            : &params->av1_dec.seq_hdr.color_config;
         a->use_128x128_superblock = seq->flags.use_128x128_superblock;
         a->enable_filter_intra = seq->flags.enable_filter_intra;
         a->enable_intra_edge_filter = seq->flags.enable_intra_edge_filter;
         a->enable_interintra_compound = seq->flags.enable_interintra_compound;
         a->enable_masked_compound = seq->flags.enable_masked_compound;
         a->enable_dual_filter = seq->flags.enable_dual_filter;
         a->enable_jnt_comp = seq->flags.enable_jnt_comp;
         a->enable_cdef = seq->flags.enable_cdef;
         a->enable_fgs = seq->flags.film_grain_params_present;
         if (cc && cc->BitDepth) {
            a->bit_depth = cc->BitDepth;
            a->chroma_format = cc->subsampling_x ? 1 : 3;
         }
      }
      const VkVideoDecodeAV1PictureInfoKHR *av1_pic =
         vk_find_struct_const(frame_info->pNext, VIDEO_DECODE_AV1_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(av1_pic && av1_pic->pStdPictureInfo && curr < 8);
      {
         const StdVideoDecodeAV1PictureInfo *pi = av1_pic->pStdPictureInfo;
         picture_index = pi->OrderHint;
         const StdVideoAV1TileInfo *ti = pi->pTileInfo;
         VIDEO_REQUIRE(a->bit_depth == 8 && a->chroma_format == 1 &&
                       !pi->flags.apply_grain && !pi->flags.use_superres &&
                       !pi->flags.use_ref_frame_mvs &&
                       ti && ti->TileCols && ti->TileRows &&
                       av1_pic->tileCount == ti->TileCols * ti->TileRows &&
                       av1_pic->tileCount <= AV1_MAX_TILES &&
                       ti->context_update_tile_id < av1_pic->tileCount &&
                       av1_pic->pTileOffsets && av1_pic->pTileSizes &&
                       ti->pMiColStarts && ti->pMiRowStarts &&
                       !ti->pMiColStarts[0] && !ti->pMiRowStarts[0]);
         if (!video_upload(cmd, AV1_TILEINFO_BUF_SIZE, &tiles_va, &tiles) ||
             !video_upload(cmd, AV1_TILESTREAMINFO_BUF_SIZE, &extra_va, &extra))
            return;
         AV1TileInfo *tile = tiles;
         AV1TileStreamInfo *stream = extra;
         const unsigned mi = a->use_128x128_superblock ? 32 : 16;
         unsigned end = 0;
         for (unsigned i = 0; i < av1_pic->tileCount; i++) {
            const unsigned x = i % ti->TileCols, y = i / ti->TileCols;
            const unsigned start = av1_pic->pTileOffsets[i], size = av1_pic->pTileSizes[i];
            VIDEO_REQUIRE(start >= end && size && start <= a->stream_len &&
                          size <= a->stream_len - start &&
                          ti->pMiColStarts[x + 1] > ti->pMiColStarts[x] &&
                          ti->pMiRowStarts[y + 1] > ti->pMiRowStarts[y]);
            end = start + size;
            stream[i].tile_start = start;
            stream[i].tile_end = end;
            unsigned w = ti->pMiColStarts[x + 1] - ti->pMiColStarts[x];
            unsigned h = ti->pMiRowStarts[y + 1] - ti->pMiRowStarts[y];
            VIDEO_REQUIRE(w <= 255 * mi && h <= 255 * mi);
            tile[i].width_in_sb = DIV_ROUND_UP(w, mi);
            tile[i].height_in_sb = DIV_ROUND_UP(h, mi);
         }
         a->gptimer_timeout_value = 81000000;
         a->tileformat = 1;
         a->gob_height = dst.gob_height;
         a->current_frame = (frame_info_t){
            .width = dst.extent.width, .height = dst.extent.height,
            .stride = {dst.pitch / 16, dst.cpitch / 16}, .frame_buffer_idx = curr,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(a->ref_frame); i++) {
            int idx = av1_pic->referenceNameSlotIndices[i];
            if (idx < 0)
               continue;
            VIDEO_REQUIRE(idx < 8 && (occupied & BITFIELD_BIT(idx)));
            const struct video_surface *ref = &surfaces[idx];
            VIDEO_REQUIRE(ref->extent.width == dst.extent.width &&
                          ref->extent.height == dst.extent.height);
            a->ref_frame[i].info = (frame_info_t){
               .width = ref->extent.width, .height = ref->extent.height,
               .stride = {ref->pitch / 16, ref->cpitch / 16}, .frame_buffer_idx = idx,
            };
            a->ref_frame[i].sf.x_scale_fp = 1 << 14;
            a->ref_frame[i].sf.y_scale_fp = 1 << 14;
            if (i == pi->primary_ref_frame)
               primary = idx;
         }
         const uint32_t w = vid->vk.max_coded.width, h = vid->vk.max_coded.height;
         a->Av1FltVertOffset = AV1_DBLK_TOP_BUF_SIZE(w) >> 8;
         a->Av1CdefVertOffset = a->Av1FltVertOffset + (AV1_DBLK_LEFT_BUF_SIZE(h) >> 8);
         a->Av1LrVertOffset = a->Av1CdefVertOffset + (AV1_CDEF_LEFT_BUF_SIZE(h) >> 8);
         a->Av1HusVertOffset = a->Av1LrVertOffset + (AV1_LR_LEFT_BUF_SIZE(h) >> 8);
         a->Av1FgsVertOffset = a->Av1HusVertOffset + (AV1_HUS_LEFT_BUF_SIZE(h) >> 8);
         a->frame_type = (unsigned int)pi->frame_type;
         a->disable_cdf_update = pi->flags.disable_cdf_update;
         a->allow_screen_content_tools = pi->flags.allow_screen_content_tools;
         a->cur_frame_force_integer_mv = pi->flags.force_integer_mv;
         a->allow_intrabc = pi->flags.allow_intrabc;
         a->allow_high_precision_mv = pi->flags.allow_high_precision_mv;
         a->interp_filter = (unsigned int)pi->interpolation_filter;
         a->switchable_motion_mode = pi->flags.is_motion_mode_switchable;
         a->use_ref_frame_mvs = pi->flags.use_ref_frame_mvs;
         a->refresh_frame_context = pi->refresh_frame_flags ? 1 : 0;
         a->frame_tx_mode = (unsigned int)pi->TxMode;
         a->skip_mode_flag = pi->flags.skip_mode_present;
         a->allow_warp = pi->flags.allow_warped_motion;
         a->reduced_tx_set_used = pi->flags.reduced_tx_set;
         if (pi->pQuantization) {
            a->base_qindex = pi->pQuantization->base_q_idx;
            a->y_dc_delta_q = (char)pi->pQuantization->DeltaQYDc;
            a->u_dc_delta_q = (char)pi->pQuantization->DeltaQUDc;
            a->v_dc_delta_q = (char)pi->pQuantization->DeltaQVDc;
            a->u_ac_delta_q = (char)pi->pQuantization->DeltaQUAc;
            a->v_ac_delta_q = (char)pi->pQuantization->DeltaQVAc;
         }
         if (pi->pTileInfo) {
            a->tile_cols = pi->pTileInfo->TileCols;
            a->tile_rows = pi->pTileInfo->TileRows;
            a->context_update_tile_id = pi->pTileInfo->context_update_tile_id;
         }
         if (pi->pLoopFilter) {
            a->filter_level[0] = pi->pLoopFilter->loop_filter_level[0];
            a->filter_level[1] = pi->pLoopFilter->loop_filter_level[1];
            a->filter_level_u = pi->pLoopFilter->loop_filter_level[2];
            a->filter_level_v = pi->pLoopFilter->loop_filter_level[3];
            a->lf_sharpness_level = pi->pLoopFilter->loop_filter_sharpness;
         }
         if (pi->pCDEF) {
            a->cdef_damping_minus_3 = pi->pCDEF->cdef_damping_minus_3;
            a->cdef_bits = pi->pCDEF->cdef_bits;
         }
      }
   }

   uint32_t app_id = (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR)
                     ? NVC9B0_SET_APPLICATION_ID_ID_AVD
                     : NVC9B0_SET_APPLICATION_ID_ID_HEVC;
   uint32_t codec_type = (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR)
                         ? NVC9B0_SET_CONTROL_PARAMS_CODEC_TYPE_AV1
                         : NVC9B0_SET_CONTROL_PARAMS_CODEC_TYPE_HEVC;

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 112);
   P_MTHD(p, NVC9B0, SET_APPLICATION_ID);
   P_INLINE_DATA(p, app_id);
   P_MTHD(p, NVC9B0, SET_CONTROL_PARAMS);
   P_INLINE_DATA(p, codec_type | (1U << 4) | (1U << 6) | (1U << 13));
   P_MTHD(p, NVC9B0, SET_DRV_PIC_SETUP_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(pic_va >> 8));
   P_MTHD(p, NVC9B0, SET_IN_BUF_BASE_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(src_addr >> 8));
   P_MTHD(p, NVC9B0, SET_PICTURE_INDEX);
   P_INLINE_DATA(p, picture_index);
   P_MTHD(p, NVC9B0, SET_NVDEC_STATUS_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(status_va >> 8));
   P_MTHD(p, NVC9B0, SET_PICTURE_LUMA_OFFSET0);
   for (unsigned i = 0; i < ARRAY_SIZE(surfaces); i++)
      P_INLINE_DATA(p, (uint32_t)(surfaces[i].y >> 8));
   P_MTHD(p, NVC9B0, SET_PICTURE_CHROMA_OFFSET0);
   for (unsigned i = 0; i < ARRAY_SIZE(surfaces); i++)
      P_INLINE_DATA(p, (uint32_t)(surfaces[i].uv >> 8));

#define NVDEC_ADDR(method, va) do { \
   P_MTHD(p, NVC9B0, method); \
   P_INLINE_DATA(p, (uint32_t)((va) >> 8)); \
} while (0)
   NVDEC_ADDR(SET_DISPLAY_BUF_LUMA_OFFSET, dst.y);
   NVDEC_ADDR(SET_DISPLAY_BUF_CHROMA_OFFSET, dst.uv);
   NVDEC_ADDR(SET_TILE_SIZE_BUF_OFFSET, tiles_va);
   if (av1) {
      uint64_t mv = vid->mems[0].size_B / 8;
      uint64_t seg = vid->mems[1].size_B / 8;
      NVDEC_ADDR(SET_COLOC_DATA_OFFSET, vid->mems[0].addr + curr * mv);
      NVDEC_ADDR(SET_FILTER_BUFFER_OFFSET, vid->mems[3].addr);
      NVDEC_ADDR(SET_INTRA_TOP_BUF_OFFSET, vid->mems[5].addr);
      NVDEC_ADDR(SET_PIC_SCRATCH_BUF_OFFSET, vid->mems[6].addr);
      NVDEC_ADDR(AV1_SET_PROB_TAB_READ_BUF_OFFSET, vid->mems[2].addr + primary * 65536);
      NVDEC_ADDR(AV1_SET_PROB_TAB_WRITE_BUF_OFFSET, vid->mems[2].addr + curr * 65536);
      NVDEC_ADDR(AV1_SET_SEGMENT_READ_BUF_OFFSET, vid->mems[1].addr + primary * seg);
      NVDEC_ADDR(AV1_SET_SEGMENT_WRITE_BUF_OFFSET, vid->mems[1].addr + curr * seg);
      NVDEC_ADDR(AV1_SET_COL_MVWRITE_BUF_OFFSET, vid->mems[0].addr + curr * mv);
      NVDEC_ADDR(AV1_SET_GLOBAL_MODEL_BUF_OFFSET, vid->mems[4].addr);
      NVDEC_ADDR(AV1_SET_FILM_GRAIN_BUF_OFFSET, vid->mems[4].addr + AV1_GLOBAL_MOTION_BUF_SIZE);
      NVDEC_ADDR(AV1_SET_TILE_STREAM_INFO_BUF_OFFSET, extra_va);
      NVDEC_ADDR(AV1_SET_SUB_STREAM_ENTRY_BUF_OFFSET, vid->mems[7].addr);
   } else {
      NVDEC_ADDR(SET_COLOC_DATA_OFFSET, vid->mems[0].addr);
      NVDEC_ADDR(SET_FILTER_BUFFER_OFFSET, vid->mems[1].addr);
      NVDEC_ADDR(SET_PIC_SCRATCH_BUF_OFFSET, vid->mems[3].addr);
      NVDEC_ADDR(SET_INTRA_TOP_BUF_OFFSET, vid->mems[4].addr);
      NVDEC_ADDR(HEVC_SET_SCALING_LIST_OFFSET, extra_va);
      NVDEC_ADDR(HEVC_SET_TILE_SIZES_OFFSET, tiles_va);
      NVDEC_ADDR(HEVC_SET_FILTER_BUFFER_OFFSET, vid->mems[1].addr);
      NVDEC_ADDR(HEVC_SET_SAO_BUFFER_OFFSET, vid->mems[2].addr);
   }
#undef NVDEC_ADDR
   P_MTHD(p, NVC9B0, EXECUTE);
   P_INLINE_DATA(p, 0);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdEncodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoEncodeInfoKHR *pEncodeInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_video_session *vid = cmd->state.video.vid;
   VIDEO_REQUIRE(vid && pEncodeInfo && !pEncodeInfo->referenceSlotCount &&
                 !pEncodeInfo->pSetupReferenceSlot && !pEncodeInfo->precedingExternallyEncodedBytes);
   uint64_t dst_addr;
   VIDEO_REQUIRE(video_bitstream(pEncodeInfo->dstBuffer, pEncodeInfo->dstBufferOffset,
                                 pEncodeInfo->dstBufferRange, &dst_addr));
   struct video_surface src;
   VIDEO_REQUIRE(video_surface(vid, &pEncodeInfo->srcPictureResource, &src));
   uint64_t setup_va = 0, status_va = 0;
   void *setup_map = NULL, *status_map = NULL;
   uint32_t setup_size = MAX2(sizeof(nvenc_h264_drv_pic_setup_s),
                              MAX2(sizeof(nvenc_h265_drv_pic_setup_s),
                                   sizeof(nvenc_av1_drv_pic_setup_s)));
   if (!video_upload(cmd, MAX2(4096, align(setup_size, 256)), &setup_va, &setup_map) ||
       !video_upload(cmd, 4096, &status_va, &status_map))
      return;
   uint64_t src_luma = src.y, src_chroma = src.uv;
   uint32_t w = src.extent.width, h = src.extent.height;
   uint32_t pitch_y = src.pitch, pitch_uv = src.cpitch;
   uint32_t bs_size = (uint32_t)pEncodeInfo->dstBufferRange;
   uint32_t picture_index;

   uint32_t app_id = NVC9B7_SET_APPLICATION_ID_ID_NVENC_H264;
   if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR && setup_map) {
      nvenc_h264_drv_pic_setup_s *ps = (nvenc_h264_drv_pic_setup_s *)setup_map;
      ps->magic = NV_NVENC_DRV_MAGIC_VALUE;
      ps->input_cfg.frame_width_minus1 = w ? (unsigned short)(w - 1) : 0;
      ps->input_cfg.frame_height_minus1 = h ? (unsigned short)(h - 1) : 0;
      ps->input_cfg.sfc_pitch = (unsigned short)pitch_y;
      ps->input_cfg.sfc_pitch_chroma = (unsigned short)pitch_uv;
      ps->outputpic_cfg = ps->input_cfg;
      ps->refpic_cfg = ps->input_cfg;
      ps->pic_control.bitstream_buf_size = bs_size;
      const VkVideoEncodeH264PictureInfoKHR *h264_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H264_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(h264_pi && h264_pi->pStdPictureInfo &&
                    h264_pi->pStdPictureInfo->primary_pic_type == STD_VIDEO_H264_PICTURE_TYPE_IDR);
      picture_index = h264_pi->pStdPictureInfo->frame_num;
      ps->pic_control.pic_type = 3;
   } else if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR && setup_map) {
      app_id = NVC9B7_SET_APPLICATION_ID_ID_NVENC_H265;
      nvenc_h265_drv_pic_setup_s *ps = (nvenc_h265_drv_pic_setup_s *)setup_map;
      ps->magic = NV_NVENC_DRV_MAGIC_VALUE;
      ps->input_cfg.frame_width_minus1 = w ? (unsigned short)(w - 1) : 0;
      ps->input_cfg.frame_height_minus1 = h ? (unsigned short)(h - 1) : 0;
      ps->input_cfg.sfc_pitch = (unsigned short)pitch_y;
      ps->input_cfg.sfc_pitch_chroma = (unsigned short)pitch_uv;
      ps->outputpic_cfg = ps->input_cfg;
      ps->refpic_cfg = ps->input_cfg;
      ps->pic_control.bitstream_buf_size = bs_size;
      const VkVideoEncodeH265PictureInfoKHR *h265_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H265_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(h265_pi && h265_pi->pStdPictureInfo &&
                    h265_pi->pStdPictureInfo->pic_type == STD_VIDEO_H265_PICTURE_TYPE_IDR);
      picture_index = h265_pi->pStdPictureInfo->PicOrderCntVal;
      ps->pic_control.pic_type = 3;
   } else if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR && setup_map) {
      app_id = NVC9B7_SET_APPLICATION_ID_ID_NVENC_AV1;
      nvenc_av1_drv_pic_setup_s *ps = (nvenc_av1_drv_pic_setup_s *)setup_map;
      ps->magic = NV_NVENC_DRV_MAGIC_VALUE;
      ps->input_cfg.frame_width_minus1 = w ? (unsigned short)(w - 1) : 0;
      ps->input_cfg.frame_height_minus1 = h ? (unsigned short)(h - 1) : 0;
      ps->input_cfg.sfc_pitch = (unsigned short)pitch_y;
      ps->input_cfg.sfc_pitch_chroma = (unsigned short)pitch_uv;
      ps->outputpic_cfg = ps->input_cfg;
      ps->refpic_cfg = ps->input_cfg;
      ps->pic_control.bitstream_buf_size = bs_size;
      const VkVideoEncodeAV1PictureInfoKHR *av1_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_AV1_PICTURE_INFO_KHR);
      VIDEO_REQUIRE(av1_pi && av1_pi->pStdPictureInfo &&
                    av1_pi->pStdPictureInfo->frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY);
      picture_index = av1_pi->pStdPictureInfo->order_hint;
      ps->pic_control.pic_type = 3;
      ps->framehdr_data.frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY;
   } else {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 30);
   P_MTHD(p, NVC9B7, SET_APPLICATION_ID);
   P_INLINE_DATA(p, app_id);
   P_MTHD(p, NVC9B7, SET_CONTROL_PARAMS);
   P_INLINE_DATA(p, 0);
   P_MTHD(p, NVC9B7, SET_PICTURE_INDEX);
   P_INLINE_DATA(p, picture_index);
   P_MTHD(p, NVC9B7, SET_IN_DRV_PIC_SETUP);
   P_INLINE_DATA(p, (uint32_t)(setup_va >> 8));
   P_MTHD(p, NVC9B7, SET_OUT_ENC_STATUS);
   P_INLINE_DATA(p, (uint32_t)(status_va >> 8));
   P_MTHD(p, NVC9B7, SET_OUT_BITSTREAM);
   P_INLINE_DATA(p, (uint32_t)(dst_addr >> 8));
   if (src_luma) {
      P_MTHD(p, NVC9B7, SET_IN_CUR_PIC);
      P_INLINE_DATA(p, (uint32_t)(src_luma >> 8));
   }
   if (src_chroma) {
      P_MTHD(p, NVC9B7, SET_IN_CUR_PIC_CHROMA_U);
      P_INLINE_DATA(p, (uint32_t)(src_chroma >> 8));
   }
   if (vid->mems[0].addr) {
      P_MTHD(p, NVC9B7, SET_IOHISTORY);
      P_INLINE_DATA(p, (uint32_t)(vid->mems[0].addr >> 8));
   }
   P_MTHD(p, NVC9B7, EXECUTE);
   P_INLINE_DATA(p, 0);
}
