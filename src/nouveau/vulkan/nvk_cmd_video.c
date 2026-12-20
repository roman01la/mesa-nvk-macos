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

static void
nvk_video_get_plane_vas(const VkVideoPictureResourceInfoKHR *res,
                        uint64_t *luma_va, uint64_t *chroma_va,
                        uint32_t *luma_pitch, uint32_t *chroma_pitch)
{
   *luma_va = 0;
   *chroma_va = 0;
   *luma_pitch = 0;
   *chroma_pitch = 0;
   if (!res || !res->imageViewBinding)
      return;
   VK_FROM_HANDLE(nvk_image_view, iv, res->imageViewBinding);
   if (!iv || !iv->vk.image)
      return;
   const struct nvk_image *img = container_of(iv->vk.image, struct nvk_image, vk);
   *luma_va = nvk_image_base_address(img, 0);
   *luma_pitch = img->planes[0].nil.levels[0].row_stride_B
                 ? img->planes[0].nil.levels[0].row_stride_B
                 : (uint32_t)align(res->codedExtent.width, 64);
   if (img->plane_count > 1) {
      *chroma_va = nvk_image_base_address(img, 1);
      *chroma_pitch = img->planes[1].nil.levels[0].row_stride_B
                      ? img->planes[1].nil.levels[0].row_stride_B
                      : *luma_pitch;
   } else {
      *chroma_va = *luma_va + (uint64_t)(*luma_pitch) * align(res->codedExtent.height, 16);
      *chroma_pitch = *luma_pitch;
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBeginVideoCodingKHR(VkCommandBuffer commandBuffer,
                           const VkVideoBeginCodingInfoKHR *pBeginInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_video_session, vid, pBeginInfo->videoSession);
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pBeginInfo->videoSessionParameters);

   cmd->state.video.vid = vid;
   cmd->state.video.params = params;

   if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR && vid->rust) {
      VkResult result = nvk_video_cmd_begin_video_coding_khr(cmd, pBeginInfo);
      if (unlikely(result != VK_SUCCESS))
         vk_command_buffer_set_error(&cmd->vk, result);
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdControlVideoCodingKHR(VkCommandBuffer commandBuffer,
                             const VkVideoCodingControlInfoKHR *pCodingControlInfo)
{
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdEndVideoCodingKHR(VkCommandBuffer commandBuffer,
                         const VkVideoEndCodingInfoKHR *pEndCodingInfo)
{
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoDecodeInfoKHR *frame_info)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_video_session *vid = cmd->state.video.vid;

   if (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR && vid->rust) {
      VkResult result = nvk_video_cmd_decode_video_khr(cmd, frame_info);
      if (unlikely(result != VK_SUCCESS))
         vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   /* Blackwell NVDEC0 (0xCFB0) HEVC / AV1 decode pushbuffer (clc9b0 offsets) */
   VK_FROM_HANDLE(nvk_buffer, src_buf, frame_info->srcBuffer);
   uint64_t src_addr = src_buf ? (src_buf->vk.device_address + frame_info->srcBufferOffset) : 0ULL;
   uint64_t pic_va = 0, status_va = 0;
   void *pic_map = NULL, *status_map = NULL;
   uint32_t pic_sz = (vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR)
                     ? (uint32_t)align(sizeof(nvdec_av1_pic_s), 256)
                     : (uint32_t)align(sizeof(nvdec_hevc_pic_s), 256);
   pic_sz = MAX2(pic_sz, 4096U);
   if (nvk_cmd_buffer_upload_alloc(cmd, pic_sz, 256, &pic_va, &pic_map) == VK_SUCCESS && pic_map)
      memset(pic_map, 0, pic_sz);
   if (nvk_cmd_buffer_upload_alloc(cmd, 4096, 256, &status_va, &status_map) == VK_SUCCESS && status_map)
      memset(status_map, 0, 4096);
   if (!src_addr)
      src_addr = pic_va;

   uint64_t dst_luma = 0, dst_chroma = 0;
   uint32_t luma_pitch = 0, chroma_pitch = 0;
   nvk_video_get_plane_vas(&frame_info->dstPictureResource,
                           &dst_luma, &dst_chroma, &luma_pitch, &chroma_pitch);
   const struct vk_video_session_parameters *params = cmd->state.video.params;

   if (pic_map && vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR) {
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
      if (h265_pic && h265_pic->pStdPictureInfo) {
         const StdVideoDecodeH265PictureInfo *pi = h265_pic->pStdPictureInfo;
         h->IDR_picture_flag = pi->flags.IdrPicFlag ? 1 : 0;
         h->RAP_picture_flag = pi->flags.IrapPicFlag ? 1 : 0;
         if (params) {
            const StdVideoH265SequenceParameterSet *sps =
               vk_video_find_h265_dec_std_sps(params, pi->pps_seq_parameter_set_id);
            if (sps) {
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
            if (pps) {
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
         h->num_ref_frames = (unsigned char)MIN2(frame_info->referenceSlotCount, 15U);
         for (uint32_t r = 0; r < h->num_ref_frames; r++) {
            const VkVideoDecodeH265DpbSlotInfoKHR *rs =
               vk_find_struct_const(frame_info->pReferenceSlots[r].pNext,
                                    VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);
            if (rs && rs->pStdReferenceInfo) {
               h->RefDiffPicOrderCnts[r] =
                  (short)(pi->PicOrderCntVal - rs->pStdReferenceInfo->PicOrderCntVal);
            }
         }
      }
   } else if (pic_map && vid->vk.op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR) {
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
      if (av1_pic && av1_pic->pStdPictureInfo) {
         const StdVideoDecodeAV1PictureInfo *pi = av1_pic->pStdPictureInfo;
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

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 36);
   P_MTHD(p, NVC9B0, SET_APPLICATION_ID);
   P_INLINE_DATA(p, app_id);
   P_MTHD(p, NVC9B0, SET_CONTROL_PARAMS);
   P_INLINE_DATA(p, codec_type | (1U << 4) | (1U << 6) | (1U << 13));
   P_MTHD(p, NVC9B0, SET_DRV_PIC_SETUP_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(pic_va >> 8));
   P_MTHD(p, NVC9B0, SET_IN_BUF_BASE_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(src_addr >> 8));
   P_MTHD(p, NVC9B0, SET_PICTURE_INDEX);
   P_INLINE_DATA(p, vid->frame_num++);
   P_MTHD(p, NVC9B0, SET_NVDEC_STATUS_OFFSET);
   P_INLINE_DATA(p, (uint32_t)(status_va >> 8));
   if (dst_luma) {
      P_MTHD(p, NVC9B0, SET_DISPLAY_BUF_LUMA_OFFSET);
      P_INLINE_DATA(p, (uint32_t)(dst_luma >> 8));
      P_MTHD(p, NVC9B0, SET_PICTURE_LUMA_OFFSET0);
      P_INLINE_DATA(p, (uint32_t)(dst_luma >> 8));
   }
   if (dst_chroma) {
      P_MTHD(p, NVC9B0, SET_DISPLAY_BUF_CHROMA_OFFSET);
      P_INLINE_DATA(p, (uint32_t)(dst_chroma >> 8));
   }
   if (vid->mems[0].addr) {
      P_MTHD(p, NVC9B0, SET_COLOC_DATA_OFFSET);
      P_INLINE_DATA(p, (uint32_t)(vid->mems[0].addr >> 8));
   }
   if (vid->mems[3].addr) {
      P_MTHD(p, NVC9B0, SET_HISTORY_OFFSET);
      P_INLINE_DATA(p, (uint32_t)(vid->mems[3].addr >> 8));
   }
   P_MTHD(p, NVC9B0, EXECUTE);
   P_INLINE_DATA(p, 0);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdEncodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoEncodeInfoKHR *pEncodeInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_video_session *vid = cmd->state.video.vid;
   if (!vid || !pEncodeInfo)
      return;

   /* 9th-Gen NVENC0 (0xCFB7) H.264 / H.265 / AV1 encode pushbuffer (clc9b7 offsets) */
   VK_FROM_HANDLE(nvk_buffer, dst_buf, pEncodeInfo->dstBuffer);
   uint64_t dst_addr = dst_buf ? (dst_buf->vk.device_address + pEncodeInfo->dstBufferOffset) : 0ULL;
   uint64_t setup_va = 0, status_va = vid->mems[2].addr;
   void *setup_map = NULL, *tmp_map = NULL;
   if (nvk_cmd_buffer_upload_alloc(cmd, 4096, 256, &setup_va, &setup_map) == VK_SUCCESS && setup_map)
      memset(setup_map, 0, 4096);
   if (!status_va && nvk_cmd_buffer_upload_alloc(cmd, 4096, 256, &status_va, &tmp_map) == VK_SUCCESS && tmp_map)
      memset(tmp_map, 0, 4096);
   if (!dst_addr)
      dst_addr = status_va;

   uint64_t src_luma = 0, src_chroma = 0;
   uint32_t src_pitch = 0, src_cpitch = 0;
   nvk_video_get_plane_vas(&pEncodeInfo->srcPictureResource,
                           &src_luma, &src_chroma, &src_pitch, &src_cpitch);
   uint32_t w = pEncodeInfo->srcPictureResource.codedExtent.width;
   uint32_t h = pEncodeInfo->srcPictureResource.codedExtent.height;
   uint32_t pitch_y = src_pitch ? src_pitch : align(w, 64);
   uint32_t pitch_uv = src_cpitch ? src_cpitch : pitch_y;
   uint32_t bs_size = (uint32_t)pEncodeInfo->dstBufferRange;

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
      ps->pic_control.pic_type = (vid->frame_num == 0) ? 3 : 0; /* IDR / P */
      const VkVideoEncodeH264PictureInfoKHR *h264_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H264_PICTURE_INFO_KHR);
      if (h264_pi && h264_pi->pStdPictureInfo) {
         switch (h264_pi->pStdPictureInfo->primary_pic_type) {
         case STD_VIDEO_H264_PICTURE_TYPE_IDR: ps->pic_control.pic_type = 3; break;
         case STD_VIDEO_H264_PICTURE_TYPE_I:   ps->pic_control.pic_type = 2; break;
         case STD_VIDEO_H264_PICTURE_TYPE_B:   ps->pic_control.pic_type = 1; break;
         default:                              ps->pic_control.pic_type = 0; break;
         }
      }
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
      ps->pic_control.pic_type = (vid->frame_num == 0) ? 3 : 0;
      const VkVideoEncodeH265PictureInfoKHR *h265_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H265_PICTURE_INFO_KHR);
      if (h265_pi && h265_pi->pStdPictureInfo) {
         switch (h265_pi->pStdPictureInfo->pic_type) {
         case STD_VIDEO_H265_PICTURE_TYPE_IDR: ps->pic_control.pic_type = 3; break;
         case STD_VIDEO_H265_PICTURE_TYPE_I:   ps->pic_control.pic_type = 2; break;
         case STD_VIDEO_H265_PICTURE_TYPE_B:   ps->pic_control.pic_type = 1; break;
         default:                              ps->pic_control.pic_type = 0; break;
         }
      }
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
      ps->pic_control.pic_type = (vid->frame_num == 0) ? 3 : 0;
      ps->framehdr_data.frame_type = (vid->frame_num == 0) ? 0 : 1;
      const VkVideoEncodeAV1PictureInfoKHR *av1_pi =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_AV1_PICTURE_INFO_KHR);
      if (av1_pi && av1_pi->pStdPictureInfo) {
         ps->framehdr_data.frame_type = (unsigned int)av1_pi->pStdPictureInfo->frame_type;
         ps->pic_control.pic_type =
            (av1_pi->pStdPictureInfo->frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY) ? 3 : 0;
      }
   }

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 30);
   P_MTHD(p, NVC9B7, SET_APPLICATION_ID);
   P_INLINE_DATA(p, app_id);
   P_MTHD(p, NVC9B7, SET_CONTROL_PARAMS);
   P_INLINE_DATA(p, 0);
   P_MTHD(p, NVC9B7, SET_PICTURE_INDEX);
   P_INLINE_DATA(p, vid->frame_num++);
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
