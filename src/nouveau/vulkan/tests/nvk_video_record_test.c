/* SPDX-License-Identifier: MIT */
/* Record into host memory. No queues, kernel calls or GPU access. */
#include "nvk_cmd_buffer.h"
#include <stdio.h>

static VkResult error;
#undef vk_command_buffer_set_error
#define vk_command_buffer_set_error(cmd, result) (error = (result))
#include "nvk_cmd_video.c"

#define CHECK(condition) do { if (!(condition)) { \
   fprintf(stderr, "Video test failed on line %d: %s\n", __LINE__, #condition); \
   return 1; \
} } while (0)

static unsigned upload_count, fail_at;
static uint32_t uploads[4][1024];

VkResult
nvk_cmd_buffer_upload_alloc(struct nvk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment, uint64_t *addr, void **ptr)
{
   if (++upload_count == fail_at)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (size > sizeof(uploads[0]) || upload_count > ARRAY_SIZE(uploads))
      abort();
   *ptr = uploads[upload_count - 1];
   *addr = upload_count * 4096;
   return VK_SUCCESS;
}

void
nvk_cmd_buffer_new_push(struct nvk_cmd_buffer *cmd)
{
   abort();
}

VkResult
nvk_video_cmd_decode_video_khr(struct nvk_cmd_buffer *cmd,
                               const VkVideoDecodeInfoKHR *info)
{
   abort();
}

const StdVideoH265SequenceParameterSet *
vk_video_find_h265_dec_std_sps(const struct vk_video_session_parameters *params, uint32_t id)
{
   static const StdVideoH265SequenceParameterSet sps = {
      .chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
      .pic_width_in_luma_samples = 128, .pic_height_in_luma_samples = 64,
   };
   return &sps;
}

const StdVideoH265PictureParameterSet *
vk_video_find_h265_dec_std_pps(const struct vk_video_session_parameters *params, uint32_t id)
{
   static const StdVideoH265PictureParameterSet pps = {0};
   return &pps;
}

int
main(void)
{
   static struct nvk_cmd_buffer cmd;
   static struct nvk_video_session vid;
   static struct vk_video_session_parameters params;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.state.video.vid = &vid;
   cmd.state.video.params = &params;
   vid.vk.max_coded = (VkExtent2D){128, 64};
   vid.vk.max_dpb_slots = 8;
   vid.vk.max_active_ref_pics = 7;
   for (unsigned i = 0; i < ARRAY_SIZE(vid.mems); i++) {
      vid.mems[i].size_B = 1 << 20;
      vid.mems[i].addr = (10 + i) << 20;
   }
   uint32_t words[128];
   nv_push_init(&cmd.push, words, ARRAY_SIZE(words), SUBC_MASK_ALL);
   cmd.push_mem_limit = cmd.push.limit;
   struct nvk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.device_address = 0x100000;
   buf.vk.size = 4096;
   struct nvk_image img = {0};
   img.vk.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   img.vk.extent = (VkExtent3D){128, 64, 1};
   img.vk.array_layers = 4;
   img.plane_count = 2;
   for (unsigned i = 0; i < 2; i++) {
      img.planes[i].addr = (2 + i) << 20;
      img.planes[i].nil.array_stride_B = 8192;
      img.planes[i].nil.levels[0].row_stride_B = 128;
      img.planes[i].nil.levels[0].tiling.y_log2 = 2;
   }
   struct nvk_image_view view = {0};
   view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view.vk.image = &img.vk;
   view.vk.base_array_layer = 1;
   view.vk.layer_count = 3;
   VkVideoPictureResourceInfoKHR res = {
      .imageViewBinding = nvk_image_view_to_handle(&view),
      .codedExtent = {128, 64}, .baseArrayLayer = 1,
   };
   struct video_surface surf;
   CHECK(video_surface(&vid, &res, &surf));
   CHECK(surf.y == 0x204000 && surf.uv == 0x304000);
   res.codedOffset.x = 16;
   CHECK(!video_surface(&vid, &res, &surf));
   res.codedOffset.x = 0;
   res.baseArrayLayer = 3;
   CHECK(!video_surface(&vid, &res, &surf));
   res.baseArrayLayer = 1;

   VkVideoDecodeInfoKHR dec = {
      .srcBuffer = nvk_buffer_to_handle(&buf), .srcBufferRange = 4096,
      .dstPictureResource = res,
   };
   VkVideoEncodeInfoKHR enc = {
      .dstBuffer = nvk_buffer_to_handle(&buf), .dstBufferRange = 4096,
      .srcPictureResource = res,
   };
   VkCommandBuffer cb = nvk_cmd_buffer_to_handle(&cmd);
   for (fail_at = 1; fail_at <= 2; fail_at++) {
      error = VK_SUCCESS;
      upload_count = 0;
      vid.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
      nvk_CmdDecodeVideoKHR(cb, &dec);
      CHECK(error == VK_ERROR_OUT_OF_HOST_MEMORY && !nv_push_dw_count(&cmd.push));
      error = VK_SUCCESS;
      upload_count = 0;
      vid.vk.op = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
      nvk_CmdEncodeVideoKHR(cb, &enc);
      CHECK(error == VK_ERROR_OUT_OF_HOST_MEMORY && !nv_push_dw_count(&cmd.push));
   }

   vid.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
   uint16_t cols[] = {0, 16, 32}, rows[] = {0, 16};
   StdVideoAV1TileInfo tile = {
      .TileCols = 2, .TileRows = 1, .pMiColStarts = cols, .pMiRowStarts = rows,
   };
   StdVideoDecodeAV1PictureInfo pi = { .pTileInfo = &tile, .primary_ref_frame = 7 };
   uint32_t offsets[] = {32, 88}, sizes[] = {48, 32};
   VkVideoDecodeAV1PictureInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
      .pStdPictureInfo = &pi, .tileCount = 2,
      .pTileOffsets = offsets, .pTileSizes = sizes,
      .referenceNameSlotIndices = {-1, -1, -1, -1, -1, -1, -1},
   };
   dec.pNext = &info;
   for (fail_at = 3; fail_at <= 4; fail_at++) {
      error = VK_SUCCESS;
      upload_count = 0;
      nvk_CmdDecodeVideoKHR(cb, &dec);
      CHECK(error == VK_ERROR_OUT_OF_HOST_MEMORY && !nv_push_dw_count(&cmd.push));
   }
   fail_at = 0;
   offsets[1] = 79;
   upload_count = 0;
   error = VK_SUCCESS;
   nvk_CmdDecodeVideoKHR(cb, &dec);
   CHECK(error != VK_SUCCESS && !nv_push_dw_count(&cmd.push));
   offsets[1] = 88;
   upload_count = 0;
   error = VK_SUCCESS;
   nvk_CmdDecodeVideoKHR(cb, &dec);
   CHECK(error == VK_SUCCESS && nv_push_dw_count(&cmd.push) > 0);
   CHECK(uploads[3][0] == 32 && uploads[3][1] == 80);
   CHECK(uploads[3][4] == 88 && uploads[3][5] == 120);
   nv_push_init(&cmd.push, words, ARRAY_SIZE(words), SUBC_MASK_ALL);
   vid.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
   StdVideoDecodeH265PictureInfo hevc_pi = { .PicOrderCntVal = 12 };
   memset(hevc_pi.RefPicSetStCurrBefore, 255, sizeof(hevc_pi.RefPicSetStCurrBefore));
   memset(hevc_pi.RefPicSetStCurrAfter, 255, sizeof(hevc_pi.RefPicSetStCurrAfter));
   memset(hevc_pi.RefPicSetLtCurr, 255, sizeof(hevc_pi.RefPicSetLtCurr));
   hevc_pi.RefPicSetStCurrBefore[0] = 5;
   hevc_pi.RefPicSetStCurrAfter[0] = 2;
   const uint32_t slice_offset = 0;
   VkVideoDecodeH265PictureInfoKHR hevc_info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PICTURE_INFO_KHR,
      .pStdPictureInfo = &hevc_pi, .sliceSegmentCount = 1,
      .pSliceSegmentOffsets = &slice_offset,
   };
   VkVideoPictureResourceInfoKHR refs[] = {res, res};
   refs[0].baseArrayLayer = 0;
   refs[1].baseArrayLayer = 2;
   StdVideoDecodeH265ReferenceInfo pictures[] = {
      { .PicOrderCntVal = 14 }, { .PicOrderCntVal = 9 },
   };
   VkVideoDecodeH265DpbSlotInfoKHR dpb[] = {
      { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR,
        .pStdReferenceInfo = &pictures[0] },
      { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR,
        .pStdReferenceInfo = &pictures[1] },
   };
   VkVideoReferenceSlotInfoKHR slots[] = {
      { .slotIndex = 2, .pNext = &dpb[0], .pPictureResource = &refs[0] },
      { .slotIndex = 5, .pNext = &dpb[1], .pPictureResource = &refs[1] },
   };
   dec.pNext = &hevc_info;
   dec.referenceSlotCount = 2;
   dec.pReferenceSlots = slots;
   upload_count = 0;
   error = VK_SUCCESS;
   nvk_CmdDecodeVideoKHR(cb, &dec);
   CHECK(error == VK_SUCCESS && nv_push_dw_count(&cmd.push) > 0);
   const nvdec_hevc_pic_s *pic = (const nvdec_hevc_pic_s *)uploads[0];
   CHECK(pic->num_ref_frames == 2 && pic->curr_pic_idx == 0);
   CHECK(pic->initreflistidxl0[0] == 5 && pic->initreflistidxl1[0] == 2);
   CHECK(pic->RefDiffPicOrderCnts[5] == 3 && pic->RefDiffPicOrderCnts[2] == -2);
   bool found = false;
   for (unsigned i = 0; i + 17 < nv_push_dw_count(&cmd.push); i++) {
      if ((words[i] & 0x1fff) == (NVC9B0_SET_PICTURE_LUMA_OFFSET0 >> 2)) {
         CHECK(words[i + 3] == 0x2020 && words[i + 6] == 0x2060);
         found = true;
      }
   }
   CHECK(found);
   puts("PASS video allocation faults, layers, AV1 tiles and HEVC DPB recording");
   return 0;
}
