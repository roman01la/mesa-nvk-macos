/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_NV_low_latency2 (NVIDIA Reflex) implementation for Mesa NVK on top of
 * Mesa's vk_frame_pacer framework.
 */

#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_queue.h"

#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "vk_frame_pacer.h"

#define NVK_LL2_ONE_MS_NS INT64_C(1000000)
#define NVK_LL2_HISTORY_LEN 64U

struct nvk_low_latency_data {
   simple_mtx_t mtx;

   bool enabled;
   VkSwapchainKHR paced_swapchain;
   uint64_t min_interval_ns;

   /* Frame pacer EMA telemetry (updated by vk_frame_pacer_evaluate) */
   uint64_t avg_frame_time_ns;
   uint64_t deviation_ns;
   uint64_t prev_input_begin_ns;
   int64_t queuing_delay_ns;
   uint64_t recalibrate_when_ns;

   /* Ring buffer of per-presentID Reflex marker reports */
   VkSwapchainKHR swapchains[NVK_LL2_HISTORY_LEN];
   VkLatencyTimingsFrameReportNV reports[NVK_LL2_HISTORY_LEN];
   uint32_t report_count;
   uint32_t report_head;
};

static VkLatencyTimingsFrameReportNV *
nvk_ll2_find_or_alloc_report(struct nvk_low_latency_data *data,
                              VkSwapchainKHR swapchain, uint64_t present_id)
{
   for (uint32_t i = 0; i < data->report_count; i++) {
      uint32_t idx = (data->report_head + NVK_LL2_HISTORY_LEN - 1U - i) % NVK_LL2_HISTORY_LEN;
      if (data->swapchains[idx] == swapchain && data->reports[idx].presentID == present_id)
         return &data->reports[idx];
   }

   uint32_t idx = data->report_head;
   data->report_head = (data->report_head + 1U) % NVK_LL2_HISTORY_LEN;
   if (data->report_count < NVK_LL2_HISTORY_LEN)
      data->report_count++;

   data->swapchains[idx] = swapchain;
   VkLatencyTimingsFrameReportNV *r = &data->reports[idx];
   memset(r, 0, sizeof(*r));
   r->sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV;
   r->presentID = present_id;
   return r;
}

static void
nvk_ll2_frame_time_cb(const struct vk_frame_time_info *info, void *user_data)
{
   struct nvk_low_latency_data *data = user_data;
   if (info->swapchain && info->present_id && info->gpu_start_ns &&
       info->gpu_end_ns >= info->gpu_start_ns) {
      VkLatencyTimingsFrameReportNV *r =
         nvk_ll2_find_or_alloc_report(data, info->swapchain, info->present_id);
      r->gpuRenderStartTimeUs = info->gpu_start_ns / 1000;
      r->gpuRenderEndTimeUs = info->gpu_end_ns / 1000;
   }
   if (info->swapchain && info->swapchain != data->paced_swapchain)
      return;
   if (info->frame_time) {
      int64_t expected_total = data->queuing_delay_ns + (int64_t)data->avg_frame_time_ns;
      int64_t current_total = info->min_delay + (int64_t)info->frame_time;
      int64_t dev = expected_total - current_total;
      int64_t abs_dev = dev < 0 ? -dev : dev;
      int64_t diff = abs_dev - (int64_t)data->deviation_ns;
      int64_t next_dev = (int64_t)data->deviation_ns + diff / 8;
      data->deviation_ns = next_dev > 0 ? (uint64_t)next_dev : 0ULL;

      if (data->avg_frame_time_ns == 0)
         data->avg_frame_time_ns = info->frame_time;
      else
         data->avg_frame_time_ns = (data->avg_frame_time_ns + info->frame_time) / 2;
   }

   data->queuing_delay_ns = -data->queuing_delay_ns / 4 + info->min_delay / 2;
}

VkResult
nvk_device_init_low_latency(struct nvk_device *dev)
{
   if (!dev->vk.enabled_extensions.NV_low_latency2)
      return VK_SUCCESS;

   VkResult result = vk_frame_pacer_init(&dev->vk, nvk_ll2_frame_time_cb,
                                         sizeof(struct nvk_low_latency_data));
   if (result != VK_SUCCESS)
      return result;

   struct nvk_low_latency_data *data =
      vk_frame_pacer_get_user_data(dev->vk.frame_pacer);
   simple_mtx_init(&data->mtx, mtx_plain);
   return VK_SUCCESS;
}

void
nvk_device_finish_low_latency(struct nvk_device *dev)
{
   if (dev->vk.frame_pacer) {
      struct nvk_low_latency_data *data =
         vk_frame_pacer_get_user_data(dev->vk.frame_pacer);
      simple_mtx_destroy(&data->mtx);
      vk_frame_pacer_finish(&dev->vk);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_SetLatencySleepModeNV(VkDevice _device,
                          VkSwapchainKHR swapchain,
                          const VkLatencySleepModeInfoNV *pSleepModeInfo)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   if (!dev->vk.frame_pacer)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   /* This backend has no clock or power-policy control. Do not acknowledge
    * an unsupported boost request or change the previous configuration. */
   if (pSleepModeInfo && pSleepModeInfo->lowLatencyBoost)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   struct nvk_low_latency_data *data =
      vk_frame_pacer_get_user_data(dev->vk.frame_pacer);

   simple_mtx_lock(&data->mtx);
   const bool enable = pSleepModeInfo && pSleepModeInfo->lowLatencyMode;
   if (enable) {
      VkResult result = vk_frame_pacer_enable(dev->vk.frame_pacer);
      if (result != VK_SUCCESS) {
         simple_mtx_unlock(&data->mtx);
         return vk_error(dev, result);
      }
   } else if (swapchain == data->paced_swapchain) {
      vk_frame_pacer_disable(dev->vk.frame_pacer);
   } else {
      simple_mtx_unlock(&data->mtx);
      return VK_SUCCESS;
   }
   if (!enable || data->paced_swapchain != swapchain) {
      data->prev_input_begin_ns = data->recalibrate_when_ns = 0;
      data->avg_frame_time_ns = data->deviation_ns = 0;
      data->queuing_delay_ns = 0;
   }
   data->enabled = enable;
   data->paced_swapchain = enable ? swapchain : VK_NULL_HANDLE;
   data->min_interval_ns = enable ? (uint64_t)pSleepModeInfo->minimumIntervalUs * 1000 : 0;
   simple_mtx_unlock(&data->mtx);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_LatencySleepNV(VkDevice _device,
                   VkSwapchainKHR swapchain,
                   const VkLatencySleepInfoNV *pSleepInfo)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   uint64_t deadline_ns = 0;

   if (dev->vk.frame_pacer) {
      struct nvk_low_latency_data *data =
         vk_frame_pacer_get_user_data(dev->vk.frame_pacer);

      simple_mtx_lock(&data->mtx);
      if (data->enabled && data->paced_swapchain == swapchain) {
         vk_frame_pacer_evaluate(dev->vk.frame_pacer);

         int64_t delay_ns = (int64_t)data->avg_frame_time_ns +
                            data->queuing_delay_ns -
                            (int64_t)MIN2(data->deviation_ns, (uint64_t)NVK_LL2_ONE_MS_NS);
         if (delay_ns < 0)
            delay_ns = 0;
         uint64_t target_delay = MAX2((uint64_t)delay_ns, data->min_interval_ns);

         uint64_t now_ns = (uint64_t)os_time_get_nano();
         if (data->prev_input_begin_ns > 0 && target_delay > 0) {
            deadline_ns = data->prev_input_begin_ns + target_delay;
            if (deadline_ns > now_ns + 250000000ULL)
               deadline_ns = now_ns + 250000000ULL;
         } else {
            deadline_ns = now_ns;
         }

         if (deadline_ns > data->recalibrate_when_ns) {
            vk_frame_pacer_calibrate(dev->vk.frame_pacer);
            data->recalibrate_when_ns = deadline_ns + 8000000000ULL;
         }
         data->prev_input_begin_ns = MAX2(now_ns, deadline_ns);
      }
      simple_mtx_unlock(&data->mtx);

      if (deadline_ns > 0)
         os_time_nanosleep_until((int64_t)deadline_ns);
   }

   if (pSleepInfo && pSleepInfo->signalSemaphore != VK_NULL_HANDLE) {
      const VkSemaphoreSignalInfo sig_info = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
         .semaphore = pSleepInfo->signalSemaphore,
         .value = pSleepInfo->value,
      };
      return dev->vk.dispatch_table.SignalSemaphore(_device, &sig_info);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_SetLatencyMarkerNV(VkDevice _device,
                       VkSwapchainKHR swapchain,
                       const VkSetLatencyMarkerInfoNV *pLatencyMarkerInfo)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   if (!dev->vk.frame_pacer || !pLatencyMarkerInfo)
      return;

   struct nvk_low_latency_data *data =
      vk_frame_pacer_get_user_data(dev->vk.frame_pacer);
   uint64_t now_ns;
   if (vk_device_get_timestamp(&dev->vk, dev->vk.calibrate_time_domain, &now_ns) != VK_SUCCESS)
      return;
   uint64_t now_us = now_ns / 1000;

   simple_mtx_lock(&data->mtx);
   VkLatencyTimingsFrameReportNV *r =
      nvk_ll2_find_or_alloc_report(data, swapchain, pLatencyMarkerInfo->presentID);

   /* Host markers are not driver, OS or GPU timestamps. Unmeasured fields
    * remain zero. Only completed, calibrated GPU queries populate GPU times. */

   switch (pLatencyMarkerInfo->marker) {
   case VK_LATENCY_MARKER_INPUT_SAMPLE_NV:
      r->inputSampleTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_SIMULATION_START_NV:
      r->simStartTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_SIMULATION_END_NV:
      r->simEndTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_RENDERSUBMIT_START_NV:
   case VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV:
      r->renderSubmitStartTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_RENDERSUBMIT_END_NV:
   case VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV:
      r->renderSubmitEndTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_PRESENT_START_NV:
   case VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV:
      r->presentStartTimeUs = now_us;
      break;
   case VK_LATENCY_MARKER_PRESENT_END_NV:
   case VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV:
      r->presentEndTimeUs = now_us;
      break;
   default:
      break;
   }
   simple_mtx_unlock(&data->mtx);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetLatencyTimingsNV(VkDevice _device,
                        VkSwapchainKHR swapchain,
                        VkGetLatencyMarkerInfoNV *pLatencyMarkerInfo)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   if (!pLatencyMarkerInfo)
      return;

   if (!dev->vk.frame_pacer) {
      pLatencyMarkerInfo->timingCount = 0;
      return;
   }

   struct nvk_low_latency_data *data =
      vk_frame_pacer_get_user_data(dev->vk.frame_pacer);

   simple_mtx_lock(&data->mtx);
   if (data->enabled)
      vk_frame_pacer_evaluate(dev->vk.frame_pacer);
   uint32_t count = 0;
   for (uint32_t i = 0; i < data->report_count; i++) {
      uint32_t idx = (data->report_head + NVK_LL2_HISTORY_LEN - data->report_count + i) %
                     NVK_LL2_HISTORY_LEN;
      if (data->swapchains[idx] != swapchain)
         continue;
      if (pLatencyMarkerInfo->pTimings) {
         if (count == pLatencyMarkerInfo->timingCount)
            break;
         VkLatencyTimingsFrameReportNV *out = &pLatencyMarkerInfo->pTimings[count];
         void *next = out->pNext;
         *out = data->reports[idx];
         out->pNext = next;
      }
      count++;
   }
   pLatencyMarkerInfo->timingCount = count;
   simple_mtx_unlock(&data->mtx);
}

VKAPI_ATTR void VKAPI_CALL
nvk_QueueNotifyOutOfBandNV(VkQueue _queue,
                           const VkOutOfBandQueueTypeInfoNV *pQueueTypeInfo)
{
   struct vk_queue *queue = vk_queue_from_handle(_queue);
   struct vk_frame_pacer *pacer = queue->base.device->frame_pacer;
   if (!pacer || !pQueueTypeInfo)
      return;

   /* Include out-of-band work in latency measurement even when a different
    * queue presents the frame. This also handles pre-enable notifications. */
   if (pQueueTypeInfo->queueType == VK_OUT_OF_BAND_QUEUE_TYPE_RENDER_NV ||
       pQueueTypeInfo->queueType == VK_OUT_OF_BAND_QUEUE_TYPE_PRESENT_NV) {
      struct nvk_low_latency_data *data = vk_frame_pacer_get_user_data(pacer);
      simple_mtx_lock(&data->mtx);
      vk_frame_pacer_mark_latency_queue(pacer, _queue);
      simple_mtx_unlock(&data->mtx);
   }
}
