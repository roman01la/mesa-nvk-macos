/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"
#include "vk_log.h"

/* =========================================================================
 * Exec Context (Hardware GR0 / Copy Engine GPFIFO Channel)
 * ========================================================================= */
static bool
nvk_skip_idle_sem_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_SKIP_IDLE_SEM");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static VkResult
nvkmd_nvgpu_exec_ctx_flush(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_ctx->dev);

   const uint32_t wait_count =
      util_dynarray_num_elements(&ctx->req_waits, NVGPUVkSemOp);
   const uint32_t exec_count =
      util_dynarray_num_elements(&ctx->req_execs, NVGPUGpfifoEntry);
   uint32_t signal_count =
      util_dynarray_num_elements(&ctx->req_signals, NVGPUVkSemOp);

   if (wait_count == 0 && exec_count == 0 && signal_count == 0)
      return VK_SUCCESS;

   if (exec_count > 0) {
      if (nvk_skip_idle_sem_enabled()) {
         __atomic_store_n(&ctx->had_exec, true, __ATOMIC_RELEASE);
      } else if (ctx->has_idle_sem) {
         uint64_t next_seq = __atomic_add_fetch(&ctx->idle_seq, 1ULL, __ATOMIC_RELEASE);
         NVGPUVkSemOp idle_op = {
            .sem_id = ctx->idle_sem.id,
            .value = next_seq,
         };
         util_dynarray_append(&ctx->req_signals, idle_op);
         signal_count = util_dynarray_num_elements(&ctx->req_signals, NVGPUVkSemOp);
      }
   }

   int rc = nvgpu_vk_chan_submit(
      dev->nvgpu, ctx->chan,
      util_dynarray_begin(&ctx->req_waits), wait_count,
      util_dynarray_begin(&ctx->req_execs), exec_count,
      util_dynarray_begin(&ctx->req_signals), signal_count);

   util_dynarray_clear(&ctx->req_waits);
   util_dynarray_clear(&ctx->req_execs);
   util_dynarray_clear(&ctx->req_signals);

   if (rc != 0)
      return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST, "nvgpu_vk_chan_submit failed");

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_exec_ctx_wait(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj,
                          uint32_t wait_count,
                          const struct vk_sync_wait *waits)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);

   /* If we already queued execs or signals, flush before appending new waits */
   if (ctx->req_execs.size > 0 || ctx->req_signals.size > 0) {
      VkResult res = nvkmd_nvgpu_exec_ctx_flush(_ctx, log_obj);
      if (res != VK_SUCCESS)
         return res;
   }

   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_nvgpu_sync *sync = nvkmd_nvgpu_sync_from_vk(waits[i].sync);
      NVGPUVkSemOp op = {
         .sem_id = sync->sem.id,
         .value = waits[i].wait_value,
      };
      util_dynarray_append(&ctx->req_waits, op);
   }

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_exec_ctx_exec(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj,
                          uint32_t exec_count,
                          const struct nvkmd_ctx_exec *execs)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);

   if (exec_count == 0)
      return VK_SUCCESS;

   if (ctx->req_signals.size > 0) {
      VkResult res = nvkmd_nvgpu_exec_ctx_flush(_ctx, log_obj);
      if (res != VK_SUCCESS)
         return res;
   }

   for (uint32_t i = 0; i < exec_count; i++) {
      assert((execs[i].addr % 4) == 0 && (execs[i].size_B % 4) == 0);
      NVGPUGpfifoEntry e = {
         .addr = execs[i].addr,
         .size_bytes = execs[i].size_B,
         .no_prefetch = execs[i].no_prefetch,
      };
      util_dynarray_append(&ctx->req_execs, e);
   }

   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_exec_ctx_signal(struct nvkmd_ctx *_ctx,
                            struct vk_object_base *log_obj,
                            uint32_t signal_count,
                            const struct vk_sync_signal *signals)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);

   for (uint32_t i = 0; i < signal_count; i++) {
      struct nvkmd_nvgpu_sync *sync = nvkmd_nvgpu_sync_from_vk(signals[i].sync);
      NVGPUVkSemOp op = {
         .sem_id = sync->sem.id,
         .value = signals[i].signal_value,
      };
      util_dynarray_append(&ctx->req_signals, op);
   }

   return nvkmd_nvgpu_exec_ctx_flush(_ctx, log_obj);
}

static VkResult
nvkmd_nvgpu_exec_ctx_sync(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_ctx->dev);

   VkResult res = nvkmd_nvgpu_exec_ctx_flush(_ctx, log_obj);
   if (res != VK_SUCCESS)
      return res;

   if (nvgpu_vk_chan_sync(dev->nvgpu, ctx->chan, 10000) != 0)
      return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST, "nvgpu_vk_chan_sync timed out");

   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_exec_ctx_destroy(struct nvkmd_ctx *_ctx)
{
   struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_ctx->dev);

   util_dynarray_fini(&ctx->req_waits);
   util_dynarray_fini(&ctx->req_execs);
   util_dynarray_fini(&ctx->req_signals);

   if (ctx->has_idle_sem) {
      nvgpu_vk_sem_free(dev->nvgpu, ctx->idle_sem.id);
      ctx->has_idle_sem = false;
   }

   if (ctx->chan)
      nvgpu_vk_chan_destroy(dev->nvgpu, ctx->chan);

   FREE(ctx);
}

const struct nvkmd_ctx_ops nvkmd_nvgpu_exec_ctx_ops = {
   .destroy = nvkmd_nvgpu_exec_ctx_destroy,
   .wait = nvkmd_nvgpu_exec_ctx_wait,
   .exec = nvkmd_nvgpu_exec_ctx_exec,
   .signal = nvkmd_nvgpu_exec_ctx_signal,
   .flush = nvkmd_nvgpu_exec_ctx_flush,
   .sync = nvkmd_nvgpu_exec_ctx_sync,
};

/* =========================================================================
 * Bind Context (Timeline-Synchronized Async MMU v3 VM_BIND Worker + Inline Fast-Path)
 * ========================================================================= */
static VkResult
nvkmd_nvgpu_bind_exec_batch(struct nvkmd_nvgpu_dev *dev,
                            const NVGPUVkSemOp *waits, uint32_t wait_count,
                            const struct nvkmd_ctx_bind *binds, uint32_t bind_count,
                            const NVGPUVkSemOp *signals, uint32_t signal_count)
{
   /* 1. Wait for all input timeline semaphores (MSI-X woken) */
   for (uint32_t i = 0; i < wait_count; i++) {
      if (nvgpu_vk_sem_wait(dev->nvgpu, &waits[i].sem_id, &waits[i].value,
                            1, false, UINT64_MAX) != 0) {
         return VK_ERROR_DEVICE_LOST;
      }
   }

   /* 2. Coalesce contiguous MMU v3 page table bind/unbind ops + single TLB invalidate */
   VkResult result = VK_SUCCESS;
   const bool defer_tlb = (signal_count == 0);
   for (uint32_t i = 0; i < bind_count; ) {
      const struct nvkmd_ctx_bind *b = &binds[i];
      struct nvkmd_nvgpu_va *va = nvkmd_nvgpu_va(b->va);
      const uint64_t va_off = b->va_offset_B;
      const uint64_t mem_off = b->mem_offset_B;
      uint64_t range = b->range_B;
      uint32_t j = i + 1;
      while (j < bind_count &&
             binds[j].op == b->op &&
             binds[j].va == b->va &&
             binds[j].va_offset_B == va_off + range &&
             (b->op != NVKMD_BIND_OP_BIND ||
              (binds[j].mem == b->mem &&
               binds[j].mem_offset_B == mem_off + range))) {
         range += binds[j].range_B;
         j++;
      }
      const bool inv_this = defer_tlb && (j == bind_count);
      if (b->op == NVKMD_BIND_OP_BIND) {
         struct nvkmd_nvgpu_mem *mem = nvkmd_nvgpu_mem(b->mem);
         if (nvgpu_vk_va_bind_mode(dev->nvgpu,
                                   va->base.addr + va_off,
                                   mem->phys_or_iova + mem_off,
                                   range,
                                   mem->is_gart,
                                   mem->gart_cache_mode,
                                   va->base.pte_kind,
                                   inv_this) != 0) {
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }
      } else {
         const bool sparse = (va->base.flags & NVKMD_VA_SPARSE) != 0;
         if (nvgpu_vk_va_unbind(dev->nvgpu,
                                va->base.addr + va_off,
                                range,
                                sparse,
                                inv_this) != 0) {
            result = VK_ERROR_UNKNOWN;
            break;
         }
      }
      i = j;
   }
   if (bind_count > 0) {
      if (!defer_tlb)
         nvgpu_vk_tlb_invalidate(dev->nvgpu);
      if (nvgpu_vk_flush_binds(dev->nvgpu) != 0 && result == VK_SUCCESS)
         result = VK_ERROR_DEVICE_LOST;
   }

   /* 3. Signal output timeline semaphores on CPU (unblocks downstream GPU & CPU waits) */
   if (result == VK_SUCCESS) {
      for (uint32_t i = 0; i < signal_count; i++) {
         nvgpu_vk_sem_signal_cpu(dev->nvgpu, signals[i].sem_id, signals[i].value);
      }
   }
   return result;
}

static void
nvkmd_nvgpu_bind_job_free(struct nvkmd_nvgpu_bind_job *job)
{
   if (!job) return;
   free(job->waits);
   free(job->binds);
   free(job->signals);
   free(job);
}

static void *
nvkmd_nvgpu_bind_worker_main(void *arg)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = (struct nvkmd_nvgpu_bind_ctx *)arg;
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(ctx->base.dev);

   pthread_mutex_lock(&ctx->queue_lock);
   while (true) {
      while (!ctx->job_head && !ctx->worker_stop) {
         ctx->worker_busy = false;
         pthread_cond_broadcast(&ctx->idle_cond);
         pthread_cond_wait(&ctx->queue_cond, &ctx->queue_lock);
      }
      if (!ctx->job_head && ctx->worker_stop) {
         ctx->worker_busy = false;
         pthread_cond_broadcast(&ctx->idle_cond);
         break;
      }
      struct nvkmd_nvgpu_bind_job *job = ctx->job_head;
      ctx->job_head = job->next;
      if (!ctx->job_head)
         ctx->job_tail = NULL;
      ctx->worker_busy = true;
      pthread_mutex_unlock(&ctx->queue_lock);

      VkResult res = nvkmd_nvgpu_bind_exec_batch(dev,
                                                 job->waits, job->wait_count,
                                                 job->binds, job->bind_count,
                                                 job->signals, job->signal_count);
      nvkmd_nvgpu_bind_job_free(job);

      pthread_mutex_lock(&ctx->queue_lock);
      if (res != VK_SUCCESS && ctx->async_error == VK_SUCCESS)
         ctx->async_error = res;
   }
   pthread_mutex_unlock(&ctx->queue_lock);
   return NULL;
}

static VkResult
nvkmd_nvgpu_bind_ctx_flush(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_ctx->dev);

   const uint32_t wait_count =
      util_dynarray_num_elements(&ctx->req_waits, NVGPUVkSemOp);
   const uint32_t bind_count =
      util_dynarray_num_elements(&ctx->req_binds, struct nvkmd_ctx_bind);
   const uint32_t signal_count =
      util_dynarray_num_elements(&ctx->req_signals, NVGPUVkSemOp);

   if (wait_count == 0 && bind_count == 0 && signal_count == 0)
      return VK_SUCCESS;

   const NVGPUVkSemOp *waits = util_dynarray_begin(&ctx->req_waits);
   const struct nvkmd_ctx_bind *binds = util_dynarray_begin(&ctx->req_binds);
   const NVGPUVkSemOp *signals = util_dynarray_begin(&ctx->req_signals);

   /* Check whether all waits are already satisfied and the async FIFO is idle */
   bool waits_ready = true;
   for (uint32_t i = 0; i < wait_count; i++) {
      if (nvgpu_vk_sem_get(dev->nvgpu, waits[i].sem_id) < waits[i].value) {
         waits_ready = false;
         break;
      }
   }

   pthread_mutex_lock(&ctx->queue_lock);
   VkResult prev_err = ctx->async_error;
   bool queue_idle = (!ctx->job_head && !ctx->worker_busy);
   if (prev_err != VK_SUCCESS) {
      pthread_mutex_unlock(&ctx->queue_lock);
      util_dynarray_clear(&ctx->req_waits);
      util_dynarray_clear(&ctx->req_binds);
      util_dynarray_clear(&ctx->req_signals);
      return vk_error(log_obj, prev_err);
   }

   /* Fast-path: zero thread wake overhead when queue is idle and waits are satisfied */
   if (queue_idle && waits_ready) {
      pthread_mutex_unlock(&ctx->queue_lock);
      VkResult res = nvkmd_nvgpu_bind_exec_batch(dev,
                                                 waits, wait_count,
                                                 binds, bind_count,
                                                 signals, signal_count);
      util_dynarray_clear(&ctx->req_waits);
      util_dynarray_clear(&ctx->req_binds);
      util_dynarray_clear(&ctx->req_signals);
      return (res == VK_SUCCESS) ? VK_SUCCESS : vk_error(log_obj, res);
   }

   /* Async path: start lazy worker thread on first non-ready VM_BIND and enqueue FIFO */
   if (!ctx->worker_started) {
      if (pthread_create(&ctx->worker_thread, NULL, nvkmd_nvgpu_bind_worker_main, ctx) == 0) {
         ctx->worker_started = true;
      }
   }

   if (ctx->worker_started) {
      struct nvkmd_nvgpu_bind_job *job = calloc(1, sizeof(*job));
      bool ok = (job != NULL);
      if (ok && wait_count > 0) {
         job->waits = malloc(wait_count * sizeof(*job->waits));
         if (!job->waits) ok = false;
         else { memcpy(job->waits, waits, wait_count * sizeof(*job->waits)); job->wait_count = wait_count; }
      }
      if (ok && bind_count > 0) {
         job->binds = malloc(bind_count * sizeof(*job->binds));
         if (!job->binds) ok = false;
         else { memcpy(job->binds, binds, bind_count * sizeof(*job->binds)); job->bind_count = bind_count; }
      }
      if (ok && signal_count > 0) {
         job->signals = malloc(signal_count * sizeof(*job->signals));
         if (!job->signals) ok = false;
         else { memcpy(job->signals, signals, signal_count * sizeof(*job->signals)); job->signal_count = signal_count; }
      }
      if (ok) {
         if (ctx->job_tail) ctx->job_tail->next = job;
         else ctx->job_head = job;
         ctx->job_tail = job;
         pthread_cond_signal(&ctx->queue_cond);
         pthread_mutex_unlock(&ctx->queue_lock);
         util_dynarray_clear(&ctx->req_waits);
         util_dynarray_clear(&ctx->req_binds);
         util_dynarray_clear(&ctx->req_signals);
         return VK_SUCCESS;
      }
      nvkmd_nvgpu_bind_job_free(job);
   }
   pthread_mutex_unlock(&ctx->queue_lock);

   /* Fallback synchronous execution if thread/alloc failed */
   VkResult res = nvkmd_nvgpu_bind_exec_batch(dev,
                                              waits, wait_count,
                                              binds, bind_count,
                                              signals, signal_count);
   util_dynarray_clear(&ctx->req_waits);
   util_dynarray_clear(&ctx->req_binds);
   util_dynarray_clear(&ctx->req_signals);
   return (res == VK_SUCCESS) ? VK_SUCCESS : vk_error(log_obj, res);
}

static VkResult
nvkmd_nvgpu_bind_ctx_wait(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj,
                          uint32_t wait_count,
                          const struct vk_sync_wait *waits)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
   if (ctx->req_binds.size > 0 || ctx->req_signals.size > 0) {
      VkResult res = nvkmd_nvgpu_bind_ctx_flush(_ctx, log_obj);
      if (res != VK_SUCCESS)
         return res;
   }
   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_nvgpu_sync *sync = nvkmd_nvgpu_sync_from_vk(waits[i].sync);
      NVGPUVkSemOp op = { .sem_id = sync->sem.id, .value = waits[i].wait_value };
      util_dynarray_append(&ctx->req_waits, op);
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_bind_ctx_bind(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj,
                          uint32_t bind_count,
                          const struct nvkmd_ctx_bind *binds)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
   if (ctx->req_signals.size > 0) {
      VkResult res = nvkmd_nvgpu_bind_ctx_flush(_ctx, log_obj);
      if (res != VK_SUCCESS)
         return res;
   }
   for (uint32_t i = 0; i < bind_count; i++) {
      util_dynarray_append(&ctx->req_binds, binds[i]);
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_nvgpu_bind_ctx_signal(struct nvkmd_ctx *_ctx,
                            struct vk_object_base *log_obj,
                            uint32_t signal_count,
                            const struct vk_sync_signal *signals)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
   for (uint32_t i = 0; i < signal_count; i++) {
      struct nvkmd_nvgpu_sync *sync = nvkmd_nvgpu_sync_from_vk(signals[i].sync);
      NVGPUVkSemOp op = { .sem_id = sync->sem.id, .value = signals[i].signal_value };
      util_dynarray_append(&ctx->req_signals, op);
   }
   return nvkmd_nvgpu_bind_ctx_flush(_ctx, log_obj);
}

static VkResult
nvkmd_nvgpu_bind_ctx_sync(struct nvkmd_ctx *_ctx,
                          struct vk_object_base *log_obj)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
   VkResult res = nvkmd_nvgpu_bind_ctx_flush(_ctx, log_obj);
   if (res != VK_SUCCESS)
      return res;

   pthread_mutex_lock(&ctx->queue_lock);
   while (ctx->job_head || ctx->worker_busy) {
      pthread_cond_wait(&ctx->idle_cond, &ctx->queue_lock);
   }
   VkResult err = ctx->async_error;
   pthread_mutex_unlock(&ctx->queue_lock);
   return (err == VK_SUCCESS) ? VK_SUCCESS : vk_error(log_obj, err);
}

static void
nvkmd_nvgpu_bind_ctx_destroy(struct nvkmd_ctx *_ctx)
{
   struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);

   if (ctx->worker_started) {
      pthread_mutex_lock(&ctx->queue_lock);
      ctx->worker_stop = true;
      pthread_cond_broadcast(&ctx->queue_cond);
      pthread_mutex_unlock(&ctx->queue_lock);
      pthread_join(ctx->worker_thread, NULL);
      ctx->worker_started = false;
   }
   while (ctx->job_head) {
      struct nvkmd_nvgpu_bind_job *next = ctx->job_head->next;
      nvkmd_nvgpu_bind_job_free(ctx->job_head);
      ctx->job_head = next;
   }
   pthread_cond_destroy(&ctx->idle_cond);
   pthread_cond_destroy(&ctx->queue_cond);
   pthread_mutex_destroy(&ctx->queue_lock);

   util_dynarray_fini(&ctx->req_waits);
   util_dynarray_fini(&ctx->req_binds);
   util_dynarray_fini(&ctx->req_signals);
   FREE(ctx);
}

const struct nvkmd_ctx_ops nvkmd_nvgpu_bind_ctx_ops = {
   .destroy = nvkmd_nvgpu_bind_ctx_destroy,
   .wait = nvkmd_nvgpu_bind_ctx_wait,
   .bind = nvkmd_nvgpu_bind_ctx_bind,
   .signal = nvkmd_nvgpu_bind_ctx_signal,
   .flush = nvkmd_nvgpu_bind_ctx_flush,
   .sync = nvkmd_nvgpu_bind_ctx_sync,
};

/* =========================================================================
 * Context Creation Dispatcher
 * ========================================================================= */
VkResult
nvkmd_nvgpu_create_ctx(struct nvkmd_dev *_dev,
                       struct vk_object_base *log_obj,
                       enum nvkmd_engines engines,
                       struct nvkmd_ctx **ctx_out)
{
   struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_dev);

   if (engines == NVKMD_ENGINE_BIND) {
      struct nvkmd_nvgpu_bind_ctx *ctx = CALLOC_STRUCT(nvkmd_nvgpu_bind_ctx);
      if (ctx == NULL)
         return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
      ctx->base.ops = &nvkmd_nvgpu_bind_ctx_ops;
      ctx->base.dev = &dev->base;
      ctx->req_waits = UTIL_DYNARRAY_INIT;
      ctx->req_binds = UTIL_DYNARRAY_INIT;
      ctx->req_signals = UTIL_DYNARRAY_INIT;
      ctx->async_error = VK_SUCCESS;
      pthread_mutex_init(&ctx->queue_lock, NULL);
      pthread_cond_init(&ctx->queue_cond, NULL);
      pthread_cond_init(&ctx->idle_cond, NULL);
      *ctx_out = &ctx->base;
      return VK_SUCCESS;
   }

   uint32_t mask = 0;
   if (engines & NVKMD_ENGINE_COPY)    mask |= NVGPU_VK_ENG_COPY;
   if (engines & NVKMD_ENGINE_2D)      mask |= NVGPU_VK_ENG_2D;
   if (engines & NVKMD_ENGINE_3D)      mask |= NVGPU_VK_ENG_3D;
   if (engines & NVKMD_ENGINE_M2MF)    mask |= NVGPU_VK_ENG_M2MF;
   if (engines & NVKMD_ENGINE_COMPUTE) mask |= NVGPU_VK_ENG_COMPUTE;
   if (engines & NVKMD_ENGINE_VDEC)    mask |= NVGPU_VK_ENG_VDEC;
   if (engines & NVKMD_ENGINE_VENC)    mask |= NVGPU_VK_ENG_VENC;
   if (engines & NVKMD_ENGINE_OFA)     mask |= NVGPU_VK_ENG_OFA;

   if (mask == 0)
      return vk_error(log_obj, VK_ERROR_INITIALIZATION_FAILED);

   if (engines & NVKMD_ENGINE_NO_L2_COH)
      mask |= NVGPU_VK_CHAN_FLAG_NO_L2_COH;

   struct nvkmd_nvgpu_exec_ctx *ctx = CALLOC_STRUCT(nvkmd_nvgpu_exec_ctx);
   if (ctx == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (nvgpu_vk_chan_create(dev->nvgpu, mask, &ctx->chan) != 0) {
      FREE(ctx);
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "nvgpu_vk_chan_create(mask=0x%x) failed", mask);
   }

   if (nvgpu_vk_sem_alloc(dev->nvgpu, 0ULL, &ctx->idle_sem) == 0) {
      ctx->has_idle_sem = true;
      ctx->idle_seq = 0ULL;
   }

   ctx->base.ops = &nvkmd_nvgpu_exec_ctx_ops;
   ctx->base.dev = &dev->base;
   ctx->req_waits = UTIL_DYNARRAY_INIT;
   ctx->req_execs = UTIL_DYNARRAY_INIT;
   ctx->req_signals = UTIL_DYNARRAY_INIT;

   *ctx_out = &ctx->base;
   return VK_SUCCESS;
}

VkResult
nvkmd_nvgpu_ctx_wait_idle_timeout(struct nvkmd_ctx *_ctx,
                                  uint32_t timeout_ms)
{
   if (!_ctx)
      return VK_SUCCESS;

   if (_ctx->ops == &nvkmd_nvgpu_exec_ctx_ops) {
      struct nvkmd_nvgpu_exec_ctx *ctx = nvkmd_nvgpu_exec_ctx(_ctx);
      struct nvkmd_nvgpu_dev *dev = nvkmd_nvgpu_dev(_ctx->dev);
      if (nvk_skip_idle_sem_enabled()) {
         if (!__atomic_load_n(&ctx->had_exec, __ATOMIC_ACQUIRE))
            return VK_SUCCESS;
         if (timeout_ms == 0U)
            return VK_NOT_READY;
         int rc = nvgpu_vk_chan_sync(dev->nvgpu, ctx->chan, timeout_ms);
         return (rc == 0) ? VK_SUCCESS : VK_NOT_READY;
      }
      if (!ctx->has_idle_sem)
         return VK_NOT_READY;
      uint64_t target = __atomic_load_n(&ctx->idle_seq, __ATOMIC_ACQUIRE);
      if (target == 0ULL || nvgpu_vk_sem_get(dev->nvgpu, ctx->idle_sem.id) >= target)
         return VK_SUCCESS;
      if (timeout_ms == 0U)
         return VK_NOT_READY;
      int wrc = nvgpu_vk_sem_wait(dev->nvgpu, &ctx->idle_sem.id, &target, 1,
                                  false, (uint64_t)timeout_ms * 1000000ULL);
      return (wrc == 0) ? VK_SUCCESS : ((wrc < 0) ? VK_ERROR_DEVICE_LOST : VK_NOT_READY);
   }

   if (_ctx->ops == &nvkmd_nvgpu_bind_ctx_ops) {
      struct nvkmd_nvgpu_bind_ctx *ctx = nvkmd_nvgpu_bind_ctx(_ctx);
      pthread_mutex_lock(&ctx->queue_lock);
      bool idle = (!ctx->job_head && !ctx->worker_busy);
      pthread_mutex_unlock(&ctx->queue_lock);
      return idle ? VK_SUCCESS : VK_NOT_READY;
   }

   return VK_SUCCESS;
}
