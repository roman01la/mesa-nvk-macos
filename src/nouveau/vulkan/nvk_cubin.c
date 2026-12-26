/*
 * Copyright © 2025 Autumn Ashton
 * SPDX-License-Identifier: MIT
 */
#include "nvk_cubin.h"

#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_instance.h"

#include "nouveau/cubin/nv_cubin.h"
#include "nouveau/cubin/nv_fatbin.h"

#include "util/u_process.h"

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <spawn.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static bool
nvk_mkdir_p(const char *path)
{
   char tmp[2048];
   size_t len = strlen(path);
   if (len == 0 || len >= sizeof(tmp))
      return false;
   memcpy(tmp, path, len + 1);
   if (len > 1 && tmp[len - 1] == '/')
      tmp[len - 1] = '\0';
   for (char *p = tmp + 1; *p; p++) {
      if (*p == '/') {
         *p = '\0';
         if (mkdir(tmp, 0755) != 0 && errno != EEXIST)
            return false;
         *p = '/';
      }
   }
   return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

static bool
nvk_read_file_alloc(const char *path, size_t max_bytes,
                    uint8_t **out_buf, size_t *out_size)
{
   struct stat st;
   if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) ||
       st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)max_bytes)
      return false;
   size_t sz = (size_t)st.st_size;
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return false;
   uint8_t *buf = malloc(sz);
   if (!buf) {
      fclose(fp);
      return false;
   }
   size_t nread = fread(buf, 1, sz, fp);
   fclose(fp);
   if (nread != sz) {
      free(buf);
      return false;
   }
   *out_buf = buf;
   *out_size = sz;
   return true;
}

static bool
nvk_cubin_jit_ptx(uint32_t target_sm, const void *ptx_data, size_t ptx_size,
                  uint8_t **out_buf, size_t *out_size)
{
   static uint32_t s_jit_seq = 0;

   if (!ptx_data || ptx_size == 0)
      return false;

   uint8_t sm_le[4] = {
      (uint8_t)(target_sm & 0xFFU),
      (uint8_t)((target_sm >> 8) & 0xFFU),
      (uint8_t)((target_sm >> 16) & 0xFFU),
      (uint8_t)((target_sm >> 24) & 0xFFU),
   };
   uint8_t digest[CC_SHA256_DIGEST_LENGTH];
   CC_SHA256_CTX ctx;
   CC_SHA256_Init(&ctx);
   CC_SHA256_Update(&ctx, sm_le, sizeof(sm_le));
   CC_SHA256_Update(&ctx, ptx_data, (CC_LONG)ptx_size);
   CC_SHA256_Final(digest, &ctx);

   char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
   static const char lut[] = "0123456789abcdef";
   for (unsigned i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
      hex[i * 2] = lut[(digest[i] >> 4) & 0x0FU];
      hex[i * 2 + 1] = lut[digest[i] & 0x0FU];
   }
   hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';

   const char *base_dir = getenv("NVK_CUBIN_CACHE_DIR");
   char default_base[1024];
   if (!base_dir || !base_dir[0]) {
      const char *home = getenv("HOME");
      if (!home || !home[0])
         return false;
      snprintf(default_base, sizeof(default_base), "%s/.cache/mesa_shader_cache", home);
      base_dir = default_base;
   }

   char cache_dir[1536];
   int dn = snprintf(cache_dir, sizeof(cache_dir), "%s/nvk_cubin_sm%u",
                     base_dir, target_sm);
   if (dn <= 0 || (size_t)dn >= sizeof(cache_dir))
      return false;

   char final_path[2048];
   int fn = snprintf(final_path, sizeof(final_path), "%s/%s.cubin",
                     cache_dir, hex);
   if (fn <= 0 || (size_t)fn >= sizeof(final_path))
      return false;

   const size_t max_cubin = 64ULL << 20;
   if (nvk_read_file_alloc(final_path, max_cubin, out_buf, out_size))
      return true;

   const char *jit_cmd = getenv("NVK_PTXJIT_CMD");
   if (!jit_cmd || !jit_cmd[0]) {
      fprintf(stderr,
              "[nvk-cubin] No cached sm_%u cubin (%s) and NVK_PTXJIT_CMD is unset\n",
              target_sm, final_path);
      return false;
   }

   if (!nvk_mkdir_p(cache_dir)) {
      fprintf(stderr, "[nvk-cubin] Failed to create cache dir: %s\n", cache_dir);
      return false;
   }

   uint32_t seq = __atomic_fetch_add(&s_jit_seq, 1U, __ATOMIC_RELAXED);
   pid_t me = getpid();
   char tmp_ptx[2048], tmp_cubin[2048], sm_arg[32];
   snprintf(tmp_ptx, sizeof(tmp_ptx), "%s/.tmp.%ld.%u.ptx", cache_dir, (long)me, seq);
   snprintf(tmp_cubin, sizeof(tmp_cubin), "%s/.tmp.%ld.%u.cubin", cache_dir, (long)me, seq);
   snprintf(sm_arg, sizeof(sm_arg), "sm_%u", target_sm);

   FILE *pf = fopen(tmp_ptx, "wb");
   if (!pf)
      return false;
   bool wrote = (fwrite(ptx_data, 1, ptx_size, pf) == ptx_size);
   if (fclose(pf) != 0)
      wrote = false;
   if (!wrote) {
      unlink(tmp_ptx);
      return false;
   }

   char *argv[5] = {
      (char *)jit_cmd,
      sm_arg,
      tmp_ptx,
      tmp_cubin,
      NULL,
   };
   pid_t child = -1;
   int src = posix_spawn(&child, jit_cmd, NULL, NULL, argv, environ);
   int status = -1;
   if (src == 0) {
      while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
   }
   unlink(tmp_ptx);

   if (src != 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "[nvk-cubin] PTX JIT failed (cmd=%s sm=%s spawn=%d status=0x%x)\n",
              jit_cmd, sm_arg, src, status);
      unlink(tmp_cubin);
      return false;
   }

   if (!nvk_read_file_alloc(tmp_cubin, max_cubin, out_buf, out_size)) {
      unlink(tmp_cubin);
      return false;
   }

   if (rename(tmp_cubin, final_path) != 0)
      unlink(tmp_cubin);

   fprintf(stderr, "[nvk-cubin] JIT compiled sm_%u cubin (%zu B) -> %s\n",
           target_sm, *out_size, final_path);
   return true;
}
#endif

static void
nvk_cubin_dump(const char *extension, const void *data, size_t size)
{
   static int dump_idx = 0;

   char path[2048];
   snprintf(path, sizeof(path), "/tmp/%s.%d.%s", util_get_process_name(),
            dump_idx++, extension);
   FILE *dump_file = fopen(path, "wb");
   if (!dump_file) {
      mesa_loge("nvk_cubin_dump: Failed to dump to: %s\n", path);
      return;
   }

   fwrite(data, 1, size, dump_file);
   fclose(dump_file);
}

/* nvk_cubin_module */

static VkResult
nvk_cubin_module_init(struct nvk_device *dev, struct nvk_cubin_module *module,
                      const VkCuModuleCreateInfoNVX *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator)
{
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);
   const void *data;
   size_t size;
   bool backwards_compat =
      instance->experimental_flags & NVK_EXPERIMENTAL_DLSS_BACK_COMPAT;

   module->has_fatbin = nv_fatbin_init(&module->fatbin, pCreateInfo->pData, pCreateInfo->dataSize);
   if (module->has_fatbin) {
      /* Must be a fatbin. */
#ifndef NDEBUG
      if (debug_get_bool_option("NVK_CUBIN_DUMP", false))
         nvk_cubin_dump("fatbin", pCreateInfo->pData, pCreateInfo->dataSize);
#endif

      if (!nv_fatbin_get_bytecode(&module->fatbin, pdev->info.sm,
                                  backwards_compat, &data, &size)) {
#ifdef __APPLE__
         const void *ptx_data = NULL;
         size_t ptx_size = 0;
         uint32_t ptx_sm = 0;
         if (nv_fatbin_get_ptx(&module->fatbin, pdev->info.sm,
                               &ptx_data, &ptx_size, &ptx_sm) &&
             nvk_cubin_jit_ptx(pdev->info.sm, ptx_data, ptx_size,
                               &module->jit_cubin_buf, &size)) {
            data = module->jit_cubin_buf;
         } else
#endif
         {
            return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                             "Fatbin does not have compatible bytecode");
         }
      }
   } else {
      /* Must be a cubin. */
      data = pCreateInfo->pData;
      size = pCreateInfo->dataSize;
   }

#ifndef NDEBUG
   if (debug_get_bool_option("NVK_CUBIN_DUMP", false))
      nvk_cubin_dump("cubin", data, size);
#endif

   module->info =
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(struct nv_cubin_module), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   /* Keep module->fatbin alive until nvk_cubin_module_destroy() so any
    * LZ4-decompressed buffer backing module->info stays valid. */
   if (!nv_cubin_module_init(module->info, data, size))
      return VK_ERROR_INITIALIZATION_FAILED;

   if (!nv_is_sm_compatible(pdev->info.sm, module->info->sm, backwards_compat))
         return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "Incompatible cubin module: pdev sm_%u vs cubin sm_%u",
                          pdev->info.sm, module->info->sm);

   return VK_SUCCESS;
}

static void
nvk_cubin_module_destroy(struct nvk_device *dev,
                         struct nvk_cubin_module *module,
                         const VkAllocationCallbacks *pAllocator)
{
   if (module->info) {
      nv_cubin_module_fini(module->info);
      vk_free2(&dev->vk.alloc, pAllocator, module->info);
   }
   if (module->jit_cubin_buf) {
      free(module->jit_cubin_buf);
      module->jit_cubin_buf = NULL;
   }
   if (module->has_fatbin) {
      nv_fatbin_finish(&module->fatbin);
      module->has_fatbin = false;
   }
   vk_object_free(&dev->vk, pAllocator, module);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateCuModuleNVX(VkDevice _device,
                      const VkCuModuleCreateInfoNVX *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkCuModuleNVX *pModule)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   struct nvk_cubin_module *module;
   VkResult result;

   if (!pCreateInfo || !pCreateInfo->pData || pCreateInfo->dataSize == 0)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   module = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*module),
                             VK_OBJECT_TYPE_CU_MODULE_NVX);
   if (!module)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = nvk_cubin_module_init(dev, module, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      nvk_cubin_module_destroy(dev, module, pAllocator);
      return result;
   }

   *pModule = nvk_cubin_module_to_handle(module);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyCuModuleNVX(VkDevice _device, VkCuModuleNVX _module,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_cubin_module, module, _module);

   if (!module)
      return;

   nvk_cubin_module_destroy(dev, module, pAllocator);
}

/* nvk_cubin_function */

static VkResult
nvk_cubin_function_init(struct nvk_device *dev,
                        struct nvk_cubin_function *function,
                        const VkCuFunctionCreateInfoNVX *pCreateInfo)
{
   VK_FROM_HANDLE(nvk_cubin_module, module, pCreateInfo->module);

   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const struct nak_compiler *nak = pdev->nak;

   function->module = module;
   function->info =
      nv_cubin_module_find_function(module->info, pCreateInfo->pName);
   if (!function->info)
      return VK_ERROR_INITIALIZATION_FAILED;

   const int alignment = 0x80; /* maxwell+ */

   VkResult result = nvk_heap_upload(
      dev, &dev->shader_heap, function->info->code_ptr,
      function->info->code_size, alignment, &function->upload_addr);
   if (result != VK_SUCCESS)
      return result;

   function->upload_size = function->info->code_size;
   function->max_warps_per_sm = nak_max_warps_per_sm(
      function->info->gpr_count, function->info->static_smem_size, 0, nak);

   if (function->info->const2_ptr && function->info->const2_size > 0) {
      size_t c2_aligned = align(function->info->const2_size, 0x100);
      uint8_t *tmp = calloc(1, c2_aligned);
      if (!tmp)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      memcpy(tmp, function->info->const2_ptr, function->info->const2_size);
      result = nvk_heap_upload(dev, &dev->shader_heap, tmp, c2_aligned,
                               0x100, &function->const2_addr);
      free(tmp);
      if (result != VK_SUCCESS)
         return result;
      function->const2_size = c2_aligned;
   }

   return VK_SUCCESS;
}

static void
nvk_cubin_function_destroy(struct nvk_device *dev,
                           struct nvk_cubin_function *function,
                           const VkAllocationCallbacks *pAllocator)
{
   if (function->const2_size) {
      nvk_heap_free(dev, &dev->shader_heap, function->const2_addr,
                    function->const2_size);
   }
   if (function->upload_size) {
      nvk_heap_free(dev, &dev->shader_heap, function->upload_addr,
                    function->upload_size);
   }

   vk_object_free(&dev->vk, pAllocator, function);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateCuFunctionNVX(VkDevice _device,
                        const VkCuFunctionCreateInfoNVX *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkCuFunctionNVX *pFunction)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   struct nvk_cubin_function *function;
   VkResult result;

   function = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*function),
                               VK_OBJECT_TYPE_CU_FUNCTION_NVX);
   if (!function)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = nvk_cubin_function_init(dev, function, pCreateInfo);
   if (result != VK_SUCCESS) {
      nvk_cubin_function_destroy(dev, function, pAllocator);
      return result;
   }

   *pFunction = nvk_cubin_function_to_handle(function);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyCuFunctionNVX(VkDevice _device, VkCuFunctionNVX _function,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VK_FROM_HANDLE(nvk_cubin_function, function, _function);

   if (!function)
      return;

   nvk_cubin_function_destroy(dev, function, pAllocator);
}

/* kernel launch */

struct nvk_cubin_root_descriptor {
   uint32_t block_dim[3];
   uint32_t grid_dim[3];
   uint8_t data[4096 - (6 * sizeof(uint32_t))];
};

/* extra launch parameters taken from vkd3d-proton */
#define CU_LAUNCH_PARAM_BUFFER_POINTER ((const void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE    ((const void *)0x02)
#define CU_LAUNCH_PARAM_END            ((const void *)0x00)

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCuLaunchKernelNVX(VkCommandBuffer commandBuffer,
                         const VkCuLaunchInfoNVX *pLaunchInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_cubin_function, function, pLaunchInfo->function);
   const struct nv_cubin_function *function_info = function->info;

   /*
    * Use a root descriptor on the stack if its < 4kb,
    * otherwise, allocate one big enough for us to hold
    * the kernel parameters.
    */
   struct nvk_cubin_root_descriptor stack_root;
   struct nvk_cubin_root_descriptor *root = NULL;
   const void *param_buffer = NULL;
   const uint32_t *param_buffer_size = NULL;
   if (pLaunchInfo->extraCount && pLaunchInfo->pExtras) {
      /* pLaunchInfo->extraCount is erroneous, pExtras is not extraCount sized.
       * It's a stream of options. Just use extraCount to key off presence. */
      const void *const *extra = pLaunchInfo->pExtras;

      while (*extra != CU_LAUNCH_PARAM_END) {
         if (*extra == CU_LAUNCH_PARAM_BUFFER_POINTER) {
            extra++;
            param_buffer = *extra;
         } else if (*extra == CU_LAUNCH_PARAM_BUFFER_SIZE) {
            extra++;
            param_buffer_size = *extra;
         }
         extra++;
      }
   }

   size_t needed_root = MAX2(sizeof(struct nvk_cubin_root_descriptor),
                             function_info->params_offset + function_info->params_size);
   size_t param_buf_off0 = function_info->params_offset;
   if (param_buffer && param_buffer_size) {
      const struct nv_cubin_function_param_info *p0 =
         nv_cubin_function_get_param_info(function_info, 0);
      param_buf_off0 = function_info->params_offset + (p0 ? p0->offset : 0);
      needed_root = MAX2(needed_root, param_buf_off0 + (size_t)(*param_buffer_size));
   }
   const size_t root_size = align(needed_root, 0x100);
   if (root_size <= 4096) {
      root = &stack_root;
   } else {
      root = malloc(root_size);
      if (!root) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }
   memset(root, 0, root_size);
   root->block_dim[0] = pLaunchInfo->blockDimX;
   root->block_dim[1] = pLaunchInfo->blockDimY;
   root->block_dim[2] = pLaunchInfo->blockDimZ;
   root->grid_dim[0] = pLaunchInfo->gridDimX;
   root->grid_dim[1] = pLaunchInfo->gridDimY;
   root->grid_dim[2] = pLaunchInfo->gridDimZ;

   if (param_buffer && param_buffer_size) {
      /* CU_LAUNCH_PARAM_BUFFER_POINTER contains ALL parameters. */
      assert(pLaunchInfo->paramCount == 0);
      if (*param_buffer_size > 0 &&
          param_buf_off0 + (size_t)(*param_buffer_size) <= root_size) {
         void *param_root_dst = ((uint8_t *)root) + param_buf_off0;
         memcpy(param_root_dst, param_buffer, *param_buffer_size);
      }
   } else {
      for (uint32_t i = 0; i < pLaunchInfo->paramCount; i++) {
         const void *param_data = pLaunchInfo->pParams[i];

         const struct nv_cubin_function_param_info *param_info =
            nv_cubin_function_get_param_info(function_info, i);
         assert(param_info != NULL);
         if (!param_info || !param_data)
            continue;

         const size_t param_offset =
            function_info->params_offset + param_info->offset;
         if (param_offset + param_info->size > root_size)
            continue;

         void *param_root_dst = ((uint8_t *)root) + param_offset;
         memcpy(param_root_dst, param_data, param_info->size);
      }
   }

   struct nvk_shader shader;
   memset(&shader, 0, sizeof(shader));
   shader.upload_size = function->upload_size;
   shader.upload_addr = function->upload_addr;
   shader.hdr_addr = function->upload_addr + function_info->func_offset;
   shader.data_addr = function->upload_addr + function_info->func_offset;
   shader.info.stage = MESA_SHADER_COMPUTE;
   shader.info.sm = function->module->info->sm;
   shader.info.num_gprs = function_info->gpr_count;
   shader.info.num_control_barriers = function_info->num_control_barriers;
   shader.info.slm_size = function_info->slm_size;
   shader.info.crs_size = function_info->crs_size;
   shader.info.cs.local_size[0] = pLaunchInfo->blockDimX;
   shader.info.cs.local_size[1] = pLaunchInfo->blockDimY;
   shader.info.cs.local_size[2] = pLaunchInfo->blockDimZ;
   shader.info.cs.smem_size =
      function_info->static_smem_size + pLaunchInfo->sharedMemBytes;
   const struct nvk_physical_device *pdev =
      nvk_device_physical(nvk_cmd_buffer_device(cmd));
   const uint32_t workgroup_size =
      pLaunchInfo->blockDimX * pLaunchInfo->blockDimY * pLaunchInfo->blockDimZ;
   shader.info.max_warps_per_sm = nak_max_warps_per_sm(
      function_info->gpr_count, shader.info.cs.smem_size,
      workgroup_size, pdev->nak);
   if (function->const2_size > 0) {
      shader.data_addr = function->const2_addr;
      shader.data_size = (uint32_t)function->const2_size;
      shader.cbuf_map.cbuf_count = 3;
      shader.cbuf_map.cbufs[0].type = NVK_CBUF_TYPE_ROOT_DESC;
      shader.cbuf_map.cbufs[1].type = NVK_CBUF_TYPE_INVALID;
      shader.cbuf_map.cbufs[2].type = NVK_CBUF_TYPE_SHADER_DATA;
   } else {
      shader.cbuf_map.cbuf_count = 1;
      shader.cbuf_map.cbufs[0].type = NVK_CBUF_TYPE_ROOT_DESC;
   }

   /* Ensure VK_NVX_image_view_handle descriptor heaps are bound before launch */
   nvk_cmd_flush_image_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_flush_sampler_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

   nvk_cmd_dispatch_with_root(cmd, &shader, root, root_size, pLaunchInfo->gridDimX,
                              pLaunchInfo->gridDimY, pLaunchInfo->gridDimZ);

   if (root != &stack_root)
      free(root);
}
