/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_physical_device.h"

#include "nak.h"
#include "nvk_buffer.h"
#include "nvk_descriptor_types.h"
#include "nvk_entrypoints.h"
#include "nvk_format.h"
#include "nvk_image.h"
#include "nvk_image_view.h"
#include "nvk_instance.h"
#include "nvk_sampler.h"
#include "nvk_rt_pipeline.h"
#include "nvk_shader.h"
#include "nvk_wsi.h"
#include "nvkmd/nvkmd.h"
#ifdef HAVE_LIBDRM
#include "nvkmd/nouveau/nvkmd_nouveau.h"
#endif
#include "git_sha1.h"
#include "nvk_compiler_sha.h"
#include "util/disk_cache.h"
#include "util/hex.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"

#include "vk_android.h"
#include "vk_device.h"
#ifdef HAVE_LIBDRM
#include "vk_drm_syncobj.h"
#endif
#include "vk_physical_device.h"
#include "vk_shader_module.h"
#include "vulkan/wsi/wsi_common.h"

#ifdef HAVE_LIBDRM
#include <sys/sysmacros.h>
#endif

#include "nv_push.h"
#include "cl90c0.h"
#include "cl91c0.h"
#include "cla097.h"
#include "cla0c0.h"
#include "cla197.h"
#include "cla1c0.h"
#include "cla297.h"
#include "clb097.h"
#include "clb0c0.h"
#include "clb197.h"
#include "clb1c0.h"
#include "clc097.h"
#include "clc0c0.h"
#include "clc1c0.h"
#include "clc397.h"
#include "clc3c0.h"
#include "clc597.h"
#include "clc5c0.h"
#include "clc797.h"
#include "clc6c0.h"
#include "clc997.h"
#include "clcdc0.h"
#include "clce97.h"

static uint32_t
nvk_get_vk_version(const struct nv_device_info *info)
{
   /* Version override takes priority */
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

#if defined(MESA_ANDROID_STRICT) && ANDROID_API_LEVEL <= 32
   return VK_MAKE_VERSION(1, 1, VK_HEADER_VERSION);
#endif

   /* Vulkan 1.3 requires vulkanMemoryModel which isn't supported by Kepler */
   if (info->cls_eng3d < MAXWELL_A)
      return VK_MAKE_VERSION(1, 2, VK_HEADER_VERSION);

   /* Vulkan 1.4 requires hostImageCopy which is currently only supported on
    * Turing+.
    */
   if (info->cls_eng3d < TURING_A)
      return VK_MAKE_VERSION(1, 3, VK_HEADER_VERSION);

   return VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);
}

static bool
nvk_class_supported(const struct nv_device_info *info)
{
   /* Tegra is not currently supported */
   if (info->type != NV_DEVICE_TYPE_DIS)
      return false;

   /* Supported class ranges do not establish platform conformance. */
   if (info->cls_eng3d >= KEPLER_A && info->cls_eng3d <= ADA_A)
      return true;

   return info->cls_eng3d == BLACKWELL_B;
}

static bool
nvk_is_conformant(const struct nv_device_info *info)
{
#ifdef __APPLE__
   /* The NVGPU memory manager and Metal WSI have no macOS CTS result. */
   return false;
#else
   return nvk_class_supported(info);
#endif
}

static bool
nvk_has_astc(const struct nv_device_info *info)
{
   /* ASTC only exists on Tegra TK1 and later */
   return info->type == NV_DEVICE_TYPE_SOC && info->cls_eng3d >= KEPLER_C;
}

static void
nvk_get_device_extensions(const struct nvk_instance *instance,
                          const struct nv_device_info *info,
                          const struct nvkmd_info *kmd_info,
                          struct vk_device_extension_table *ext)
{
   const bool h264dec = nvk_video_enabled(instance, info);
   /* The separate Rust H.264 decoder is available by default on macOS.
    * The new C paths require an explicit opt-in until DPB and feedback
    * handling are validated with real multi-frame streams. */
   const bool extra_video = info->has_video &&
      (instance->experimental_flags & NVK_EXPERIMENTAL_VIDEO);
   const bool h265dec = extra_video && VIDEO_CODEC_H265DEC;
#ifdef __APPLE__
   /* Do not enable the unvalidated AV1 and encode paths via the general
    * video switch. Native media probes still report firmware failures. */
   const bool av1dec = false;
   const bool h264enc = false, h265enc = false, av1enc = false;
#else
   const bool av1dec  = extra_video && VIDEO_CODEC_AV1DEC;
   const bool h264enc = extra_video && VIDEO_CODEC_H264ENC;
   const bool h265enc = extra_video && VIDEO_CODEC_H265ENC;
   const bool av1enc  = extra_video && VIDEO_CODEC_AV1ENC;
#endif
   const bool video_dec = h264dec || h265dec || av1dec;
   const bool video_enc = h264enc || h265enc || av1enc;
   const bool video = video_dec || video_enc;
   const bool has_cmat = info->cls_eng3d >= TURING_A && info->chipset != 0x167 && info->chipset != 0x168;
   const bool has_dma_buf = kmd_info->has_dma_buf;
   const bool has_tiled_bos = kmd_info->has_alloc_tiled;

   *ext = (struct vk_device_extension_table) {
      .KHR_8bit_storage = true,
      .KHR_16bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = true,
      .KHR_calibrated_timestamps = true,
      .KHR_compute_shader_derivatives = info->cls_eng3d >= TURING_A,
      .KHR_cooperative_matrix = info->cls_eng3d >= TURING_A,
      .KHR_copy_commands2 = true,
      .KHR_copy_memory_indirect = true,
      .KHR_acceleration_structure = info->cls_eng3d >= TURING_A,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_deferred_host_operations = info->cls_eng3d >= TURING_A,
      .KHR_depth_clamp_zero_one = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_address_commands = true,
      .KHR_device_group = true,
      .KHR_draw_indirect_count = info->cls_eng3d >= TURING_A,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_dynamic_rendering_local_read = true,
      .KHR_external_fence =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .KHR_external_fence_fd =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .KHR_external_memory = has_dma_buf,
      .KHR_external_memory_fd = has_dma_buf,
      .KHR_external_semaphore =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .KHR_external_semaphore_fd =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .KHR_format_feature_flags2 = true,
      .KHR_fragment_shader_barycentric = info->cls_eng3d >= TURING_A,
      .KHR_fragment_shading_rate = info->cls_eng3d >= TURING_A,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
#ifdef NVK_USE_WSI_PLATFORM
      .KHR_incremental_present = true,
#endif
      .KHR_index_type_uint8 = true,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_maintenance9 = true,
      .KHR_maintenance10 = true,
      .KHR_maintenance11 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_performance_query = true,
      .KHR_pipeline_binary = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_pipeline_library = true,
#ifdef NVK_USE_WSI_PLATFORM
      .KHR_present_id = true,
      .KHR_present_id2 = true,
      .KHR_present_wait = true,
      .KHR_present_wait2 = true,
#endif
      .KHR_push_descriptor = true,
      .KHR_ray_query = info->cls_eng3d >= TURING_A,
      .KHR_ray_tracing_maintenance1 = info->cls_eng3d >= TURING_A,
      .KHR_ray_tracing_pipeline = info->cls_eng3d >= TURING_A,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_atomic_int64 = info->cls_eng3d >= KEPLER_B,
      .KHR_shader_clock = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_maximal_reconvergence = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_quad_control = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_shader_untyped_pointers = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
#ifdef NVK_USE_WSI_PLATFORM
      .KHR_swapchain = true,
      .KHR_swapchain_maintenance1 = true,
      .KHR_swapchain_mutable_format = true,
#endif
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_unified_image_layouts = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_variable_pointers = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_video_queue = video,
      .KHR_video_decode_queue = video_dec,
      .KHR_video_decode_h264 = h264dec,
      .KHR_video_decode_h265 = h265dec,
      .KHR_video_decode_av1 = av1dec,
      .KHR_video_encode_queue = video_enc,
      .KHR_video_encode_h264 = h264enc,
      .KHR_video_encode_h265 = h265enc,
      .KHR_video_encode_av1 = av1enc,
      .KHR_video_maintenance1 = false,
      .KHR_video_maintenance2 = false,
      .KHR_vulkan_memory_model = info->cls_eng3d >= MAXWELL_A,
      .KHR_workgroup_memory_explicit_layout = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_4444_formats = true,
      .EXT_attachment_feedback_loop_dynamic_state = true,
      .EXT_attachment_feedback_loop_layout = true,
      .EXT_border_color_swizzle = true,
      .EXT_buffer_device_address = true,
      .EXT_calibrated_timestamps = true,
      .EXT_conditional_rendering = true,
      .EXT_conservative_rasterization = info->cls_eng3d >= MAXWELL_B,
      .EXT_color_write_enable = true,
      .EXT_custom_border_color = true,
      .EXT_debug_marker = true,
      .EXT_depth_bias_control = true,
      .EXT_depth_clamp_control = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_depth_range_unrestricted = info->cls_eng3d >= VOLTA_A,
      .EXT_descriptor_buffer = info->cls_eng3d >= MAXWELL_A,
      .EXT_descriptor_indexing = true,
      .EXT_device_generated_commands = info->cls_eng3d >= MAXWELL_B,
      .EXT_discard_rectangles = true,
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
      .EXT_display_control = true,
#endif
      .EXT_image_drm_format_modifier =
#ifdef HAVE_LIBDRM
         has_dma_buf && has_tiled_bos,
#else
         false,
#endif
      .EXT_dynamic_rendering_unused_attachments = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_dma_buf =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .EXT_external_semaphore_drm_syncobj =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_graphics_pipeline_library = true,
      .EXT_hdr_metadata = true,
      .EXT_host_query_reset = true,
      .EXT_host_image_copy = info->cls_eng3d >= TURING_A,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_robustness = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_image_view_min_lod = true,
      .EXT_index_type_uint8 = true,
      .EXT_inline_uniform_block = true,
      .EXT_legacy_vertex_attributes = true,
      .EXT_line_rasterization = true,
      .EXT_load_store_op_none = true,
      .EXT_mesh_shader = info->cls_eng3d >= TURING_A,
      .EXT_map_memory_placed = kmd_info->has_map_fixed,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_mutable_descriptor_type = true,
      .EXT_nested_command_buffer = true,
      .EXT_cooperative_matrix_maintenance1 = has_cmat,
      .EXT_shader_float8 = has_cmat,
      .EXT_opacity_micromap = false,
      .EXT_non_seamless_cube_map = true,
      .EXT_pci_bus_info = info->type == NV_DEVICE_TYPE_DIS,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_pipeline_robustness = true,
      .EXT_physical_device_drm =
#ifdef HAVE_LIBDRM
         has_dma_buf,
#else
         false,
#endif
      .EXT_post_depth_coverage = info->cls_eng3d >= MAXWELL_B,
#ifdef NVK_USE_WSI_PLATFORM
      .EXT_present_timing = true,
#endif
      .EXT_primitive_restart_index = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_private_data = true,
      .EXT_primitives_generated_query = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_robustness2 = true,
      .EXT_sample_locations = info->cls_eng3d >= MAXWELL_B,
      .EXT_sampler_filter_minmax = info->cls_eng3d >= MAXWELL_B,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_atomic_float = true,
      .EXT_shader_image_atomic_int64 = info->cls_eng3d >= KEPLER_B,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_module_identifier = true,
      .EXT_shader_object = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_shader_viewport_index_layer = info->cls_eng3d >= MAXWELL_B,
      .EXT_shader_uniform_buffer_unsized_array = true,
      .EXT_subgroup_size_control = true,
#ifdef NVK_USE_WSI_PLATFORM
      .EXT_swapchain_maintenance1 = true,
#endif
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_vertex_input_dynamic_state = true,
      .EXT_ycbcr_2plane_444_formats = true,
      .EXT_ycbcr_image_arrays = true,
      .EXT_zero_initialize_device_memory = true,
      .AMD_buffer_marker = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
      .ANDROID_native_buffer = vk_android_get_ugralloc() != NULL,
#endif
      .GOOGLE_decorate_string = true,
#ifdef NVK_USE_WSI_PLATFORM
      .GOOGLE_display_timing = wsi_instance_supports_google_display_timing(&instance->vk, &instance->drirc.options),
#endif
      .GOOGLE_hlsl_functionality1 = true,
      .GOOGLE_user_type = true,
      .MESA_image_alignment_control = true,
      .NV_compute_shader_derivatives = info->cls_eng3d >= TURING_A,
      .NV_cooperative_matrix2 = has_cmat,
      .NV_low_latency2 = (instance->experimental_flags & NVK_EXPERIMENTAL_LOW_LATENCY) != 0,
      .NV_optical_flow = info->sm >= 120,
      .NV_ray_tracing_invocation_reorder = false,
      .NV_shader_atomic_float16_vector = info->cls_eng3d >= TURING_A,
      .NV_shader_sm_builtins = true,
      .NVX_image_view_handle = info->cls_eng3d >= MAXWELL_A, /* needs true bindless descriptors */
      .NVX_binary_import = info->cls_eng3d >= MAXWELL_A &&
         ((instance->experimental_flags & NVK_EXPERIMENTAL_DLSS)
#ifdef __APPLE__
          || info->sm >= 120
#endif
         ),
      .VALVE_buffer_device_address_allocation_alignment = true,
      .VALVE_mutable_descriptor_type = true,
   };
}

static void
nvk_get_device_features(const struct nv_device_info *info,
                        const struct vk_device_extension_table *supported_extensions,
                        struct vk_features *features)
{
   /* TU11x uses the same shader model as other Turing but don't support the same features. */
   bool is_tu11x = info->chipset == 0x167 || info->chipset == 0x168;

   *features = (struct vk_features) {
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = true,
      .tessellationShader = true,
      .sampleRateShading = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .depthBiasClamp = true,
      .fillModeNonSolid = true,
      .depthBounds = true,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .multiViewport = true,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = false,
      .textureCompressionBC = true,
      .textureCompressionASTC_LDR = nvk_has_astc(info),
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = true,
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = true,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = true,
      .shaderStorageImageReadWithoutFormat = info->cls_eng3d >= MAXWELL_A,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderFloat64 = true,
      .shaderInt64 = true,
      .shaderInt16 = true,
      .shaderResourceResidency = info->cls_eng3d >= VOLTA_A,
      .shaderResourceMinLod = info->cls_eng3d >= VOLTA_A,
      .sparseBinding = info->cls_eng3d >= MAXWELL_B,
      .sparseResidency2Samples = info->cls_eng3d >= MAXWELL_B,
      .sparseResidency4Samples = info->cls_eng3d >= MAXWELL_B,
      .sparseResidency8Samples = info->cls_eng3d >= MAXWELL_B,
      .sparseResidencyAliased = info->cls_eng3d >= MAXWELL_B,
      .sparseResidencyBuffer = info->cls_eng3d >= MAXWELL_B,
      .sparseResidencyImage2D = info->cls_eng3d >= MAXWELL_B,
      .sparseResidencyImage3D = info->cls_eng3d >= MAXWELL_B,
      .variableMultisampleRate = true,
      .inheritedQueries = true,

      /* Vulkan 1.1 */
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .storagePushConstant16 = true,
      .multiview = true,
      .multiviewGeometryShader = true,
      .multiviewTessellationShader = true,
      .variablePointersStorageBuffer = true,
      .variablePointers = true,
      .shaderDrawParameters = true,
      .samplerYcbcrConversion = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = info->cls_eng3d >= TURING_A,
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .shaderBufferInt64Atomics = info->cls_eng3d >= KEPLER_B,
      .shaderSharedInt64Atomics = info->cls_eng3d >= KEPLER_B,
      .shaderFloat16 = info->sm >= 70,
      .shaderInt8 = true,
      .descriptorIndexing = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = true,
      .runtimeDescriptorArray = true,
      .samplerFilterMinmax = info->cls_eng3d >= MAXWELL_B,
      .scalarBlockLayout = true,
      .imagelessFramebuffer = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .separateDepthStencilLayouts = true,
      .hostQueryReset = true,
      .timelineSemaphore = true,
      .bufferDeviceAddress = true,
      .bufferDeviceAddressCaptureReplay = true,
      .bufferDeviceAddressMultiDevice = false,
      .vulkanMemoryModel = info->cls_eng3d >= MAXWELL_A,
      .vulkanMemoryModelDeviceScope = info->cls_eng3d >= MAXWELL_A,
      .vulkanMemoryModelAvailabilityVisibilityChains = info->cls_eng3d >= MAXWELL_A,
      .shaderOutputViewportIndex = info->cls_eng3d >= MAXWELL_B,
      .shaderOutputLayer = info->cls_eng3d >= MAXWELL_B,
      .subgroupBroadcastDynamicId = true,

      /* Vulkan 1.3 */
      .robustImageAccess = true,
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .pipelineCreationCacheControl = true,
      .privateData = true,
      .shaderDemoteToHelperInvocation = true,
      .shaderTerminateInvocation = true,
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,
      .synchronization2 = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .dynamicRendering = true,
      .shaderIntegerDotProduct = true,
      .maintenance4 = true,

      /* Vulkan 1.4 */
      .globalPriorityQuery = true,
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,
      .shaderFloatControls2 = true,
      .shaderExpectAssume = true,
      .rectangularLines = true,
      .bresenhamLines = true,
      .smoothLines = true,
      .stippledRectangularLines = true,
      .stippledBresenhamLines = true,
      .stippledSmoothLines = true,
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,
      .indexTypeUint8 = true,
      .dynamicRenderingLocalRead = true,
      .maintenance5 = true,
      .maintenance6 = true,
      .pipelineRobustness = true,
      .hostImageCopy = info->cls_eng3d >= TURING_A,
      .pushDescriptor = true,

      /* VK_KHR_copy_memory_indirect */
      .indirectMemoryCopy = true,

      /* VK_KHR_cooperative_matrix */
      /* TU11X can run coop matrix but the performances are abysal */
      .cooperativeMatrix = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixRobustBufferAccess = false,

      /* VK_EXT_cooperative_matrix_maintenance1 */
      .cooperativeMatrixProperties2 = info->cls_eng3d >= TURING_A && !is_tu11x,

      /* VK_EXT_shader_float8 */
      .shaderFloat8 = info->cls_eng3d >= TURING_A && !is_tu11x,
      .shaderFloat8CooperativeMatrix = false,

      /* VK_NV_cooperative_matrix2 */
      .cooperativeMatrixWorkgroupScope = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixFlexibleDimensions = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixReductionsNV = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixConversionsNV = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixPerElementOperationsNV = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixTensorAddressing = info->cls_eng3d >= TURING_A && !is_tu11x,
      .cooperativeMatrixBlockLoads = info->cls_eng3d >= TURING_A && !is_tu11x,

      /* VK_EXT_opacity_micromap */
      .micromapEXT = supported_extensions->EXT_opacity_micromap,
      .micromapCaptureReplay = false,
      .micromapHostCommands = false,

      /* VK_NV_ray_tracing_invocation_reorder */
      .rayTracingInvocationReorderNV = supported_extensions->NV_ray_tracing_invocation_reorder,

      /* VK_NV_optical_flow */
      .opticalFlow = supported_extensions->NV_optical_flow,

      /* VK_KHR_video_encode_av1 */
      .videoEncodeAV1 = supported_extensions->KHR_video_encode_av1,

      /* VK_KHR_compute_shader_derivatives */
      .computeDerivativeGroupQuads = info->cls_eng3d >= TURING_A,
      .computeDerivativeGroupLinear = info->cls_eng3d >= TURING_A,

      /* VK_KHR_device_address_commands */
      .deviceAddressCommands = true,

      /* VK_KHR_fragment_shader_barycentric */
      .fragmentShaderBarycentric = info->cls_eng3d >= TURING_A,

      /* VK_KHR_fragment_shading_rate */
      .pipelineFragmentShadingRate = info->cls_eng3d >= TURING_A,
      .primitiveFragmentShadingRate = info->cls_eng3d >= TURING_A,
      .attachmentFragmentShadingRate = info->cls_eng3d >= TURING_A,

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_KHR_maintenance9 */
      .maintenance9 = true,

      /* VK_KHR_maintenance10 */
      .maintenance10 = true,

      /* VK_KHR_maintenance11 */
      .maintenance11 = true,

      /* VK_KHR_pipeline_binary */
      .pipelineBinaries = true,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

#ifdef NVK_USE_WSI_PLATFORM
      /* VK_KHR_present_id */
      .presentId = true,

      /* VK_KHR_present_wait */
      .presentWait = true,
#endif

      /* VK_KHR_shader_quad_control */
      .shaderQuadControl = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* VK_KHR_shader_clock */
      .shaderSubgroupClock = true,
      .shaderDeviceClock = true,

      /* VK_KHR_shader_maximal_reconvergence */
      .shaderMaximalReconvergence = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* VK_KHR_unified_image_layouts */
      .unifiedImageLayouts = true,
      .unifiedImageLayoutsVideo = false,

      /* VK_KHR_video_maintenance1 */
      .videoMaintenance1 = false,

      /* VK_KHR_video_maintenance2 */
      .videoMaintenance2 = false,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,

      /* VK_EXT_4444_formats */
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,

      /* VK_EXT_attachment_feedback_loop_dynamic_state */
      .attachmentFeedbackLoopDynamicState = true,

      /* VK_EXT_attachment_feedback_loop_layout */
      .attachmentFeedbackLoopLayout = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = false,

      /* VK_EXT_buffer_device_address */
      .bufferDeviceAddressCaptureReplayEXT = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = true,

      /* VK_EXT_conditional_rendering */
      .conditionalRendering = true,
      .inheritedConditionalRendering = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,
      .customBorderColorWithoutFormat = true,

      /* VK_EXT_depth_bias_control */
      .depthBiasControl = true,
      .leastRepresentableValueForceUnormRepresentation = true,
      .floatRepresentation = false,
      .depthBiasExact = true,

      /* VK_EXT_depth_clamp_control */
      .depthClampControl = true,

      /* VK_KHR_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_descriptor_buffer */
      .descriptorBuffer = info->cls_eng3d >= MAXWELL_A,
      /*
       * CaptureReplay is disabled until we fix
       * https://gitlab.freedesktop.org/mesa/mesa/-/issues/14518
       */
      .descriptorBufferCaptureReplay = false, /* info->cls_eng3d >= MAXWELL_A, */
      .descriptorBufferImageLayoutIgnored = info->cls_eng3d >= MAXWELL_A,
      .descriptorBufferPushDescriptors = info->cls_eng3d >= MAXWELL_A,

      /* VK_EXT_device_generated_commands
       *
       * We don't enable VK_EXT_device_generated_commands or the corresponding
       * features on Maxwell A and newer because we need to allocate QMDs from
       * the QMD heap and not from arbitrary client memory.
       *
       * See also nvk_cmd_buffer_alloc_qmd().
       */
      .deviceGeneratedCommands = info->cls_eng3d >= MAXWELL_B,
      .dynamicGeneratedPipelineLayout = info->cls_eng3d >= MAXWELL_B,

      /* VK_EXT_dynamic_rendering_unused_attachments */
      .dynamicRenderingUnusedAttachments = true,

      /* VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = true,
      .extendedDynamicState2PatchControlPoints = true,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = true,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = true,
      .extendedDynamicState3AlphaToOneEnable = true,
      .extendedDynamicState3LogicOpEnable = true,
      .extendedDynamicState3ColorBlendEnable = true,
      .extendedDynamicState3ColorBlendEquation = true,
      .extendedDynamicState3ColorWriteMask = true,
      .extendedDynamicState3RasterizationStream = true,
      .extendedDynamicState3ConservativeRasterizationMode = false,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3SampleLocationsEnable = info->cls_eng3d >= MAXWELL_B,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3LineStippleEnable = true,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibrary = true,

      /* VK_EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = true,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

#ifdef NVK_USE_WSI_PLATFORM
      /* VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = true,
#endif

      /* VK_EXT_image_view_min_lod */
      .minLod = true,

      /* VK_EXT_legacy_vertex_attributes */
      .legacyVertexAttributes = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_KHR_acceleration_structure / VK_KHR_ray_query / VK_KHR_ray_tracing_pipeline */
      .accelerationStructure = info->cls_eng3d >= TURING_A,
      .descriptorBindingAccelerationStructureUpdateAfterBind = info->cls_eng3d >= TURING_A,
      .rayQuery = info->cls_eng3d >= TURING_A,
      .rayTracingPipeline = info->cls_eng3d >= TURING_A,
      .rayTracingPipelineTraceRaysIndirect = info->cls_eng3d >= TURING_A,
      .rayTraversalPrimitiveCulling = info->cls_eng3d >= TURING_A,

      /* VK_KHR_ray_tracing_maintenance1 */
      .rayTracingMaintenance1 = info->cls_eng3d >= TURING_A,
      .rayTracingPipelineTraceRaysIndirect2 = info->cls_eng3d >= TURING_A,

      /* VK_EXT_mesh_shader */
      .taskShader = info->cls_eng3d >= TURING_A,
      .meshShader = info->cls_eng3d >= TURING_A,
      .multiviewMeshShader = info->cls_eng3d >= TURING_A,
      .primitiveFragmentShadingRateMeshShader = info->cls_eng3d >= TURING_A,
      /* TODO: Implement TASK_SHADER_INVOCATIONS_BIT_EXT & MESH_SHADER_INVOCATIONS_BIT_EXT */
      .meshShaderQueries = false,

      /* VK_EXT_multi_draw */
      .multiDraw = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* VK_EXT_nested_command_buffer */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      .nestedCommandBufferSimultaneousUse = true,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* VK_EXT_primitive_restart_index */
      .primitiveRestartIndex = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,
      .primitiveTopologyPatchListRestart = true,

      /* VK_EXT_primitives_generated_query */
      .primitivesGeneratedQuery = true,
      .primitivesGeneratedQueryWithNonZeroStreams = true,
      .primitivesGeneratedQueryWithRasterizerDiscard = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = true,

      /* VK_KHR_robustness2 */
      .robustBufferAccess2 = true,
      .robustImageAccess2 = true,
      .nullDescriptor = true,

      /* VK_EXT_shader_atomic_float */
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = true,
      .shaderBufferFloat64Atomics = info->cls_eng3d >= TURING_A,
      .shaderBufferFloat64AtomicAdd = info->cls_eng3d >= TURING_A,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd = true,
      .shaderSharedFloat64Atomics = info->cls_eng3d >= TURING_A,
      .shaderSharedFloat64AtomicAdd = info->cls_eng3d >= TURING_A,
      .shaderImageFloat32Atomics = true,
      .shaderImageFloat32AtomicAdd = true,
      .sparseImageFloat32Atomics = true,
      .sparseImageFloat32AtomicAdd = true,

      /* VK_EXT_shader_image_atomic_int64 */
      .shaderImageInt64Atomics = info->cls_eng3d >= KEPLER_B,
      .sparseImageInt64Atomics = info->cls_eng3d >= MAXWELL_A,

      /* VK_EXT_shader_module_identifier */
      .shaderModuleIdentifier = true,

      /* VK_EXT_shader_object */
      .shaderObject = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_EXT_shader_uniform_buffer_unsized_array */
      .shaderUniformBufferUnsizedArray = true,

      /* VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,
      .geometryStreams = true,

      /* VK_EXT_vertex_input_dynamic_state */
      .vertexInputDynamicState = true,

      /* VK_EXT_ycbcr_2plane_444_formats */
      .ycbcr2plane444Formats = true,

      /* VK_EXT_ycbcr_image_arrays */
      .ycbcrImageArrays = true,

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* VK_MESA_image_alignment_control */
      .imageAlignmentControl = true,

      /* VK_NV_shader_atomic_float16_vector */
      .shaderFloat16VectorAtomics = info->cls_eng3d >= TURING_A,

      /* VK_NV_shader_sm_builtins */
      .shaderSMBuiltins = true,

#ifdef NVK_USE_WSI_PLATFORM
      /* VK_KHR_present_id2 */
      .presentId2 = true,

      /* VK_KHR_present_wait2 */
      .presentWait2 = true,

      /* VK_EXT_present_timing */
      .presentTiming = true,
      .presentAtRelativeTime = true,
      .presentAtAbsoluteTime = true,
#endif

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = info->sm >= 70,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = true,

      /* VK_KHR_performance_query */
      .performanceCounterQueryPools = true,
      .performanceCounterMultipleQueryPools = false,

      /* VK_VALVE_buffer_device_address_allocation_alignment */
      .bufferDeviceAddressAllocationAlignment = true,

      /* VK_EXT_external_semaphore_drm_syncobj */
      .externalSemaphoreDrmSyncobj = supported_extensions->EXT_external_semaphore_drm_syncobj,
   };
}

static void
nvk_get_device_properties(const struct nvk_instance *instance,
                          const struct nv_device_info *info,
                          struct vk_properties *properties)
{
   /* Note: update nir_shader_compiler_options.max_samples when changing this. */
   const VkSampleCountFlagBits sample_counts = VK_SAMPLE_COUNT_1_BIT |
                                               VK_SAMPLE_COUNT_2_BIT |
                                               VK_SAMPLE_COUNT_4_BIT |
                                               VK_SAMPLE_COUNT_8_BIT;

   assert(sample_counts <= (NVK_MAX_SAMPLES << 1) - 1);

   uint64_t os_page_size = 4096;
   os_get_page_size(&os_page_size);

   uint32_t supported_shader_stages =
      VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;

   if (info->cls_eng3d >= TURING_A)
      supported_shader_stages |=
         VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;

   *properties = (struct vk_properties) {
      .apiVersion = nvk_get_vk_version(info),
      .driverVersion = vk_get_driver_version(),
      .vendorID = instance->drirc.debug.force_vk_vendor != 0 ?
                  instance->drirc.debug.force_vk_vendor : NVIDIA_VENDOR_ID,
      .deviceID = info->device_id,
      .deviceType = info->type == NV_DEVICE_TYPE_DIS ?
                    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU :
                    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Vulkan 1.0 limits */
      .maxImageDimension1D = nvk_image_max_dimension(info, VK_IMAGE_TYPE_1D),
      .maxImageDimension2D = nvk_image_max_dimension(info, VK_IMAGE_TYPE_2D),
      .maxImageDimension3D = nvk_image_max_dimension(info, VK_IMAGE_TYPE_3D),
      .maxImageDimensionCube = 0x8000,
      .maxImageArrayLayers = 2048,
      .maxTexelBufferElements = 128 * 1024 * 1024,
      .maxUniformBufferRange = 65536,
      .maxStorageBufferRange = UINT32_MAX,
      .maxPushConstantsSize = NVK_MAX_PUSH_SIZE,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = 4000,
      .bufferImageGranularity = info->cls_eng3d >= MAXWELL_B ? 0x400 : 0x10000,
      .sparseAddressSpaceSize = NVK_SPARSE_ADDR_SPACE_SIZE,
      .maxBoundDescriptorSets = NVK_MAX_SETS,
      .maxPerStageDescriptorSamplers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUniformBuffers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageBuffers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorSampledImages = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageImages = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorInputAttachments = NVK_MAX_DESCRIPTORS,
      .maxPerStageResources = UINT32_MAX,
      .maxDescriptorSetSamplers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetStorageBuffers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetSampledImages = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageImages = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetInputAttachments = NVK_MAX_DESCRIPTORS,
      .maxVertexInputAttributes = 32,
      .maxVertexInputBindings = 32,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128,
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 128,
      .maxTessellationControlPerVertexOutputComponents = 128,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 4216,
      .maxTessellationEvaluationInputComponents = 128,
      .maxTessellationEvaluationOutputComponents = 128,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 128,
      .maxGeometryOutputComponents = 128,
      .maxGeometryOutputVertices = 1024,
      .maxGeometryTotalOutputComponents = 1024,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = NVK_MAX_RTS,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = NVK_MAX_RTS + NVK_MAX_DESCRIPTORS,
      /* Nvidia limits this to 48kB for consistency reasons, we could lift the
       * limit if we wanted to.
       */
      .maxComputeSharedMemorySize = MIN2(
         NVK_MAX_SHARED_SIZE,
         info->sm_smem_sizes_kB[info->sm_smem_size_count - 1] * 1024
      ),
      .maxComputeWorkGroupCount = {0x7fffffff, 65535, 65535},
      .maxComputeWorkGroupInvocations = 1024,
      .maxComputeWorkGroupSize = {1024, 1024, 64},
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = UINT32_MAX,
      .maxSamplerLodBias = 15,
      .maxSamplerAnisotropy = 16,
      .maxViewports = NVK_MAX_VIEWPORTS,
      .maxViewportDimensions = { 32768, 32768 },
      .viewportBoundsRange = { -65536, 65536 },
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = os_page_size,
      .minTexelBufferOffsetAlignment = NVK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .minUniformBufferOffsetAlignment = nvk_min_cbuf_alignment(info),
      .minStorageBufferOffsetAlignment = nvk_min_ssbo_alignment(instance),
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .minInterpolationOffset = -0.5,
      .maxInterpolationOffset = 0.4375,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferHeight = nvk_image_max_dimension(info, VK_IMAGE_TYPE_2D),
      .maxFramebufferWidth = nvk_image_max_dimension(info, VK_IMAGE_TYPE_2D),
      .maxFramebufferLayers = 2048,
      .framebufferColorSampleCounts = sample_counts,
      .framebufferDepthSampleCounts = sample_counts,
      .framebufferNoAttachmentsSampleCounts = sample_counts,
      .framebufferStencilSampleCounts = sample_counts,
      .maxColorAttachments = NVK_MAX_RTS,
      .sampledImageColorSampleCounts = sample_counts,
      .sampledImageIntegerSampleCounts = sample_counts,
      .sampledImageDepthSampleCounts = sample_counts,
      .sampledImageStencilSampleCounts = sample_counts,
      .storageImageSampleCounts = sample_counts,
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = true,
      /* FIXME: Is timestamp period actually 1? */
      .timestampPeriod = 1.0f,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .pointSizeRange = { 1.0, 2047.94 },
      .lineWidthRange = { 1, 64 },
      .pointSizeGranularity = 0.0625,
      .lineWidthGranularity = 0.0625,
      .strictLines = true,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 1,
      .optimalBufferCopyRowPitchAlignment = 1,
      /* Default to 64 if we don't know the atom size */
      .nonCoherentAtomSize = info->nc_atom_size_B ? info->nc_atom_size_B : 64,

      /* Vulkan 1.0 sparse properties */
      .sparseResidencyNonResidentStrict = true,
      .sparseResidencyAlignedMipSize = info->cls_eng3d < MAXWELL_B, /* DXVK/vkd3d-proton requires this to be advertised as VK_FALSE for FL12 */
      .sparseResidencyStandard2DBlockShape = true,
      .sparseResidencyStandard2DMultisampleBlockShape = true,
      .sparseResidencyStandard3DBlockShape = true,

      /* Vulkan 1.1 properties */
      .subgroupSize = 32,
      .subgroupSupportedStages = supported_shader_stages,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_QUAD_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
                                     VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT,
      .subgroupQuadOperationsInAllStages = true,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,
      .maxMultiviewViewCount = NVK_MAX_MULTIVIEW_VIEW_COUNT,
      .maxMultiviewInstanceIndex = UINT32_MAX,
      .maxPerSetDescriptors = UINT32_MAX,
      .maxMemoryAllocationSize = (1u << 31),

      /* Vulkan 1.2 properties */
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                                    VK_RESOLVE_MODE_AVERAGE_BIT |
                                    VK_RESOLVE_MODE_MIN_BIT |
                                    VK_RESOLVE_MODE_MAX_BIT,
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                                      VK_RESOLVE_MODE_MIN_BIT |
                                      VK_RESOLVE_MODE_MAX_BIT,
      .independentResolveNone = true,
      .independentResolve = true,
      .driverID = VK_DRIVER_ID_MESA_NVK,
      .conformanceVersion =
         nvk_is_conformant(info) ? (VkConformanceVersion) { 1, 4, 3, 0 }
                                 : (VkConformanceVersion) { 0, 0, 0, 0 },
      .denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = true,
      .shaderDenormPreserveFloat64 = true,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = true,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = true,
      .shaderRoundingModeRTEFloat32 = true,
      .shaderRoundingModeRTEFloat64 = true,
      .shaderRoundingModeRTZFloat16 = false,
      .shaderRoundingModeRTZFloat32 = true,
      .shaderRoundingModeRTZFloat64 = true,
      .maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX,
      .shaderUniformBufferArrayNonUniformIndexingNative = true,
      .shaderSampledImageArrayNonUniformIndexingNative = info->cls_eng3d >= TURING_A,
      .shaderStorageBufferArrayNonUniformIndexingNative = true,
      .shaderStorageImageArrayNonUniformIndexingNative = info->cls_eng3d >= TURING_A,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = true,
      .quadDivergentImplicitLod = info->cls_eng3d >= TURING_A,
      .maxPerStageDescriptorUpdateAfterBindSamplers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = NVK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = NVK_MAX_DESCRIPTORS,
      .maxPerStageUpdateAfterBindResources = UINT32_MAX,
      .maxDescriptorSetUpdateAfterBindSamplers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindSampledImages = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageImages = NVK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindInputAttachments = NVK_MAX_DESCRIPTORS,
      .filterMinmaxSingleComponentFormats = info->cls_eng3d >= MAXWELL_B,
      .filterMinmaxImageComponentMapping = info->cls_eng3d >= MAXWELL_B,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = sample_counts,

      /* Vulkan 1.3 properties */
      .minSubgroupSize = 32,
      .maxSubgroupSize = 32,
      .maxComputeWorkgroupSubgroups = 1024 / 32,
      .requiredSubgroupSizeStages = supported_shader_stages,
      .maxInlineUniformBlockSize = NVK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = 32,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 32,
      .maxDescriptorSetInlineUniformBlocks = 6 * 32,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 6 * 32,
      .maxInlineUniformTotalSize = 1 << 16,
      .integerDotProduct4x8BitPackedUnsignedAccelerated
         = info->cls_eng3d >= VOLTA_A,
      .integerDotProduct4x8BitPackedSignedAccelerated
         = info->cls_eng3d >= VOLTA_A,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated
         = info->cls_eng3d >= VOLTA_A,
      .storageTexelBufferOffsetAlignmentBytes = NVK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = NVK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = true,
      .maxBufferSize = NVK_MAX_BUFFER_SIZE,

      /* Vulkan 1.4 properties */
      .lineSubPixelPrecisionBits = 8,
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,
      .maxPushDescriptors = NVK_MAX_PUSH_DESCRIPTORS,
      .dynamicRenderingLocalReadDepthStencilAttachments = true,
      .dynamicRenderingLocalReadMultisampledAttachments = true,
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = true,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = true,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = false,
      .blockTexelViewCompatibleMultipleLayers = true,
      .maxCombinedImageSamplerDescriptorCount = NVK_MAX_IMAGE_PLANES,
      .fragmentShadingRateClampCombinerInputs = false, /* TODO */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT,

      /* VK_KHR_cooperative_matrix */
      .cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,

      /* VK_NV_cooperative_matrix2 */
      .cooperativeMatrixWorkgroupScopeMaxWorkgroupSize = 256,
      .cooperativeMatrixFlexibleDimensionsMaxDimension = 1024,
      .cooperativeMatrixWorkgroupScopeReservedSharedMemory = 16384,

      /* VK_EXT_opacity_micromap */
      .maxOpacity2StateSubdivisionLevel = 12,
      .maxOpacity4StateSubdivisionLevel = 12,

      /* VK_NV_ray_tracing_invocation_reorder */
      .rayTracingInvocationReorderReorderingHint = VK_RAY_TRACING_INVOCATION_REORDER_MODE_NONE_NV,

      /* VK_NV_optical_flow */
      .supportedOutputGridSizes = VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV |
                                  VK_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_NV |
                                  VK_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_NV,
      .supportedHintGridSizes = VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV,
      .hintSupported = VK_TRUE,
      .costSupported = VK_TRUE,
      .bidirectionalFlowSupported = VK_FALSE,
      .globalFlowSupported = VK_FALSE,
      .minWidth = 32,
      .minHeight = 32,
      .maxWidth = 4096,
      .maxHeight = 4096,
      .maxNumRegionsOfInterest = 0,

      /* VK_KHR_discard_rectangles */
      .maxDiscardRectangles = NVK_MAX_DISCARD_RECTANGLES,

      /* VK_KHR_compute_shader_derivatives */
      .meshAndTaskShaderDerivatives = false,

      /* VK_KHR_pipeline_binary
       *
       * InternalCache properties are set by
       * nvk_physical_device_init_pipeline_cache()
       */
      .pipelineBinaryCompressedData = false,

      /* VK_KHR_copy_memory_indirect */
      .supportedQueues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,

      /* VK_EXT_conservative_rasterization */
      .primitiveOverestimationSize = info->cls_eng3d >= VOLTA_A ? 1.0f / 512.0f : 0.0,
      .maxExtraPrimitiveOverestimationSize = 0.75,
      .extraPrimitiveOverestimationSizeGranularity = 0.25,
      .primitiveUnderestimation = info->cls_eng3d >= VOLTA_A,
      .conservativePointAndLineRasterization = true,
      .degenerateLinesRasterized = info->cls_eng3d >= VOLTA_A,
      .degenerateTrianglesRasterized = info->cls_eng3d >= PASCAL_A,
      .fullyCoveredFragmentShaderInputVariable = false,
      .conservativeRasterizationPostDepthCoverage = info->cls_eng3d >= MAXWELL_B,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers = 4000,

      /* VK_EXT_descriptor_buffer */
      .combinedImageSamplerDescriptorSingleArray = true,
      .bufferlessPushDescriptors = true,
      .allowSamplerImageViewPostSubmitCreation = false,
      .descriptorBufferOffsetAlignment = nvk_min_cbuf_alignment(info),
      .maxDescriptorBufferBindings = 32,
      .maxResourceDescriptorBufferBindings = 32,
      .maxSamplerDescriptorBufferBindings = 32,
      .maxEmbeddedImmutableSamplerBindings = 32,
      .maxEmbeddedImmutableSamplers = 4000,
      .bufferCaptureReplayDescriptorDataSize = sizeof(uint64_t),
      .imageCaptureReplayDescriptorDataSize = 0,
      .imageViewCaptureReplayDescriptorDataSize =
         sizeof(struct nvk_image_view_capture),
      .samplerCaptureReplayDescriptorDataSize =
         sizeof(struct nvk_sampler_capture),
      .accelerationStructureCaptureReplayDescriptorDataSize = 0, // todo
      .EDBsamplerDescriptorSize = sizeof(struct nvk_sampled_image_descriptor),
      .combinedImageSamplerDescriptorSize = sizeof(struct nvk_sampled_image_descriptor),
      .sampledImageDescriptorSize = sizeof(struct nvk_sampled_image_descriptor),
      .storageImageDescriptorSize = sizeof(struct nvk_storage_image_descriptor),
      .uniformTexelBufferDescriptorSize = sizeof(struct nvk_edb_buffer_view_descriptor),
      .robustUniformTexelBufferDescriptorSize = sizeof(struct nvk_edb_buffer_view_descriptor),
      .storageTexelBufferDescriptorSize = sizeof(struct nvk_edb_buffer_view_descriptor),
      .robustStorageTexelBufferDescriptorSize = sizeof(struct nvk_edb_buffer_view_descriptor),
      .uniformBufferDescriptorSize = sizeof(union nvk_buffer_descriptor),
      .robustUniformBufferDescriptorSize = sizeof(union nvk_buffer_descriptor),
      .storageBufferDescriptorSize = sizeof(union nvk_buffer_descriptor),
      .robustStorageBufferDescriptorSize = sizeof(union nvk_buffer_descriptor),
      .inputAttachmentDescriptorSize = sizeof(struct nvk_sampled_image_descriptor),
      .accelerationStructureDescriptorSize = sizeof(uint64_t),

      /* VK_KHR_acceleration_structure */
      .maxGeometryCount = (1u << 24) - 1,
      .maxInstanceCount = (1u << 24) - 1,
      .maxPrimitiveCount = (1u << 24) - 1,
      .maxPerStageDescriptorAccelerationStructures = 1048576,
      .maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 1048576,
      .maxDescriptorSetAccelerationStructures = 1048576,
      .maxDescriptorSetUpdateAfterBindAccelerationStructures = 1048576,
      .minAccelerationStructureScratchOffsetAlignment = 128,

      /* VK_KHR_ray_tracing_pipeline */
      .shaderGroupHandleSize = 32,
      .maxRayRecursionDepth = NVK_RT_MAX_RECURSION,
      .maxShaderGroupStride = 4096,
      .shaderGroupBaseAlignment = 64,
      .shaderGroupHandleCaptureReplaySize = 32,
      .maxRayDispatchInvocationCount = 1u << 30,
      .shaderGroupHandleAlignment = 32,
      .maxRayHitAttributeSize = 32,
      .maxSamplerDescriptorBufferRange = UINT32_MAX,
      .maxResourceDescriptorBufferRange = UINT32_MAX,
      .samplerDescriptorBufferAddressSpaceSize = UINT32_MAX,
      .resourceDescriptorBufferAddressSpaceSize = UINT32_MAX,
      .descriptorBufferAddressSpaceSize = UINT32_MAX,

      /* VK_EXT_device_generated_commands */
      .maxIndirectPipelineCount = UINT32_MAX,
      .maxIndirectShaderObjectCount = UINT32_MAX,
      .maxIndirectSequenceCount = 1 << 20,
      .maxIndirectCommandsTokenCount = 16,
      .maxIndirectCommandsTokenOffset = 2047,
      .maxIndirectCommandsIndirectStride = 1 << 12,
      .supportedIndirectCommandsInputModes =
         VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT |
         VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
      .supportedIndirectCommandsShaderStages = supported_shader_stages,
      .supportedIndirectCommandsShaderStagesPipelineBinding = supported_shader_stages,
      .supportedIndirectCommandsShaderStagesShaderBinding = supported_shader_stages,
      .deviceGeneratedCommandsTransformFeedback = true,
      .deviceGeneratedCommandsMultiDrawIndirectCount = info->cls_eng3d >= TURING_A,

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = true,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking = true,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = true,

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalStorageBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = NVK_MAX_DYNAMIC_BUFFERS,

      /* VK_KHR_maintenance9 */
      .image2DViewOf3DSparse = false,
      .defaultVertexAttributeValue =
         VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR,

      /* VK_KHR_maintenance10 */
      .rgba4OpaqueBlackSwizzled = true,
      .resolveSrgbFormatAppliesTransferFunction = true,
      .resolveSrgbFormatSupportsTransferFunctionControl = true,

      /* VK_EXT_legacy_vertex_attributes */
      .nativeUnalignedPerformance = true,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = os_page_size,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = UINT32_MAX,

      /* VK_EXT_mesh_shader */
      .maxTaskWorkGroupTotalCount = 1 << 22,
      .maxTaskWorkGroupCount = {1 << 22, UINT16_MAX, UINT16_MAX},
      .maxTaskWorkGroupInvocations = 128,
      .maxTaskWorkGroupSize = {128, 128, 128},
      .maxTaskPayloadSize = 1 << 14,
      .maxTaskSharedMemorySize = 1 << 15,
      .maxTaskPayloadAndSharedMemorySize = 1 << 15,
      .maxMeshWorkGroupTotalCount = 1 << 22,
      .maxMeshWorkGroupCount = {1 << 22, UINT16_MAX, UINT16_MAX},
      .maxMeshWorkGroupInvocations = 128,
      .maxMeshWorkGroupSize = {128, 128, 128},
      .maxMeshSharedMemorySize = 28672,
      .maxMeshPayloadAndSharedMemorySize = 28672,
      .maxMeshOutputMemorySize = 1 << 15,
      .maxMeshPayloadAndOutputMemorySize = 48128,
      .maxMeshOutputComponents = 128,
      .maxMeshOutputVertices = 256,
      .maxMeshOutputPrimitives = 256,
      .maxMeshOutputLayers = 2048,
      .maxMeshMultiviewViewCount = 4,
      .meshOutputPerVertexGranularity = 32,
      .meshOutputPerPrimitiveGranularity = 32,
      .maxPreferredTaskWorkGroupInvocations = 32,
      .maxPreferredMeshWorkGroupInvocations = 32,
      .prefersLocalInvocationVertexOutput = false,
      .prefersLocalInvocationPrimitiveOutput = false,
      .prefersCompactVertexOutput = false,
      .prefersCompactPrimitiveOutput = true,

      /* VK_EXT_nested_command_buffer */
      .maxCommandBufferNestingLevel = UINT32_MAX,

      /* VK_EXT_pci_bus_info */
      .pciDomain   = info->pci.domain,
      .pciBus      = info->pci.bus,
      .pciDevice   = info->pci.dev,
      .pciFunction = info->pci.func,

      /* VK_EXT_physical_device_drm gets populated later */

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = true,

      /* VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = NVK_SSBO_BOUNDS_CHECK_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = nvk_min_cbuf_alignment(info),

      /* VK_EXT_sample_locations
       *
       * There's a weird HW issue with per-sample interpolation for 1x.  It
       * always interpolates at (0.5, 0.5) so we just disable custom sample
       * locations for 1x.
       */
      .sampleLocationSampleCounts = sample_counts & ~VK_SAMPLE_COUNT_1_BIT,
      .maxSampleLocationGridSize = (VkExtent2D){ 1, 1 },
      .sampleLocationCoordinateRange[0] = 0.0f,
      .sampleLocationCoordinateRange[1] = 0.9375f,
      .sampleLocationSubPixelBits = 4,
      .variableSampleLocations = true,

      /* VK_EXT_shader_object */
      .shaderBinaryVersion = 0,

      /* VK_EXT_transform_feedback */
      .maxTransformFeedbackStreams = 4,
      .maxTransformFeedbackBuffers = 4,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = 2048,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 2048,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = true,
      .transformFeedbackDraw = true,

      /* VK_KHR_fragment_shader_barycentric */
      .triStripVertexOrderIndependentOfProvokingVertex = false,

      /* VK_KHR_fragment_shading_rate */
      .minFragmentShadingRateAttachmentTexelSize = { 16, 16 },
      .maxFragmentShadingRateAttachmentTexelSize = { 16, 16 },
      .maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1,
      .primitiveFragmentShadingRateWithMultipleViewports = info->cls_eng3d >= AMPERE_B,
      .layeredShadingRateAttachments = true,
      .fragmentShadingRateNonTrivialCombinerOps = true,
      .maxFragmentSize = { 4, 4 },
      .maxFragmentSizeAspectRatio = 2,
      .maxFragmentShadingRateCoverageSamples = 16,
      .maxFragmentShadingRateRasterizationSamples = 16,
      .fragmentShadingRateWithShaderDepthStencilWrites = true,
      .fragmentShadingRateWithSampleMask = true,
      .fragmentShadingRateWithShaderSampleMask = true,
      .fragmentShadingRateWithConservativeRasterization = true,
      //.fragmentShadingRateWithFragmentShaderInterlock = true,
      .fragmentShadingRateWithCustomSampleLocations = true,
      .fragmentShadingRateStrictMultiplyCombiner = true,

      /* VK_MESA_image_alignment_control */
      .supportedImageAlignmentMask = (4 * 1024) | (16 * 1024) | (64 * 1024),

      /* VK_NV_shader_sm_builtins */
      .shaderSMCount = (uint32_t)info->tpc_count * info->mp_per_tpc,
      .shaderWarpsPerSM = info->max_warps_per_mp,

      /* VK_KHR_performance_query */
      .allowCommandBufferQueryCopies = false,

      /* VK_VALVE_buffer_device_address_allocation_alignment */
      /* 2 MiB is arbitrary */
      .maxBufferDeviceAddressAllocationAlignment = 2 * 1024 * 1024,
   };

   /* Add the driver to the device name (like other Mesa drivers do) */
   if (strlen(instance->drirc.debug.force_vk_devicename) > 0) {
      snprintf(properties->deviceName, sizeof(properties->deviceName),
               "%s", instance->drirc.debug.force_vk_devicename);
   } else if (!strcmp(info->device_name, info->chipset_name)) {
      snprintf(properties->deviceName, sizeof(properties->deviceName),
               "NVK %s", info->device_name);
   } else {
      snprintf(properties->deviceName, sizeof(properties->deviceName),
               "%s (NVK %s)", info->device_name, info->chipset_name);
   }

   /* VK_EXT_host_image_copy */

   /* Not sure if there are layout specific things, so for now just reporting
    * all layouts from extensions.
    */
   static const VkImageLayout supported_layouts[] = {
      VK_IMAGE_LAYOUT_GENERAL, /* this one is required by spec */
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      /* Keep the video layouts last: they are only reported when the video
       * extensions are enabled and are trimmed off otherwise.
       */
      VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
      VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR,
      VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
   };

   uint32_t supported_layout_count = ARRAY_SIZE(supported_layouts);
   if (!nvk_video_enabled(instance, info))
      supported_layout_count -= 3;

   properties->pCopySrcLayouts = (VkImageLayout *)supported_layouts;
   properties->copySrcLayoutCount = supported_layout_count;
   properties->pCopyDstLayouts = (VkImageLayout *)supported_layouts;
   properties->copyDstLayoutCount = supported_layout_count;

   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->optimalTilingLayoutUUID,
          instance->driver_build_sha, VK_UUID_SIZE);

   properties->identicalMemoryTypeRequirements = false;

   /* VK_EXT_shader_module_identifier */
   STATIC_ASSERT(sizeof(vk_shaderModuleIdentifierAlgorithmUUID) ==
      sizeof(properties->shaderModuleIdentifierAlgorithmUUID));
   memcpy(properties->shaderModuleIdentifierAlgorithmUUID,
            vk_shaderModuleIdentifierAlgorithmUUID,
            sizeof(properties->shaderModuleIdentifierAlgorithmUUID));

   nv_device_uuid(info, properties->deviceUUID, VK_UUID_SIZE, true);
   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->driverUUID, instance->driver_build_sha, VK_UUID_SIZE);

   snprintf(properties->driverName, VK_MAX_DRIVER_NAME_SIZE, "NVK");
   snprintf(properties->driverInfo, VK_MAX_DRIVER_INFO_SIZE,
            "Mesa " PACKAGE_VERSION MESA_GIT_SHA1);
}

static void
nvk_physical_device_init_pipeline_cache(struct nvk_physical_device *pdev)
{
   const struct nvk_instance *instance = nvk_physical_device_instance(pdev);

   blake3_hasher blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   const char *env_build_id = getenv("NVK_BUILD_ID_OVERRIDE");
   if (env_build_id && env_build_id[0] != '\0') {
      _mesa_blake3_update(&blake3_ctx, env_build_id, strlen(env_build_id));
   } else {
#ifdef NVK_BUILD_ID_OVERRIDE
      {
         unsigned size = strlen(NVK_BUILD_ID_OVERRIDE) / 2;
         unsigned char *data = alloca(size);
         mesa_hex_to_bytes(data, NVK_BUILD_ID_OVERRIDE, size);
         _mesa_blake3_update(&blake3_ctx, data, size);
      }
#elif defined(__APPLE__) && defined(NVK_COMPILER_SHA)
      _mesa_blake3_update(&blake3_ctx, NVK_COMPILER_SHA,
                          sizeof(NVK_COMPILER_SHA) - 1);
#else
      _mesa_blake3_update(&blake3_ctx, instance->driver_build_sha,
                          sizeof(instance->driver_build_sha));
#endif
   }

   _mesa_blake3_update(&blake3_ctx, &pdev->info.chipset,
                     sizeof(pdev->info.chipset));

   const uint64_t compiler_flags = nvk_physical_device_compiler_flags(pdev);
   _mesa_blake3_update(&blake3_ctx, &compiler_flags, sizeof(compiler_flags));

   unsigned char blake3[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&blake3_ctx, blake3);

   STATIC_ASSERT(BLAKE3_KEY_LEN >= VK_UUID_SIZE);
   memcpy(pdev->vk.properties.pipelineCacheUUID, blake3, VK_UUID_SIZE);
   memcpy(pdev->vk.properties.shaderBinaryUUID, blake3, VK_UUID_SIZE);

#ifdef ENABLE_SHADER_CACHE
   char renderer[10];
   ASSERTED int len = snprintf(renderer, sizeof(renderer), "nvk_%04x",
                               pdev->info.chipset);
   assert(len == sizeof(renderer) - 2);

   char driver_id[BLAKE3_HEX_LEN];
   _mesa_blake3_format(driver_id, blake3);

   const uint64_t driver_flags = nvk_physical_device_compiler_flags(pdev);
   pdev->vk.disk_cache = disk_cache_create(renderer, driver_id, driver_flags);
   if (pdev->vk.disk_cache != NULL) {
      pdev->vk.properties.pipelineBinaryInternalCache = true;
      pdev->vk.properties.pipelineBinaryInternalCacheControl = true;
      pdev->vk.properties.pipelineBinaryPrefersInternalCache = true;
      pdev->vk.properties.pipelineBinaryPrecompiledInternalCache = true;
   }
#endif
}

static void
nvk_physical_device_free_disk_cache(struct nvk_physical_device *pdev)
{
#ifdef ENABLE_SHADER_CACHE
   if (pdev->vk.disk_cache) {
      disk_cache_destroy(pdev->vk.disk_cache);
      pdev->vk.disk_cache = NULL;
   }
#else
   assert(pdev->vk.disk_cache == NULL);
#endif
}

static uint64_t
nvk_get_sysmem_heap_available(struct nvk_physical_device *pdev)
{
   uint64_t sysmem_size_B = 0;
   if (!os_get_available_system_memory(&sysmem_size_B)) {
      vk_loge(VK_LOG_OBJS(pdev), "Failed to query available system memory");
      return 0;
   }

#ifdef __APPLE__
   if (pdev->nvkmd->kmd_info.has_get_gart_used) {
      const uint64_t gart_budget = nvkmd_pdev_get_gart_budget(pdev->nvkmd);
      const uint64_t gart_used = nvkmd_pdev_get_gart_used(pdev->nvkmd);
      const uint64_t budget = gart_budget > 0 ? gart_budget : (1920ULL << 20);
      /* Reserve 192 MB for slab-boundary fragmentation and internal NVK GART. */
      const uint64_t reserve = 192ULL << 20;
      const uint64_t eff_budget = budget > reserve ? (budget - reserve) : budget;
      uint64_t gart_avail = (eff_budget > gart_used) ? (eff_budget - gart_used) : 0ULL;
      if (nvkmd_nvgpu_vram_shadow_enabled() && pdev->nvkmd->kmd_info.has_get_vram_used) {
         const uint64_t vram_used = nvkmd_pdev_get_vram_used(pdev->nvkmd);
         const uint64_t vram_avail = (pdev->info.vram_size_B > vram_used)
                                        ? (pdev->info.vram_size_B - vram_used) : 0ULL;
         const uint64_t vram_reserve = 1024ULL << 20;
         const uint64_t shadow_avail = (vram_avail > vram_reserve)
                                          ? (vram_avail - vram_reserve) : 0ULL;
         gart_avail += shadow_avail;
      }
      sysmem_size_B = MIN2(sysmem_size_B, gart_avail);
   } else {
      sysmem_size_B = MIN2(sysmem_size_B, 1536ULL << 20);
   }
#endif
   return ROUND_DOWN_TO(sysmem_size_B, 1 << 20);
}

#ifdef __APPLE__
static uint64_t
nvk_get_apple_gart_heap_budget(struct nvk_physical_device *pdev,
                               const struct nvk_memory_heap *heap,
                               uint64_t proc_used)
{
   const uint64_t gart_budget = nvkmd_pdev_get_gart_budget(pdev->nvkmd);
   const uint64_t gart_used = nvkmd_pdev_get_gart_used(pdev->nvkmd);
   const uint64_t budget = gart_budget > 0 ? gart_budget : (1920ULL << 20);
   /* Keep 192 MB reserve below the hard 1,920 MB Apple DART cap so VKD3D-Proton
    * and UE5 observe CurrentUsage >= Budget and trim upload pools before OOM. */
   const uint64_t reserve = 192ULL << 20;
   const uint64_t eff_budget = budget > reserve ? (budget - reserve) : budget;

   uint64_t target;
   if (nvkmd_nvgpu_vram_shadow_enabled() && pdev->nvkmd->kmd_info.has_get_vram_used) {
      /* With VRAM-backed host-shadowed HOST_VISIBLE overflow enabled, UPLOAD
       * allocations spill seamlessly into 12 GB GDDR7 VRAM once DART GART crosses
       * NVK_VRAM_SHADOW_THRESHOLD_MB, while keeping >= 1 GiB VRAM headroom for
       * render targets and textures. */
      const uint64_t gart_headroom = (eff_budget > gart_used) ? (eff_budget - gart_used) : 0ULL;
      const uint64_t vram_used = nvkmd_pdev_get_vram_used(pdev->nvkmd);
      const uint64_t vram_avail = (pdev->info.vram_size_B > vram_used)
                                     ? (pdev->info.vram_size_B - vram_used) : 0ULL;
      const uint64_t vram_reserve = 1024ULL << 20;
      const uint64_t vram_headroom = (vram_avail > vram_reserve)
                                        ? (vram_avail - vram_reserve) : 0ULL;
      const uint64_t total_headroom = gart_headroom + vram_headroom;
      target = proc_used + (uint64_t)((double)total_headroom * 0.85);
   } else {
      /* Account for other broker clients (e.g. Steam) + internal NVK GART allocs. */
      const uint64_t other_used = (gart_used > proc_used) ? (gart_used - proc_used) : 0ULL;
      const uint64_t proc_cap = (eff_budget > other_used) ? (eff_budget - other_used) : 0ULL;

      if (proc_used <= proc_cap) {
         /* Give 85% of remaining headroom so apps start trimming smoothly. */
         target = proc_used + (uint64_t)((double)(proc_cap - proc_used) * 0.85);
      } else {
         /* Strictly below proc_used: signals active over-budget memory pressure. */
         target = proc_cap;
      }

      /* If DART cannot even fit a single 32 MB slab/range, signal pressure early. */
      if (pdev->nvkmd->ops->get_gart_available) {
         const uint64_t contiguous = pdev->nvkmd->ops->get_gart_available(pdev->nvkmd);
         if (contiguous < (32ULL << 20)) {
            const uint64_t tight = proc_used > (32ULL << 20)
                                 ? (proc_used - (32ULL << 20)) : contiguous;
            target = MIN2(target, tight);
         }
      }
   }

   /* Also respect available host OS RAM. */
   uint64_t sysmem_avail = 0;
   if (os_get_available_system_memory(&sysmem_avail)) {
      const uint64_t os_cap = proc_used + (uint64_t)((double)sysmem_avail * 0.75);
      target = MIN2(target, os_cap);
   }

   target = MIN2(target, heap->size);
   /* Vulkan spec requires non-zero heapBudget for valid heaps. */
   target = MAX2(ROUND_DOWN_TO(target, 1ULL << 20), 4ULL << 20);
   return MIN2(target, heap->size);
}
#endif

static uint64_t
nvk_get_vram_heap_available(struct nvk_physical_device *pdev)
{
   const uint64_t used = nvkmd_pdev_get_vram_used(pdev->nvkmd);
   if (used > pdev->info.vram_size_B)
      return 0;

   return pdev->info.vram_size_B - used;
}

static uint64_t
nvk_get_bar1_heap_available(struct nvk_physical_device *pdev)
{
   const uint64_t used = nvkmd_pdev_get_bar1_used(pdev->nvkmd);
   if (used >= pdev->info.bar_size_B)
      return 0;

   return pdev->info.bar_size_B - used;
}

static VkResult
nvk_create_physical_device_from_nvkmd(struct nvk_instance *instance,
                                      struct nvkmd_pdev *nvkmd,
                                      struct vk_physical_device **pdev_out)
{
   VkResult result;

   /* We don't support anything pre-Kepler */
   if (nvkmd->dev_info.cls_eng3d < KEPLER_A) {
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
      goto fail_nvkmd;
   }

   if (!nvk_class_supported(&nvkmd->dev_info) &&
       !debug_get_bool_option("NVK_I_WANT_A_BROKEN_VULKAN_DRIVER", false)) {
#ifdef NDEBUG
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
#else
      result = vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                         "WARNING: NVK is not well-tested on %s, pass "
                         "NVK_I_WANT_A_BROKEN_VULKAN_DRIVER=1 "
                         "if you know what you're doing.",
                         nvkmd->dev_info.device_name);
#endif
      goto fail_nvkmd;
   }

   if (!nvk_is_conformant(&nvkmd->dev_info))
      vk_warn_non_conformant_implementation("NVK");

   struct nvk_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev),
                8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);

   if (pdev == NULL) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_nvkmd;
   }

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &nvk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   struct vk_device_extension_table supported_extensions;
   nvk_get_device_extensions(instance, &nvkmd->dev_info,
                             &nvkmd->kmd_info,
                             &supported_extensions);

   struct vk_features supported_features;
   nvk_get_device_features(&nvkmd->dev_info, &supported_extensions,
                           &supported_features);

   struct vk_properties properties;
   nvk_get_device_properties(instance, &nvkmd->dev_info, &properties);

#ifdef HAVE_LIBDRM
   if (nvkmd->drm.render_dev) {
      properties.drmHasRender = true;
      properties.drmRenderMajor = major(nvkmd->drm.render_dev);
      properties.drmRenderMinor = minor(nvkmd->drm.render_dev);
   }

   if (nvkmd->drm.primary_dev) {
      properties.drmHasPrimary = true;
      properties.drmPrimaryMajor = major(nvkmd->drm.primary_dev);
      properties.drmPrimaryMinor = minor(nvkmd->drm.primary_dev);
   }
#endif

   result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                    &supported_extensions,
                                    &supported_features,
                                    &properties,
                                    &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   pdev->nvkmd = nvkmd;
   pdev->info = nvkmd->dev_info;
   pdev->transfer_gart_mem_type_idx = -1;
   pdev->upload_vram_mem_type_idx = -1;
   pdev->gb205_ttu = false;
#ifdef __APPLE__
   const char *ttu = getenv("NVK_GB205_TTU");
   pdev->gb205_ttu = pdev->info.device_id == 0x2f04 &&
                     pdev->info.sm == 120 && !(ttu && strcmp(ttu, "0") == 0);
#endif
   pdev->debug_flags = instance->debug_flags;

   pdev->nak = nak_compiler_create(&pdev->info);
   if (pdev->nak == NULL) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_init;
   }

   nvk_physical_device_init_pipeline_cache(pdev);

   uint64_t heap_size =
      os_get_gpu_heap_size(instance->drirc.misc.heap_memory_percent,
                           &instance->drirc.misc.heap_memory_percent);
   if (heap_size == 0) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to query total system memory");
      goto fail_disk_cache;
   }

   uint32_t bar_heap_idx = 0;
   if (pdev->info.vram_size_B > 0) {
      uint32_t vram_heap_idx = pdev->mem_heap_count++;
      bar_heap_idx = vram_heap_idx;
      pdev->mem_heaps[vram_heap_idx] = (struct nvk_memory_heap) {
         .size = pdev->info.vram_size_B,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      };

      bool split_bar_heap = pdev->info.bar_size_B > 0 &&
                            pdev->info.bar_size_B < pdev->info.vram_size_B &&
                            pdev->info.cls_eng3d >= MAXWELL_A;
#ifdef __APPLE__
      /* Keep the 4,080 MiB ReBAR heap split by default on macOS USB4 so
       * VKD3D-Proton places bindless VK_EXT_descriptor_buffer heaps in 4 GiB
       * zero-copy WC BAR1 without routing bulk streaming UPLOAD writes onto
       * USB4's uncoalesced ~160 MB/s CPU->BAR1 MMIO path. Set
       * NVK_UNIFY_REBAR_HEAP=1 to opt into unified HVV topology. */
      const char *unify_env = getenv("NVK_UNIFY_REBAR_HEAP");
      if (pdev->info.bar_size_B >= (1ULL << 30) &&
          unify_env && unify_env[0] == '1' && unify_env[1] == '\0') {
         split_bar_heap = false;
      }
#endif
      if (split_bar_heap) {
         bar_heap_idx = pdev->mem_heap_count++;
         pdev->mem_heaps[bar_heap_idx] = (struct nvk_memory_heap) {
            .size = pdev->info.bar_size_B,
            .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
            .available = nvkmd->ops->get_bar1_used ? nvk_get_bar1_heap_available : NULL,
         };
      }

      /* Only set available if we have the ioctl. */
      if (nvkmd->kmd_info.has_get_vram_used)
         pdev->mem_heaps[vram_heap_idx].available = nvk_get_vram_heap_available;

      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = vram_heap_idx,
      };

#ifndef __APPLE__
      if (pdev->info.cls_eng3d >= MAXWELL_A) {
         pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            .heapIndex = bar_heap_idx,
         };
      }
#endif
   }

   uint32_t sysmem_heap_idx = pdev->mem_heap_count++;
#ifdef __APPLE__
   if (nvkmd_nvgpu_vram_shadow_enabled() && pdev->info.vram_size_B > 0) {
      /* With VRAM-backed host-shadowed HOST_VISIBLE overflow enabled, advertise
       * up to 6 GiB (or half VRAM, min 2 GiB) so AAA DX12/UE5 titles never hit
       * Apple T8110 DART's 1.92 GB pinned-sysmem ceiling on UPLOAD heaps. */
      const uint64_t shadow_cap = MIN2(6ULL << 30, MAX2(2ULL << 30, pdev->info.vram_size_B / 2));
      heap_size = MIN2(heap_size, shadow_cap);
   } else {
      /* Advertise 1,728 MB host-visible heap safely within Apple T8110 DART's 1,920 MB GART budget */
      heap_size = MIN2(heap_size, 1728ULL << 20);
   }
#endif
   pdev->mem_heaps[sysmem_heap_idx] = (struct nvk_memory_heap) {
      .size = heap_size,
      .flags = 0,
      .available = nvk_get_sysmem_heap_available,
   };

   if (pdev->info.type == NV_DEVICE_TYPE_SOC) {
      /* On Tegra, we only have sysmem so we claim it's DEVICE_LOCAL.  The
       * only difference in memory types is between cached and uncached (but
       * coherent) maps.
       */
      assert(pdev->info.vram_size_B == 0);
      assert(pdev->mem_heap_count == 1);
      pdev->mem_heaps[sysmem_heap_idx].flags |= VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = sysmem_heap_idx,
      };
      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = sysmem_heap_idx,
      };
   } else {
#ifdef __APPLE__
      /* Expose an uncached HOST_VISIBLE|HOST_COHERENT type BEFORE HOST_CACHED
       * (strict subset ordering per Vulkan spec) so D3D12_HEAP_TYPE_UPLOAD
       * allocations select it and can overflow cleanly into VRAM-backed host-
       * shadowed memory, while D3D12_HEAP_TYPE_READBACK (requiring HOST_CACHED)
       * always lands in real zero-copy DART GART. */
      if (nvkmd_nvgpu_vram_shadow_enabled()) {
         if (nvkmd_nvgpu_upload_to_vram_enabled()) {
            pdev->transfer_gart_mem_type_idx = pdev->mem_type_count++;
            pdev->mem_types[pdev->transfer_gart_mem_type_idx] = (VkMemoryType) {
               .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               .heapIndex = sysmem_heap_idx,
            };
            pdev->upload_vram_mem_type_idx = pdev->mem_type_count++;
            pdev->mem_types[pdev->upload_vram_mem_type_idx] = (VkMemoryType) {
               .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               .heapIndex = sysmem_heap_idx,
            };
         } else {
            pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
               .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               .heapIndex = sysmem_heap_idx,
            };
         }
      }
#endif
      /* On discrete GPUs, all sysmem maps are cached+coherent and the GPU
       * snoops the CPU caches when it accesses memory across the PCI bus.
       */
      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = sysmem_heap_idx,
      };
#ifdef __APPLE__
      /* Place 256 MB WC BAR1 (DEVICE_LOCAL|HOST_VISIBLE) AFTER cached GART
       * sysmem so generic HOST_VISIBLE|HOST_COHERENT staging/readback/placed-map
       * requests use cached Normal RAM (DART GART), while apps explicitly
       * requesting DEVICE_LOCAL|HOST_VISIBLE get direct WC BAR1 VRAM. */
      if (pdev->info.vram_size_B > 0 && pdev->info.bar_size_B > 0 &&
          pdev->info.cls_eng3d >= MAXWELL_A) {
         pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType) {
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            .heapIndex = bar_heap_idx,
         };
      }
#endif
   }

   assert(pdev->mem_heap_count <= ARRAY_SIZE(pdev->mem_heaps));
   assert(pdev->mem_type_count <= ARRAY_SIZE(pdev->mem_types));
#ifndef NDEBUG
   /* Verify Vulkan strict-subset ordering: no later memory type may be a
    * strict subset of an earlier memory type's propertyFlags. */
   for (uint32_t i = 0; i < pdev->mem_type_count; i++) {
      for (uint32_t j = i + 1; j < pdev->mem_type_count; j++) {
         const VkMemoryPropertyFlags f_i = pdev->mem_types[i].propertyFlags;
         const VkMemoryPropertyFlags f_j = pdev->mem_types[j].propertyFlags;
         assert((f_j & f_i) != f_j || f_i == f_j);
      }
   }
#endif

#ifdef __APPLE__
   const char *ac_env = getenv("NVGPU_ASYNC_COMPUTE");
   const bool enable_async_compute = ac_env && ac_env[0] == '1';
#endif
   pdev->queue_families[pdev->queue_family_count++] = (struct nvk_queue_family) {
      .queue_flags = VK_QUEUE_GRAPHICS_BIT |
                     VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT |
                     VK_QUEUE_SPARSE_BINDING_BIT
#ifdef __APPLE__
                     | (pdev->info.sm >= 120 && !enable_async_compute ?
                        VK_QUEUE_OPTICAL_FLOW_BIT_NV : 0)
#endif
                     ,
      .queue_count = 1,
   };
#ifdef __APPLE__
   /* Dedicated Async Compute queue family (own hardware GR0 TSG + GPFIFO).
    * Disabled by default because sharing SMs/caches with GR0 thrashes both
    * queues; opt in via NVGPU_ASYNC_COMPUTE=1. */
   if (enable_async_compute) {
      pdev->queue_families[pdev->queue_family_count++] = (struct nvk_queue_family) {
         .queue_flags = VK_QUEUE_COMPUTE_BIT |
                        VK_QUEUE_TRANSFER_BIT |
                        VK_QUEUE_SPARSE_BINDING_BIT |
                        (pdev->info.sm >= 120 ? VK_QUEUE_OPTICAL_FLOW_BIT_NV : 0),
         .queue_count = 1,
      };
   }
#endif
   if (pdev->info.has_transfer_queue) {
      pdev->queue_families[pdev->queue_family_count++] = (struct nvk_queue_family) {
         .queue_flags = VK_QUEUE_TRANSFER_BIT |
                        VK_QUEUE_SPARSE_BINDING_BIT,
         .queue_count = 2,
      };
   }
   if (supported_extensions.KHR_video_decode_queue) {
      pdev->queue_families[pdev->queue_family_count++] = (struct nvk_queue_family) {
         .queue_flags = VK_QUEUE_VIDEO_DECODE_BIT_KHR |
                        VK_QUEUE_SPARSE_BINDING_BIT,
         .queue_count = 1,
      };
   }
   if (supported_extensions.KHR_video_encode_queue) {
      pdev->queue_families[pdev->queue_family_count++] = (struct nvk_queue_family) {
         .queue_flags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR |
                        VK_QUEUE_SPARSE_BINDING_BIT,
         .queue_count = 1,
      };
   }
   assert(pdev->queue_family_count <= ARRAY_SIZE(pdev->queue_families));

   pdev->vk.supported_sync_types = nvkmd->sync_types;

#ifdef NVK_USE_WSI_PLATFORM
   result = nvk_init_wsi(pdev);
   if (result != VK_SUCCESS)
      goto fail_disk_cache;
#endif

   *pdev_out = &pdev->vk;

   return VK_SUCCESS;

fail_disk_cache:
   nvk_physical_device_free_disk_cache(pdev);
   nak_compiler_destroy(pdev->nak);
fail_init:
   vk_physical_device_finish(&pdev->vk);
fail_alloc:
   vk_free(&instance->vk.alloc, pdev);
fail_nvkmd:
   nvkmd_pdev_destroy(nvkmd);
   return result;
}

VkResult
nvk_create_drm_physical_device(struct vk_instance *_instance,
                               struct _drmDevice *drm_device,
                               struct vk_physical_device **pdev_out)
{
   struct nvk_instance *instance = (struct nvk_instance *)_instance;
   struct nvkmd_pdev *nvkmd;
   VkResult result = nvkmd_try_create_pdev_for_drm(drm_device, &instance->vk.base,
                                                   instance->debug_flags, &nvkmd);
   if (result != VK_SUCCESS)
      return result;

   return nvk_create_physical_device_from_nvkmd(instance, nvkmd, pdev_out);
}

#ifdef __APPLE__
VkResult
nvk_enumerate_nvgpu_physical_devices(struct vk_instance *_instance)
{
   struct nvk_instance *instance = (struct nvk_instance *)_instance;
   struct nvkmd_pdev *nvkmd = NULL;
   VkResult result = nvkmd_try_create_pdev_nvgpu(&instance->vk.base,
                                                 instance->debug_flags, &nvkmd);
   if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
      return VK_SUCCESS;
   if (result != VK_SUCCESS)
      return result;

   struct vk_physical_device *pdev = NULL;
   result = nvk_create_physical_device_from_nvkmd(instance, nvkmd, &pdev);
   if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
      return VK_SUCCESS;
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&pdev->link, &instance->vk.physical_devices.list);
   return VK_SUCCESS;
}
#endif

void
nvk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct nvk_physical_device *pdev =
      container_of(vk_pdev, struct nvk_physical_device, vk);

#ifdef NVK_USE_WSI_PLATFORM
   nvk_finish_wsi(pdev);
#endif
   nvk_physical_device_free_disk_cache(pdev);
   nak_compiler_destroy(pdev->nak);
   nvkmd_pdev_destroy(pdev->nvkmd);
   vk_physical_device_finish(&pdev->vk);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);

   pMemoryProperties->memoryProperties.memoryHeapCount = pdev->mem_heap_count;
   for (int i = 0; i < pdev->mem_heap_count; i++) {
      pMemoryProperties->memoryProperties.memoryHeaps[i] = (VkMemoryHeap) {
         .size = pdev->mem_heaps[i].size,
         .flags = pdev->mem_heaps[i].flags,
      };
   }

   pMemoryProperties->memoryProperties.memoryTypeCount = pdev->mem_type_count;
   for (int i = 0; i < pdev->mem_type_count; i++) {
      pMemoryProperties->memoryProperties.memoryTypes[i] = pdev->mem_types[i];
   }

   vk_foreach_struct(sType, ext, pMemoryProperties->pNext)
   {
      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *p = ext;
         const struct nvk_instance *instance =
            nvk_physical_device_instance(pdev);

         for (unsigned i = 0; i < pdev->mem_heap_count; i++) {
            const struct nvk_memory_heap *heap = &pdev->mem_heaps[i];
            uint64_t used = p_atomic_read(&heap->used);

            /* From the Vulkan 1.3.278 spec:
             *
             *    "heapUsage is an array of VK_MAX_MEMORY_HEAPS VkDeviceSize
             *    values in which memory usages are returned, with one element
             *    for each memory heap. A heap’s usage is an estimate of how
             *    much memory the process is currently using in that heap."
             *
             * TODO: Include internal allocations?
             */
            p->heapUsage[i] = used;

#ifdef __APPLE__
            if (heap->available == nvk_get_sysmem_heap_available &&
                pdev->nvkmd->kmd_info.has_get_gart_used) {
               p->heapBudget[i] = nvk_get_apple_gart_heap_budget(pdev, heap, used);
               continue;
            }
#endif

            /* Set the budget at 90% to avoid thrashing */
            float percent = 0.9f;

            uint64_t available = heap->size;
            if (heap->available) {
               available = heap->available(pdev);

               if (heap->available == nvk_get_sysmem_heap_available) {
                  /* Scale the budget the same way the heap was scaled. */
                  percent *= instance->drirc.misc.heap_memory_percent;
               }
            }

            p->heapBudget[i] =
               vk_physical_device_heap_budget(available, percent, heap->size,
                                              used);
         }

         /* From the Vulkan 1.3.278 spec:
          *
          *    "The heapBudget and heapUsage values must be zero for array
          *    elements greater than or equal to
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount. The
          *    heapBudget value must be non-zero for array elements less than
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount."
          */
         for (unsigned i = pdev->mem_heap_count; i < VK_MAX_MEMORY_HEAPS; i++) {
            p->heapBudget[i] = 0u;
            p->heapUsage[i] = 0u;
         }
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   for (uint8_t i = 0; i < pdev->queue_family_count; i++) {
      const struct nvk_queue_family *queue_family = &pdev->queue_families[i];

      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
         p->queueFamilyProperties.queueFlags = queue_family->queue_flags;
         p->queueFamilyProperties.queueCount = queue_family->queue_count;
         if (queue_family->queue_flags &
             (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
              VK_QUEUE_TRANSFER_BIT)) {
            p->queueFamilyProperties.timestampValidBits = 64;
         } else {
            p->queueFamilyProperties.timestampValidBits = 0;
         }
         p->queueFamilyProperties.minImageTransferGranularity =
            (VkExtent3D){1, 1, 1};

         vk_foreach_struct(sType, ext, p->pNext) {
            switch (sType) {
            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
               VkQueueFamilyGlobalPriorityProperties *p = ext;
               p->priorityCount = 1;
               p->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR: {
                VkQueueFamilyQueryResultStatusPropertiesKHR *p = ext;
                p->queryResultStatusSupport = VK_FALSE;
                break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR: {
               VkQueueFamilyOwnershipTransferPropertiesKHR *p = ext;
               p->optimalImageTransferToQueueFamilies = ~0;
               break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR: {
               VkQueueFamilyVideoPropertiesKHR *p = (void *)ext;
               p->videoCodecOperations = 0;
               if (queue_family->queue_flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) {
                  if (pdev->vk.supported_extensions.table.KHR_video_decode_h264)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
                  if (pdev->vk.supported_extensions.table.KHR_video_decode_h265)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
                  if (pdev->vk.supported_extensions.table.KHR_video_decode_av1)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
               }
               if (queue_family->queue_flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) {
                  if (pdev->vk.supported_extensions.table.KHR_video_encode_h264)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
                  if (pdev->vk.supported_extensions.table.KHR_video_encode_h265)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
                  if (pdev->vk.supported_extensions.table.KHR_video_encode_av1)
                     p->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
               }
               break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR: {
               VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *prop =
                  (VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *)ext;
               prop->optimalImageTransferGranularity = (VkExtent3D){ 1, 1, 1, };
               break;
            }

            default:
               vk_debug_ignored_stype(sType);
               break;
            }
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetPhysicalDeviceMultisamplePropertiesEXT(
   VkPhysicalDevice physicalDevice,
   VkSampleCountFlagBits samples,
   VkMultisamplePropertiesEXT *pMultisampleProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);

   if (samples & pdev->vk.properties.sampleLocationSampleCounts) {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){1, 1};
   } else {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){0, 0};
   }
}

VkExtent2D
nvk_max_shading_rate(const struct nvk_physical_device *pdev,
                     VkSampleCountFlagBits samples)
{
   const struct nil_Extent4D_Samples px_extent_sa =
      nil_px_extent_sa(nil_choose_sample_layout(samples));

   assert(px_extent_sa.width <= 4);
   assert(px_extent_sa.height <= 4);
   assert(px_extent_sa.depth == 1);
   assert(px_extent_sa.array_len == 1);

   return (VkExtent2D) {
      .width = 4 / px_extent_sa.width,
      .height = 4 / px_extent_sa.height,
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceFragmentShadingRatesKHR(
   VkPhysicalDevice physicalDevice,
   uint32_t *pFragmentShadingRateCount,
   VkPhysicalDeviceFragmentShadingRateKHR *pFragmentShadingRates)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkPhysicalDeviceFragmentShadingRateKHR, out,
                          pFragmentShadingRates, pFragmentShadingRateCount);


   /* From the Vulkan 1.3.297 spec:
    *
    *    "The returned array of fragment shading rates must be ordered from
    *    largest fragmentSize.width value to smallest, and each set of
    *    fragment shading rates with the same fragmentSize.width value must be
    *    ordered from largest fragmentSize.height to smallest. Any two entries
    *    in the array must not have the same fragmentSize values."
    */
   VkExtent2D shading_rates[] = {
      { 4, 4 },
      { 4, 2 },
      { 2, 4 },
      { 2, 2 },
      { 2, 1 },
      { 1, 2 },
      { 1, 1 },
   };

   for (uint32_t i = 0; i < ARRAY_SIZE(shading_rates); i++) {
      vk_outarray_append_typed(VkPhysicalDeviceFragmentShadingRateKHR, &out, p) {
         p->fragmentSize = shading_rates[i];
         if (shading_rates[i].width == 1 && shading_rates[i].height == 1) {
            /* The Vulkan spec requires us to set ~0 for 1x1. */
            p->sampleCounts = ~0;
         } else {
            for (uint32_t samples = 1; samples <= 16; samples <<= 1) {
               VkExtent2D max_rate = nvk_max_shading_rate(pdev, samples);
               if (shading_rates[i].width > max_rate.width ||
                   shading_rates[i].height > max_rate.height)
                  break;

               p->sampleCounts |= samples;
            }
         }
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
                                                    VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out, pProperties, pPropertyCount);

   if (pdev->info.cls_compute < VOLTA_COMPUTE_A)
      return VK_SUCCESS;

   if (pdev->info.cls_compute >= TURING_COMPUTE_A) {
      for (int use_result_f32 = 0; use_result_f32 < 2; use_result_f32++) {
         const VkComponentTypeKHR input_type_cd = use_result_f32 ? VK_COMPONENT_TYPE_FLOAT32_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;

         vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
         {
            *p = (struct VkCooperativeMatrixPropertiesKHR){
               .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
               .MSize = 16,
               .NSize = 16,
               .KSize = 16,
               .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .CType = input_type_cd,
               .ResultType = input_type_cd,
               .saturatingAccumulation = false,
               .scope = VK_SCOPE_SUBGROUP_KHR
            };
         }

         vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
         {
            *p = (struct VkCooperativeMatrixPropertiesKHR){
               .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
               .MSize = 16,
               .NSize = 8,
               .KSize = 16,
               .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .CType = input_type_cd,
               .ResultType = input_type_cd,
               .saturatingAccumulation = false,
               .scope = VK_SCOPE_SUBGROUP_KHR
            };
         }

         vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
         {
            *p = (struct VkCooperativeMatrixPropertiesKHR){
               .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
               .MSize = 16,
               .NSize = 8,
               .KSize = 8,
               .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
               .CType = input_type_cd,
               .ResultType = input_type_cd,
               .saturatingAccumulation = false,
               .scope = VK_SCOPE_SUBGROUP_KHR
            };
         }
      }
   }

   /* IMMA got added with Turing */
   if (pdev->info.cls_compute >= TURING_COMPUTE_A) {
      for (int sat = 0; sat < 2; sat++) {
         for (unsigned is_signed = 0; is_signed < 2; is_signed++) {
            const VkComponentTypeKHR input_type_ab = is_signed ? VK_COMPONENT_TYPE_SINT8_KHR  : VK_COMPONENT_TYPE_UINT8_KHR;
            const VkComponentTypeKHR result_type   = is_signed ? VK_COMPONENT_TYPE_SINT32_KHR : VK_COMPONENT_TYPE_UINT32_KHR;

            /* we don't have hw support for uint32, so we can't saturate on C or D */
            if (result_type == VK_COMPONENT_TYPE_UINT32_KHR && sat)
               continue;

            vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
            {
               *p = (struct VkCooperativeMatrixPropertiesKHR){
                  .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                  .MSize = 16,
                  .NSize = 16,
                  .KSize = 32,
                  .AType = input_type_ab,
                  .BType = input_type_ab,
                  .CType = result_type,
                  .ResultType = result_type,
                  .saturatingAccumulation = sat,
                  .scope = VK_SCOPE_SUBGROUP_KHR
               };
            }

            vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
            {
               *p = (struct VkCooperativeMatrixPropertiesKHR){
                  .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                  .MSize = 16,
                  .NSize = 8,
                  .KSize = 32,
                  .AType = input_type_ab,
                  .BType = input_type_ab,
                  .CType = result_type,
                  .ResultType = result_type,
                  .saturatingAccumulation = sat,
                  .scope = VK_SCOPE_SUBGROUP_KHR
               };
            }

            if (pdev->info.cls_compute >= AMPERE_COMPUTE_A) {
               vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
               {
                  *p = (struct VkCooperativeMatrixPropertiesKHR){
                     .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                     .MSize = 16,
                     .NSize = 8,
                     .KSize = 16,
                     .AType = input_type_ab,
                     .BType = input_type_ab,
                     .CType = result_type,
                     .ResultType = result_type,
                     .saturatingAccumulation = sat,
                     .scope = VK_SCOPE_SUBGROUP_KHR
                  };
               }
            }

            if (pdev->info.cls_compute < BLACKWELL_COMPUTE_A) {
               vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p)
               {
                  *p = (struct VkCooperativeMatrixPropertiesKHR){
                     .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                     .MSize = 8,
                     .NSize = 8,
                     .KSize = 16,
                     .AType = input_type_ab,
                     .BType = input_type_ab,
                     .CType = result_type,
                     .ResultType = result_type,
                     .saturatingAccumulation = sat,
                  .scope = VK_SCOPE_SUBGROUP_KHR
                  };
               }
            }
         }
      }
      /* FP8 fragments require a different lane layout from FP16 MMA. */
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(
   VkPhysicalDevice physicalDevice,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixFlexibleDimensionsPropertiesNV *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixFlexibleDimensionsPropertiesNV, out,
                          pProperties, pPropertyCount);

   if (pdev->info.cls_eng3d >= TURING_A) {
      static const struct {
         VkScopeKHR scope;
         uint32_t workgroup_invocations;
      } scopes[] = {
         { VK_SCOPE_SUBGROUP_KHR, 32 },
         { VK_SCOPE_WORKGROUP_KHR, 64 },
         { VK_SCOPE_WORKGROUP_KHR, 128 },
         { VK_SCOPE_WORKGROUP_KHR, 256 },
      };
      const VkComponentTypeKHR res_types[2] = {
         VK_COMPONENT_TYPE_FLOAT16_KHR,
         VK_COMPONENT_TYPE_FLOAT32_KHR,
      };
      for (unsigned s = 0; s < ARRAY_SIZE(scopes); s++) {
         for (unsigned i = 0; i < 2; i++) {
            vk_outarray_append_typed(VkCooperativeMatrixFlexibleDimensionsPropertiesNV, &out, p) {
               *p = (VkCooperativeMatrixFlexibleDimensionsPropertiesNV) {
                  .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV,
                  .MGranularity = 16,
                  .NGranularity = 8,
                  .KGranularity = 16,
                  .AType = VK_COMPONENT_TYPE_FLOAT16_KHR,
                  .BType = VK_COMPONENT_TYPE_FLOAT16_KHR,
                  .CType = res_types[i],
                  .ResultType = res_types[i],
                  .saturatingAccumulation = VK_FALSE,
                  .scope = scopes[s].scope,
                  .workgroupInvocations = scopes[s].workgroup_invocations,
               };
            }
         }
         vk_outarray_append_typed(VkCooperativeMatrixFlexibleDimensionsPropertiesNV, &out, p) {
            *p = (VkCooperativeMatrixFlexibleDimensionsPropertiesNV) {
               .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV,
               .MGranularity = 16,
               .NGranularity = 8,
               .KGranularity = 32,
               .AType = VK_COMPONENT_TYPE_SINT8_KHR,
               .BType = VK_COMPONENT_TYPE_SINT8_KHR,
               .CType = VK_COMPONENT_TYPE_SINT32_KHR,
               .ResultType = VK_COMPONENT_TYPE_SINT32_KHR,
               .saturatingAccumulation = VK_FALSE,
               .scope = scopes[s].scope,
               .workgroupInvocations = scopes[s].workgroup_invocations,
            };
         }
      }
      /* FP8 fragments require a different lane layout from FP16 MMA. */
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceCooperativeMatrixProperties2EXT(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceCooperativeMatrixInfo2EXT *pCooperativeMatrixInfo,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixProperties2EXT *pProperties)
{
   /* Only subgroup scope is implemented. invocations applies to
    * workgroup scope only. NVK subgroups have 32 invocations. */
   if (pCooperativeMatrixInfo && pCooperativeMatrixInfo->subgroupSize &&
       pCooperativeMatrixInfo->subgroupSize != 32) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   uint32_t base_count = 0;
   nvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &base_count, NULL);
   VkCooperativeMatrixPropertiesKHR *base = NULL;
   if (base_count > 0) {
      base = calloc(base_count, sizeof(*base));
      if (!base)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      for (uint32_t i = 0; i < base_count; i++)
         base[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
      nvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &base_count, base);
   }
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixProperties2EXT, out, pProperties, pPropertyCount);
   bool want_sat = pCooperativeMatrixInfo &&
                   (pCooperativeMatrixInfo->flags & VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT);
   for (uint32_t i = 0; i < base_count; i++) {
      if (pCooperativeMatrixInfo && pCooperativeMatrixInfo->scope != base[i].scope)
         continue;
      if (want_sat != (bool)base[i].saturatingAccumulation)
         continue;
      vk_outarray_append_typed(VkCooperativeMatrixProperties2EXT, &out, p) {
         p->MGranularity = base[i].MSize;
         p->NGranularity = base[i].NSize;
         p->KGranularity = base[i].KSize;
         p->AType = base[i].AType;
         p->BType = base[i].BType;
         p->CType = base[i].CType;
         p->ResultType = base[i].ResultType;
      }
   }
   free(base);
   return vk_outarray_status(&out);
}
