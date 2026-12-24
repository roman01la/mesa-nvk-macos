/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "wsi_common_metal_layer.h"

#include "vk_format.h"

#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#import <objc/message.h>

void
wsi_metal_layer_size(const CAMetalLayer *metal_layer,
   uint32_t *width, uint32_t *height)
{
   @autoreleasepool {
      /* The reason why "drawableSize" is not being used here because it will
       * only return non-zero values if there has actually been any kind of
       * drawable allocated (acquired). Without this we also run into crashes
       * in KosmicKrisp. Initializing the CAMetalLayer with a NSView with
       * a frame does not create the drawable. Due to this, we fail/crash
       * tests in the following Vulkan CTS test family:
       * dEQP-VK.wsi.metal.surface.*
       *
       * There are 2 possible ways to fix this:
       * 1. The one implemented.
       * 2. Return the special value allowed by the spec to state that we will
       *    actually give it a value once the swapchain is created
       *    https://docs.vulkan.org/refpages/latest/refpages/source/VkSurfaceCapabilitiesKHR.html
       */
      CGSize size = metal_layer.bounds.size;
      CGFloat scaleFactor = metal_layer.contentsScale;
      size.width *= scaleFactor;
      size.height *= scaleFactor;

      if (width)
         *width = size.width;
      if (height)
         *height = size.height;
   }
}

static VkResult
get_mtl_pixel_format(VkFormat format, MTLPixelFormat *metal_format)
{
   switch (format) {
      case VK_FORMAT_B8G8R8A8_SRGB:
         *metal_format = MTLPixelFormatBGRA8Unorm_sRGB;
         break;
      case VK_FORMAT_B8G8R8A8_UNORM:
         *metal_format = MTLPixelFormatBGRA8Unorm;
         break;
      case VK_FORMAT_R16G16B16A16_SFLOAT:
         *metal_format = MTLPixelFormatRGBA16Float;
         break;
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
         *metal_format = MTLPixelFormatRGB10A2Unorm;
         break;
      case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
         *metal_format = MTLPixelFormatBGR10A2Unorm;
         break;
      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   return VK_SUCCESS;
}

static VkResult
get_color_space_info(VkColorSpaceKHR color_space, CGColorSpaceRef *cg_color_space,
                     bool *wants_edr)
{
   CFStringRef color_space_name;
   switch (color_space) {
      case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
         color_space_name = kCGColorSpaceSRGB;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceDisplayP3;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
         color_space_name = kCGColorSpaceExtendedLinearSRGB;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
         color_space_name = kCGColorSpaceLinearDisplayP3;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceDCIP3;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceITUR_709;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
         color_space_name = kCGColorSpaceLinearITUR_2020;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_HDR10_ST2084_EXT:
         color_space_name = kCGColorSpaceITUR_2100_PQ;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_HDR10_HLG_EXT:
         color_space_name = kCGColorSpaceITUR_2100_HLG;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceAdobeRGB1998;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_PASS_THROUGH_EXT:
         color_space_name = nil;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceExtendedSRGB;
         *wants_edr = true;
         break;
      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (color_space_name) {
      *cg_color_space = CGColorSpaceCreateWithName(color_space_name);
   } else {
      *cg_color_space = nil;
   }

   return VK_SUCCESS;
}

void
wsi_metal_layer_set_immediate(const CAMetalLayer *metal_layer,
                              bool enable_immediate)
{
   metal_layer.displaySyncEnabled = !enable_immediate;
}

VkResult
wsi_metal_layer_configure(const CAMetalLayer *metal_layer,
   uint32_t width, uint32_t height, uint32_t image_count,
   VkFormat format, VkColorSpaceKHR color_space,
   bool enable_opaque, bool enable_immediate, bool framebuffer_only)
{
   @autoreleasepool {
      MTLPixelFormat metal_format;
      VkResult result = get_mtl_pixel_format(format, &metal_format);
      if (result != VK_SUCCESS)
         return result;

      CGColorSpaceRef cg_color_space;
      bool wants_edr;
      result = get_color_space_info(color_space, &cg_color_space, &wants_edr);
      if (result != VK_SUCCESS)
         return result;

      if (metal_layer.device == nil)
         metal_layer.device = metal_layer.preferredDevice;

      /* So acquire timeout works */
      metal_layer.allowsNextDrawableTimeout = YES;
      metal_layer.framebufferOnly = framebuffer_only;

      metal_layer.maximumDrawableCount = image_count;
      metal_layer.drawableSize = (CGSize){.width = width, .height = height};
      metal_layer.opaque = enable_opaque;
      metal_layer.displaySyncEnabled = !enable_immediate;
      metal_layer.pixelFormat = metal_format;

      metal_layer.colorspace = cg_color_space;
      metal_layer.wantsExtendedDynamicRangeContent =
         wants_edr && (vk_format_is_float(format) ||
                       format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                       format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
      /* Needs release: https://github.com/KhronosGroup/MoltenVK/issues/940 */
      CGColorSpaceRelease(cg_color_space);
   }

   return VK_SUCCESS;
}

/* Note: HDR data is in big endian */
struct cie1931xy {
   uint16_t x;
   uint16_t y;
} __attribute__((packed));
static_assert(sizeof(struct cie1931xy) == 4, "cie1931xy must be 4 bytes");

struct mastering_display_color_volume {
   struct cie1931xy display_primaries[3];
   struct cie1931xy white_point;
   uint32_t max_display_mastering_luminance;
   uint32_t min_display_mastering_luminance;
} __attribute__((packed));
static_assert(sizeof(struct mastering_display_color_volume) == 24,
              "mastering_display_color_volume must be 24 bytes");

struct content_light_level_info {
   uint16_t max_content_light_level;
   uint16_t max_pic_average_light_level;
} __attribute__((packed));
static_assert(sizeof(struct content_light_level_info) == 4,
              "content_light_level_info must be 4 bytes");

static inline uint16_t
chromaticity_to_cie1931(float value)
{
   /* 1 unit = 0.00002 */
   return __builtin_bswap16((uint16_t)(value * 50000.0f));
}

static inline struct cie1931xy
vk_xy_color_ext_to_cie1931xy(VkXYColorEXT xy)
{
   return (struct cie1931xy){
      .x = chromaticity_to_cie1931(xy.x),
      .y = chromaticity_to_cie1931(xy.y),
   };
}

static inline uint32_t
nits_to_mastering_luminance(float nits)
{
   /* 1 unit = 0.0001 nits */
   return __builtin_bswap32((uint32_t)(nits * 10000.0f));
}

static inline uint16_t
nits_to_light_level(float nits)
{
   return __builtin_bswap16((uint16_t)nits);
}

void
wsi_metal_layer_set_hdr_metadata(const CAMetalLayer *metal_layer,
                                 const VkHdrMetadataEXT *metadata)
{
   /* Convert to HDR10 metadata. Apple does not provide structures for this,
    * so we roll our own based on the spec. */
   struct mastering_display_color_volume color_volume = {
       .display_primaries[0] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryGreen),
       .display_primaries[1] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryBlue),
       .display_primaries[2] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryRed),
       .white_point = vk_xy_color_ext_to_cie1931xy(metadata->whitePoint),
       .max_display_mastering_luminance = nits_to_mastering_luminance(metadata->maxLuminance),
       .min_display_mastering_luminance = nits_to_mastering_luminance(metadata->minLuminance),
   };
   struct content_light_level_info light_level = {
       .max_content_light_level = nits_to_light_level(metadata->maxContentLightLevel),
       .max_pic_average_light_level = nits_to_light_level(metadata->maxFrameAverageLightLevel),
   };

   @autoreleasepool {
      NSData* display_info = [NSData dataWithBytesNoCopy:&color_volume
                                                  length:sizeof(color_volume)
                                            freeWhenDone:false];
      NSData* content_info = [NSData dataWithBytesNoCopy:&light_level
                                                  length:sizeof(light_level)
                                            freeWhenDone:false];
      CAEDRMetadata* edr_metadata = [CAEDRMetadata HDR10MetadataWithDisplayInfo:display_info
                                                                    contentInfo:content_info
                                                             opticalOutputScale:1];
      metal_layer.EDRMetadata = edr_metadata;
   }
}

CAMetalDrawable *
wsi_metal_layer_acquire_drawable(const CAMetalLayer *metal_layer)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [metal_layer nextDrawable];
      return (CAMetalDrawable *)[drawable retain];
   }
}

void
wsi_metal_release_drawable(CAMetalDrawable *drawable_ptr)
{
   [(id<CAMetalDrawable>)drawable_ptr release];
}

void
wsi_metal_layer_add_presented_handler(CAMetalDrawable *drawable_ptr,
                                      void (*presented_handler)(void *, uint64_t, uint64_t),
                                      void *present_info_ptr, uint64_t present_id)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)drawable_ptr;
      [drawable addPresentedHandler: ^(id<MTLDrawable> mtlDrwbl) {
         struct timespec ts;
         clock_gettime(CLOCK_MONOTONIC, &ts);
         uint64_t mono_now_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
         double ca_now = CACurrentMediaTime();
         double ca_pres = mtlDrwbl.presentedTime;
         uint64_t pres_ns = mono_now_ns;
         if (ca_pres > 0.0 && ca_now > 0.0) {
            double delta_ns = (ca_pres - ca_now) * 1e9;
            if (delta_ns > -1e9 && delta_ns < 1e9) {
               int64_t adj = (int64_t)mono_now_ns + (int64_t)delta_ns;
               if (adj > 0) pres_ns = (uint64_t)adj;
            }
         }
         presented_handler(present_info_ptr, present_id, pres_ns);
      }];
   }
}

uint64_t
wsi_metal_layer_get_refresh_period_ns(const CAMetalLayer *metal_layer)
{
   (void)metal_layer;
   @autoreleasepool {
      Class ns_screen = NSClassFromString(@"NSScreen");
      if (ns_screen && [ns_screen respondsToSelector:@selector(mainScreen)]) {
         id screen = ((id (*)(id, SEL))objc_msgSend)(ns_screen, @selector(mainScreen));
         if (screen && [screen respondsToSelector:@selector(maximumFramesPerSecond)]) {
            NSInteger fps = ((NSInteger (*)(id, SEL))objc_msgSend)(screen, @selector(maximumFramesPerSecond));
            if (fps >= 24 && fps <= 1000)
               return 1000000000ULL / (uint64_t)fps;
         }
      }
   }
   return 8333333ULL; /* 120 Hz ProMotion fallback */
}

struct wsi_metal_layer_blit_context {
   id<MTLDevice> device;
   id<MTLCommandQueue> commandQueue;
   id<MTLLibrary> unpackLib;
   id<MTLFunction> unpackVS;
   id<MTLFunction> unpackFS;
   id<MTLRenderPipelineState> unpackPSO[4];
   MTLPixelFormat unpackFmt[4];
   uint32_t unpackPSOCount;
};

static const char *k_wsi_ycocg422_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct VSOut { float4 pos [[position]]; };\n"
   "vertex VSOut ycocg_vs(uint vid [[vertex_id]]) {\n"
   "   VSOut o;\n"
   "   float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);\n"
   "   o.pos = float4(p, 0.0f, 1.0f);\n"
   "   return o;\n"
   "}\n"
   "static inline float srgb_to_linear(float c) {\n"
   "   return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);\n"
   "}\n"
   "fragment float4 ycocg_fs(VSOut in [[stage_in]],\n"
   "                         device const uint *packed [[buffer(0)]],\n"
   "                         constant uint4 &params [[buffer(1)]]) {\n"
   "   uint x = min(uint(in.pos.x), params.x - 1u);\n"
   "   uint y = min(uint(in.pos.y), params.y - 1u);\n"
   "   uint w = packed[y * params.z + (x >> 1u)];\n"
   "   int Y  = int((w >> ((x & 1u) != 0u ? 8u : 0u)) & 0xFFu);\n"
   "   int Co = (int((w >> 16u) & 0xFFu) - 128) << 1;\n"
   "   int Cg = (int((w >> 24u) & 0xFFu) - 128) << 1;\n"
   "   int t  = Y - (Cg >> 1);\n"
   "   int b  = t - (Co >> 1);\n"
   "   int r  = b + Co;\n"
   "   int g  = Cg + t;\n"
   "   float3 rgb = float3(clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255)) * (1.0f / 255.0f);\n"
   "   if (params.w != 0u)\n"
   "      rgb = float3(srgb_to_linear(rgb.r), srgb_to_linear(rgb.g), srgb_to_linear(rgb.b));\n"
   "   return float4(rgb, 1.0f);\n"
   "}\n";

static id<MTLRenderPipelineState>
wsi_metal_get_unpack_pso(struct wsi_metal_layer_blit_context *ctx, MTLPixelFormat fmt)
{
   for (uint32_t i = 0; i < ctx->unpackPSOCount; i++) {
      if (ctx->unpackFmt[i] == fmt)
         return ctx->unpackPSO[i];
   }
   if (!ctx->unpackVS || !ctx->unpackFS || ctx->unpackPSOCount >= 4)
      return nil;

   MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
   desc.vertexFunction = ctx->unpackVS;
   desc.fragmentFunction = ctx->unpackFS;
   desc.colorAttachments[0].pixelFormat = fmt;
   NSError *err = nil;
   id<MTLRenderPipelineState> pso = [ctx->device newRenderPipelineStateWithDescriptor:desc error:&err];
   [desc release];
   if (!pso) {
      if (err)
         NSLog(@"[wsi-metal] Failed to build YCoCg422 unpack PSO (fmt=%lu): %@", (unsigned long)fmt, err);
      return nil;
   }
   uint32_t idx = ctx->unpackPSOCount++;
   ctx->unpackFmt[idx] = fmt;
   ctx->unpackPSO[idx] = pso;
   return pso;
}

struct wsi_metal_layer_blit_context *
wsi_create_metal_layer_blit_context()
{
   @autoreleasepool {
      struct wsi_metal_layer_blit_context *context = malloc(sizeof(struct wsi_metal_layer_blit_context));
      memset((void*)context, 0, sizeof(*context));

      context->device = MTLCreateSystemDefaultDevice();
      context->commandQueue = [context->device newCommandQueue];
      if (context->device) {
         NSError *err = nil;
         NSString *src = [NSString stringWithUTF8String:k_wsi_ycocg422_msl];
         context->unpackLib = [context->device newLibraryWithSource:src options:nil error:&err];
         if (context->unpackLib) {
            context->unpackVS = [context->unpackLib newFunctionWithName:@"ycocg_vs"];
            context->unpackFS = [context->unpackLib newFunctionWithName:@"ycocg_fs"];
         } else if (err) {
            NSLog(@"[wsi-metal] Failed to compile YCoCg422 MSL library: %@", err);
         }
      }

      return context;
   }
}

void
wsi_destroy_metal_layer_blit_context(struct wsi_metal_layer_blit_context *context)
{
   for (uint32_t i = 0; i < context->unpackPSOCount; i++) {
      [context->unpackPSO[i] release];
      context->unpackPSO[i] = nil;
   }
   [context->unpackFS release];
   [context->unpackVS release];
   [context->unpackLib release];
   [context->commandQueue release];
   [context->device release];
   context->device = nil;
   context->commandQueue = nil;
   free(context);
}

void *
wsi_metal_layer_create_buffer(struct wsi_metal_layer_blit_context *context,
   void *buffer, uint32_t height, uint32_t row_pitch)
{
   if (!context || !context->device || !buffer || height == 0 || row_pitch == 0)
      return NULL;

   @autoreleasepool {
      NSUInteger image_size = (NSUInteger)height * (NSUInteger)row_pitch;
      /* Apple Silicon MTLDevice newBufferWithBytesNoCopy requires 16 KB page-aligned length */
      NSUInteger page_size = (NSUInteger)getpagesize();
      NSUInteger aligned_size = (image_size + page_size - 1UL) & ~(page_size - 1UL);
      id<MTLBuffer> mtl_buf = [context->device newBufferWithBytesNoCopy:buffer
         length:aligned_size
         options:MTLResourceStorageModeShared
         deallocator:nil];
      return (void *)mtl_buf;
   }
}

void
wsi_metal_layer_destroy_buffer(void *mtl_buffer)
{
   if (!mtl_buffer)
      return;

   @autoreleasepool {
      [(id<MTLBuffer>)mtl_buffer release];
   }
}

void
wsi_metal_layer_blit_and_present_ex(struct wsi_metal_layer_blit_context *context,
   CAMetalDrawable **drawable_ptr, void *buffer, void *cached_mtl_buffer,
   uint32_t width, uint32_t height, uint32_t row_pitch,
   bool packed_422, bool is_srgb,
   wsi_metal_blit_complete_cb completed_cb, void *completed_ctx)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [(id<CAMetalDrawable>)*drawable_ptr autorelease];
      *drawable_ptr = nil;

      id<MTLCommandBuffer> commandBuffer = [context->commandQueue commandBuffer];
      if (!commandBuffer) {
         if (completed_cb)
            completed_cb(completed_ctx);
         return;
      }

      NSUInteger image_size = (NSUInteger)height * (NSUInteger)row_pitch;
      id<MTLBuffer> image_buffer = (id<MTLBuffer>)cached_mtl_buffer;
      if (!image_buffer) {
         NSUInteger page_size = (NSUInteger)getpagesize();
         NSUInteger aligned_size = (image_size + page_size - 1UL) & ~(page_size - 1UL);
         image_buffer = [[context->device newBufferWithBytesNoCopy:buffer
            length:aligned_size
            options:MTLResourceStorageModeShared
            deallocator:nil] autorelease];
      }

      if (packed_422 && image_buffer) {
         id<MTLRenderPipelineState> pso =
            wsi_metal_get_unpack_pso(context, drawable.texture.pixelFormat);
         if (pso) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = drawable.texture;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [commandBuffer renderCommandEncoderWithDescriptor:rpd];
            if (renc) {
               uint32_t params[4] = { width, height, row_pitch / 4U, is_srgb ? 1U : 0U };
               [renc setRenderPipelineState:pso];
               [renc setFragmentBuffer:image_buffer offset:0 atIndex:0];
               [renc setFragmentBytes:params length:sizeof(params) atIndex:1];
               [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               [renc endEncoding];
            }
         }
      } else {
         id<MTLBlitCommandEncoder> commandEncoder = [commandBuffer blitCommandEncoder];
         if (commandEncoder && image_buffer) {
            uint32_t copy_w = width < (uint32_t)drawable.texture.width ? width : (uint32_t)drawable.texture.width;
            uint32_t copy_h = height < (uint32_t)drawable.texture.height ? height : (uint32_t)drawable.texture.height;
            [commandEncoder copyFromBuffer:image_buffer
               sourceOffset:0
               sourceBytesPerRow:row_pitch
               sourceBytesPerImage:image_size
               sourceSize:MTLSizeMake(copy_w, copy_h, 1)
               toTexture:drawable.texture
               destinationSlice:0
               destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            [commandEncoder endEncoding];
         } else if (commandEncoder) {
            [commandEncoder endEncoding];
         }
      }

      if (completed_cb) {
         [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            (void)cb;
            completed_cb(completed_ctx);
         }];
      }

      [commandBuffer presentDrawable:drawable];
      [commandBuffer commit];
   }
}

void
wsi_metal_layer_blit_and_present(struct wsi_metal_layer_blit_context *context,
   CAMetalDrawable **drawable_ptr, void *buffer,
   uint32_t width, uint32_t height, uint32_t row_pitch)
{
   wsi_metal_layer_blit_and_present_ex(context, drawable_ptr, buffer, NULL,
      width, height, row_pitch, false, false, NULL, NULL);
}

void
wsi_metal_layer_present(CAMetalDrawable **drawable_ptr)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [(id<CAMetalDrawable>)*drawable_ptr autorelease];
      [drawable present];

      *drawable_ptr = nil;
   }
}

void
wsi_metal_layer_make_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue)
{
/* Metal4 was introduced in macOS26 */
#if defined(MAC_OS_VERSION_26_0) && __MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_VERSION_26_0
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)mtl4_command_queue;
      [queue addResidencySet:metal_layer.residencySet];
      [metal_layer.residencySet requestResidency];
   }
#endif
}

void
wsi_metal_layer_remove_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue)
{
/* Metal4 was introduced in macOS26 */
#if defined(MAC_OS_VERSION_26_0) && __MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_VERSION_26_0
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)mtl4_command_queue;
      [queue removeResidencySet:metal_layer.residencySet];
   }
#endif
}
