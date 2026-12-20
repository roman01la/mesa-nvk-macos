# Mesa NVK for macOS Apple Silicon (`mesa-nvk-macos`)

> **Full Setup Guide:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for the complete end-to-end hardware, macOS/Recovery OS, firmware, Mesa NVK, and Windows gaming setup guide.

Fork of Mesa 27.0-devel adding a native macOS Apple Silicon backend (`nvkmd/nvgpu/`) to **NVK** (the open-source NVIDIA Vulkan 1.4 driver) backed by [`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext).

Verified on an **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, `sm_120`, 12 GB GDDR7)** connected over USB4 / PCIe Gen4 x4 on macOS 15.6 Apple Silicon.

## Key Additions Over Upstream Mesa

* **macOS NVGPU KMD Backend (`src/nouveau/vulkan/nvkmd/nvgpu/`):**
  * Bridges NVK directly to `libnvgpu_compute.dylib` (and `nvgpu-brokerd` for multi-process Vulkan sharing) without Linux DRM/libdrm.
  * Supports 57-bit MMU v3 virtual memory, 1 GB DART-pinned GART, 256 MB Write-Combining BAR1 (`DEVICE_LOCAL | HOST_VISIBLE`), GDDR7 color compression, timeline semaphores, and MSI-X non-stall interrupts.
* **Window System Integration:**
  * Zero-copy 16 KB `CAMetalLayer` WSI (`VK_EXT_metal_surface` / `VK_MVK_macos_surface`).
  * Direct GPU HDMI/DisplayPort output via `VK_KHR_display` + `VK_KHR_get_display_properties2` (`nvk_wsi_display.c` → `NV_DISPLAY`).
* **Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`):**
  * Complete BVH build/encode (`src/nouveau/vulkan/bvh/`), ray-query lowering (`nvk_nir_lower_ray_queries.c`), and monolithic SBT ray-tracing pipeline compiler (`nvk_rt_pipeline.c`) with RayGen, ClosestHit, AnyHit, Miss, Intersection, Callable, `shaderRecordEXT`, `VK_KHR_pipeline_library`, and `vkCmdTraceRaysIndirectKHR`.
  * Exposes `VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR` (enabling **DX12 RaytracingTier 1.1 / DXR 1.1** under VKD3D-Proton 3.2).
  * Adds **Opacity Micromap** (`VK_EXT_opacity_micromap`) and **Shader Execution Reordering** (`VK_NV_ray_tracing_invocation_reorder`).
* **Modern Gaming, ML & Latency Extensions:**
  * **Low Latency 2** (`VK_NV_low_latency2`), **DLSS / Cubin binary import** (`VK_NVX_binary_import`), **Optical Flow** (`VK_NV_optical_flow`, compute path with `OFA0` broker channel), **FP8** (`VK_EXT_shader_float8`), and **Cooperative Matrix 2**.
* **Hardware Video (`NVDEC0`):**
  * Vulkan Video H.264 / HEVC / AV1 (`-Dvideo-codecs=all`) wired through Blackwell NVDEC0 (`0xCFB0`).
* **Universal (`arm64` + `x86_64`) Binary Support:**
  * Cross-compiles both `arm64` (native macOS Vulkan apps) and `x86_64` (Rosetta 2 Wine / DXVK / VKD3D-Proton) slices into a single Universal `libvulkan_nouveau.dylib`.

## Prerequisites

1. Clone and build [`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext) as a sibling directory (`../nvgpu-apple-kext`, or pass `-Dnvgpu-kext-dir=/path/to/nvgpu-apple-kext` to Meson):
   ```bash
   git clone https://github.com/roman01la/nvgpu-apple-kext.git
   cd nvgpu-apple-kext && make && make -C compute
   ```
2. Install build tools (Xcode CLT / Xcode, Homebrew `llvm`, `bison`, `zstd`, `spirv-tools`, `glslang`, `vulkan-loader`, Rust + `rustup target add x86_64-apple-darwin` + `bindgen-cli`, and Python `meson`/`ninja`/`mako`/`pyyaml`).

## Building Universal `libvulkan_nouveau.dylib` (`arm64` + `x86_64`)

```bash
export LIBCLANG_PATH="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib"
export SDKROOT="$(xcrun --show-sdk-path)"
export PATH="$PWD/.venv/bin:/opt/homebrew/opt/llvm/bin:/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:$PATH"

# 1. Native macOS arm64 build
meson setup build-macos \
  -Dplatforms=macos \
  -Dgallium-drivers= \
  -Dvulkan-drivers=nouveau \
  -Dglx=disabled -Degl=disabled -Dopengl=false \
  -Dvideo-codecs=all \
  -Dbuildtype=release
ninja -C build-macos src/compiler/clc/mesa_clc src/compiler/spirv/vtn_bindgen2 src/nouveau/vulkan/libvulkan_nouveau.dylib

# 2. Cross-compiled x86_64 build (for Rosetta 2 Wine / DXVK / VKD3D-Proton)
meson setup build-macos-x86_64 \
  --cross-file macos-x86_64.cross \
  --native-file macos-native.ini \
  -Dplatforms=macos \
  -Dgallium-drivers= \
  -Dvulkan-drivers=nouveau \
  -Dglx=disabled -Degl=disabled -Dopengl=false \
  -Dvideo-codecs=all \
  -Dbuildtype=release
# If Meson picked system /usr/bin/bison instead of Homebrew bison:
sed -i '' 's|/usr/bin/bison|/opt/homebrew/opt/bison/bin/bison|g' build-macos-x86_64/build.ninja
ninja -C build-macos-x86_64 src/nouveau/vulkan/libvulkan_nouveau.dylib

# 3. Combine into a Universal dylib and ad-hoc sign
cp build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib build-macos/src/nouveau/vulkan/libvulkan_nouveau.arm64.dylib
lipo -create \
  build-macos/src/nouveau/vulkan/libvulkan_nouveau.arm64.dylib \
  build-macos-x86_64/src/nouveau/vulkan/libvulkan_nouveau.dylib \
  -output build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib
codesign --force --sign - --timestamp=none build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib
```

## Using the Driver

Point the Vulkan loader at the generated ICD JSON:

```bash
export VK_ICD_FILENAMES="$PWD/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json"
vulkaninfo --summary
```

## License

Mesa is licensed under the MIT License (and component licenses listed in [docs/license.rst](docs/license.rst)). All new macOS NVK files are MIT-licensed (`SPDX-License-Identifier: MIT`).
