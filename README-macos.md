# Mesa NVK for macOS Apple Silicon (`mesa-nvk-macos`) — Archived

> [!IMPORTANT]
> **Archived Repository:** `mesa-nvk-macos` is retired and no longer used by the NVGPU macOS eGPU stack.
> - **Windows DX11 / DX12 / Vulkan Gaming, Hardware Ray Tracing & DLSS 4:** Run via **[`nvidia-linux-icd`](https://github.com/roman01la/nvidia-linux-icd)** (`nv-vm` + official NVIDIA `620.85.02` ARM64 ICD + native ARM64 VKD3D-Proton 3.2) and **[`win-stack`](https://github.com/roman01la/win-stack)**.
> - **CUDA 13, PyTorch, Triton, ComfyUI, vLLM & Bare-Metal `sm_120` Compute:** Run via **[`nvidia-linux-icd`](https://github.com/roman01la/nvidia-linux-icd)** (`nv-vm --compute` + universal `libcuda.dylib`) and **[`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext)** (`libcudart.dylib` / `libcublas.dylib` / `cuBLASLt` over `nvgpu-brokerd`).
> - **Full Setup Guide & `.pkg` Installer:** See **[`nvgpu-apple-kext/README.md`](https://github.com/roman01la/nvgpu-apple-kext#readme)** and **[`nvgpu-installer`](https://github.com/roman01la/nvgpu-installer/releases/latest)**.

Fork of Mesa 27.0-devel adding a native macOS Apple Silicon backend (`nvkmd/nvgpu/`) to **NVK** (the open-source NVIDIA Vulkan 1.4 driver) backed by [`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext). Part of the five-repo Apple Silicon RTX 5070 eGPU stack alongside [`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext), [`nvidia-linux-icd`](https://github.com/roman01la/nvidia-linux-icd), [`win-stack`](https://github.com/roman01la/win-stack), and [`nvgpu-installer`](https://github.com/roman01la/nvgpu-installer) (powering native macOS ARM64/Universal Vulkan applications via `nvgpu-brokerd` / `nvgpu run -- ./app`, while Windows Steam/DX11/DX12 gaming defaults to `nvidia-linux-d3d12` in `nv-vm`).

Verified on an **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, `sm_120`, 12 GB GDDR7)** connected over USB4 / PCIe Gen4 x4 on macOS 15.6 Apple Silicon.

## Key Additions Over Upstream Mesa

* **macOS NVGPU KMD Backend (`src/nouveau/vulkan/nvkmd/nvgpu/`):**
  * Bridges NVK directly to `libnvgpu_compute.dylib` (and `nvgpu-brokerd` for multi-process Vulkan sharing) without Linux DRM/libdrm.
  * Live GART accounting includes a contiguous range estimate. The backing DART GART cap is **1,920 MiB** (with a **1,728 MiB** fallback host-visible heap when `NVK_VRAM_SHADOW_GART=0`). With `NVGPUDirect.kext` v1.2.4, BAR1 dynamically resizes up to a **4 GiB split ReBAR** multi-PD0 pool (`NVGPU_REBAR_MB`, falling back to a 256 MiB BAR1 aperture), paired with Apple Silicon `Device-GRE` unaligned BAR1 emulation and `>= 16 KiB` BAR1 client shadowing; remote BAR1 is enabled by default (`NVGPU_REMOTE_BAR1=0` or `NVGPU_NO_BAR1=1` to disable — an auxiliary client crash can reset the shared GPU).
  * **VRAM-backed host-shadowed `HOST_VISIBLE` overflow & hot VB/IB auto-promoter:** Enabled by default (`NVK_VRAM_SHADOW_GART=0` kill-switch), advertising up to **6 GiB** (half VRAM, min 2 GiB) for `UPLOAD` heaps via `64 KiB × 2` (`128 KiB`) Mach `EXC_BAD_ACCESS` dirty-page tracking, SIMD zero-pass-2 diffing, coalesced gap-tolerant `mprotect` (`NVK_SHADOW_MPROTECT_GAP_KB`, default `1024`), and `COPY5` sync on `vkQueueSubmit`, while `HOST_CACHED` (`READBACK`) and WSI buffers stay in zero-copy DART GART. Hot vertex/index/BDA buffers auto-promote into GDDR7 VRAM (`2 GiB` budget / `1 GiB` reserve).
  * **2 MiB & 64 KiB MMU big pages + VA cache:** `>= 2 MiB` and `>= 64 KiB` VRAM, BAR1, and VRAM-shadow allocations use Blackwell big-page PDEs/PTEs with segregated small-VA caching (`NVK_VA_CACHE`).
  * **VRAM descriptor tables, command/push uploads & Rosetta 2 submit optimizations:** TIC/TSC descriptor tables, `VkDescriptorPool` storage (flushed in coalesced 1 KiB chunks, `NVK_VRAM_DESC_COALESCE=0`), and command/push buffers (`NVK_CMD_UPLOAD_VRAM`, `NVK_CMD_PUSH_VRAM`) reside in GDDR7 VRAM with a compact 1,024 B compute root descriptor (`NVK_OPT_COMPACT_CS_ROOT`), barrier deduplication (`NVK_OPT_BARRIER_FAST`), per-submit lazy TIC/TSC/SKED invalidation (`NVK_OPT_LAZY_CB_INV=0` kill-switch), and combined `COPY5 + GR0` shared-memory submit-ring batching (`NVGPU_BATCH_SUBMIT_RING=0` kill-switch). Both `dev->upload` and the private WSI blit queue pass `NVKMD_ENGINE_NO_L2_COH` to skip redundant L2 coherency ops.
* **Window System Integration:**
  * Metal WSI compresses frames to **YCoCg422** (8-bit and 10-bit) into a coherent (`PCF=0x19`) host staging buffer over a private **dedicated `COPY4` (`et=13`, `pce=0x3`)** async WSI blit queue (`NVGPU_WSI_DEDICATED_CE=0` to share `COPY5`), paired with a triple-buffered async `CAMetalLayer` present worker and persistent per-image `MTLBuffer` caching. Frame submission rates do not measure scanout.
  * HDMI/DisplayPort probing is diagnostic only. Direct scanout and VRR are unavailable. The macOS ICD omits both KHR display instance extensions.
* **Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`):**
  * On RTX 5070 (`GB205`, `sm_120`), **PLOC SAH static BLAS building** and **hardware 4th-gen Blackwell TTU ray traversal + HW culling** (with TTU traversal stack depth raised to 31 levels) are enabled by default (`NVK_GB205_TTU=0` falls back to shader traversal), wired through `nvk-shaderd` and `NVK_COMPILER_SHA`. NVK uses a monolithic ray pipeline with recursion capped at four levels. Serialization, relocation, property queries and hit/miss dispatch have live regression coverage. Updates can rebuild. Compact copies may retain full size and stack storage is compiler allocated.
  * The DX12 fixture queries the reported ray tracing tier. DXR workloads require separate validation.
  * Opacity micromaps and invocation reordering are withheld. Mixed subdivision traversal, preserved hit objects and hardware reordering remain incomplete.
* **NAK Blackwell (`sm_120`) Compiler Optimizations:**
  * Coordinated prepass + register-allocation GPR occupancy caps on `SM >= 100` (`NAK_CS_MAX_GPRS=128`, `NAK_FS_MAX_GPRS=128`, upper bound `200`, `=0` kill-switches) keep local spills L1-resident while doubling SM occupancy on high-register UE5 shaders, alongside SM120 latency/dependency scheduling fixes, `opt_copy_cse`, and SM instruction-cache invalidation on shader uploads.
* **Modern Gaming, ML & Latency Extensions:**
  * Optical flow uses compute with external hints, cost output and quality presets. Scalar FP8 is separate from cooperative matrices. FP8 matrix shapes and incomplete operations are withheld.
  * `NVK_EXPERIMENTAL=low_latency` enables experimental present-ID correlated queue timestamps. Boost is unsupported. `nvk_cubin.c` adds PTX JIT `sm_120` compilation and disk caching (`NVK_CUBIN_CACHE_DIR`, `NVK_PTXJIT_CMD`) for real DLSS titles (proprietary NGX/DLSS DLLs must be supplied by the user).
* **Hardware Video (`NVDEC0`):**
  * H.264 is the default. `NVK_EXPERIMENTAL=video` adds experimental HEVC decode. AV1 decode and all encode codecs are withheld on macOS pending successful output validation. `-Dvideo-codecs=all` controls compilation only.
* **Universal (`arm64` + `x86_64`) Binary Support & `nvk-shaderd`:**
  * Cross-compiles both `arm64` (native macOS Vulkan apps) and `x86_64` (Rosetta 2 Wine / DXVK / VKD3D-Proton) slices into a single Universal `libvulkan_nouveau.dylib`, paired with the native `arm64` **`nvk-shaderd`** single-RPC SPIR-V-to-SASS compiler offload daemon (with `NVK_COMPILER_SHA` cache-key matching).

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
ninja -C build-macos src/compiler/clc/mesa_clc src/compiler/spirv/vtn_bindgen2 src/nouveau/vulkan/libvulkan_nouveau.dylib src/nouveau/vulkan/nvk-shaderd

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
codesign --force --sign - --timestamp=none build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib build-macos/src/nouveau/vulkan/nvk-shaderd
```

## Using the Driver

Point the Vulkan loader at the generated ICD JSON:

```bash
export VK_ICD_FILENAMES="$PWD/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json"
vulkaninfo --summary
```

## Verification

Vulkan 1.4 is the API target. The macOS backend reports a zero conformance version pending CTS validation. Rebuild clients and broker together for protocol v3.

```sh
python3 bin/nvk_gpu_timing_test.py
python3 src/nouveau/compiler/tests/run_nvk_refit.py
python3 src/nouveau/compiler/tests/run_nvk_ttu.py
for dir in build-macos build-macos-x86_64; do
  python3 src/nouveau/compiler/tests/run_nak_fp8.py "$dir"
  python3 src/nouveau/vulkan/tests/run_flow_latency_test.py "$dir" --shader
  python3 src/nouveau/vulkan/tests/run_video_record_test.py "$dir"
done
make -C ../nvgpu-apple-kext/compute verify-build verify-host
../nvgpu-apple-kext/compute/tests/run_vulkan.sh
```

## License

Mesa is licensed under the MIT License (and component licenses listed in [docs/license.rst](docs/license.rst)). All new macOS NVK files are MIT-licensed (`SPDX-License-Identifier: MIT`).
