# Mesa NVK for macOS Apple Silicon (`mesa-nvk-macos`)

> **Full Setup Guide:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for the complete end-to-end hardware, macOS/Recovery OS, firmware, Mesa NVK, and Windows gaming setup guide.

Fork of Mesa 27.0-devel adding a native macOS Apple Silicon backend (`nvkmd/nvgpu/`) to **NVK** (the open-source NVIDIA Vulkan 1.4 driver) backed by [`nvgpu-apple-kext`](https://github.com/roman01la/nvgpu-apple-kext).

Verified on an **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, `sm_120`, 12 GB GDDR7)** connected over USB4 / PCIe Gen4 x4 on macOS 15.6 Apple Silicon.

## Key Additions Over Upstream Mesa

* **macOS NVGPU KMD Backend (`src/nouveau/vulkan/nvkmd/nvgpu/`):**
  * Bridges NVK directly to `libnvgpu_compute.dylib` (and `nvgpu-brokerd` for multi-process Vulkan sharing) without Linux DRM/libdrm.
  * Live GART accounting includes a contiguous range estimate. The backing cap is 1,856 MiB and the NVK host heap cap is 1,536 MiB. The 256 MiB BAR1 aperture has a 176 MiB pool. Remote BAR1 requires `NVGPU_REMOTE_BAR1=1`. An auxiliary client crash can reset the shared GPU.
* **Window System Integration:**
  * Metal WSI shares a host buffer and blits into the Metal drawable. Frame submission rates do not measure scanout.
  * HDMI/DisplayPort probing is diagnostic only. Direct scanout and VRR are unavailable. The macOS ICD omits both KHR display instance extensions.
* **Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`):**
  * NVK uses shader traversal and a monolithic ray pipeline. Recursion is capped at four levels. Serialization, relocation, property queries and hit/miss dispatch have live regression coverage. Updates can rebuild. Compact copies may retain full size and stack storage is compiler allocated.
  * The DX12 fixture queries the reported ray tracing tier. DXR workloads require separate validation.
  * Opacity micromaps and invocation reordering are withheld. Mixed subdivision traversal, preserved hit objects and hardware reordering remain incomplete.
* **Modern Gaming, ML & Latency Extensions:**
  * Optical flow uses compute with external hints, cost output and quality presets. Scalar FP8 is separate from cooperative matrices. FP8 matrix shapes and incomplete operations are withheld.
  * `NVK_EXPERIMENTAL=low_latency` enables experimental present-ID correlated queue timestamps. Boost is unsupported. NVX cubin import alone cannot validate DLSS.
* **Hardware Video (`NVDEC0`):**
  * H.264 is the default. `NVK_EXPERIMENTAL=video` adds experimental HEVC decode. AV1 decode and all encode codecs are withheld on macOS pending successful output validation. `-Dvideo-codecs=all` controls compilation only.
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

## Verification

Vulkan 1.4 is the API target. The macOS backend reports a zero conformance version pending CTS validation. Rebuild clients and broker together for protocol v3.

```sh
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
