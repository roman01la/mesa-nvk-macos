# AGENTS.md — mesa-nvk-macos

macOS port of Mesa **NVK + NAK** (`origin: github.com/roman01la/mesa-nvk-macos`) targeting an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU via `nvgpu-brokerd` (from `../nvgpu-apple-kext`).

## Upstream & AI Policy

Mesa is a community of humans. **Do not create merge requests or post comments to [Mesa's upstream GitLab repository](https://gitlab.freedesktop.org/mesa/mesa).** All work here targets this personal macOS NVK fork (`origin`).

Upstream Mesa policy notes for commits intended for Mesa:
- Commits developed with AI must carry `Generated-by: LLM` (or `Assisted-by: LLM`).
- Upstream directories with additional AI restrictions (if ever contributing upstream):
  * [`src/asahi`](https://asahilinux.org/llm-policy/)
  * [`src/gallium/drivers/asahi`](https://asahilinux.org/llm-policy/)
  * [`src/gallium/drivers/nouveau`](https://nouveau.freedesktop.org/Humanity.html)
  * [`src/gallium/drivers/panfrost`](docs/drivers/panfrost.rst)
  * [`src/imagination`](src/imagination/README.md#contribution-policy)
  * [`src/intel/compiler/jay`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/compiler/jay/README.md)
  * [`src/nouveau`](https://nouveau.freedesktop.org/Humanity.html)
  * [`src/panfrost`](docs/drivers/panfrost.rst)
  * [`src/poly`](docs/drivers/panfrost.rst)

## Key Directories

| Path | Description |
| --- | --- |
| `src/nouveau/vulkan/` | NVK Vulkan 1.4 driver — macOS `CAMetalLayer` WSI, `nvkmd_nvgpu_*` backend to `nvgpu-brokerd`, RT pipelines/OMM/SER, DLSS cubin/NVX, optical flow, Vulkan Video (NVDEC/NVENC), Low Latency 2, CoopMat2/FP8. |
| `src/nouveau/compiler/` | NAK shader compiler (`nak_nir.c`, `nak_nir_lower_cmat.c`, Rust backend in `nak/`). |
| `src/nouveau/cubin/` | CUDA cubin & LZ4 fatbin parser (`.nv.constant2.*` support). |
| `src/compiler/spirv/` | SPIR-V to NIR lowering (`HitObjectNV` / SER, `Float8EXT`). |

## Required Build Environment (CRITICAL)

Always export these before running `meson` or `ninja`:
```bash
export LIBCLANG_PATH="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib"
export SDKROOT="$(xcrun --show-sdk-path)"
export PATH="$PWD/.venv/bin:/opt/homebrew/opt/llvm/bin:/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:$PATH"
```

## Building

### Initial Configure (only if regenerating build dirs)

- **`arm64` (`build-macos`):**
  ```bash
  meson setup build-macos \
    -Dbuildtype=release -Dplatforms=macos -Dvulkan-drivers=nouveau \
    -Dgallium-drivers= -Dglx=disabled -Degl=disabled \
    -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
    -Dllvm=enabled -Dshared-llvm=enabled \
    -Dmesa-clc=enabled -Dinstall-mesa-clc=false \
    -Dvalgrind=disabled -Dlibunwind=disabled -Dvideo-codecs=all
  ```
- **`x86_64` cross for Rosetta 2 / Wine (`build-macos-x86_64`):**
  ```bash
  meson setup build-macos-x86_64 \
    -Dbuildtype=release -Dplatforms=macos -Dvulkan-drivers=nouveau \
    -Dgallium-drivers= -Dglx=disabled -Degl=disabled \
    -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
    -Dllvm=disabled -Dzstd=disabled -Dspirv-tools=disabled \
    -Dmesa-clc=system -Dprecomp-compiler=system \
    -Dvalgrind=disabled -Dlibunwind=disabled -Dvideo-codecs=all \
    --cross-file="$PWD/macos-x86_64.cross" \
    --native-file="$PWD/macos-native.ini"
  ```
  - **Pitfall:** If `build-macos-x86_64/build.ninja` is regenerated, replace `/usr/bin/bison` with `/opt/homebrew/opt/bison/bin/bison`.

### Incremental Universal (`arm64` + `x86_64`) Build Workflow

Always preserve the pure `arm64` slice before running `lipo` so you never overwrite it with a fat binary:
```bash
# 1. Build arm64 slice and save a clean copy
ninja -C build-macos src/nouveau/vulkan/libvulkan_nouveau.dylib
cp build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib \
   build-macos/src/nouveau/vulkan/libvulkan_nouveau.arm64.dylib

# 2. Build x86_64 slice
ninja -C build-macos-x86_64 src/nouveau/vulkan/libvulkan_nouveau.dylib

# 3. Combine into Universal dylib and ad-hoc codesign
lipo -create \
  build-macos/src/nouveau/vulkan/libvulkan_nouveau.arm64.dylib \
  build-macos-x86_64/src/nouveau/vulkan/libvulkan_nouveau.dylib \
  -output build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib
codesign --force --sign - --timestamp=none \
  build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib

# 4. Verify both architectures are present
file build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib
```

### Embedded SPIR-V Headers

When updating embedded compute/helper shaders (e.g. `src/nouveau/vulkan/nvk_omm_blas_spv.h`):
```bash
glslangValidator -V --target-env vulkan1.2 --vn <symbol> <input.comp> -o <output_spv.h>
```

## Running & Testing

Required Vulkan loader environment (assuming `MESA_ROOT="$PWD"` and `NVGPU_ROOT="$PWD/../nvgpu-apple-kext"`):
```bash
export VK_ICD_FILENAMES="$MESA_ROOT/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json"
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
export VK_LOADER_DRIVERS_SELECT="*nouveau*"
export DYLD_FALLBACK_LIBRARY_PATH="$NVGPU_ROOT/compute/build:$NVGPU_ROOT/userspace:/usr/lib"
export NVK_EXPERIMENTAL="dlss,dlss_backwards_compat"
```

- **DART safety:** Always run live GPU tests (`vulkaninfo`, native verification binaries) inside a single self-cleaning script that starts `nvgpu-brokerd` and halts it via `SIGTERM` on exit (confirming `[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)`). Never `kill -9` `nvgpu-brokerd`.
- **Debugging shader compile failures:** Do not set `MESA_DEBUG=silent` when diagnosing `VK_ERROR_UNKNOWN` (`-13`) from pipeline creation; inspect stderr for NIR validation or NAK errors (`nvk_shader.c`).
