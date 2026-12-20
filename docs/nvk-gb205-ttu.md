# GB205 hardware ray queries on macOS

Set `NVK_GB205_TTU=1` before Vulkan device creation to enable experimental hardware traversal and refits on PCI 10de:2f04, SM 120. The option is off by default. It changes shader cache keys and acceleration structure allocation sizes. Rebuild application-managed serialized acceleration structures when switching modes. The 56-byte header has a new compatibility UUID (NVK-BVH-v2). Use a matched driver build throughout the process.

## Traversal

NVK retains the binary tree and adds a 12-wide quantized native tree. The additional storage for an eligible BLAS includes one 128-byte block per triangle, 128 bytes per internal node, headers and an identity instance wrapper. For more than twelve triangles the encoder widens the Mesa binary tree. It reserves up to ceil(N/4) + 12 native nodes for N eligible triangles. A small BLAS uses one node. The native path trades more build work and storage for less overlap between sibling bounds. Sizing queries reserve storage for eligible counts even if the actual build later uses the portable tree.

* Native BLAS traversal covers finite opaque triangle data up to 1,048,576 primitives. The published hardware primitive index maps back to a binary-tree leaf to recover Vulkan IDs.
* The single-node TLAS covers up to twelve full-mask instances with eligible BLASes. Larger or mixed structures use the binary TLAS. Eligible subtrees can use the TTU in object space via their identity wrappers.
* Unsupported ray flags, face culling, procedural geometry, opacity micromaps, invalid bounds, inactive leaves and unsupported opacity use the binary traversal where needed. Clones, compacted copies and deserializations clear the native root because packed addresses may have moved. The native path resumes on an eligible rebuild.
* UPDATE with ALLOW_UPDATE reconstructs parent links from the source topology, refits bounds in scratch and re-encodes the native levels. It skips the Morton sort. The implementation still rewrites native blocks. It does not track individual dirty triangles.

## Spatial BLAS encoding

The split rule follows Mesa [ANV find_children](../src/intel/vulkan/bvh/encode.comp) and [RADV encode_gfx12](../src/amd/vulkan/bvh/encode_gfx12.comp) at upstream revision 2cb8e8d37358. NVK first classifies binary subtrees in parallel using the retired sort buffer. An internal node with eleven or fewer binary branches fits into one triangle block group. The encoder expands the largest surface area among remaining eligible branches until the node has twelve children or no more splits are needed. This keeps internal nodes and triangle blocks in separate groups, following the local GB205 format in compute/rt_bvh.py.

Each parent reserves consecutive children. A compute barrier separates levels. Each triangle stores its original dense leaf index so shading still finds the application IDs after packing or UPDATE. A final pass checks allocation totals before publishing the root. Budget exhaustion, an unsupported depth, or a smaller destination selects binary traversal. The dispatch budget allows at most eleven levels, with fewer for smaller builds. The existing single-node TLAS and identity wrappers are unchanged.

## Verification

After building the macOS NVK library, run these from the Mesa checkout.

```sh
python3 src/nouveau/compiler/tests/run_nvk_ttu.py build-macos
python3 src/nouveau/compiler/tests/run_nvk_refit.py
python3 bin/nvk_gpu_timing_test.py
```

The first test compiles an SM120 ray query in both modes and counts TTU instructions. The second simulates refit under randomized execution order. See the companion nvgpu-apple-kext checkout under compute/tests/ttu for real Vulkan comparisons and compute/profile.md for broker telemetry. [GPU timings](nvk-gpu-timing.md) describes the per-pass capture. The verification workloads do not establish Vulkan conformance or game performance.
