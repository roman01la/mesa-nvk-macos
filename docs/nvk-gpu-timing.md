# NVK GPU timing on macOS

Use a rebuilt universal NVK driver. Leave `NVK_GPU_TIMING` unset for normal operation. Start with `frames` to timestamp primary command buffers. Repeat the same workload with `passes` to rank rendering regions, compute dispatches and ray launches. Both modes inject GPU commands. Pass boundaries can serialize work, particularly on compute. Compare with an uninstrumented run before attributing a slowdown.

From the Mesa checkout, pass the Windows executable as `game_exe` to the self-cleaning Wine launcher. Follow the broker shutdown procedure in AGENTS.md and verify the clean GSP halt. Keep stderr private because it can contain application debug labels and Wine diagnostics.

```sh
umask 077
capture=$(mktemp -d)
NVK_GPU_TIMING=frames ../win-stack/sikarugir-rtx5070 "$game_exe" 2>"$capture/frames.log"
python3 bin/nvk_gpu_timing.py "$capture/frames.log" --top 10
NVK_GPU_TIMING=passes ../win-stack/sikarugir-rtx5070 "$game_exe" 2>"$capture/passes.log"
python3 bin/nvk_gpu_timing.py "$capture/passes.log" > "$capture/frames.csv"
python3 bin/nvk_gpu_timing.py "$capture/passes.log" --passes --top 20
python3 bin/nvk_gpu_timing.py "$capture/passes.log" --passes --frame 42
```

## Reading the CSV

Each device has its own frame counter starting at 1. The counter advances on return from each QueuePresentKHR call. A frame includes submissions tagged since the previous return, including WSI blits when dispatched through Mesa. Async queues, multiple swapchains, startup work and frames in flight can shift work between groups. The counter identifies a submission interval. It cannot identify the exact displayed image or measure display latency.

* `span_ms` runs from the earliest GPU begin marker to the latest end marker in the group. It includes gaps, stalls and preemption. `covered_ms` takes the union of command-buffer intervals, counting overlapping queue intervals once. Both can include idle time. Use hardware counters for utilization.
* `host_present_interval_ms` measures spacing of host present returns. Compare GPU `start_ns` and `end_ns` against broker PTIMER timestamps. NVK exposes 64-bit timestamps at one nanosecond per tick. Keep host monotonic `host_present_ns` separate.
* `--passes` reports GPU marker deltas and the deepest active debug label when available. Render x/y denote pixels and z counts color attachments. Depth rows have a depth view and zero color attachment slots. For as-build, x counts all structures, y counts top-level structures and z counts updates. The interval includes driver compute work for that build. Compute dimensions are workgroup counts. Ray dimensions are launch sizes. Indirect sizes remain unknown and use zeros. Secondary work contributes to the enclosing primary interval. Internal work without a dispatch-table call has no dedicated pass row.
* The driver skips simultaneous-use command buffers and unsupported families. It bounds capture at 255 passes per primary. It reads results without waiting on reset, destruction or safe resubmission. Exit normally to drain results. A truncated capture can lose final intervals entirely. The report flags missing buffers, missing pass rows, dropped passes, failed queries and unpresented groups. `--top` ranks only groups marked `ok`. Use the unfiltered CSV to inspect partial data, including headless submissions.
* Run `python3 -B bin/nvk_gpu_timing_test.py` for host-only report checks.
