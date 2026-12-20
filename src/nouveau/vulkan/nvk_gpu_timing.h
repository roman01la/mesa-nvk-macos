/* SPDX-License-Identifier: MIT */
#ifndef NVK_GPU_TIMING_H
#define NVK_GPU_TIMING_H

#include "nvk_cmd_buffer.h"

/* Private allocation tail. Keep the NVK and Rust-visible layouts unchanged. */
struct nvk_timed_cmd {
   struct nvk_cmd_buffer base;
   struct nvk_timing_record *record;
};

static inline struct nvk_timed_cmd *
nvk_timed_cmd(struct nvk_cmd_buffer *cmd)
{
   return container_of(cmd, struct nvk_timed_cmd, base);
}

void nvk_timing_reset(struct nvk_cmd_buffer *cmd, bool release);

#endif
