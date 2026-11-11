/*
 * SPDX-License-Identifier: MIT
 *
 * Midgard (arch 5): what the rest of the driver calls that has no Midgard
 * implementation yet. Each goes away with the milestone that writes the real
 * one (MIDGARD.md). Nothing here claims to work: Vulkan commands with no arch 5
 * entry point fall through to the waist stubs, and the device offers no
 * features to reach these.
 */

#include "mali_cmd_state.h"
#include "mali_shader.h"
#include "mali_image.h"
#include "mali_blend.h"
#include "mali_query.h"

/* Midgard's tiler heap: one fixed block for the device. */
void
mali_jm_heap_init(struct mali_jm_device *jd)
{
   const struct mali_kbase_alloc_info ai = {
      .size = MALI_V5_TILER_HEAP_SIZE,
      .commit_size = MALI_V5_TILER_HEAP_SIZE,
      .flags = MALI_KBASE_FLAGS_DEVICE_TRANSIENT,
      .mem_class = MALI_KBASE_MEM_CLASS_DEVICE_TRANSIENT,
   };
   if (mali_kbase_alloc(jd->kb, &ai, &jd->heap.bo[0]) != MALI_KBASE_SUCCESS)
      memset(&jd->heap.bo[0], 0, sizeof(jd->heap.bo[0]));
}

void
mali_jm_heap_finish(struct mali_jm_device *jd)
{
   if (jd->heap.bo[0].size)
      mali_kbase_free(jd->kb, &jd->heap.bo[0]);
}

void
mali_jm_heap_note_submit(struct mali_jm_device *jd, uint32_t tiled)
{
}

/* Milestone 6: meta operations, framebuffers, image views. */

