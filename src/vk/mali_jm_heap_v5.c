/*
 * SPDX-License-Identifier: MIT
 *
 * Midgard (arch 5): the tiler heap, one fixed block for the device in place
 * of the growing heap of mali_jm_heap.c.
 */

#include "mali_cmd_state.h"
#include "mali_shader.h"
#include "mali_image.h"
#include "mali_blend.h"
#include "mali_query.h"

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
mali_jm_heap_note_submit(struct mali_jm_device *jd, uint32_t tiled, uint32_t heap_waits)
{
}

