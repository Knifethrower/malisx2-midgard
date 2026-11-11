/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * VkEvent commands on the job manager (v7, v9): vkCmdSetEvent2,
 * vkCmdResetEvent2, vkCmdWaitEvents2. The Vulkan 1.0 forms are Mesa's,
 * which call these, as on v11 (mali_cmd_event.c). The object and the host
 * side are mali_event.c; the word is the same one.
 *
 * A set or reset is a barrier from all earlier work into the vtc chain,
 * then a Write Value job (Immediate 32, with the Barrier bit) of the word
 * on that chain. The barrier makes the job's atom wait for every earlier
 * fragment atom and the Barrier bit for the jobs before it in the chain,
 * so the write lands after everything recorded before the command,
 * whatever stage mask the application gives (the strictest reading the
 * specification allows). One chain writes every set and reset, so a reset
 * recorded after a set lands after it. The kernel cleans the GPU caches at
 * the end of the atom, which publishes the word, and the writes before it,
 * to the host.
 *
 * vkCmdWaitEvents2 is a pipeline barrier built from its dependency infos,
 * with the same limit as on v11: one queue, so the event is set earlier in
 * it or by the host before submission, and the barrier already orders
 * what the wait would. An event the host sets after the waiting command
 * buffer was submitted is not waited for.
 */

#include "mali_cmd_state.h"

#include "util/log.h"
#include "vk_log.h"

#include "mali_event.h"

static void
emit_event_write(struct mali_cmd_buffer *cmd, const struct mali_event *ev, bool set)
{
   mali_jm_cmd_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   struct mali_jm_chain *c = mali_jm_cmd_vtc(cmd);
   if (!c)
      return;
#if PAN_ARCH == 5
   /* No immediates: 0 clears the word, a system timestamp is non-zero. */
   mali_jm_cmd_write_value(cmd, c,
                           set ? MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP : MALI_WRITE_VALUE_TYPE_ZERO,
                           mali_event_va(ev), 0, true);
#else
   mali_jm_cmd_write_value(cmd, c, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32, mali_event_va(ev),
                           set ? 1 : 0, true);
#endif
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdSetEvent2)(VkCommandBuffer commandBuffer, VkEvent _event,
                            const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_event, ev, _event);

   /* Not valid inside a render pass instance (Vulkan). */
   if (cmd->gfx.render.active) {
      mesa_logw("malisx2: vkCmdSetEvent inside a render pass instance ignored");
      return;
   }
   emit_event_write(cmd, ev, true);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdResetEvent2)(VkCommandBuffer commandBuffer, VkEvent _event,
                              VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(mali_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(mali_event, ev, _event);

   if (cmd->gfx.render.active) {
      mesa_logw("malisx2: vkCmdResetEvent inside a render pass instance ignored");
      return;
   }
   emit_event_write(cmd, ev, false);
}

VKAPI_ATTR void VKAPI_CALL
MALI_PER_ARCH(CmdWaitEvents2)(VkCommandBuffer commandBuffer, uint32_t eventCount,
                              const VkEvent *pEvents, const VkDependencyInfo *pDependencyInfos)
{
   for (uint32_t i = 0; i < eventCount; i++)
      MALI_PER_ARCH(CmdPipelineBarrier2)(commandBuffer, &pDependencyInfos[i]);
}
