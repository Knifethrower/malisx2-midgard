/*
 * SPDX-FileCopyrightText: 2026 ARMSX2 and bmdhacks
 * SPDX-License-Identifier: MIT
 */

/*
 * VkPhysicalDevice: one per kbase device node. What we report matches
 * the blob's values, including the memory types.
 */

#include "panfrost/compiler/bifrost/bi_quirks.h"
#include "mali_queue.h"
#include "mali_vk.h"
#include "mali_shader.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "model/pan_model.h"
#include "vk_alloc.h"
#include "vk_limits.h"
#include "vk_util.h"

#include "mali_version.h"

#ifndef __ANDROID__
/* The shared WSI's physical-device entry points (VK_KHR_display). */
#include "wsi_common.h"
#endif
#include "mali_shader_cache_id.h"

/* Arm's PCI-style vendor ID, as the blob reports it. */
#define MALI_VENDOR_ID 0x13b5

/* The r44p1 blob's driverVersion, 44.1.0 in VK_MAKE_VERSION layout.
 * ARMSX2's Arm driver rules match on exactly this. */
#define MALI_DRIVER_VERSION VK_MAKE_VERSION(44, 1, 0)

/* driverInfo keeps the blob's "v1.r44p1-" prefix (ARMSX2 looks for
 * "r44p1"; the blob's own version parse still yields 44.1) and then says
 * what we are. It ends in the shader cache ID, not the commit: ARMSX2 keys
 * its pipeline cache file to driverInfo as well as pipelineCacheUUID, so a
 * commit here would empty the cache on every driver update. The commit is
 * logged when the physical device is created instead. */
#define MALI_DRIVER_INFO \
   "v1.r44p1-malisx2." MALI_VERSION_STRING ".s" MALI_SHADER_CACHE_ID_SHORT

/*
 * What identity the G57 build (arch 9) reports to ARMSX2: the
 * working choice is to report the same scheme the G615 build uses
 * above, not the T820 blob's own values (driverVersion 40.0.0,
 * driverInfo "v1.r40p0-01eac0.<hash>"). Either way driverID is 9
 * (VK_DRIVER_ID_ARM_PROPRIETARY), so ARMSX2 treats both the same
 * way for that check. Switching to the blob's own values instead
 * of the G615 scheme is a one-line change to these two
 * definitions.
 */
#define MALI_V9_DRIVER_VERSION MALI_DRIVER_VERSION
/* The same scheme, ending in the v9 build's own shader cache ID. */
#define MALI_V9_DRIVER_INFO \
   "v1.r44p1-malisx2." MALI_VERSION_STRING ".s" MALI_SHADER_CACHE_ID_V9_SHORT
/* The G52 build (arch 7): the same scheme, ending in the v7 build's own
 * shader cache ID. */
#define MALI_V5_DRIVER_INFO \
   "v1.r44p1-malisx2." MALI_VERSION_STRING ".s" MALI_SHADER_CACHE_ID_V5_SHORT
#define MALI_V7_DRIVER_VERSION MALI_DRIVER_VERSION
#define MALI_V7_DRIVER_INFO \
   "v1.r44p1-malisx2." MALI_VERSION_STRING ".s" MALI_SHADER_CACHE_ID_V7_SHORT

static inline const char *
driver_info_for_arch(uint32_t arch)
{
   return arch == 5 ? MALI_V5_DRIVER_INFO
          : arch == 7 ? MALI_V7_DRIVER_INFO
          : arch == 9 ? MALI_V9_DRIVER_INFO
                      : MALI_DRIVER_INFO;
}

static inline uint32_t
driver_version_for_arch(uint32_t arch)
{
   return arch == 7 ? MALI_V7_DRIVER_VERSION
          : arch == 9 ? MALI_V9_DRIVER_VERSION
                      : MALI_DRIVER_VERSION;
}

/* Arch the driver was built for (meson.build pan_arch). */
#ifndef MALI_PAN_ARCH
#error "MALI_PAN_ARCH must be defined"
#endif

/* VkFence and binary VkSemaphore, then the timeline semaphore type built on
 * them (mali_sync.c, built once per arch; MALI_PER_ARCH(sync_types)() also
 * fills in the point type both share). */

void
mali_kbase_log_to_vk(void *user, const char *msg)
{
   mesa_logw("malisx2: kbase: %s", msg);
}

/* ---------------------------------------------------------------------- */
/* Identity                                                                */

/*
 * Arch 9 (first-generation Valhall, job manager). The product major in
 * product_id picks the part, and the names are the ones Arm's userspace
 * drivers print:
 *
 *   0x9000  Mali-G77; the r32p1 driver (the only one we have for G77
 *           silicon) calls it G57 instead when the GPU has fewer than 7
 *           shader cores, and appends " MC<cores>" either way
 *   0x9001  Mali-G57
 *   0x9002  Mali-G78
 *   0x9003  Mali-G57 (the second G57 product ID; each Arm driver build
 *           names only one of 0x9001 and 0x9003)
 *   0x9004  Mali-G68
 *   0x9005  Mali-G78AE
 *
 * The G57 IDs get the bare "Mali-G57" that the Arm driver on the Unisoc
 * T820 prints, and G78, G68 and G78AE are bare in every Arm driver we
 * know of. An arch 9 product that is not listed is named as 0x9000 is:
 * every arch 9 part is a first-generation Valhall, and ARMSX2 takes the
 * family and the core count from the name.
 */
static void
v9_device_name(const struct mali_kbase_gpu_props *p, char *buf, size_t size)
{
   switch (p->product_id & 0xf00f) {
   case 0x9001:
   case 0x9003:
      snprintf(buf, size, "Mali-G57");
      return;
   case 0x9002:
      snprintf(buf, size, "Mali-G78");
      return;
   case 0x9004:
      snprintf(buf, size, "Mali-G68");
      return;
   case 0x9005:
      snprintf(buf, size, "Mali-G78AE");
      return;
   case 0x9000:
      break;
   default:
      mesa_logw("malisx2: unknown arch 9 product 0x%04x, naming it by core count",
                p->product_id);
      break;
   }

   /* No shader cores reported (a property stream without the register):
    * there is no count to choose a family by. */
   if (!p->core_count) {
      snprintf(buf, size, "Mali-G77");
      return;
   }
   snprintf(buf, size, "Mali-%s MC%u", p->core_count < 7 ? "G57" : "G77", p->core_count);
}

/*
 * Arch 7 (Bifrost, job manager): the accepted parts are keyed by the
 * (arch major, arch minor, product major) fields of the kbase product id.
 * The Mali-G52 is product major 2, accepted at any arch minor and revision;
 * Mesa's model table names arch minor 2 "G52" and 4 "G52 r1"; the two differ
 * in tile buffer size (tilebuf_budget). The Mali-G76 measures as product id
 * 0x7211, matching Mesa's PAN_PROD_ID(7, 2, 1), and is accepted at any
 * revision. The Mali-G31 is product major 3 (0x7093 on the Allwinner
 * H700 and the Rockchip RK3326, Mesa's PAN_PROD_ID(7, 0, 3)), accepted at
 * any arch minor and revision. The G51 is not supported, and
 * physical_device_create skips it.
 */
static bool
v7_device_name(const struct mali_kbase_gpu_props *p, char *buf, size_t size)
{
   if ((p->product_id & 0xf00f) == 0x7002) {
      snprintf(buf, size, "Mali-G52");
      return true;
   }
   if ((p->product_id & 0xf00f) == 0x7003) {
      snprintf(buf, size, "Mali-G31");
      return true;
   }
   if ((p->product_id & 0xff0f) == 0x7201) {
      snprintf(buf, size, "Mali-G76");
      return true;
   }
   return false;
}

bool
mali_device_name(const struct mali_kbase_gpu_props *p, char *buf, size_t size)
{
   /* Midgard: only the T860 has been run (MIDGARD.md). */
   if (p->arch_major == 5) {
      if (p->product_id != 0x860)
         return false;
      snprintf(buf, size, "Mali-T860");
      return true;
   }
   if (p->arch_major == 7)
      return v7_device_name(p, buf, size);
   if (p->arch_major == 9) {
      v9_device_name(p, buf, size);
      return true;
   }
   if (p->arch_major != MALI_PAN_ARCH)
      return false;

   /*
    * The blob's naming for arch 11: product 0xb003 is the G615;
    * 0xb002 is the G715, named G615 when it has fewer than 7 cores. The
    * blob's "G715-Immortalis" variant is not reproduced.
    */
   const char *model;
   switch (p->product_id & 0xf00f) {
   case 0xb003:
      model = "G615";
      break;
   case 0xb002:
      model = p->core_count < 7 ? "G615" : "G715";
      break;
   default:
      return false;
   }
   snprintf(buf, size, "Mali-%s MC%u", model, p->core_count);
   return true;
}

/* ---------------------------------------------------------------------- */
/* Timestamps                                                              */

/*
 * GPU timestamps count the Arm generic timer (the blob takes 13 MHz
 * from its platform config on the RG 477V); CNTFRQ_EL0 gives the same
 * frequency without a config store.
 */
static uint64_t
timestamp_frequency(void)
{
#if defined(__aarch64__)
   uint64_t hz;
   __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hz));
   return hz;
#else
   return 0;
#endif
}

/* ---------------------------------------------------------------------- */
/* Memory                                                                  */

/*
 * One DEVICE_LOCAL heap whose size is the smaller of the memory kbase
 * reports and 2^VA bits, at least 1 GiB; three types (uncached coherent,
 * cached, lazily allocated). The cached type is host-coherent only when
 * the kernel runs the GPU in full ACE coherency (coherency mode 1). No
 * protected type.
 */
static uint64_t
heap_size(const struct mali_kbase_gpu_props *p)
{
   uint64_t size = p->gpu_available_memory_size;
   if (p->va_bits && p->va_bits < 64)
      size = MIN2(size, 1ull << p->va_bits);
   return MAX2(size, 1ull << 30);
}

static void
init_memory(struct mali_physical_device *pdev)
{
   const struct mali_kbase_gpu_props *p = &pdev->props;
   VkPhysicalDeviceMemoryProperties *m = &pdev->memory;
   const bool ace = p->coherency_mode == 1;

   m->memoryHeapCount = 1;
   m->memoryHeaps[0] = (VkMemoryHeap) {
      .size = heap_size(p),
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };

   m->memoryTypeCount = 3;
   m->memoryTypes[0] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };
   m->memoryTypes[1] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                       (ace ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : 0),
      .heapIndex = 0,
   };
   m->memoryTypes[2] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
      .heapIndex = 0,
   };
}

/*
 * Available system memory for VK_EXT_memory_budget. VMA asks for the budget
 * once a frame, and reading /proc/meminfo each time costs several percent
 * of a light frame, so the value is kept for a second. Two threads may both
 * refresh it; either result is fine.
 */
static uint64_t
available_memory(struct mali_physical_device *pdev)
{
   const uint64_t now = os_time_get_nano();
   const uint64_t then = p_atomic_read(&pdev->avail_mem_ns);
   if (then && now - then < 1000000000ull)
      return p_atomic_read(&pdev->avail_mem);

   /* If it cannot be read, report the whole heap rather than a budget
    * no larger than our own usage. */
   uint64_t avail;
   if (!os_get_available_system_memory(&avail))
      avail = pdev->memory.memoryHeaps[0].size;
   p_atomic_set(&pdev->avail_mem, avail);
   p_atomic_set(&pdev->avail_mem_ns, now);
   return avail;
}

/* ---------------------------------------------------------------------- */
/* Features, properties, extensions                                        */

/*
 * Only what ARMSX2 and the Android loader need.
 * VK_KHR_driver_properties is what makes ARMSX2 read driverID/driverInfo.
 */
static const struct vk_device_extension_table mali_device_extensions = {
   .KHR_driver_properties = true,
   /* vkResetQueryPool from the host (mali_query.c). */
   .EXT_host_query_reset = true,
   /* Sync-file import and export: the Android loader signals present
    * fences by importing the release fence (swapchain_maintenance1). */
   .KHR_external_fence_fd = true,
   .KHR_external_semaphore_fd = true,
   /* ARMSX2 logs the fault records after VK_ERROR_DEVICE_LOST. */
   .EXT_device_fault = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   /* Without it the Android loader builds no swapchain. */
   .ANDROID_native_buffer = true,
   /* Buffers' memory from BLOB hardware buffers (mali_android.c): an
    * emulator's guest RAM read in place. Images are not importable. */
   .ANDROID_external_memory_android_hardware_buffer = true,
   .EXT_queue_family_foreign = true,
#else
   /* The Linux window system: Mesa's WSI owns the swapchain for a
    * VK_KHR_display surface (mali_wsi_linux.c). */
   .KHR_swapchain = true,
   /* What Arm's WSI layer (vulkan-wsi-layer, which ROCKNIX installs) needs
    * for Wayland swapchains: it allocates linear dma-bufs itself, imports
    * them with an explicit DRM format modifier layout, and calibrates
    * present timing against the device clock. Only DRM_FORMAT_MOD_LINEAR
    * is offered, and image formats report dma-bufs as importable only
    * (mali_formats.c): export is limited to the display swapchain's
    * dedicated GBM allocations (mali_device_memory.c). */
   .KHR_external_memory_fd = true,
   .EXT_external_memory_dma_buf = true,
   .EXT_image_drm_format_modifier = true,
   .KHR_image_format_list = true,
   .KHR_calibrated_timestamps = true,
   /* Vulkan 1.1 core; for an application that asks for Vulkan 1.0 the
    * layer enables them by name. */
   .KHR_bind_memory2 = true,
   .KHR_dedicated_allocation = true,
   .KHR_external_fence = true,
   .KHR_external_memory = true,
   .KHR_external_semaphore = true,
   .KHR_get_memory_requirements2 = true,
   .KHR_maintenance1 = true,
#endif
   /* ARMSX2's in-tile destination read (the blob advertises both names).
    * Without it ARMSX2 reads the destination through an input attachment
    * with a by-region barrier between primitives, splitting draws (3.5
    * times the draw calls on Stuntman) and running up to 6.9 times the
    * blob's frame time. Input attachments are tile reads already; with
    * the rasterization-order flags the pipeline turns off forward pixel
    * kill and early depth/stencil updates (mali_pipeline_state.c), as
    * panvk does on v10+. v9's draw descriptor has no DCD Flags 2 word,
    * but that word holds tile-buffer read/write masks, which this
    * extension does not touch; the Flags 0 bits it needs exist on v9
    * the same as v11, and mali_jm_cmd_draw.c already copies them into
    * the job. On v7 the same bits are in the Renderer State Descriptor's
    * properties word (mali_pipeline_state.c). Advertised on every arch. */
   .EXT_rasterization_order_attachment_access = true,
   .ARM_rasterization_order_attachment_access = true,

   /* ARMSX2 selects Bresenham rasterization on every line pipeline; the
    * promoted KHR name and the original EXT name are separate table
    * entries but the same feature and property structs. */
   .KHR_line_rasterization = true,
   .EXT_line_rasterization = true,

   /* VMA (ARMSX2's allocator) only asks for a memory budget when this is
    * listed. */
   .EXT_memory_budget = true,
   /* FAIL_ON_PIPELINE_COMPILE_REQUIRED and EARLY_RETURN_ON_FAILURE are
    * handled (mali_pipeline.c); core in 1.3, which the device is not. */
   .EXT_pipeline_creation_cache_control = true,

   /* Without it ARMSX2 de-indexes every flat-shaded draw on the CPU to
    * fake a last-vertex convention (up to 3x the vertices) instead of
    * just setting the pipeline's mode. Same hardware bit on v9 and v11;
    * on v7 it is a bit of each tiler job's Primitive word
    * (mali_jm_cmd_draw_v7.c). */
   .EXT_provoking_vertex = true,

   /* ARMSX2 pushes its texture set instead of allocating and writing a new
    * descriptor set per draw; every arch shares the same descriptor-set
    * code (mali_descriptor_set.c), so this needs no per-arch gate. */
   .KHR_push_descriptor = true,

   /* The timeline semaphore type is Mesa's emulated one over our binary
    * sync (mali_sync.c), so the device runs in Mesa's emulated timeline
    * mode. */
   .KHR_timeline_semaphore = true,

   /* Dynamic rendering, and the two extensions the Vulkan 1.1 form of it
    * depends on. The driver implements vkCmdBeginRendering /
    * vkCmdEndRendering on every arch; the render pass object API
    * (vkCreateRenderPass2, vkCmdBeginRenderPass2, ...) is Mesa's common
    * one (vk_render_pass.c), which lowers each subpass to those two. */
   .KHR_dynamic_rendering = true,
   .KHR_depth_stencil_resolve = true,
   .KHR_create_renderpass2 = true,

   /* Promoted to Vulkan 1.2 and offered by name to 1.1 applications too.
    * Framebuffers and render passes are Mesa's common objects, which take
    * imageless framebuffers (attachments at vkCmdBeginRenderPass) and
    * separate stencil layouts; the driver looks at image layouts only for
    * UNDEFINED/PREINITIALIZED (discard), so separate layouts change
    * nothing. Stencil usage is honoured in format queries and image
    * creation (mali_formats.c, mali_image.c). std430 uniform buffers are
    * explicit offsets from SPIR-V, the same as storage buffers. Subgroup
    * extended types: only basic subgroup operations are offered, none of
    * which take a value. SPIR-V 1.4 is vtn's (Vulkan 1.2 requires 1.5);
    * float controls only reports, with no guarantees beyond 1.1's. */
   .KHR_imageless_framebuffer = true,
   .KHR_separate_depth_stencil_layouts = true,
   .KHR_uniform_buffer_standard_layout = true,
   .KHR_shader_subgroup_extended_types = true,
   .EXT_separate_stencil_usage = true,
   .KHR_shader_float_controls = true,
   .KHR_spirv_1_4 = true,
};

static struct vk_device_extension_table
device_extensions_for_arch(uint32_t arch)
{
   struct vk_device_extension_table ext = mali_device_extensions;
   if (arch == 7) {
         ext.EXT_shader_demote_to_helper_invocation = true;
         ext.KHR_vulkan_memory_model = true;
         ext.KHR_buffer_device_address = true;
         ext.EXT_inline_uniform_block = true;
         ext.EXT_extended_dynamic_state = true;
         ext.EXT_extended_dynamic_state2 = true;
         ext.EXT_image_robustness = true;
         /* Vulkan 1.3 batch 1 (milestone 8, VULKAN13.md). */
         ext.KHR_synchronization2 = true;
         ext.EXT_private_data = true;
         ext.KHR_maintenance4 = true;
         ext.KHR_shader_terminate_invocation = true;
         ext.KHR_zero_initialize_workgroup_memory = true;
         ext.EXT_subgroup_size_control = true;
         ext.KHR_shader_integer_dot_product = true;
         ext.KHR_format_feature_flags2 = true;
         /* Milestone 11 batch A1: promoted extensions by name (MILESTONE11.md). */
         ext.KHR_maintenance2 = true;
         ext.KHR_multiview = true;
         ext.KHR_maintenance3 = true;
         ext.KHR_copy_commands2 = true;
         ext.KHR_descriptor_update_template = true;
         ext.KHR_device_group = true;
         ext.KHR_storage_buffer_storage_class = true;
         ext.KHR_relaxed_block_layout = true;
         ext.KHR_shader_non_semantic_info = true;
         ext.KHR_map_memory2 = true;
         ext.KHR_sampler_mirror_clamp_to_edge = true;
         ext.EXT_pipeline_creation_feedback = true;
         ext.EXT_tooling_info = true;
         /* Milestone 11 batch B1: subgroup operations (MILESTONE11.md). */
         ext.EXT_shader_subgroup_ballot = true;
         ext.EXT_shader_subgroup_vote = true;
         ext.KHR_shader_subgroup_rotate = true;
         /* Milestone 11 batch B2: small and 64-bit types. */
         ext.KHR_8bit_storage = true;
         ext.KHR_16bit_storage = true;
         ext.KHR_shader_float16_int8 = true;
         /* Milestone 11 batch B3: layouts, pointers, float controls. */
         ext.EXT_scalar_block_layout = true;
         ext.KHR_variable_pointers = true;
         ext.KHR_shader_float_controls2 = true;
         /* Milestone 11 batch B6: 64-bit atomics. */
         ext.KHR_shader_atomic_int64 = true;
         /* Milestone 11 batch A2a: small features. */
         ext.KHR_index_type_uint8 = true;
         ext.EXT_index_type_uint8 = true;
         ext.EXT_primitive_topology_list_restart = true;
         ext.EXT_custom_border_color = true;
         ext.KHR_vertex_attribute_divisor = true;
         ext.EXT_vertex_attribute_divisor = true;
         ext.EXT_non_seamless_cube_map = true;
         ext.KHR_shader_draw_parameters = true;
         /* Milestone 11 batch A2b. */
         ext.EXT_pipeline_robustness = true;
         ext.EXT_border_color_swizzle = true;
         ext.EXT_image_2d_view_of_3d = true;
         ext.EXT_4444_formats = true;
         ext.EXT_robustness2 = true;
         ext.KHR_robustness2 = true;
         /* Milestone 11 batch A3. */
         ext.KHR_load_store_op_none = true;
         ext.EXT_load_store_op_none = true;
         ext.KHR_shader_expect_assume = true;
         ext.KHR_shader_subgroup_uniform_control_flow = true;
         ext.KHR_pipeline_executable_properties = true;
         ext.KHR_maintenance5 = true;
         ext.KHR_maintenance6 = true;
         /* Milestone 11 batch A4. */
         ext.KHR_maintenance7 = true;
         ext.EXT_dynamic_rendering_unused_attachments = true;
         ext.EXT_vertex_input_dynamic_state = true;
         ext.EXT_extended_dynamic_state3 = true;
         ext.EXT_depth_clip_enable = true;
         ext.EXT_host_image_copy = true;
         ext.KHR_dynamic_rendering_local_read = true;
   }
   /* Midgard offers an extension once its milestone has proven it. */
   if (arch == 5) {
      memset(&ext, 0, sizeof(ext));
      ext.KHR_swapchain = true;
      /* Mesa's common render pass objects, and what they need at 1.0. */
      ext.KHR_create_renderpass2 = true;
      ext.KHR_maintenance2 = true;
      ext.KHR_multiview = true;
      ext.EXT_host_query_reset = true;
      ext.KHR_separate_depth_stencil_layouts = true;
      /* Flags only (mali_pipeline.c, shared). CTS api.object_management
       * enables it on every device below 1.3, without checking. */
      ext.EXT_pipeline_creation_cache_control = true;
      /* Every pass already renders through the driver's dynamic rendering
       * (Mesa's render passes lower to it), as on the other arches. */
      ext.KHR_dynamic_rendering = true;
      ext.KHR_depth_stencil_resolve = true;
      ext.EXT_shader_demote_to_helper_invocation = true;
      ext.KHR_vulkan_memory_model = true;
      ext.KHR_buffer_device_address = true;
      ext.EXT_inline_uniform_block = true;
      ext.EXT_extended_dynamic_state = true;
      ext.EXT_extended_dynamic_state2 = true;
      ext.EXT_image_robustness = true;
      /* Vulkan 1.3 batch 1 (milestone 8, VULKAN13.md). */
      ext.KHR_synchronization2 = true;
      ext.EXT_private_data = true;
      ext.KHR_maintenance4 = true;
      ext.KHR_shader_terminate_invocation = true;
      ext.KHR_zero_initialize_workgroup_memory = true;
      ext.EXT_subgroup_size_control = true;
      ext.KHR_shader_integer_dot_product = true;
      ext.KHR_format_feature_flags2 = true;
      /* Milestone 11 batch A1: promoted extensions by name (MILESTONE11.md). */
      ext.KHR_maintenance3 = true;
      ext.KHR_copy_commands2 = true;
      ext.KHR_descriptor_update_template = true;
      ext.KHR_device_group = true;
      ext.KHR_storage_buffer_storage_class = true;
      ext.KHR_relaxed_block_layout = true;
      ext.KHR_shader_non_semantic_info = true;
      ext.KHR_map_memory2 = true;
      /* KHR_sampler_mirror_clamp_to_edge: not on Midgard (m11_a1_names.py). */
      ext.EXT_pipeline_creation_feedback = true;
      ext.EXT_tooling_info = true;
   }
   return ext;
}

/*
 * Dual-source blending. No arch has a second-source operand in the
 * fixed-function blender: a render target whose equation uses a SRC1
 * factor runs a blend shader, and only pipelines with such an equation
 * keep the fragment shader's second colour output (mali_shader.c). The
 * fragment shader's BLEND passes that colour in r4-r7 (blend2_pan) and the
 * blend shader reads it from there (load_blend_input_pan); on v7 Mesa's
 * Bifrost backend does both, as for panvk_v7.
 *
 * Reported on v7, v9 and v11. ARMSX2 then hardware-blends some draws into
 * 16-bit PS2 frames without the PS2's colour truncation, a few levels too
 * bright, as on every other driver that reports it; it saves those draws
 * a framebuffer read. Without it ARMSX2 also takes its render-target-read
 * path for stencil shadows (fast_stencil_shadow needs it); on a G52 those
 * reads cost a pass and a copy each.
 */
static bool
dual_src_blend_for_arch(uint32_t arch)
{
   switch (arch) {
   case 7:
   case 9:
   case 11:
      return true;
   default:
      return false;
   }
}

/*
 * The features we intend to implement for ARMSX2 on this GPU, not the
 * blob's full list. Values that decide ARMSX2's paths follow the blob
 * where we can back them.
 */
static void
get_features(struct vk_features *f, uint32_t arch)
{
   /* Midgard offers a feature once its milestone has proven it; Vulkan 1.0
    * requires this one. */
   if (arch == 5) {
      *f = (struct vk_features) {
         .robustBufferAccess = true,
         /* Image layouts only matter for UNDEFINED and PREINITIALIZED here. */
         .separateDepthStencilLayouts = true,
         .textureCompressionETC2 = true,
         .textureCompressionASTC_LDR = true,
         .multiview = true,
         .occlusionQueryPrecise = true,
         .hostQueryReset = true,
         .pipelineCreationCacheControl = true,
         /* gl_PointSize is clamped to 1..1024 (mali_shader.c), which the
          * tiler draws; the limits are the other arches'. */
         .largePoints = true,
         /* Register-selected texture and sampler indices (Mesa's
          * emit_texop_native); Midgard threads run alone, so the index may
          * differ per invocation. */
         .shaderSampledImageArrayDynamicIndexing = true,
         /* Vulkan 1.2's required features (milestone 8). Timelines are
          * Mesa's emulated ones over the binary sync (mali_sync.c), as on
          * every arch; imageless framebuffers and std430 uniform buffers
          * are common code; with subgroups of one, extended types and a
          * dynamic broadcast id add nothing to basic operations. */
         .timelineSemaphore = true,
         .dynamicRendering = true,
         .imagelessFramebuffer = true,
         .uniformBufferStandardLayout = true,
         .shaderSubgroupExtendedTypes = true,
         .subgroupBroadcastDynamicId = true,
         /* Vulkan 1.3 batch 1 (milestone 8, VULKAN13.md). */
         .synchronization2 = true,
         .privateData = true,
         .maintenance4 = true,
         .shaderTerminateInvocation = true,
         .shaderZeroInitializeWorkgroupMemory = true,
         .subgroupSizeControl = true,
         .computeFullSubgroups = true,
         .shaderIntegerDotProduct = true,
         /* Vulkan 1.3 batch 2: demote (v5_lower_demote, mali_shader.c) and
          * the memory model (scoped barriers). */
         .shaderDemoteToHelperInvocation = true,
         .vulkanMemoryModel = true,
         .vulkanMemoryModelDeviceScope = true,
         /* Vulkan 1.3 batch 3: buffer device address (64-bit global access). */
         .bufferDeviceAddress = true,
         /* Vulkan 1.3 batch 4: inline uniform blocks. */
         .inlineUniformBlock = true,
         /* Vulkan 1.3 batch 5: extended dynamic state 1 and 2. */
         .extendedDynamicState = true,
         .extendedDynamicState2 = true,
         /* Vulkan 1.3 batch 6: robust image access (mali_shader.c). */
         .robustImageAccess = true,
         /* Milestone 11 batch A1: no samplerMirrorClampToEdge on Midgard
          * (B4G4R4A4 misreads with it, m11_a1_names.py). */
      };
      return;
   }
   *f = (struct vk_features) {
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = false,        /* blob: true; no GS in our compiler */
      .tessellationShader = false,
      .sampleRateShading = true,
      .dualSrcBlend = dual_src_blend_for_arch(arch),
      /* Milestone 11 batch B4: logic ops run in the blend shader. */
      .logicOp = arch == 7,
      /* v7 only: the job manager's indirect draws (mali_jm_indirect_v7.c);
       * v9 and v11 have none yet. */
      .multiDrawIndirect = arch == 7,
      .drawIndirectFirstInstance = arch == 7,
      .depthClamp = true,
      .depthBiasClamp = true,
      /* v7 and v11 (not v9): clip distances are varyings the fragment
       * shader tests and discards on (mali_shader.c, "Clip distances").
       * The test is per pixel, at the pixel centre, so under
       * multisampling the clipped edge is not antialiased; and with a
       * fragment shader that forces early fragment tests and also
       * discards or writes memory, depth or stencil, clipped fragments
       * still write depth and stencil. Cull distances are not
       * supported. */
      .shaderClipDistance = arch == 7 || arch == 11,
      .fillModeNonSolid = false,
      .depthBounds = false,
      /* Milestone 11 batch B4: the v7 primitive size is an fp32. */
      .wideLines = arch == 7,
      .largePoints = true,
      .alphaToOne = false,
      .multiViewport = false,
      /* No minimum revision on v7 or v9: Mesa's model table lists none
       * for the G52, G57 or G68 (it does for the G51 and G72). */
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      .textureCompressionASTC_LDR = true,
      .textureCompressionBC = false,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = false,
      /* v7 has no IDVS: a vertex shader runs in its own compute-style job, so
       * no speculative invocations reach its stores (panvk gates this for
       * IDVS). Unreferenced vertices inside an indexed range are shaded. */
      .vertexPipelineStoresAndAtomics = arch == 7,
      .fragmentStoresAndAtomics = true,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderInt16 = true,

      /* Vulkan 1.1: multiview is required of a 1.1 device. */
      .multiview = true,

      /* VK_EXT_rasterization_order_attachment_access, every arch: the
       * draw descriptor's Flags 0 word (mali_pipeline_state.c) carries
       * this on v9 the same as v11, the Renderer State Descriptor's
       * properties word on v7. */
      .rasterizationOrderColorAttachmentAccess = true,
      .rasterizationOrderDepthAttachmentAccess = true,
      .rasterizationOrderStencilAttachmentAccess = true,

      /* VK_EXT_line_rasterization: the aligned-line-ends DCD bit
       * (mali_pipeline_state.c) already follows the pipeline's line mode.
       * Bresenham is what ARMSX2 asks for; the non-Bresenham modes are the
       * hardware's one fixed algorithm already, which panvk also reports
       * as rectangular. No smooth (coverage-based) lines, no stipple. */
      .rectangularLines = true,
      .bresenhamLines = true,
      .smoothLines = false,
      .stippledRectangularLines = false,
      .stippledBresenhamLines = false,
      .stippledSmoothLines = false,

      /* VK_EXT_provoking_vertex. No transform feedback, so the second
       * bit is moot either way. */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = false,

      /* VK_EXT_device_fault */
      .deviceFaultEXT = true,
      .deviceFaultVendorBinaryEXT = false,

      /* VK_KHR_push_descriptor */
      .pushDescriptor = true,

      /* VK_EXT_host_query_reset */
      .hostQueryReset = true,
      /* VK_EXT_pipeline_creation_cache_control. */
      .pipelineCreationCacheControl = true,

      /* VK_KHR_timeline_semaphore. The binary sync type wrapped by Mesa's
       * vk_sync_timeline (mali_sync.c): each signalled value is a point
       * sync the queue submits like a binary semaphore. ARMSX2 does not use
       * it; hakuX's GPU clock is one timeline semaphore (frame completion,
       * readbacks, slot reuse and present) and a floor feature there. */
      .timelineSemaphore = true,

      /* VK_KHR_dynamic_rendering, and the two extensions it needs below
       * Vulkan 1.2 (KHR_depth_stencil_resolve and KHR_create_renderpass2).
       * Begin and end rendering and the pipeline's dynamic rendering state
       * are what malisx2 has always used (mali_fb.c); the render pass object
       * API behind those two extensions is Mesa's common one, which lowers
       * render passes to them (vk_render_pass.c). Advertised for hakuX,
       * whose only rendering path on a 1.1 device is vkCmdBeginRendering
       * and which requires all three names. */
      .dynamicRendering = true,

      /* The features Vulkan 1.2 requires (see the extension table). */
      .imagelessFramebuffer = true,
      .separateDepthStencilLayouts = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .subgroupBroadcastDynamicId = true,
   };
   if (arch == 7) {
      /* Vulkan 1.3 batch 1 (milestone 8, VULKAN13.md). */
      f->synchronization2 = true;
      f->privateData = true;
      f->maintenance4 = true;
      f->shaderTerminateInvocation = true;
      f->shaderZeroInitializeWorkgroupMemory = true;
      f->subgroupSizeControl = true;
      f->computeFullSubgroups = true;
      f->shaderIntegerDotProduct = true;
      /* Milestone 11 batch B1: rotate lowers to shuffle (bifrost_nir.c). */
      f->shaderSubgroupRotate = true;
      f->shaderSubgroupRotateClustered = true;
      /* Milestone 11 batch B2: Bifrost loads and stores 8 and 16 bits and
       * has 16-bit ALU lanes; int64 is lowered (nir_lower_int64). */
      f->storageBuffer16BitAccess = true;
      f->uniformAndStorageBuffer16BitAccess = true;
      f->storagePushConstant16 = true;
      f->storageInputOutput16 = true;
      f->storageBuffer8BitAccess = true;
      f->uniformAndStorageBuffer8BitAccess = true;
      f->storagePushConstant8 = true;
      f->shaderInt8 = true;
      f->shaderFloat16 = true;
      f->shaderInt64 = true;
      /* Milestone 11 batch B3: SSBOs are 64-bit global addresses on v7. */
      f->scalarBlockLayout = true;
      f->variablePointersStorageBuffer = true;
      f->variablePointers = true;
      f->shaderFloatControls2 = true;
      /* Milestone 11 batch B6: ATOM_C.i64, AXCHG.i64, ACMPXCHG.i64. */
      f->shaderBufferInt64Atomics = true;
      f->shaderSharedInt64Atomics = true;
      /* Milestone 11 batch A2a. */
      f->indexTypeUint8 = true;
      f->primitiveTopologyListRestart = true;
      f->customBorderColors = true;
      f->customBorderColorWithoutFormat = true;
      f->vertexAttributeInstanceRateDivisor = true;
      f->vertexAttributeInstanceRateZeroDivisor = true;
      f->nonSeamlessCubeMap = true;
      f->shaderDrawParameters = true;
      /* Milestone 11 batch A2b. */
      f->pipelineRobustness = true;
      f->borderColorSwizzle = true;
      f->borderColorSwizzleFromImage = true;
      f->image2DViewOf3D = true;
      f->sampler2DViewOf3D = true;
      f->formatA4R4G4B4 = true;
      f->formatA4B4G4R4 = true;
      f->robustBufferAccess2 = true;
      f->nullDescriptor = true;
      /* Milestone 11 batch A3. */
      f->shaderExpectAssume = true;
      f->shaderSubgroupUniformControlFlow = true;
      f->pipelineExecutableInfo = true;
      f->maintenance5 = true;
      f->maintenance6 = true;
      /* Milestone 11 batch A4. */
      f->maintenance7 = true;
      f->dynamicRenderingUnusedAttachments = true;
      f->vertexInputDynamicState = true;
      f->depthClipEnable = true;
      f->extendedDynamicState3DepthClampEnable = true;
      f->extendedDynamicState3RasterizationSamples = true;
      f->extendedDynamicState3SampleMask = true;
      f->extendedDynamicState3AlphaToCoverageEnable = true;
      f->extendedDynamicState3LogicOpEnable = true;
      f->extendedDynamicState3ColorBlendEnable = true;
      f->extendedDynamicState3ColorBlendEquation = true;
      f->extendedDynamicState3ColorWriteMask = true;
      f->extendedDynamicState3DepthClipEnable = true;
      f->extendedDynamicState3LineRasterizationMode = true;
      f->hostImageCopy = true;
      f->dynamicRenderingLocalRead = true;
      /* Vulkan 1.3 batch 2: kraid takes demote; scoped barriers. */
      f->shaderDemoteToHelperInvocation = true;
      f->vulkanMemoryModel = true;
      f->vulkanMemoryModelDeviceScope = true;
      /* Vulkan 1.3 batch 3: buffer device address (64-bit global access). */
      f->bufferDeviceAddress = true;
      /* Vulkan 1.3 batch 4: inline uniform blocks. */
      f->inlineUniformBlock = true;
      /* Vulkan 1.3 batch 5: extended dynamic state 1 and 2. */
      f->extendedDynamicState = true;
      f->extendedDynamicState2 = true;
      /* Vulkan 1.3 batch 6: robust image access (mali_shader.c). */
      f->robustImageAccess = true;
      /* Milestone 11 batch A1. */
      f->samplerMirrorClampToEdge = true;
   }
}

/*
 * The sample counts we report. v7 renders with 1 and 4 samples
 * (mali_fb.c) and resolves (mali_cmd_image.c); v9 and v11 render
 * single-sampled only, below the minimum Vulkan requires (1|4 for the
 * framebuffer and sampledImage limits).
 *
 * 4 samples fit every format: eight 16-byte targets at 4 samples take
 * 8 KiB for the smallest tile (4x4), the G31's and G52 r1's whole colour
 * tile buffer, which the tile size choice may use when it gives up
 * pipelining (pan_get_max_msaa, panvk_get_sample_counts). 8 and 16 are
 * not offered yet.
 */
static VkSampleCountFlags
sample_counts(const struct mali_kbase_gpu_props *p, unsigned bytes_per_pixel)
{
   (void)bytes_per_pixel;
   if (p->arch_major == 7 || p->arch_major == 5)
      return VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
   return VK_SAMPLE_COUNT_1_BIT;
}

/*
 * v11 (G615): 32 KiB when the low byte of core_features is 3 or 4, else
 * 16 KiB. v9: a fixed 16 KiB for every part. The four Arm drivers we have
 * for arch 9 (G77, and G57 from three vendors) all store the same constant
 * whatever core_features says, and Mesa's model table gives the G57 and
 * G68 the same 16 KiB.
 *
 * v7: Mesa's model table gives the G52 (arch minor 2) 16 KiB of colour
 * tile buffer and the G52 r1 (arch minor 4) 8 KiB. Any arch minor from 4
 * on is taken as the r1, any below as the G52. The G31 (product major 3)
 * has 8 KiB at arch minor 0.
 */
static unsigned
tilebuf_budget(const struct mali_kbase_gpu_props *p)
{
   if (p->arch_major == 7)
      return p->arch_minor >= 4 || p->product_major == 3 ? 8192 : 16384;
   if (p->arch_major == 9)
      return 16384;
   unsigned variant = p->core_features & 0xff;
   return (variant == 3 || variant == 4) ? 32768 : 16384;
}

/* For image format queries (mali_formats.c, declared in mali_image.h). */
VkSampleCountFlags mali_physical_device_sample_counts(const struct mali_physical_device *pdev,
                                                      unsigned bytes_per_pixel);

VkSampleCountFlags
mali_physical_device_sample_counts(const struct mali_physical_device *pdev,
                                   unsigned bytes_per_pixel)
{
   return sample_counts(&pdev->props, bytes_per_pixel);
}

/* For the tile size choice on v7, where the two G52 revisions differ
 * (mali_fb.c, declared in mali_image.h). */
unsigned mali_physical_device_tilebuf_color_bytes(const struct mali_physical_device *pdev);

unsigned
mali_physical_device_tilebuf_color_bytes(const struct mali_physical_device *pdev)
{
   return tilebuf_budget(&pdev->props);
}

static void
hash_uuid(uint8_t out[VK_UUID_SIZE], const void *data, size_t size)
{
   blake3_hash h;
   _mesa_blake3_compute(data, size, h);
   memcpy(out, h, VK_UUID_SIZE);
}

/*
 * pipelineCacheUUID must change whenever our compiler or the shader binary
 * format changes, and should not change otherwise: ARMSX2 throws its
 * whole pipeline cache away when the UUID differs, so a UUID tied to the
 * commit made every driver update start with an empty cache. It hashes
 * the architecture's shader cache ID (a hash of every source that can
 * change that architecture's shader binaries, src/vk/gen_shader_cache_id.py:
 * MALI_SHADER_CACHE_ID for the G615, MALI_SHADER_CACHE_ID_V9 for the G57,
 * MALI_SHADER_CACHE_ID_V7 for the G52) and the GPU ID.
 */
static void
pipeline_cache_uuid(uint8_t out[VK_UUID_SIZE], const char *cache_id, size_t cache_id_size,
                    uint64_t gpu_id)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, cache_id, cache_id_size);
   _mesa_blake3_update(&ctx, &gpu_id, sizeof(gpu_id));

   blake3_hash h;
   _mesa_blake3_final(&ctx, h);
   memcpy(out, h, VK_UUID_SIZE);
}

static void
get_properties(const struct mali_physical_device *pdev, const char *name,
               struct vk_properties *props)
{
   const struct mali_kbase_gpu_props *p = &pdev->props;
   const VkSampleCountFlags samples = sample_counts(p, 4);

   /* min(max_workgroup_size, max_barrier_size); 1024 on the device.
    * Fall back to Vulkan's minimum if the kernel did not say. */
   uint32_t wg = MIN2(p->max_workgroup_size, p->max_barrier_size);
   if (!wg)
      wg = 128;

   const uint64_t max_alloc = MIN2(heap_size(p), 8ull << 30);
   const float ts_period = pdev->timestamp_hz ? 1e9f / (float)pdev->timestamp_hz : 1.0f;

   /* The G57 and G52 builds' own identity schemes (above). */
   const uint32_t driver_version = driver_version_for_arch(p->arch_major);
   const char *const driver_info = driver_info_for_arch(p->arch_major);

   *props = (struct vk_properties) {
      /* Midgard: Vulkan 1.2 below (milestone 8). */
      .apiVersion = MALI_API_VERSION,
      .driverVersion = driver_version,
      .vendorID = MALI_VENDOR_ID,
      .deviceID = (uint32_t)p->gpu_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Hardware limits: the blob's values. */
      .maxImageDimension1D = 16384,
      .maxImageDimension2D = 16384,
      .maxImageDimension3D = 16384,
      .maxImageDimensionCube = 16384,
      .maxImageArrayLayers = 4096,
      .maxTexelBufferElements = 1u << 28,
      .maxStorageBufferRange = 1u << 31,
      .maxMemoryAllocationCount = 16384,
      .maxSamplerAllocationCount = 4000,
      .bufferImageGranularity = 1,
      .sparseAddressSpaceSize = 0,
      .maxComputeSharedMemorySize = 32768,
      .maxComputeWorkGroupCount = { 65535, 65535, 65535 },
      .maxComputeWorkGroupInvocations = wg,
      .maxComputeWorkGroupSize = { wg, wg, wg },
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .lineSubPixelPrecisionBits = 8,     /* same as panvk on this hardware */
      .maxDrawIndexedIndexValue = UINT32_MAX,
      /* v7: one patch job per draw, recorded by the CPU (multiDrawIndirect
       * asks for at least 2^16 - 1). */
      .maxDrawIndirectCount = p->arch_major == 7 ? UINT16_MAX : 1,
      .maxSamplerLodBias = 126.0f,
      .maxSamplerAnisotropy = 16.0f,
      .maxViewports = 1,
      .maxViewportDimensions = { 16384, 16384 },
      .viewportBoundsRange = { -32768.0f, 32767.0f },
      .viewportSubPixelBits = 0,
      .minMemoryMapAlignment = 64,
      .minTexelBufferOffsetAlignment = 64,
      .minUniformBufferOffsetAlignment = 16,
      .minStorageBufferOffsetAlignment = 64,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7,
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.5f,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferWidth = 16384,
      .maxFramebufferHeight = 16384,
      .maxFramebufferLayers = 256,
      .framebufferColorSampleCounts = samples,
      .framebufferDepthSampleCounts = samples,
      .framebufferStencilSampleCounts = samples,
      .framebufferNoAttachmentsSampleCounts = samples,
      .maxColorAttachments = 8,
      .sampledImageColorSampleCounts = samples,
      .sampledImageIntegerSampleCounts = p->arch_major == 5 ? VK_SAMPLE_COUNT_1_BIT : samples,
      .sampledImageDepthSampleCounts = samples,
      .sampledImageStencilSampleCounts = samples,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = pdev->timestamp_hz != 0,
      .timestampPeriod = ts_period,
      .maxClipDistances = 0,
      .maxCullDistances = 0,
      .maxCombinedClipAndCullDistances = 0,
      .discreteQueuePriorities = 2,
      .pointSizeRange = { 1.0f, 1024.0f },
      .lineWidthRange = { 1.0f, pdev->arch == 7 ? 255.0f : 1.0f },
      .pointSizeGranularity = 0.0625f,
      .lineWidthGranularity = pdev->arch == 7 ? 0.0625f : 0.0f,
      .strictLines = true,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 64,
      .optimalBufferCopyRowPitchAlignment = 64,
      .nonCoherentAtomSize = 64,

      /*
       * Limits that follow from our descriptor and shader-interface design,
       * which is panvk's for v11: 7 sets, 2^20 descriptors per type, 16
       * dynamic uniform and 8 dynamic storage buffers, 16 vertex buffers,
       * 1 MiB uniform buffers (12-bit entry count of 16-byte entries),
       * 256 bytes of push constants.
       */
      .maxUniformBufferRange = 1u << 20,
      .maxPushConstantsSize = 256,
      .maxBoundDescriptorSets = 7,

      /* VK_KHR_push_descriptor. panvk's value; ARMSX2 needs 7 (its TFX
       * texture set). */
      .maxPushDescriptors = 32,
      .maxPerStageDescriptorSamplers = 1u << 20,
      .maxPerStageDescriptorUniformBuffers = 1u << 20,
      .maxPerStageDescriptorStorageBuffers = 1u << 20,
      .maxPerStageDescriptorSampledImages = 1u << 20,
      .maxPerStageDescriptorStorageImages = 1u << 20,
      .maxPerStageDescriptorInputAttachments = 9,
      .maxPerStageResources = 5 * (1u << 20) + 9,
      .maxDescriptorSetSamplers = 1u << 20,
      .maxDescriptorSetUniformBuffers = 1u << 20,
      .maxDescriptorSetUniformBuffersDynamic = 16,
      .maxDescriptorSetStorageBuffers = 1u << 20,
      .maxDescriptorSetStorageBuffersDynamic = 8,
      .maxDescriptorSetSampledImages = 1u << 20,
      .maxDescriptorSetStorageImages = 1u << 20,
      .maxDescriptorSetInputAttachments = 9,
      .maxVertexInputAttributes = 16,
      .maxVertexInputBindings = 16,
      .maxVertexInputAttributeOffset = UINT32_MAX,
      .maxVertexInputBindingStride = MESA_VK_MAX_VERTEX_BINDING_STRIDE,
      .maxVertexOutputComponents = 128,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = 8,
      /* kraid takes one second colour per shader (location 0). */
      .maxFragmentDualSrcAttachments = dual_src_blend_for_arch(pdev->arch) ? 1 : 0,
      .maxFragmentCombinedOutputResources = 8 + (1u << 12) + (1u << 8),

      /* Vulkan 1.1 */
      .subgroupSize = 16,
      /*
       * Only what a 1.1 device must have until we have checked which
       * subgroup operations kraid (Mesa's Bifrost backend on v7) handles.
       * Not in the vertex stage: the hardware may run vertex invocations
       * for indices that are never drawn (panvk's reasoning).
       */
      .subgroupSupportedStages = VK_SHADER_STAGE_FRAGMENT_BIT |
                                 VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT,
      .subgroupQuadOperationsInAllStages = false,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      .maxMultiviewViewCount = 8,
      .maxMultiviewInstanceIndex = UINT32_MAX,
      .protectedNoFault = false,
      .maxPerSetDescriptors = UINT16_MAX,
      .maxMemoryAllocationSize = max_alloc,

      /* VK_KHR_timeline_semaphore: Mesa's emulated timelines
       * (vk_sync_timeline) keep 64-bit values with no limit on the gap. */
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,

      /* VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_ARM_PROPRIETARY,
      .conformanceVersion = { 0, 0, 0, 0 },

      /* VK_KHR_depth_stencil_resolve (advertised with
       * VK_KHR_dynamic_rendering, which depends on it below Vulkan 1.2).
       * Vulkan requires SAMPLE_ZERO in both sets. v7 resolves in a shader
       * (mali_cmd_image.c), which does every mode, depth and stencil
       * apart; v9 and v11 render single-sampled. */
      .supportedDepthResolveModes =
         p->arch_major == 7 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
                                 VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT
                            : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .supportedStencilResolveModes =
         p->arch_major == 7 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
                                 VK_RESOLVE_MODE_MAX_BIT
                            : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .independentResolveNone = p->arch_major == 7,
      .independentResolve = p->arch_major == 7,

      /* VK_EXT_provoking_vertex: the hardware bit is per render pass, not
       * per pipeline (panvk reports the same). */
      .provokingVertexModePerPipeline = false,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,
   };

   /*
    * The Mali-G52 (v7) has no resource tables and takes panvk_v7's limits:
    * per set, those of the Renderer State's 16-bit sampler and texture
    * counts and 8-bit uniform buffer count, the Uniform Buffer's 12-bit
    * entry count and the Attribute's 9-bit buffer index
    * (panvk_descriptor_set_layout.h); per stage, panvk_shader.h's. The
    * exception is the per-stage sampled image limit: storage images,
    * storage texel buffers and uniform texel buffers share a stage's image
    * table of MALI_V7_MAX_STAGE_IMG_ENTRIES (mali_shader.h), and Vulkan
    * counts uniform texel buffers as sampled images, so that limit is what
    * the storage images leave of the table. Uniform buffers hold at most
    * 4096 16-byte entries (genxml v7.xml). Warps are 8 lanes from 7.2
    * and 4 before it (bifrost_subgroup_size).
    */
   if (p->arch_major == 5) {
      /* Midgard reads a texel buffer through the image unit, whose
       * coordinates and 3D continuation dimensions are 16 bits
       * (mali_jm_desc_v7.c): Vulkan's minimum, 65536 texels. */
      props->maxTexelBufferElements = 1u << 16;
      /* Vulkan 1.1: subgroups of one invocation (legal: Imagination's
       * conformant driver on the TSP does the same), basic operations
       * only, in compute, the one stage 1.1 requires. Midgard's compiler
       * has no subgroup instructions; v5_lower_subgroups (mali_shader.c)
       * folds them away. */
      props->subgroupSize = 1;
      props->subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
      props->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT;
      props->subgroupQuadOperationsInAllStages = false;
      /* Vulkan 1.3 (milestone 8), as the G31: integer colour attachments
       * render single-sampled (mali_formats.c). */
      props->apiVersion = MALI_API_VERSION_V7;
      props->framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   }
   if (p->arch_major == 11) {
      props->maxClipDistances = MALI_V11_MAX_CLIP_DISTANCES;
      props->maxCombinedClipAndCullDistances = MALI_V11_MAX_CLIP_DISTANCES;
   }
   if (p->arch_major == 7) {
      props->apiVersion = MALI_API_VERSION_V7;
      /* Vulkan 1.3. Integer colour attachments take 4 samples, as the
       * image format answers say (milestone 11 batch B8). */
      props->framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
      props->maxClipDistances = MALI_V7_MAX_CLIP_DISTANCES;
      props->maxCombinedClipAndCullDistances = MALI_V7_MAX_CLIP_DISTANCES;
      props->maxUniformBufferRange = 1u << 16;
      props->maxPerStageDescriptorSamplers = 128;
      props->maxPerStageDescriptorUniformBuffers = UINT8_MAX - 32;
      props->maxPerStageDescriptorStorageBuffers = 64;
      props->maxPerStageDescriptorStorageImages = 32;
      props->maxPerStageDescriptorSampledImages =
         MALI_V7_MAX_STAGE_IMG_ENTRIES - props->maxPerStageDescriptorStorageImages;
      props->maxPerStageResources =
         props->maxPerStageDescriptorSamplers + props->maxPerStageDescriptorUniformBuffers +
         props->maxPerStageDescriptorStorageBuffers + props->maxPerStageDescriptorSampledImages +
         props->maxPerStageDescriptorStorageImages + props->maxPerStageDescriptorInputAttachments;
      props->maxDescriptorSetSamplers = UINT16_MAX;
      props->maxDescriptorSetUniformBuffers = UINT8_MAX - 32;
      props->maxDescriptorSetStorageBuffers = 1u << 12;
      props->maxDescriptorSetSampledImages = UINT16_MAX;
      props->maxDescriptorSetStorageImages = 1u << 8;
      /* The warp width: 8 lanes from 7.2 (G52, G76), 4 before it (G31 and
       * G51 at 7.0), as the compiler lowers subgroups for this GPU. */
      props->subgroupSize = bifrost_subgroup_size(7, pdev->model);
      /* Milestone 11 batch B1: everything Mesa's Bifrost compiler lowers to
       * ballot and read_invocation (bifrost_nir.c), as panvk offers;
       * fragment and compute stages only (above). */
      props->subgroupSupportedOperations =
         VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
      /* Milestone 11 batch B3: float controls. kraid takes the rounding and
       * fp32 flush modes per shader; the descriptor's flush-to-zero mode
       * follows the shader (ftz_mode, mali_shader.c). No fp64. */
      props->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
      props->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
      props->shaderSignedZeroInfNanPreserveFloat16 = true;
      props->shaderSignedZeroInfNanPreserveFloat32 = true;
      props->shaderDenormPreserveFloat16 = true;
      props->shaderDenormPreserveFloat32 = true;
      props->shaderDenormFlushToZeroFloat16 = true;
      props->shaderDenormFlushToZeroFloat32 = true;
      props->shaderRoundingModeRTEFloat16 = true;
      props->shaderRoundingModeRTEFloat32 = true;
      props->shaderRoundingModeRTZFloat16 = true;
      props->shaderRoundingModeRTZFloat32 = true;
      /* Milestone 11 batch A2a. */
      props->maxCustomBorderColorSamplers = 4000;
      props->maxVertexAttribDivisor = UINT32_MAX;
      /* firstInstance * stride + the divided local instance index
       * (the Attribute offset, mali_jm_cmd_draw_v7.c). */
      props->supportsNonZeroFirstInstance = true;
      /* Milestone 11 batch A2b: what a pipeline gets without robustness. */
      props->defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
      props->defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
      props->defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
      props->defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT;
      /* robustness2: SSBO ranges are exact to the byte (checked per
       * 32-bit access), UBO ranges are 16-byte entries. */
      props->robustStorageBufferAccessSizeAlignment = 4;
      props->robustUniformBufferAccessSizeAlignment = 16;
      /* Milestone 11 batch A3: maintenance5 and 6 (panvk's values, apart
       * from the two left false here: neither is tested on v7). */
      props->earlyFragmentMultisampleCoverageAfterSampleCounting = true;
      props->earlyFragmentSampleMaskTestBeforeSampleCounting = true;
      props->depthStencilSwizzleOneSupport = false;
      props->polygonModePointSize = false;
      props->nonStrictSinglePixelWideLinesUseParallelogram = false;
      props->nonStrictWideLinesUseParallelogram = false;
      props->blockTexelViewCompatibleMultipleLayers = false;
      props->maxCombinedImageSamplerDescriptorCount = 1;
      props->fragmentShadingRateClampCombinerInputs = false;
      /* Milestone 11 batch A4: maintenance7 (the per-set dynamic buffer
       * limits; no update-after-bind dynamic buffers on v7). */
      props->robustFragmentShadingRateAttachmentAccess = false;
      props->separateDepthStencilAttachmentAccess = false;
      props->maxDescriptorSetTotalUniformBuffersDynamic =
         props->maxDescriptorSetUniformBuffersDynamic;
      props->maxDescriptorSetTotalStorageBuffersDynamic =
         props->maxDescriptorSetStorageBuffersDynamic;
      props->maxDescriptorSetTotalBuffersDynamic =
         props->maxDescriptorSetUniformBuffersDynamic + props->maxDescriptorSetStorageBuffersDynamic;
      props->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 0;
      props->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 0;
      props->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 0;
      /* extendedDynamicState3: the bake handles any topology switch, but
       * nothing tests one across classes here yet. */
      props->dynamicPrimitiveTopologyUnrestricted = false;
      /* VK_EXT_host_image_copy: layouts are not tracked, so every one.
       * The memory types of an image do not depend on HOST_TRANSFER. */
      static const VkImageLayout host_copy_layouts[] = {
         VK_IMAGE_LAYOUT_GENERAL,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_PREINITIALIZED,
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR,
      };
      props->pCopySrcLayouts = (VkImageLayout *)host_copy_layouts;
      props->copySrcLayoutCount = ARRAY_SIZE(host_copy_layouts);
      props->pCopyDstLayouts = (VkImageLayout *)host_copy_layouts;
      props->copyDstLayoutCount = ARRAY_SIZE(host_copy_layouts);
      props->identicalMemoryTypeRequirements = true;
      /* VK_KHR_dynamic_rendering_local_read: tile reads of depth/stencil
       * and of every sample (panvk's values). */
      props->dynamicRenderingLocalReadDepthStencilAttachments = true;
      props->dynamicRenderingLocalReadMultisampledAttachments = true;
   }

   if (p->arch_major == 5 || p->arch_major == 7) {
      /* VK_EXT_subgroup_size_control: the one size there is. */
      props->minSubgroupSize = props->subgroupSize;
      props->maxSubgroupSize = props->subgroupSize;
      props->maxComputeWorkgroupSubgroups =
         props->maxComputeWorkGroupInvocations / props->subgroupSize;
      props->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
      /* VK_KHR_maintenance4 */
      props->maxBufferSize = props->maxMemoryAllocationSize;
      /* VK_EXT_inline_uniform_block: each block is a UBO over set memory,
       * so it counts against the uniform buffers too. The update-after-bind
       * limits must still meet the 1.3 minimums. */
      props->maxInlineUniformBlockSize = 4096;
      props->maxPerStageDescriptorInlineUniformBlocks = 16;
      props->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 16;
      props->maxDescriptorSetInlineUniformBlocks = 16;
      props->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 16;
      props->maxInlineUniformTotalSize = 16 * 4096;
   }

   snprintf(props->deviceName, sizeof(props->deviceName), "%s", name);
   /* The blob reports the device name as driverName too. */
   snprintf(props->driverName, sizeof(props->driverName), "%s", name);
   snprintf(props->driverInfo, sizeof(props->driverInfo), "%s", driver_info);

   /* deviceUUID: gpu_id little-endian, then 1. */
   uint32_t id = (uint32_t)p->gpu_id;
   memcpy(props->deviceUUID, &id, sizeof(id));
   props->deviceUUID[4] = 1;
   /* driverUUID: a hash of driverInfo, so never the blob's. */
   hash_uuid(props->driverUUID, driver_info, strlen(driver_info) + 1);
   /* VK_EXT_host_image_copy: the image layouts follow this build's rules. */
   memcpy(props->optimalTilingLayoutUUID, props->driverUUID, VK_UUID_SIZE);
   if (p->arch_major == 7)
      pipeline_cache_uuid(props->pipelineCacheUUID, MALI_SHADER_CACHE_ID_V7,
                          sizeof(MALI_SHADER_CACHE_ID_V7), p->gpu_id);
   else if (p->arch_major == 9)
      pipeline_cache_uuid(props->pipelineCacheUUID, MALI_SHADER_CACHE_ID_V9,
                          sizeof(MALI_SHADER_CACHE_ID_V9), p->gpu_id);
   else
      pipeline_cache_uuid(props->pipelineCacheUUID, MALI_SHADER_CACHE_ID,
                          sizeof(MALI_SHADER_CACHE_ID), p->gpu_id);
}

/* ---------------------------------------------------------------------- */
/* Queries we implement ourselves                                          */

VKAPI_ATTR void VKAPI_CALL
mali_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                             uint32_t *pQueueFamilyPropertyCount,
                                             VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(mali_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = (VkQueueFamilyProperties) {
         .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                       VK_QUEUE_TRANSFER_BIT,
         .queueCount = MALI_QUEUE_COUNT,
         .timestampValidBits = pdev->timestamp_hz ? 64 : 0,
         .minImageTransferGranularity = { 1, 1, 1 },
      };
      /* No pNext structure we know is filled: we expose no global
       * priorities and no other queue-family extension. */
   }
}

VKAPI_ATTR void VKAPI_CALL
mali_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                        VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(mali_physical_device, pdev, physicalDevice);
   pMemoryProperties->memoryProperties = pdev->memory;

   vk_foreach_struct(stype, ext, pMemoryProperties->pNext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = ext;
         const uint64_t used = p_atomic_read(&mali_heap_used);

         for (unsigned i = 0; i < VK_MAX_MEMORY_HEAPS; i++) {
            b->heapBudget[i] = 0;
            b->heapUsage[i] = 0;
         }
         /* One heap (init_memory above). The budget never drops below our
          * own usage and never exceeds the heap: min(heap size, usage +
          * available system memory), no margin held back. */
         b->heapUsage[0] = used;
         b->heapBudget[0] = vk_physical_device_heap_budget(
            available_memory(pdev), 1.0f, pdev->memory.memoryHeaps[0].size, used);
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }
}

/* ---------------------------------------------------------------------- */
/* Creation                                                                */

/* Collects the kbase layer's messages while probing a node, so a node
 * that does not exist costs no log line. */
struct probe_log {
   char text[512];
   size_t len;
};

static void
probe_log_append(void *user, const char *msg)
{
   struct probe_log *l = user;
   int n = snprintf(l->text + l->len, sizeof(l->text) - l->len, "%s%s",
                    l->len ? "; " : "", msg);
   if (n > 0)
      l->len = MIN2(l->len + (size_t)n, sizeof(l->text) - 1);
}

static VkResult
physical_device_create(struct mali_instance *instance, const char *path,
                       struct vk_physical_device **out)
{
   struct probe_log log = { .len = 0 };
   struct mali_kbase *kb;

   /*
    * Like the blob, open a kbase context just to read the GPU
    * properties, then close it again. Each VkDevice opens its own.
    */
   const struct mali_kbase_create_info info = {
      .device_path = path,
      .backend = instance->kbase_backend,
      .log = probe_log_append,
      .log_user = &log,
   };
   enum mali_kbase_result r = mali_kbase_create(&info, &kb);
   if (r == MALI_KBASE_ERROR_DEVICE_NOT_FOUND)
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   if (r != MALI_KBASE_SUCCESS) {
      mesa_logw("malisx2: skipping %s: %s (%s)", path, mali_kbase_result_str(r),
                log.text);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   struct mali_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      mali_kbase_destroy(kb);
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   snprintf(pdev->path, sizeof(pdev->path), "%s", path);
   pdev->props = kb->props;
   pdev->cs_work_registers = kb->glb.cs_work_registers;
   pdev->arch = pdev->props.arch_major;
   /* Mesa's model table keys the command-stream parts by the low byte of
    * CORE_FEATURES (what panthor reports as the variant) and lists the
    * job-manager parts as variant 0 (the panfrost kernel driver reports
    * none). */
   pdev->model = pan_get_model(pdev->props.gpu_id,
                               pdev->arch >= 10 ? pdev->props.core_features & 0xff : 0,
                               pdev->props.core_count, pdev->props.gpu_features);
   const enum mali_kbase_frontend frontend = kb->frontend;
   /* A job-manager kbase built without sync files (the RK3326's 4.4 BSP
    * one) answers STREAM_CREATE with ENOENT: its fences and semaphores
    * then get no SYNC_FD handle type (mali_sync.c). */
   bool sync_files = true;
   if (frontend == MALI_KBASE_FRONTEND_JM) {
      int sfd;
      if (mali_kbase_stream_create(kb, "malisx2_probe", &sfd) == MALI_KBASE_SUCCESS)
         close(sfd);
      else
         sync_files = false;
   }
   mali_kbase_destroy(kb);

   /* The arch has to match the frontend the kernel speaks: CSF with v11,
    * the job manager with v7 and v9. */
   const bool arch_ok =
      (pdev->arch == MALI_PAN_ARCH && frontend == MALI_KBASE_FRONTEND_CSF) ||
      (mali_arch_is_jm(pdev->arch) && frontend == MALI_KBASE_FRONTEND_JM &&
       /* Until Midgard can render, an app is better told there is no GPU. */
       (pdev->arch != 5 || getenv("MALISX2_MIDGARD")));
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
   if (!arch_ok || !mali_device_name(&pdev->props, name, sizeof(name))) {
      mesa_logw("malisx2: skipping %s: GPU product 0x%04x (arch %u) is not "
                "one this driver was built for (arch %u, arch 9, or the "
                "Mali-G31, Mali-G52 or Mali-G76 of arch 7)", path,
                pdev->props.product_id, pdev->props.arch_major, MALI_PAN_ARCH);
      vk_free(&instance->vk.alloc, pdev);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   /* Midgard: AFBC waits for milestone 6. */
   pdev->afbc = pdev->arch != 5 && !(pdev->arch == 7 && pdev->props.product_major == 3);
   /* MALISX2_AFBC=0: no AFBC images (for measuring what compression costs). */
   if (debug_get_bool_option("MALISX2_AFBC", true) == false)
      pdev->afbc = false;
   pdev->timestamp_hz = timestamp_frequency();
   init_memory(pdev);
   /* driverInfo carries the shader cache ID, not the commit; say which build
    * this is here. No "malisx2:" prefix: the corpus tools count those lines
    * as warnings. */
   mesa_logi("malisx2 build %s, driverInfo %s", MALI_GIT_SHA,
            driver_info_for_arch(pdev->arch));

   struct vk_features features;
   struct vk_properties props;
   get_features(&features, pdev->arch);
   get_properties(pdev, name, &props);

   const struct vk_device_extension_table extensions =
      device_extensions_for_arch(pdev->arch);

   struct vk_physical_device_dispatch_table dispatch;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch, &mali_physical_device_entrypoints, true);
#ifndef __ANDROID__
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch, &wsi_physical_device_entrypoints, false);
#endif

   VkResult result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                             &extensions, &features,
                                             &props, &dispatch);
   if (result != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, pdev);
      return result;
   }
   vk_physical_device_dispatch_table_from_entrypoints(
      &pdev->vk.dispatch_table, &mali_waist_physical_device_entrypoints, false);

   if (sync_files)
      pdev->vk.supported_sync_types = pdev->arch == 5 ? mali_v5_sync_types()
                                      : pdev->arch == 7 ? mali_v7_sync_types()
                                      : pdev->arch == 9 ? mali_v9_sync_types()
                                                        : mali_v11_sync_types();
   else
      pdev->vk.supported_sync_types = pdev->arch == 5 ? mali_v5_sync_types_no_sync_file()
                                      : pdev->arch == 7 ? mali_v7_sync_types_no_sync_file()
                                      : pdev->arch == 9 ? mali_v9_sync_types_no_sync_file()
                                                        : mali_v11_sync_types_no_sync_file();
   if (!sync_files)
      mesa_logi("malisx2 kbase without sync files (STREAM_CREATE failed): fences and "
                "semaphores have no SYNC_FD handle type");

   /* Compiled shaders are what pipeline caches hold. */
   pdev->vk.pipeline_cache_import_ops = pdev->arch == 5 ? mali_v5_pipeline_cache_import_ops
                                        : pdev->arch == 7 ? mali_v7_pipeline_cache_import_ops
                                        : pdev->arch == 9 ? mali_v9_pipeline_cache_import_ops
                                                          : mali_v11_pipeline_cache_import_ops;

#ifndef __ANDROID__
   /* Last: wsi_device_init asks the runtime what the device can export,
    * which needs the sync types and pipeline-cache ops above. */
   result = mali_wsi_init(pdev);
   if (result != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      vk_free(&instance->vk.alloc, pdev);
      return result;
   }
#endif

   *out = &pdev->vk;
   return VK_SUCCESS;
}

VkResult
mali_physical_devices_enumerate(struct vk_instance *vk_instance)
{
   struct mali_instance *instance = container_of(vk_instance, struct mali_instance, vk);
   const bool os_backend = instance->kbase_backend == mali_kbase_os_backend();

   for (unsigned i = 0; i < MALI_MAX_PHYSICAL_DEVICES; i++) {
      char path[32];
      snprintf(path, sizeof(path), "/dev/mali%u", i);

      /* The blob checks each node with access() first. With a test
       * backend the node exists only in the fake, so we ask it. */
      if (os_backend && access(path, F_OK) != 0)
         continue;

      struct vk_physical_device *pdev;
      VkResult result = physical_device_create(instance, path, &pdev);
      if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
         continue;
      if (result != VK_SUCCESS)
         return result;
      list_addtail(&pdev->link, &vk_instance->physical_devices.list);
   }
   return VK_SUCCESS;
}

void
mali_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct mali_physical_device *pdev =
      container_of(vk_pdev, struct mali_physical_device, vk);
#ifndef __ANDROID__
   mali_wsi_finish(pdev);
#endif
   vk_physical_device_finish(&pdev->vk);
   vk_free(&pdev->vk.instance->alloc, pdev);
}
