/*
 * SPDX-License-Identifier: MIT
 */

/*
 * The kbase layer on the Panfrost kernel driver (a /dev/dri/renderD node), for
 * job-manager GPUs on kernels with no kbase, such as ROCKNIX on the H700. The
 * queue above keeps building kbase atoms and reading kbase events: this file
 * gives them the same meaning with DRM_PANFROST_SUBMIT and syncobjs.
 *
 *   hardware atom      one SUBMIT; its syncobj takes the job's fence, and the
 *                      fences of its dependencies are its in_syncs
 *   FENCE_WAIT         no job: the sync file's fence goes into the atom's syncobj
 *   dependency-only    no job and no fence: what it waits for is a set of atoms
 *   FENCE_TRIGGER      likewise, and its sync file merges the fences of that set
 *   EVENT_SET, _RESET  a SUBMIT of one Write Value job on the event's word
 *   EVENT_WAIT         dependency-only: what it follows includes every EVENT_SET
 *                      submitted before it. An event that only vkSetEvent sets,
 *                      after the submit, is not waited for: DRM_PANFROST_SUBMIT
 *                      takes no fence that does not exist yet
 *
 * Each atom keeps that set (flat) as a bitmap of atom numbers, so a dependency
 * on an atom without a fence becomes the fences behind it. Events do not come
 * from the kernel: read_events looks at the oldest unfinished job of each slot
 * (a slot's jobs depend on each other, so they finish in order) and at the fence
 * waits, and makes up the event of whatever has finished. A job that failed has
 * an error on its fence, which reaches user space through a sync file.
 *
 * What kbase offers and Panfrost does not: a fault's event code (the kernel log
 * has it), and dependencies that fail their dependents. A failure makes the
 * device lost above this layer, so the second one does not change anything.
 *
 * No SUBMIT lists its buffers. Panfrost keeps every BO of a file mapped until
 * its handle is closed whatever is on the GPU, and Vulkan already makes the
 * application keep memory alive while it is in use. Scanout buffers get the
 * present's sync file (wsi->no_dma_buf_implicit_sync), as on kbase.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>

#include "drm-uapi/drm.h"
#include "drm-uapi/panfrost_drm.h"
#include "drm-uapi/sync_file.h"

#include "kbase_priv.h"

/* A tiler heap BO: as Mesa's gallium driver sizes them. Every BO of a file has
 * to fit in the file's 4 GiB of GPU VA, and heaps take their whole size from it,
 * backed or not. */
#define PF_HEAP_MAX_SIZE (64ull << 20)

enum pf_kind {
   PF_JOB,
   PF_FENCE_WAIT,
   PF_DEP,
   PF_FENCE_TRIGGER,
};

#define PF_SLOT_FRAG 0
#define PF_SLOT_VTC 1
#define PF_SLOT_NONE 2

struct pf_atom {
   bool live;           /* submitted, event not made yet */
   bool done;           /* its own fence has signalled (jobs and fence waits) */
   uint8_t kind;
   uint8_t slot;
   uint32_t syncobj;    /* created on first use, kept for the number's next atom */
   uint32_t event_code;
   uint64_t udata[2];
   uint32_t flat[8];    /* atoms it waits for that have fences, by number */
};

struct pf_import {
   uint32_t handle;
   uint32_t refs;
};

struct mali_kbase_pf {
   pthread_mutex_t lock;
   struct mali_kbase_bo event_jobs;  /* one Write Value job per atom number */
   uint32_t signaled;   /* an always-signaled syncobj, for an empty trigger */
   struct pf_atom atoms[256];
   /* The live atoms in submission order. */
   uint8_t order[256];
   unsigned count;
   /* Imports of one dma-buf share a GEM handle, which has to be closed once. */
   struct pf_import *imports;
   unsigned import_count, import_room;
};

/* ---------------------------------------------------------------------- */
/* Helpers                                                                 */

static long
pf_ioctl(struct mali_kbase *kb, unsigned long request, void *arg)
{
   long ret;
   do {
      ret = kb_ioctl(kb, request, arg);
   } while (ret == -EAGAIN || ret == -EINTR);
   return ret;
}

static inline bool
flat_test(const uint32_t *f, unsigned n)
{
   return (f[n / 32] >> (n % 32)) & 1;
}

static inline void
flat_set(uint32_t *f, unsigned n)
{
   f[n / 32] |= 1u << (n % 32);
}

static inline bool
flat_empty(const uint32_t *f)
{
   for (unsigned i = 0; i < 8; i++) {
      if (f[i])
         return false;
   }
   return true;
}

static long
syncobj_create(struct mali_kbase *kb, uint32_t flags, uint32_t *handle)
{
   struct drm_syncobj_create c = {.flags = flags};
   long ret = pf_ioctl(kb, DRM_IOCTL_SYNCOBJ_CREATE, &c);
   if (ret >= 0)
      *handle = c.handle;
   return ret;
}

/* The atom's syncobj, with whichever fence it last held: only ever read after
 * the atom has given it a new one. */
static long
atom_syncobj(struct mali_kbase *kb, struct pf_atom *a)
{
   return a->syncobj ? 0 : syncobj_create(kb, 0, &a->syncobj);
}

static int
syncobj_export(struct mali_kbase *kb, uint32_t handle)
{
   struct drm_syncobj_handle h = {
      .handle = handle,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
      .fd = -1,
   };
   long ret = pf_ioctl(kb, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h);
   if (ret < 0) {
      errno = (int)-ret;
      return -1;
   }
   return h.fd;
}

/* 1 signalled, 0 not yet, negative -errno. abs_ns on CLOCK_MONOTONIC. */
static long
syncobj_wait_any(struct mali_kbase *kb, const uint32_t *handles, unsigned n, int64_t abs_ns)
{
   struct drm_syncobj_wait w = {
      .handles = (uint64_t)(uintptr_t)handles,
      .timeout_nsec = abs_ns,
      .count_handles = n,
   };
   long ret = pf_ioctl(kb, DRM_IOCTL_SYNCOBJ_WAIT, &w);
   if (ret == -ETIME)
      return 0;
   return ret < 0 ? ret : 1;
}

/* The fence's error, through a sync file: 0, or negative. */
static int
syncobj_status(struct mali_kbase *kb, uint32_t handle)
{
   int fd = syncobj_export(kb, handle);
   if (fd < 0)
      return 0;
   struct sync_file_info info;
   memset(&info, 0, sizeof(info));
   int status = 0;
   if (ioctl(fd, SYNC_IOC_FILE_INFO, &info) == 0 && info.status < 0)
      status = info.status;
   close(fd);
   return status;
}

/* ---------------------------------------------------------------------- */
/* Properties                                                              */

static uint64_t
pf_param(struct mali_kbase *kb, uint32_t param, uint64_t fallback)
{
   struct drm_panfrost_get_param g = {.param = param};
   return pf_ioctl(kb, DRM_IOCTL_PANFROST_GET_PARAM, &g) < 0 ? fallback : g.value;
}

static unsigned
popcount64_(uint64_t v)
{
   return (unsigned)__builtin_popcountll(v);
}

/* What the kbase kernel works out for GET_GPUPROPS, from the same registers. */
static void
pf_load_props(struct mali_kbase *kb)
{
   struct mali_kbase_gpu_props *p = &kb->props;
   memset(p, 0, sizeof(*p));

   p->product_id = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_GPU_PROD_ID, 0);
   const uint32_t revision = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_GPU_REVISION, 0);
   p->gpu_id = ((uint64_t)p->product_id << 16) | revision;
   p->version_status = revision & 0xf;
   p->minor_revision = (revision >> 4) & 0xff;
   p->major_revision = (revision >> 12) & 0xf;
   p->log2_program_counter_size = 24;

   for (unsigned i = 0; i < 4; i++) {
      p->raw_texture_features[i] =
         (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_TEXTURE_FEATURES0 + i, 0);
      p->texture_features[i] = p->raw_texture_features[i];
   }
   for (unsigned i = 0; i < 3; i++)
      p->js_features[i] = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_JS_FEATURES0 + i, 0);

   p->shader_present = pf_param(kb, DRM_PANFROST_PARAM_SHADER_PRESENT, 0);
   p->tiler_present = pf_param(kb, DRM_PANFROST_PARAM_TILER_PRESENT, 0);
   p->l2_present = pf_param(kb, DRM_PANFROST_PARAM_L2_PRESENT, 0);
   p->stack_present = pf_param(kb, DRM_PANFROST_PARAM_STACK_PRESENT, 0);
   p->l2_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_L2_FEATURES, 0);
   p->core_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_CORE_FEATURES, 0);
   p->mem_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_MEM_FEATURES, 0);
   p->mmu_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_MMU_FEATURES, 0);
   p->as_present = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_AS_PRESENT, 0);
   p->js_present = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_JS_PRESENT, 0);
   p->tiler_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_TILER_FEATURES, 0);

   p->thread_max_threads = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_MAX_THREADS, 0);
   p->thread_max_workgroup_size =
      (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_THREAD_MAX_WORKGROUP_SZ, 0);
   p->thread_max_barrier_size =
      (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_THREAD_MAX_BARRIER_SZ, 0);
   p->thread_features = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_THREAD_FEATURES, 0);
   p->thread_tls_alloc = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_THREAD_TLS_ALLOC, 0);
   p->coherency_mode = (uint32_t)pf_param(kb, DRM_PANFROST_PARAM_SELECTED_COHERENCY,
                                          DRM_PANFROST_GPU_COHERENCY_NONE);

   /* mali_kbase_gpuprops.c, with its defaults. */
   p->l2_log2_line_size = p->l2_features & 0xff;
   p->l2_log2_cache_size = (p->l2_features >> 16) & 0xff;
   p->l2_num_l2_slices = ((p->mem_features >> 8) & 0xf) + 1;
   p->tiler_bin_size_bytes = 1u << (p->tiler_features & 0x3f);
   p->tiler_max_active_levels = (p->tiler_features >> 8) & 0xf;
   p->max_threads = p->thread_max_threads ? p->thread_max_threads : 256;
   p->max_workgroup_size = p->thread_max_workgroup_size ? p->thread_max_workgroup_size : 256;
   p->max_barrier_size = p->thread_max_barrier_size ? p->thread_max_barrier_size : 256;
   p->tls_alloc = p->thread_tls_alloc ? p->thread_tls_alloc : p->max_threads;
   p->max_registers = (p->thread_features & 0xffff) ? p->thread_features & 0xffff : 256;
   p->max_task_queue = (p->thread_features >> 16) & 0xff;

   p->num_core_groups = popcount64_(p->l2_present);
   p->num_coherent_groups = 1;
   p->coherency = p->mem_features;
   p->coherent_group_core_mask[0] = p->shader_present;

   p->arch_major = (p->product_id >> 12) & 0xf;
   p->arch_minor = (p->product_id >> 8) & 0xf;
   p->arch_rev = (p->product_id >> 4) & 0xf;
   p->product_major = p->product_id & 0xf;
   p->core_count = popcount64_(p->shader_present);
   p->coherent_group_num_cores[0] = p->core_count;
   /* A Panfrost file's GPU VA is 4 GiB, whatever the MMU can do. */
   p->va_bits = 32;

   struct sysinfo si;
   if (sysinfo(&si) == 0)
      p->gpu_available_memory_size = (uint64_t)si.totalram * si.mem_unit;
}

/* ---------------------------------------------------------------------- */
/* Context                                                                 */

/* Whether the path is a node this file handles rather than kbase's. */
bool
kb_pf_is_path(const char *path)
{
   return strncmp(path, "/dev/dri/", 9) == 0;
}

enum mali_kbase_result
kb_pf_init(struct mali_kbase *kb)
{
   char name[32] = {0};
   struct drm_version v = {.name = name, .name_len = sizeof(name) - 1};
   long ret = pf_ioctl(kb, DRM_IOCTL_VERSION, &v);
   if (ret < 0 || strcmp(name, "panfrost") != 0)
      return MALI_KBASE_ERROR_DEVICE_NOT_FOUND;

   struct mali_kbase_pf *pf = calloc(1, sizeof(*pf));
   if (!pf)
      return MALI_KBASE_ERROR_OUT_OF_HOST_MEMORY;
   pthread_mutex_init(&pf->lock, NULL);
   kb->pf = pf;
   kb->frontend = MALI_KBASE_FRONTEND_JM;
   kb->uk_major = (uint16_t)v.version_major;
   kb->uk_minor = (uint16_t)v.version_minor;
   kb->context_created = true;
   pf_load_props(kb);
   if (!kb->props.product_id) {
      KB_LOG(kb, "panfrost answered no GPU product");
      return MALI_KBASE_ERROR_MALFORMED_PROPERTIES;
   }
   if (syncobj_create(kb, DRM_SYNCOBJ_CREATE_SIGNALED, &pf->signaled) < 0) {
      KB_LOG(kb, "this kernel has no syncobjs");
      return MALI_KBASE_ERROR_INCOMPATIBLE_KERNEL;
   }
   return MALI_KBASE_SUCCESS;
}

/* The fd's close takes the BOs and syncobjs with it. */
void
kb_pf_finish(struct mali_kbase *kb)
{
   struct mali_kbase_pf *pf = kb->pf;
   if (!pf)
      return;
   pthread_mutex_destroy(&pf->lock);
   free(pf->imports);
   free(pf);
   kb->pf = NULL;
}

/* ---------------------------------------------------------------------- */
/* Memory                                                                  */

static void
gem_close(struct mali_kbase *kb, uint32_t handle)
{
   struct drm_gem_close c = {.handle = handle};
   long ret = pf_ioctl(kb, DRM_IOCTL_GEM_CLOSE, &c);
   if (ret < 0)
      KB_LOG(kb, "GEM_CLOSE %u failed: %s", handle, strerror((int)-ret));
}

enum mali_kbase_result
kb_pf_map(struct mali_kbase *kb, struct mali_kbase_bo *bo)
{
   if (bo->attrs & MALI_KBASE_BO_CPU_MAPPED)
      return MALI_KBASE_SUCCESS;
   struct drm_panfrost_mmap_bo m = {.handle = bo->handle};
   long ret = pf_ioctl(kb, DRM_IOCTL_PANFROST_MMAP_BO, &m);
   if (ret < 0) {
      KB_LOG(kb, "MMAP_BO of handle %u failed: %s", bo->handle, strerror((int)-ret));
      return MALI_KBASE_ERROR_MAP_FAILED;
   }
   int prot = PROT_NONE;
   if (bo->flags & KB_MEM_PROT_CPU_RD)
      prot |= PROT_READ;
   if (bo->flags & KB_MEM_PROT_CPU_WR)
      prot |= PROT_WRITE;
   void *p = kb->backend->mmap(kb->backend->priv, bo->size, prot, kb->fd, m.offset);
   if (p == MAP_FAILED) {
      KB_LOG(kb, "mmap of handle %u (%llu bytes) failed: %s", bo->handle,
             (unsigned long long)bo->size, strerror(errno));
      return MALI_KBASE_ERROR_MAP_FAILED;
   }
   bo->cpu = p;
   bo->attrs |= MALI_KBASE_BO_CPU_MAPPED;
   return MALI_KBASE_SUCCESS;
}

enum mali_kbase_result
kb_pf_alloc(struct mali_kbase *kb, const struct mali_kbase_alloc_info *info, uint64_t va_pages,
            uint64_t flags, struct mali_kbase_bo *bo)
{
   uint64_t size = va_pages << KB_PAGE_SHIFT;
   const bool heap = (flags & KB_MEM_GROW_ON_GPF) != 0;
   /* The size comes back in bo->size, which is what the heap descriptor uses. */
   if (heap && size > PF_HEAP_MAX_SIZE)
      size = PF_HEAP_MAX_SIZE;
   if (size > UINT32_MAX) {
      KB_LOG(kb, "alloc: %llu bytes do not fit a Panfrost BO", (unsigned long long)size);
      return MALI_KBASE_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint32_t bo_flags = 0;
   if (!(flags & KB_MEM_PROT_GPU_EX))
      bo_flags |= PANFROST_BO_NOEXEC;
   if (heap)
      bo_flags |= PANFROST_BO_HEAP;
   /* Only memory the application asked to read fast is cached: everything of
    * ours is written and never read back. */
   const bool want_wb = info->mem_class == MALI_KBASE_MEM_CLASS_DEVICE_CPU_CACHED && !heap;

   struct drm_panfrost_create_bo c = {
      .size = (uint32_t)size,
      .flags = bo_flags | (want_wb ? PANFROST_BO_WB_MMAP : 0),
   };
   long ret = pf_ioctl(kb, DRM_IOCTL_PANFROST_CREATE_BO, &c);
   bool wb = want_wb;
   if (ret == -EINVAL && want_wb) {
      /* A kernel before PANFROST_BO_WB_MMAP. */
      wb = false;
      c.flags = bo_flags;
      ret = pf_ioctl(kb, DRM_IOCTL_PANFROST_CREATE_BO, &c);
   }
   if (ret < 0) {
      KB_LOG(kb, "CREATE_BO of %llu bytes, flags 0x%x failed: %s", (unsigned long long)size,
             c.flags, strerror((int)-ret));
      return kb_result_from_errno((int)-ret, KB_ERRNO_DEVICE_MEMORY);
   }

   bo->gpu_va = c.offset;
   bo->size = size;
   bo->va_pages = size >> KB_PAGE_SHIFT;
   bo->flags = flags;
   bo->handle = c.handle;
   bo->attrs = (wb ? MALI_KBASE_BO_CPU_CACHED : 0) | (heap ? MALI_KBASE_BO_GROW_ON_GPF : 0);

   /* Panfrost refuses a CPU mapping of a heap. */
   if (!heap && (flags & (KB_MEM_PROT_CPU_RD | KB_MEM_PROT_CPU_WR))) {
      enum mali_kbase_result r = kb_pf_map(kb, bo);
      if (r != MALI_KBASE_SUCCESS) {
         gem_close(kb, c.handle);
         memset(bo, 0, sizeof(*bo));
         return r;
      }
   }
   return MALI_KBASE_SUCCESS;
}

void
kb_pf_unmap(struct mali_kbase *kb, struct mali_kbase_bo *bo)
{
   if (!(bo->attrs & MALI_KBASE_BO_CPU_MAPPED))
      return;
   kb->backend->munmap(kb->backend->priv, bo->cpu, bo->size);
   bo->cpu = NULL;
   bo->attrs &= ~MALI_KBASE_BO_CPU_MAPPED;
}

void
kb_pf_free(struct mali_kbase *kb, struct mali_kbase_bo *bo)
{
   kb_pf_unmap(kb, bo);
   if (bo->attrs & MALI_KBASE_BO_IMPORTED) {
      struct mali_kbase_pf *pf = kb->pf;
      bool close_it = true;
      pthread_mutex_lock(&pf->lock);
      for (unsigned i = 0; i < pf->import_count; i++) {
         if (pf->imports[i].handle != bo->handle)
            continue;
         if (--pf->imports[i].refs)
            close_it = false;
         else
            pf->imports[i] = pf->imports[--pf->import_count];
         break;
      }
      pthread_mutex_unlock(&pf->lock);
      if (!close_it)
         return;
   }
   gem_close(kb, bo->handle);
}

enum mali_kbase_result
kb_pf_import_dmabuf(struct mali_kbase *kb, int fd, uint64_t flags, struct mali_kbase_bo *bo)
{
   struct mali_kbase_pf *pf = kb->pf;
   const off_t end = lseek(fd, 0, SEEK_END);
   if (end <= 0)
      return MALI_KBASE_ERROR_OUT_OF_DEVICE_MEMORY;

   pthread_mutex_lock(&pf->lock);
   struct drm_prime_handle ph = {.fd = fd};
   long ret = pf_ioctl(kb, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph);
   if (ret < 0) {
      pthread_mutex_unlock(&pf->lock);
      KB_LOG(kb, "PRIME_FD_TO_HANDLE of dma-buf fd %d failed: %s", fd, strerror((int)-ret));
      return kb_result_from_errno((int)-ret, KB_ERRNO_DEVICE_MEMORY);
   }
   bool seen = false;
   for (unsigned i = 0; i < pf->import_count; i++) {
      if (pf->imports[i].handle == ph.handle) {
         pf->imports[i].refs++;
         seen = true;
         break;
      }
   }
   if (!seen) {
      if (pf->import_count == pf->import_room) {
         const unsigned room = pf->import_room ? pf->import_room * 2 : 16;
         struct pf_import *n = realloc(pf->imports, room * sizeof(*n));
         if (!n) {
            pthread_mutex_unlock(&pf->lock);
            gem_close(kb, ph.handle);
            return MALI_KBASE_ERROR_OUT_OF_HOST_MEMORY;
         }
         pf->imports = n;
         pf->import_room = room;
      }
      pf->imports[pf->import_count++] = (struct pf_import){.handle = ph.handle, .refs = 1};
   }
   pthread_mutex_unlock(&pf->lock);

   struct drm_panfrost_get_bo_offset o = {.handle = ph.handle};
   ret = pf_ioctl(kb, DRM_IOCTL_PANFROST_GET_BO_OFFSET, &o);
   bo->handle = ph.handle;
   bo->attrs = MALI_KBASE_BO_IMPORTED;
   if (ret < 0) {
      KB_LOG(kb, "GET_BO_OFFSET failed: %s", strerror((int)-ret));
      kb_pf_free(kb, bo);
      memset(bo, 0, sizeof(*bo));
      return MALI_KBASE_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   bo->gpu_va = o.offset;
   bo->size = (uint64_t)end;
   bo->va_pages = (uint64_t)end >> KB_PAGE_SHIFT;
   bo->flags = flags;
   /* As on kbase: CPU access goes through an mmap of the dma-buf itself. */
   bo->cpu = NULL;
   return MALI_KBASE_SUCCESS;
}

/* ---------------------------------------------------------------------- */
/* Submission                                                              */

/* All of the set in one sync file, in *out. Under pf->lock. */
static long
flat_to_sync_file(struct mali_kbase *kb, const uint32_t *flat, int *out)
{
   struct mali_kbase_pf *pf = kb->pf;
   int fd = -1;
   for (unsigned n = 1; n < 256; n++) {
      if (!flat_test(flat, n))
         continue;
      int one = syncobj_export(kb, pf->atoms[n].syncobj);
      if (one < 0) {
         long err = -(long)errno;
         if (fd >= 0)
            close(fd);
         return err;
      }
      if (fd < 0) {
         fd = one;
         continue;
      }
      struct sync_merge_data m;
      memset(&m, 0, sizeof(m));
      snprintf(m.name, sizeof(m.name), "malisx2");
      m.fd2 = one;
      int r = ioctl(fd, SYNC_IOC_MERGE, &m);
      long err = r ? -(long)errno : 0;
      close(one);
      close(fd);
      if (r)
         return err;
      fd = m.fence;
   }
   if (fd < 0) {
      fd = syncobj_export(kb, pf->signaled);
      if (fd < 0)
         return -(long)errno;
   }
   *out = fd;
   return 0;
}

/* The Write Value job of an event atom, in the atom number's own slot of
 * pf->event_jobs (allocated at the first event; the number comes back only once
 * the job has finished). Layouts: genxml's Job Header and Write Value Job
 * Payload, the same from arch 5 to 9. Under pf->lock. */
#define PF_EVENT_JOB_SIZE 64u

static enum mali_kbase_result
event_job(struct mali_kbase *kb, const struct kb_jm_atom *in, uint64_t *jc)
{
   struct mali_kbase_pf *pf = kb->pf;
   if (!pf->event_jobs.cpu) {
      const struct mali_kbase_alloc_info info = {
         .size = 256 * PF_EVENT_JOB_SIZE,
         .commit_size = 256 * PF_EVENT_JOB_SIZE,
         .flags = MALI_KBASE_FLAGS_DEVICE_UNCACHED,
         .mem_class = MALI_KBASE_MEM_CLASS_INTERNAL,
      };
      enum mali_kbase_result r = mali_kbase_alloc(kb, &info, &pf->event_jobs);
      if (r != MALI_KBASE_SUCCESS)
         return r;
   }
   uint32_t *w = (uint32_t *)((uint8_t *)pf->event_jobs.cpu +
                              in->atom_number * PF_EVENT_JOB_SIZE);
   const uint32_t set = (in->core_req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_EVENT_SET;
   uint32_t job[PF_EVENT_JOB_SIZE / 4] = {0};
   job[4] = 1u | (2u << 1) | (1u << 16); /* 64-bit descriptors, WRITE_VALUE, index 1 */
   job[8] = (uint32_t)in->jc;
   job[9] = (uint32_t)(in->jc >> 32);
   job[10] = 6;                          /* Immediate 32 */
   job[12] = set;
   memcpy(w, job, sizeof(job));
   *jc = pf->event_jobs.gpu_va + in->atom_number * PF_EVENT_JOB_SIZE;
   return MALI_KBASE_SUCCESS;
}

/* One atom. Under pf->lock. */
static enum mali_kbase_result
submit_one(struct mali_kbase *kb, const struct kb_jm_atom *in)
{
   struct mali_kbase_pf *pf = kb->pf;
   struct pf_atom *a = &pf->atoms[in->atom_number];
   uint32_t req = in->core_req;
   uint64_t jc = in->jc;
   long ret = 0;

   memset(a->flat, 0, sizeof(a->flat));
   for (unsigned d = 0; d < 2; d++) {
      const uint8_t id = in->pre_dep[d].atom_id;
      if (!id)
         continue;
      const struct pf_atom *p = &pf->atoms[id];
      if (!p->live)
         continue;
      /* A job's fence already covers what the job waited for. */
      if (p->kind != PF_JOB) {
         for (unsigned i = 0; i < 8; i++)
            a->flat[i] |= p->flat[i];
      }
      if (p->kind == PF_JOB || p->kind == PF_FENCE_WAIT)
         flat_set(a->flat, id);
   }

   a->udata[0] = in->udata[0];
   a->udata[1] = in->udata[1];
   a->event_code = KB_JM_EVENT_DONE;
   a->done = false;
   a->slot = PF_SLOT_NONE;

   if ((req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_EVENT_SET ||
       (req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_EVENT_RESET) {
      enum mali_kbase_result r = event_job(kb, in, &jc);
      if (r != MALI_KBASE_SUCCESS)
         return r;
      req = KB_JM_REQ_V; /* a Write Value job, on the vtc slot */
   } else if ((req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_EVENT_WAIT) {
      req = 0; /* dependency-only */
   }

   if ((req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_FENCE_WAIT) {
      a->kind = PF_FENCE_WAIT;
      const struct kb_fence *f = (const struct kb_fence *)(uintptr_t)in->jc;
      ret = atom_syncobj(kb, a);
      if (ret >= 0) {
         struct drm_syncobj_handle h = {
            .handle = a->syncobj,
            .flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
            .fd = f->fd,
         };
         ret = pf_ioctl(kb, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &h);
      }
      if (ret < 0)
         KB_LOG(kb, "the sync file of a fence wait: %s", strerror((int)-ret));
   } else if ((req & KB_JM_REQ_SOFT_JOB_TYPE) == KB_JM_REQ_SOFT_FENCE_TRIGGER) {
      a->kind = PF_FENCE_TRIGGER;
      struct kb_fence *f = (struct kb_fence *)(uintptr_t)in->jc;
      f->fd = -1;
      ret = flat_to_sync_file(kb, a->flat, &f->fd);
      if (ret < 0)
         KB_LOG(kb, "the sync file of a fence trigger: %s", strerror((int)-ret));
   } else if (req & KB_JM_REQ_SOFT_JOB) {
      KB_LOG(kb, "soft job 0x%x has no meaning on Panfrost", req);
      return MALI_KBASE_ERROR_INVALID_ARGUMENT;
   } else if (!(req & KB_JM_REQ_ATOM_TYPE)) {
      a->kind = PF_DEP;
   } else {
      a->kind = PF_JOB;
      a->slot = (req & KB_JM_REQ_FS) ? PF_SLOT_FRAG : PF_SLOT_VTC;
      uint32_t in_syncs[256];
      unsigned n_in = 0;
      for (unsigned n = 1; n < 256; n++) {
         if (flat_test(a->flat, n))
            in_syncs[n_in++] = pf->atoms[n].syncobj;
      }
      ret = atom_syncobj(kb, a);
      if (ret >= 0) {
         struct drm_panfrost_submit s = {
            .jc = jc,
            .in_syncs = (uint64_t)(uintptr_t)in_syncs,
            .in_sync_count = n_in,
            .out_sync = a->syncobj,
            .requirements = ((req & KB_JM_REQ_FS) ? PANFROST_JD_REQ_FS : 0) |
                            ((req & KB_JM_REQ_PERMON) ? PANFROST_JD_REQ_CYCLE_COUNT : 0),
         };
         ret = pf_ioctl(kb, DRM_IOCTL_PANFROST_SUBMIT, &s);
      }
      if (ret < 0)
         KB_LOG(kb, "SUBMIT of a job chain at 0x%llx failed: %s",
                (unsigned long long)jc, strerror((int)-ret));
   }
   if (ret < 0)
      return kb_result_from_errno((int)-ret, KB_ERRNO_GENERIC);

   a->live = true;
   pf->order[pf->count++] = in->atom_number;
   return MALI_KBASE_SUCCESS;
}

enum mali_kbase_result
kb_pf_jm_submit(struct mali_kbase *kb, const struct kb_jm_atom *atoms, unsigned n)
{
   struct mali_kbase_pf *pf = kb->pf;
   enum mali_kbase_result r = MALI_KBASE_SUCCESS;
   pthread_mutex_lock(&pf->lock);
   for (unsigned i = 0; i < n && r == MALI_KBASE_SUCCESS; i++)
      r = submit_one(kb, &atoms[i]);
   pthread_mutex_unlock(&pf->lock);
   return r;
}

/* ---------------------------------------------------------------------- */
/* Completion                                                              */

/* Whether the atom's event can be made. slot_busy: a slot's older job has not
 * finished, so its newer ones need no look. Under pf->lock. */
static bool
atom_finished(struct mali_kbase *kb, struct pf_atom *a, bool *slot_busy)
{
   if ((a->kind == PF_JOB || a->kind == PF_FENCE_WAIT) && !a->done) {
      if (a->kind == PF_JOB && slot_busy[a->slot])
         return false;
      long r = syncobj_wait_any(kb, &a->syncobj, 1, 0);
      if (r < 0) {
         KB_LOG(kb, "SYNCOBJ_WAIT failed: %s", strerror((int)-r));
         a->done = true;
         a->event_code = KB_JM_EVENT_UNKNOWN;
         return true;
      }
      if (r == 0) {
         if (a->kind == PF_JOB)
            slot_busy[a->slot] = true;
         return false;
      }
      a->done = true;
      const int status = syncobj_status(kb, a->syncobj);
      if (status < 0) {
         if (a->kind == PF_FENCE_WAIT) {
            a->event_code = KB_JM_EVENT_JOB_CANCELLED;
         } else {
            KB_LOG(kb, "a job failed (fence status %d); the kernel log has the fault", status);
            a->event_code = KB_JM_EVENT_UNKNOWN;
         }
      }
   }
   /* A job's fence covers what it waited for; the others wait for theirs here. */
   return a->kind == PF_JOB || flat_empty(a->flat);
}

enum mali_kbase_result
kb_pf_jm_read_events(struct mali_kbase *kb, struct kb_jm_event *ev, unsigned max, unsigned *n)
{
   struct mali_kbase_pf *pf = kb->pf;
   *n = 0;
   pthread_mutex_lock(&pf->lock);
   bool progress = true;
   while (progress && *n < max) {
      progress = false;
      bool slot_busy[3] = {false, false, false};
      unsigned kept = 0;
      for (unsigned i = 0; i < pf->count; i++) {
         const uint8_t num = pf->order[i];
         struct pf_atom *a = &pf->atoms[num];
         if (*n == max || !atom_finished(kb, a, slot_busy)) {
            pf->order[kept++] = num;
            continue;
         }
         struct kb_jm_event *e = &ev[(*n)++];
         memset(e, 0, sizeof(*e));
         e->event_code = a->event_code;
         e->atom_number = num;
         e->udata[0] = a->udata[0];
         e->udata[1] = a->udata[1];
         a->live = false;
         /* The number can come back as another atom: nobody may wait on it. */
         for (unsigned j = i + 1; j < pf->count; j++)
            pf->atoms[pf->order[j]].flat[num / 32] &= ~(1u << (num % 32));
         for (unsigned j = 0; j < kept; j++)
            pf->atoms[pf->order[j]].flat[num / 32] &= ~(1u << (num % 32));
         progress = true;
      }
      pf->count = kept;
   }
   pthread_mutex_unlock(&pf->lock);
   return MALI_KBASE_SUCCESS;
}

int
kb_pf_jm_poll(struct mali_kbase *kb, int timeout_ms)
{
   struct mali_kbase_pf *pf = kb->pf;
   uint32_t handles[256];
   unsigned n = 0;
   bool ready = false;
   bool slot_seen[3] = {false, false, false};

   pthread_mutex_lock(&pf->lock);
   for (unsigned i = 0; i < pf->count && !ready; i++) {
      const struct pf_atom *a = &pf->atoms[pf->order[i]];
      if (a->kind == PF_JOB) {
         if (a->done) {
            ready = true;
         } else if (!slot_seen[a->slot]) {
            slot_seen[a->slot] = true;
            handles[n++] = a->syncobj;
         }
      } else if (a->kind == PF_FENCE_WAIT && !a->done) {
         handles[n++] = a->syncobj;
      } else if (flat_empty(a->flat)) {
         ready = true;
      }
   }
   pthread_mutex_unlock(&pf->lock);
   if (ready)
      return 1;

   struct timespec now;
   clock_gettime(CLOCK_MONOTONIC, &now);
   if (!n) {
      struct timespec d = {.tv_sec = timeout_ms / 1000, .tv_nsec = (timeout_ms % 1000) * 1000000l};
      nanosleep(&d, NULL);
      return 0;
   }
   const int64_t abs_ns = (int64_t)now.tv_sec * 1000000000ll + now.tv_nsec +
                          (int64_t)timeout_ms * 1000000ll;
   long r = syncobj_wait_any(kb, handles, n, abs_ns);
   if (r < 0) {
      errno = (int)-r;
      return -1;
   }
   return r ? 1 : 0;
}

/* A sync file's timeline is the job's own here: callers only keep this fd to
 * name it in FENCE_TRIGGER atoms, which ignore it. */
enum mali_kbase_result
kb_pf_stream_create(struct mali_kbase *kb, int *out_fd)
{
   int fd = eventfd(0, EFD_CLOEXEC);
   if (fd < 0)
      return kb_result_from_errno(errno, KB_ERRNO_GENERIC);
   *out_fd = fd;
   return MALI_KBASE_SUCCESS;
}

enum mali_kbase_result
kb_pf_fence_validate(struct mali_kbase *kb, int fd)
{
   struct sync_file_info info;
   memset(&info, 0, sizeof(info));
   return ioctl(fd, SYNC_IOC_FILE_INFO, &info) == 0 ? MALI_KBASE_SUCCESS
                                                    : MALI_KBASE_ERROR_INVALID_ARGUMENT;
}

enum mali_kbase_result
kb_pf_timeinfo(struct mali_kbase *kb, uint64_t *mono_ns, uint64_t *gpu_ts)
{
   struct timespec ts;
   *gpu_ts = pf_param(kb, DRM_PANFROST_PARAM_SYSTEM_TIMESTAMP, 0);
   clock_gettime(CLOCK_MONOTONIC, &ts);
   *mono_ns = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
   return MALI_KBASE_SUCCESS;
}
