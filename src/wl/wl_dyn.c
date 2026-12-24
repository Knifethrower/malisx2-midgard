/*
 * SPDX-License-Identifier: MIT
 */

/*
 * libwayland-client without a dependency on it: one driver file has to load on
 * systems with no Wayland at all. Mesa's Wayland WSI calls wl_* as usual, and each
 * of those is a jump through a pointer filled from the system's library, if it has
 * one. Jumps, because wl_proxy_marshal_flags is variadic and can't be forwarded
 * from C. An application can only reach this code with a wl_surface in its hand,
 * so the library is there when it is called.
 *
 * The wl_*_interface objects come from wayland.xml's generated code, compiled in.
 * libwayland goes by the names and signatures in them, not their addresses.
 */

#include <dlfcn.h>
#include <stddef.h>

#if !defined(__aarch64__)
#error "the jumps below are aarch64"
#endif

#define WL_FUNCTIONS(X)                \
   X(wl_array_add)                     \
   X(wl_array_copy)                    \
   X(wl_array_init)                    \
   X(wl_array_release)                 \
   X(wl_display_cancel_read)           \
   X(wl_display_create_queue)          \
   X(wl_display_dispatch_queue)        \
   X(wl_display_dispatch_queue_pending)\
   X(wl_display_flush)                 \
   X(wl_display_get_error)             \
   X(wl_display_get_fd)                \
   X(wl_display_prepare_read_queue)    \
   X(wl_display_read_events)           \
   X(wl_display_roundtrip_queue)       \
   X(wl_event_queue_destroy)           \
   X(wl_list_empty)                    \
   X(wl_list_init)                     \
   X(wl_list_insert)                   \
   X(wl_list_insert_list)              \
   X(wl_list_length)                   \
   X(wl_list_remove)                   \
   X(wl_proxy_add_listener)            \
   X(wl_proxy_create_wrapper)          \
   X(wl_proxy_destroy)                 \
   X(wl_proxy_get_id)                  \
   X(wl_proxy_get_user_data)           \
   X(wl_proxy_get_version)             \
   X(wl_proxy_marshal_array_flags)     \
   X(wl_proxy_marshal_flags)           \
   X(wl_proxy_set_queue)               \
   X(wl_proxy_set_user_data)           \
   X(wl_proxy_wrapper_destroy)

#define X(name)                                                                \
   void *wl_dyn_##name __attribute__((visibility("hidden")));                  \
   __asm__(".text\n"                                                           \
           ".global " #name "\n"                                               \
           ".hidden " #name "\n"                                               \
           ".type " #name ", %function\n" #name ":\n"                          \
           "   adrp x16, wl_dyn_" #name "\n"                                   \
           "   ldr x16, [x16, :lo12:wl_dyn_" #name "]\n"                       \
           "   br x16\n"                                                       \
           ".size " #name ", . - " #name "\n");
WL_FUNCTIONS(X)
#undef X

__attribute__((constructor)) static void
wl_dyn_load(void)
{
   void *h = dlopen("libwayland-client.so.0", RTLD_NOW | RTLD_LOCAL);
   if (!h)
      return;
#define X(name) wl_dyn_##name = dlsym(h, #name);
   WL_FUNCTIONS(X)
#undef X
}
