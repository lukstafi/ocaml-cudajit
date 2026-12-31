/* Which driver objects a reset of a primary context has destroyed.

   A context keeps its address over a reset, and the driver reuses the addresses
   of what it held, so an address alone does not tell an old value from a new
   one. An origin does: the context that was current when the driver made the
   object, and how many resets the process had made by then.

   This is in C because it has to be one step with the driver call. In OCaml a
   finalizer can run between any two calls, even without an allocation, and the
   user's hook can make another context current there, or reset one.

   The *_in functions write the origin of what they make, or of the check they
   do. The *_of functions clean up something of the given origin. They return
   CUDAJIT_ENDED, without a driver call, once a reset has destroyed it. A
   function that takes [closed] flags returns CUDAJIT_CLOSED, without a driver
   call, once the program has destroyed the value of one. */

#ifndef CUDAJIT_ORIGIN_H
#define CUDAJIT_ORIGIN_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* A clean-up holds this lock shared, and a reset holds it exclusively. So a
   clean-up in another thread waits for the outcome of a reset in progress. No
   OCaml code runs with the lock held, and the reset itself waits for the work
   that a clean-up can be waiting for. */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
typedef SRWLOCK cudajit_lock;
#define CUDAJIT_LOCK_INIT SRWLOCK_INIT
#define cudajit_init_lock(lock) InitializeSRWLock(lock)
#define cudajit_share(lock) AcquireSRWLockShared(lock)
#define cudajit_unshare(lock) ReleaseSRWLockShared(lock)
#define cudajit_exclude(lock) AcquireSRWLockExclusive(lock)
#define cudajit_unexclude(lock) ReleaseSRWLockExclusive(lock)
#else
#include <pthread.h>
typedef pthread_rwlock_t cudajit_lock;
#define CUDAJIT_LOCK_INIT PTHREAD_RWLOCK_INITIALIZER
#define cudajit_init_lock(lock) pthread_rwlock_init(lock, NULL)
#define cudajit_share(lock) pthread_rwlock_rdlock(lock)
#define cudajit_unshare(lock) pthread_rwlock_unlock(lock)
#define cudajit_exclude(lock) pthread_rwlock_wrlock(lock)
#define cudajit_unexclude(lock) pthread_rwlock_unlock(lock)
#endif

/* Not statuses of the driver. */
#define CUDAJIT_ENDED ((CUresult)0x10000)
#define CUDAJIT_CLOSED ((CUresult)0x10001)

static cudajit_lock cudajit_resets_lock = CUDAJIT_LOCK_INIT;
static uint64_t cudajit_resets = 0;

/* The contexts that were reset. There is one primary context for each device,
   so there are few, and none is removed. */
typedef struct cudajit_reset {
  uint64_t context;
  uint64_t last; /* The number of the last reset, from 1. */
  struct cudajit_reset *next;
} cudajit_reset;
static cudajit_reset *cudajit_reset_contexts = NULL;

/* With the lock held. */
static inline cudajit_reset *cudajit_find_reset(uint64_t context) {
  cudajit_reset *reset = cudajit_reset_contexts;
  while (reset != NULL && reset->context != context) reset = reset->next;
  return reset;
}

/* With the lock held. */
static inline int cudajit_is_ended(const uint64_t *origin) {
  const cudajit_reset *reset = cudajit_find_reset(origin[0]);
  return reset != NULL && origin[1] < reset->last;
}

static inline int cudajit_ended(const uint64_t *origin) {
  int ended;
  cudajit_share(&cudajit_resets_lock);
  ended = cudajit_is_ended(origin);
  cudajit_unshare(&cudajit_resets_lock);
  return ended;
}

/* Before the driver call, and without holding the lock over it: loading a
   module can take long. What is made while another thread resets the context
   then counts as destroyed. The driver call must not follow a refusal: what it
   makes would have no origin that a reset or a check could end. */
static inline CUresult cudajit_read_origin(uint64_t *origin) {
  CUcontext context = NULL;
  const CUresult status = cuCtxGetCurrent(&context);
  if (status != CUDA_SUCCESS) context = NULL;
  origin[0] = (uint64_t)(uintptr_t)context;
  cudajit_share(&cudajit_resets_lock);
  origin[1] = cudajit_resets;
  cudajit_unshare(&cudajit_resets_lock);
  return status;
}

/* Resets the primary context [context] of [dev]. */
static inline CUresult cudajit_cuDevicePrimaryCtxReset(CUdevice dev, CUcontext context) {
  const uint64_t address = (uint64_t)(uintptr_t)context;
  cudajit_reset *fresh = (cudajit_reset *)malloc(sizeof *fresh);
  cudajit_reset *reset;
  CUresult status;
  if (fresh == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
  cudajit_exclude(&cudajit_resets_lock);
  status = cuDevicePrimaryCtxReset(dev);
  if (status == CUDA_SUCCESS) {
    reset = cudajit_find_reset(address);
    if (reset == NULL) {
      reset = fresh;
      fresh = NULL;
      reset->context = address;
      reset->next = cudajit_reset_contexts;
      cudajit_reset_contexts = reset;
    }
    reset->last = ++cudajit_resets;
  }
  cudajit_unexclude(&cudajit_resets_lock);
  free(fresh);
  return status;
}

/* Only the retain names the primary context, which another library can have made
   current. All three calls are one step, so that nothing can come between the
   retain and the release. For the same reason this writes the statuses: a
   returned one would be allocated before the caller can act on the reset. */
static inline void cudajit_reset_primary_ctx(CUdevice dev, CUresult *statuses) {
  CUcontext context = NULL;
  statuses[0] = cuDevicePrimaryCtxRetain(&context, dev);
  if (statuses[0] != CUDA_SUCCESS) return;
  statuses[1] = cudajit_cuDevicePrimaryCtxReset(dev, context);
  statuses[2] = cuDevicePrimaryCtxRelease(dev);
}

/* A stream or a graph is [closed] once its destruction has begun, before the
   driver call that destroys it. This lock is apart from the other since closing
   must not wait for a clean-up that waits for the device. */
static cudajit_lock cudajit_gates_lock = CUDAJIT_LOCK_INIT;

static inline void cudajit_close_gate(int *closed) {
  cudajit_exclude(&cudajit_gates_lock);
  *closed = 1;
  cudajit_unexclude(&cudajit_gates_lock);
}

/* For a driver call that uses the handle, right before it. OCaml cannot make
   this test: the generated binding can run a finalizer after any check there,
   and the user's hook can destroy the value then.

   The lock is not held over the driver call: a launch can wait for the device.
   So another thread can still destroy the value in between. */
static inline int cudajit_is_closed(const int *closed) {
  int result;
  cudajit_share(&cudajit_gates_lock);
  result = *closed;
  cudajit_unshare(&cudajit_gates_lock);
  return result;
}

/* What is made. The handle alone tells whether the driver made something: it
   stays null after a refusal. The caller starts with null, and may never see the
   status. */

static inline CUresult cudajit_cuCtxCreate(CUcontext *context, unsigned int flags, CUdevice dev) {
  const CUresult status = cudajit_cuCtxCreate_compat(context, flags, dev);
  if (status != CUDA_SUCCESS) *context = NULL;
  return status;
}

static inline CUresult cudajit_cuDevicePrimaryCtxRetain(CUcontext *context, CUdevice dev) {
  const CUresult status = cuDevicePrimaryCtxRetain(context, dev);
  if (status != CUDA_SUCCESS) *context = NULL;
  return status;
}

static inline CUresult cudajit_cuMemAlloc_in(CUdeviceptr *ptr, size_t size, uint64_t *origin) {
  CUresult status = cudajit_read_origin(origin);
  if (status == CUDA_SUCCESS) status = cuMemAlloc(ptr, size);
  if (status != CUDA_SUCCESS) *ptr = 0;
  return status;
}

static inline CUresult cudajit_cuMemAllocAsync_in(CUdeviceptr *ptr, size_t size, CUstream stream,
                                                  uint64_t *origin) {
  CUresult status = cudajit_read_origin(origin);
  if (status == CUDA_SUCCESS) status = cuMemAllocAsync(ptr, size, stream);
  if (status != CUDA_SUCCESS) *ptr = 0;
  return status;
}

static inline CUresult cudajit_cuModuleLoadDataEx_in(CUmodule *module, const void *image,
                                                     unsigned int count, CUjit_option *options,
                                                     void **values, uint64_t *origin) {
  CUresult status = cudajit_read_origin(origin);
  if (status == CUDA_SUCCESS) status = cuModuleLoadDataEx(module, image, count, options, values);
  if (status != CUDA_SUCCESS) *module = NULL;
  return status;
}

static inline CUresult cudajit_cuModuleGetGlobal_in(CUdeviceptr *ptr, size_t *size, CUmodule module,
                                                    const char *name, uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  return status == CUDA_SUCCESS ? cuModuleGetGlobal(ptr, size, module, name) : status;
}

static inline CUresult cudajit_cuStreamCreateWithPriority_in(CUstream *stream, unsigned int flags,
                                                             int priority, uint64_t *origin) {
  CUresult status = cudajit_read_origin(origin);
  if (status == CUDA_SUCCESS) status = cuStreamCreateWithPriority(stream, flags, priority);
  if (status != CUDA_SUCCESS) *stream = NULL;
  return status;
}

static inline CUresult cudajit_cuEventCreate_in(CUevent *event, unsigned int flags,
                                                uint64_t *origin) {
  CUresult status = cudajit_read_origin(origin);
  if (status == CUDA_SUCCESS) status = cuEventCreate(event, flags);
  if (status != CUDA_SUCCESS) *event = NULL;
  return status;
}

/* The origin of a graph is that of the captured stream. So this one only tells
   which context to retain, and need not be known. */
static inline CUresult cudajit_cuStreamEndCapture_in(CUstream stream, CUgraph *graph,
                                                     uint64_t *origin) {
  CUresult status;
  (void)cudajit_read_origin(origin);
  status = cuStreamEndCapture(stream, graph);
  if (status != CUDA_SUCCESS) *graph = NULL;
  return status;
}

/* Also writes the status, which the caller may never see: a refusal can end the
   capture too, and then there is no graph to tell. */
static inline CUresult cudajit_cuStreamEndCapture_writing(CUstream stream, CUgraph *graph,
                                                          CUresult *written, uint64_t *origin) {
  *written = cudajit_cuStreamEndCapture_in(stream, graph, origin);
  return *written;
}

static inline CUresult cudajit_cuGraphInstantiateWithFlags_in(CUgraphExec *exec, CUgraph graph,
                                                              unsigned long long flags,
                                                              const int *closed,
                                                              uint64_t *origin) {
  CUresult status;
  (void)cudajit_read_origin(origin);
  if (cudajit_is_closed(closed)) return CUDAJIT_CLOSED;
  status = cuGraphInstantiateWithFlags(exec, graph, flags);
  if (status != CUDA_SUCCESS) *exec = NULL;
  return status;
}

/* Launches and checks. */

static inline CUresult cudajit_cuCtxSynchronize_in(uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  return status == CUDA_SUCCESS ? cuCtxSynchronize() : status;
}

static inline CUresult cudajit_cuStreamSynchronize_in(CUstream stream, uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  return status == CUDA_SUCCESS ? cuStreamSynchronize(stream) : status;
}

static inline CUresult cudajit_cuStreamQuery_in(CUstream stream, uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  return status == CUDA_SUCCESS ? cuStreamQuery(stream) : status;
}

static inline CUresult cudajit_cuGraphLaunch_in(CUgraphExec exec, const int *exec_closed,
                                                CUstream stream, const int *stream_closed,
                                                uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  if (cudajit_is_closed(exec_closed)) return CUDAJIT_CLOSED;
  if (cudajit_is_closed(stream_closed)) return CUDAJIT_CLOSED;
  return status == CUDA_SUCCESS ? cuGraphLaunch(exec, stream) : status;
}

static inline CUresult cudajit_cuLaunchKernel_in(CUfunction f, unsigned int gx, unsigned int gy,
                                                 unsigned int gz, unsigned int bx, unsigned int by,
                                                 unsigned int bz, unsigned int shared,
                                                 CUstream stream, const int *closed,
                                                 void **params, void **extra,
                                                 uint64_t *origin) {
  const CUresult status = cudajit_read_origin(origin);
  if (cudajit_is_closed(closed)) return CUDAJIT_CLOSED;
  return status == CUDA_SUCCESS ? cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, stream, params, extra) : status;
}

static inline CUresult cudajit_cuStreamAttachMemAsync_open(CUstream stream, const int *closed,
                                                           CUdeviceptr ptr, size_t length,
                                                           unsigned int flags) {
  if (cudajit_is_closed(closed)) return CUDAJIT_CLOSED;
  return cuStreamAttachMemAsync(stream, ptr, length, flags);
}

/* Clean-ups. */

#define CUDAJIT_CLEAN_UP(name, type, call)                                     \
  static inline CUresult cudajit_##name##_of(type value, const uint64_t *origin) { \
    CUresult status = CUDAJIT_ENDED;                                           \
    cudajit_share(&cudajit_resets_lock);                                       \
    if (!cudajit_is_ended(origin)) status = call(value);                       \
    cudajit_unshare(&cudajit_resets_lock);                                     \
    return status;                                                             \
  }

CUDAJIT_CLEAN_UP(cuModuleUnload, CUmodule, cuModuleUnload)
CUDAJIT_CLEAN_UP(cuStreamSynchronize, CUstream, cuStreamSynchronize)
CUDAJIT_CLEAN_UP(cuStreamDestroy, CUstream, cuStreamDestroy)
CUDAJIT_CLEAN_UP(cuEventSynchronize, CUevent, cuEventSynchronize)
CUDAJIT_CLEAN_UP(cuEventQuery, CUevent, cuEventQuery)
CUDAJIT_CLEAN_UP(cuEventDestroy, CUevent, cuEventDestroy)
CUDAJIT_CLEAN_UP(cuGraphDestroy, CUgraph, cuGraphDestroy)
CUDAJIT_CLEAN_UP(cuGraphExecDestroy, CUgraphExec, cuGraphExecDestroy)

/* Whether the driver destroyed a delimited event for the program. A call that
   uses the event holds the lock shared, over the driver call too, and the
   release holds it exclusively. So a release waits for the calls in progress in
   other threads. No OCaml code runs with the lock held, and the work that such a
   call can be waiting for ends without the release.

   The *_unreleased functions return CUDAJIT_ENDED, without a driver call, if the
   driver no longer has the event, also since a reset. */
typedef struct {
  cudajit_lock lock;
  int released;
} cudajit_event_state;

static inline size_t cudajit_event_state_size(void) { return sizeof(cudajit_event_state); }

/* Nothing destroys the lock. On the platforms of CUDA, Linux with glibc and
   Windows, it is plain memory, and its initialization cannot fail. */
static inline void cudajit_init_event_state(void *memory) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  cudajit_init_lock(&state->lock);
  state->released = 0;
}

static inline CUresult cudajit_cuEventQuery_unreleased(CUevent event, void *memory,
                                                       const uint64_t *origin) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  CUresult status = CUDAJIT_ENDED;
  cudajit_share(&state->lock);
  if (!state->released) status = cudajit_cuEventQuery_of(event, origin);
  cudajit_unshare(&state->lock);
  return status;
}

static inline CUresult cudajit_cuEventSynchronize_unreleased(CUevent event, void *memory,
                                                             const uint64_t *origin) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  CUresult status = CUDAJIT_ENDED;
  cudajit_share(&state->lock);
  if (!state->released) status = cudajit_cuEventSynchronize_of(event, origin);
  cudajit_unshare(&state->lock);
  return status;
}

static inline CUresult cudajit_cuStreamWaitEvent_unreleased(CUstream stream, unsigned int flags,
                                                            CUevent event, void *memory,
                                                            const uint64_t *origin) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  CUresult status = CUDAJIT_ENDED;
  cudajit_share(&state->lock);
  cudajit_share(&cudajit_resets_lock);
  if (!state->released && !cudajit_is_ended(origin)) status = cuStreamWaitEvent(stream, event, flags);
  cudajit_unshare(&cudajit_resets_lock);
  cudajit_unshare(&state->lock);
  return status;
}

/* After a refusal the event stays unreleased, for another try. */
static inline CUresult cudajit_cuEventDestroy_unreleased(CUevent event, void *memory,
                                                         const uint64_t *origin) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  CUresult status = CUDAJIT_ENDED;
  cudajit_exclude(&state->lock);
  if (!state->released) status = cudajit_cuEventDestroy_of(event, origin);
  if (status == CUDA_SUCCESS) state->released = 1;
  cudajit_unexclude(&state->lock);
  return status;
}

static inline int cudajit_event_is_released(void *memory, const uint64_t *origin) {
  cudajit_event_state *state = (cudajit_event_state *)memory;
  int released;
  cudajit_share(&state->lock);
  released = state->released;
  cudajit_unshare(&state->lock);
  return released || cudajit_ended(origin);
}

/* cuMemFree needs no current context, but the driver refuses it while a context
   is current that a reset has destroyed. A finalizer could not try again, so
   this sets such contexts aside for the call. The stack can hold several. */
static CUresult cudajit_free_beside_reset(CUdeviceptr ptr) {
  CUcontext current = NULL;
  CUresult status = cuMemFree(ptr);
  if (status == CUDA_ERROR_CONTEXT_IS_DESTROYED && cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
      cudajit_find_reset((uint64_t)(uintptr_t)current) != NULL &&
      cuCtxPopCurrent(&current) == CUDA_SUCCESS) {
    status = cudajit_free_beside_reset(ptr);
    (void)cuCtxPushCurrent(current);
  }
  return status;
}
CUDAJIT_CLEAN_UP(cuMemFree, CUdeviceptr, cudajit_free_beside_reset)

/* Makes the context of [origin] current. */
static inline CUresult cudajit_cuCtxPushCurrent_of(const uint64_t *origin) {
  CUresult status = CUDAJIT_ENDED;
  cudajit_share(&cudajit_resets_lock);
  if (!cudajit_is_ended(origin)) status = cuCtxPushCurrent((CUcontext)(uintptr_t)origin[0]);
  cudajit_unshare(&cudajit_resets_lock);
  return status;
}

/* Pops [context] if it is current, and otherwise returns CUDAJIT_ENDED. */
static inline CUresult cudajit_cuCtxPopCurrent_if(CUcontext context) {
  CUcontext current = NULL;
  const CUresult status = cuCtxGetCurrent(&current);
  if (status != CUDA_SUCCESS) return status;
  return current == context ? cuCtxPopCurrent(&current) : CUDAJIT_ENDED;
}

/* For a constructor that also records the event. */
static inline CUresult cudajit_cuEventRecordWithFlags_of(CUevent event, CUstream stream,
                                                         const int *closed, unsigned int flags,
                                                         const uint64_t *origin) {
  CUresult status = CUDAJIT_ENDED;
  if (cudajit_is_closed(closed)) return CUDAJIT_CLOSED;
  cudajit_share(&cudajit_resets_lock);
  if (!cudajit_is_ended(origin)) status = cuEventRecordWithFlags(event, stream, flags);
  cudajit_unshare(&cudajit_resets_lock);
  return status;
}

/* The lock is held over the call, so no free can reach a stream that is being
   destroyed. CUDAJIT_ENDED here also stands for a reset that destroyed the
   stream only. */
static inline CUresult cudajit_cuMemFreeAsync_of(CUdeviceptr ptr, const uint64_t *origin,
                                                 CUstream stream, const uint64_t *stream_origin,
                                                 const int *closed) {
  CUresult status;
  cudajit_share(&cudajit_gates_lock);
  if (*closed) {
    status = CUDAJIT_CLOSED;
  } else {
    cudajit_share(&cudajit_resets_lock);
    status = cudajit_is_ended(origin) || cudajit_is_ended(stream_origin)
                 ? CUDAJIT_ENDED
                 : cuMemFreeAsync(ptr, stream);
    cudajit_unshare(&cudajit_resets_lock);
  }
  cudajit_unshare(&cudajit_gates_lock);
  return status;
}

/* Frees memory on the default stream of the context of [made_in], and makes the
   caller's context current again. The driver takes the NULL stream as that of
   the current context: if that is another one, the free waits for the wrong
   work, and the memory can be reused while its own context still writes to it.

   Once a reset has ended [made_in], its work is over and cuMemFree is left. If
   it has also ended [origin], the memory is gone.

   Writes the statuses of the push, the free, the pop and the cuMemFree, which
   are CUDAJIT_ENDED for a call that is not made. Returns whether the driver
   refused to free the memory. */
static inline int cudajit_free_on_default_stream(CUdeviceptr ptr, const uint64_t *origin,
                                                 const uint64_t *made_in, CUresult *statuses) {
  CUcontext popped = NULL;
  int refused = 0;
  statuses[0] = statuses[1] = statuses[2] = statuses[3] = CUDAJIT_ENDED;
  cudajit_share(&cudajit_resets_lock);
  if (cudajit_is_ended(origin)) {
    /* Nothing to free. */
  } else if (cudajit_is_ended(made_in)) {
    statuses[3] = cudajit_free_beside_reset(ptr);
    refused = statuses[3] != CUDA_SUCCESS;
  } else {
    statuses[0] = cuCtxPushCurrent((CUcontext)(uintptr_t)made_in[0]);
    refused = statuses[0] != CUDA_SUCCESS;
    if (!refused) {
      statuses[1] = cuMemFreeAsync(ptr, NULL);
      refused = statuses[1] != CUDA_SUCCESS;
      statuses[2] = cuCtxPopCurrent(&popped);
    }
  }
  cudajit_unshare(&cudajit_resets_lock);
  return refused;
}

#endif
