## [Unreleased]

### Fixed

- `Stream.create`, `Deviceptr.mem_alloc`, `Stream.mem_alloc`, `Module.load_data_ex`,
  `Graph.end_capture`, `Graph.instantiate`, `Context.create` and `Context.get_primary`
  do not lose what the driver has made if an exception of a finalizer or a signal
  handler interrupts them. It was never released if the exception came right after
  the driver call, and `Context.create` left the lost context current. An interrupted
  `Graph.end_capture` could also leave the capture counted as open, so that finalizers
  released nothing until the stream was destroyed, or ever (#119).

- `Delimited_event.record` destroys its event exactly once if an exception of a
  finalizer or a signal handler interrupts it. The next synchronization of the
  stream could destroy the event again, which can crash the process, or the event
  was never destroyed. It was not destroyed either if a finalizer destroyed the
  stream meanwhile, and the driver could get the destroyed stream: now that raises
  `Use_after_free`. `Event.create` does not lose its event to such an exception
  anymore either (#108).

- `Context.push_current`, `set_current`, `enable_peer_access` and
  `disable_peer_access`, and `memcpy_peer` of `Deviceptr` and `Stream`, keep the
  contexts they are given alive until the driver call has returned. On its last use,
  a context could be destroyed during the call by a garbage collection in another
  thread. The driver then got the destroyed context (#104).

- What `cuda_call_hook` makes in the primary context when it hears of the retain by
  `Context.get_primary` keeps that context alive. If the context was still current
  after its last value had been released, it could be reset under a stream, an event,
  a module or memory made there, and a synchronization after a delimited event on
  `Stream.no_stream` crashed the process. If the hook raises, `Context.get_primary`
  now leaves the release to the finalizer (#106).

- Several threads or domains can use delimited events at once, and release them by
  synchronizing them or their stream. Synchronizing `Stream.no_stream` in two
  domains crashed the process, even if each had a context of its own, since one
  could use an event that the other was destroying. `Delimited_event.is_released`
  is no longer true for a moment for an event that the driver then refuses to
  destroy (#78).

- What `cuda_call_hook` makes in a new context when it hears of its creation by
  `Context.create` keeps that context alive. The context could be destroyed under
  a stream, an event, a module or memory made there, and the next synchronization
  after a delimited event on `Stream.no_stream` crashed the process. If the hook
  raises, `Context.create` now pops the context at once, and leaves it to its
  finalizer to destroy it (#79).

- The finalizer of an event from `Event.create` leaves the event alone while it is
  reachable. If another finalizer had stored the event, it was destroyed all the
  same, and the driver could get the destroyed event, which can crash the process.
  The operations of `Event` also keep their events alive until the driver call has
  returned (#100).

- `Stream.synchronize` no longer crashes the process if a finalizer's
  `cuda_call_hook` destroys the stream while the call releases its delimited
  events. `Stream.synchronize` and `Stream.destroy` do not call `cuStreamGetCtx`
  anymore, so the hook does not hear of it from them (#91).

- The third count of `Stream.total_unreleased_unfinished_delimited_events` is of the
  events whose work is still pending. It was of the unreleased events whose work had
  finished. The interface of `cuda_call_hook` now says that a query answered with
  `CUDA_ERROR_NOT_READY` is reported as a success (#80).

- A module stays loaded for as long as one of its functions is reachable, and the
  context of memory from `Deviceptr.mem_alloc` or `Stream.mem_alloc` stays for as
  long as the pointer is. If another finalizer had stored the function, its module
  was unloaded. If one had stored the pointer and the driver refused to free the
  memory, the context was destroyed (#93).

- `Stream.mem_free Stream.no_stream` frees on the default stream of the context that
  the memory was made in, and leaves the current context as it was. It used the
  current context's default stream: if that was another one, the memory could be
  reused while its own context still wrote to it. `cuda_call_hook` hears of the
  push and the pop of the context too. If `Device.primary_ctx_reset` has destroyed
  the context, memory from `Stream.mem_alloc` is freed by `cuMemFree` (#92).

- While a graph capture is open, finalizers no longer release what the driver
  refuses to release then. They leave it to a later garbage collection, when no
  capture is open. The refusal leaked the resource, and mostly made
  `Graph.end_capture` fail with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`. This
  covers captures begun by `Graph.begin_capture`, on any thread and in any mode.
  Explicit releases are unchanged. Memory from `Stream.mem_alloc` that belongs to the graph must be
  freed explicitly: the interface says when (#81).

- The host copies `memcpy_H_to_D` and `memcpy_D_to_H` of `Deviceptr` and `Stream`
  keep the bigarray alive until the driver call has returned. On its last use, a
  garbage collection before the call could free the host memory, and a copy to
  the host then wrote into it. The interface says how long the caller must keep
  the bigarray for a `Stream` copy, and that a graph retains nothing for the
  copies and memsets captured into it (#77).

- The interface says when `Deviceptr.mem_free` may be called: once all work that
  uses the memory has finished, whichever `mem_alloc` it is from. It no longer says
  that all functions of `Deviceptr` run synchronously, since CUDA can return from
  a memset or a copy before the device is done (#88).

- The interface of `Deviceptr.mem_alloc` no longer calls its finalizer safe without
  saying that it does not wait for the device. Only launches retain the pointer:
  before you drop it, wait for any copy or memset that uses the memory (#110).

- The interface says how several threads or domains can use one `Stream.t`, and
  what they may do while one of them is in `Stream.destroy`: free the stream's
  memory, or destroy the stream too (#44).

- `Stream.get_context` raises `Use_after_free` if a finalizer's `cuda_call_hook`
  destroys the stream while the call allocates its result. The driver got the
  destroyed handle, which can crash the process (#83).

- `Stream.launch_kernel`, `Stream.attach_mem`, `Graph.instantiate` and
  `Graph.launch` raise `Use_after_free` if a finalizer's `cuda_call_hook`
  destroys the stream or the graph before the driver call. The driver could get
  the destroyed handle, which can crash the process (#72).

- The calls that take a `Deviceptr` raise `Use_after_free` if a finalizer's
  `cuda_call_hook` frees it while they prepare the driver call. The driver could
  get the freed address (#72).

- A memset, a copy or `Stream.attach_mem` on the last use of a `Deviceptr` keeps
  it alive until the driver call has returned. A garbage collection during the
  call could free the memory first, and the driver then used an address that was
  free or belonged to another allocation. A pointer from `Module.get_global` now
  retains its module, whose finalizer would unload the memory (#74), also after
  a finalizer has made the pointer reachable again (#87).

- Synchronizing `Stream.no_stream`, or `Context.synchronize`, no longer releases
  a `Delimited_event` recorded on `no_stream` in another context while its work
  is pending. `Delimited_event.wait` on it then did nothing, so work could start
  too early. The library queries such events, and releases the finished ones. It
  reports that to `cuda_call_hook` as `cu_event_query` (#73).

- After `Device.primary_ctx_reset`, cleaning up what the reset destroyed no
  longer calls the driver, whether a finalizer or an explicit call such as
  `Deviceptr.mem_free` does it. It could crash the process, or free newer memory
  that the driver had put at the same address. Memory from `Stream.mem_alloc`
  outlives a reset, and is still freed. What launches before the reset used is
  released. The interface says what is still the caller's duty. The reset also
  reports `cu_device_primary_ctx_retain` and `cu_device_primary_ctx_release` to
  `cuda_call_hook` (#70).

- A constructor such as `Event.create` retains the context that its driver call
  used. It could retain another one, or none, if a finalizer's `cuda_call_hook`
  made that current meanwhile (#70).

- The interface says what an exception from outside, such as one of a finalizer or
  of a signal handler, can do if it interrupts a call of the library (#70).

- `Stream.create` no longer leaves the live stream count one too low if another
  finalizer raises just before it returns (#70).

- `Stream.mem_free` no longer waits forever if a finalizer's `cuda_call_hook`
  destroys the same stream meanwhile (#70).

- An unreleased `Delimited_event` on `Stream.no_stream` retains its context. When
  the last reference to a primary context was released before the event, which
  resets that context, releasing the event crashed (#70).

- `Stream.synchronize`, `Stream.destroy` and the finalizer of a stream leave the
  caller's context current. When the stream belonged to another context and had an
  unreleased `Delimited_event`, that context stayed current afterwards. The
  release of the events now reports `cu_ctx_push_current` and
  `cu_ctx_pop_current` to `cuda_call_hook` instead of `cu_ctx_set_current` (#67).

- `Stream.synchronize` and `Context.synchronize` no longer release a
  `Delimited_event` that `cuda_call_hook` records during the call. Its work can
  still be pending. The next synchronization releases it (#67).

- `Context.get_flags` reports its driver call as `cu_ctx_get_flags`, to
  `cuda_call_hook` and in `Cuda_error`. It said `cu_ctx_create` (#67).

- A stream dropped after a launch without synchronizing is now collected, and so
  are its own allocations among the launch's arguments. They kept each other
  alive until the process ended. An allocation no longer keeps its stream alive,
  but an unreleased `Delimited_event` now does. The arguments of a dropped
  stream's launches, other streams' allocations included, are finalized only
  after its work is done. If the driver refuses to synchronize a stream being
  destroyed, neither `Stream.destroy` nor a finalizer frees its remaining
  allocations or its launches' arguments, which the device may still be using (#66).

- A `cuda_call_hook` can no longer make a stream let go of the arguments of
  pending work, by raising on a successful launch, or by launching from the hook
  of a synchronization or query (#66).

- Synchronizing or querying `Stream.no_stream`, or `Context.synchronize`, no
  longer lets go of the arguments of launches on `no_stream` in another context.
  They stay retained, with their context, until that context is synchronized or
  found idle (#66).

- If `cuda_call_hook` raises after a constructor's driver call succeeds, the new
  resource is released before the exception reaches the caller. It used to leak
  in `Context.create`, `Context.get_primary`, `Module.load_data_ex`,
  `Deviceptr.mem_alloc`, `Stream.mem_alloc`, `Event.create`,
  `Delimited_event.record`, `Graph.end_capture` and `Graph.instantiate`.
  `Delimited_event.record` also destroys its event when recording fails. Only a
  context from `Context.create` is left to its finalizer: see #79 above.
  A hook that changes the current context or synchronizes the captured stream no
  longer makes these constructors retain the wrong context or drop the captured
  resources.

- `Module.load_data_ex` no longer reports `cu_ctx_get_current` to
  `cuda_call_hook`. It reads the context without the hook, as the other
  constructors do.

- Unloading a module reports `cu_ctx_push_current`, `cu_module_unload` and
  `cu_ctx_pop_current` to `cuda_call_hook` only after all three calls, with the
  caller's context current again. A hook that changed the context between them
  could unload in the wrong context or pop the caller's.

- `Module.load_data_ex` and `Stream.mem_alloc` on `Stream.no_stream` raise before
  they create anything when the current context cannot be read.

- Memory from `Stream.mem_alloc` on `Stream.no_stream` retains its context, and
  its finalizer frees on that context's default stream. It used the default
  stream of whichever context was current when the finalizer ran.

- Failed `Stream.create` calls leave the live stream count unchanged. If the hook
  raises after creation succeeds, the stream is immediately submitted for
  destruction and the original exception is preserved.

- `Stream.launch_kernel` raises `Invalid_argument` for grid and block dimensions
  or shared memory sizes outside the unsigned 32-bit range, before they can wrap.

- Stream, context, module, event and graph finalizers suppress all exceptions,
  including those from `cuda_call_hook`. A raising hook no longer skips module
  unload or the matching context pop. Explicit cleanup still reports errors.

- Keep the allocation wrapper alive through a free's driver call and hook,
  preserving the finalizer's chance to retry after a refusal.

- `Deviceptr.mem_free` and `Stream.mem_free` allow a retry when the driver
  returns an error. The new `Deviceptr.is_freed` distinguishes a refusal
  from a hook raising after success under exclusive access.

- `Stream.destroy` attempts all deferred frees, event releases and stream
  destruction before re-raising the first exception. A refused deferred
  free can now be retried by the caller or a pending allocation finalizer.
  Delimited events report successful release before the hook runs, so
  reentrant cleanup cannot destroy the same event twice.

- The links from `Mem_pool` and `Graph` into NVIDIA's driver API documentation
  open at the entry they name. Ten of them opened at the top of its page (#45).

## [0.9.0] 2026-12-01

opam's `cudajit.0.9.0` is built from the tag `0.9.0.1` (2026-12-02), which adds
the first two fixes below, found by testing the opam release on native Windows.

### Added

- `?flags:Module.occupancy_flag list` on
  `Module.max_active_blocks_per_multiprocessor`. The one flag,
  `DISABLE_CACHING_OVERRIDE`, suppresses the calculator's default fallback of
  computing as if global caching were disabled where caching would otherwise
  leave zero occupancy, so such a configuration reports 0. The empty list
  (the default) keeps the previous behavior and the previous entry point. New
  FFI binding: `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`.

- `Module.suggested_launch_config`: the block size that achieves a kernel's
  maximum occupancy, and the minimum grid size that achieves it, as a
  `{ min_grid_size; block_size }` record. Where
  `max_active_blocks_per_multiprocessor` scores a block size you picked, this
  picks one for you. Takes the same `?dynamic_smem_bytes` and `?flags`, plus
  `?block_size_limit` for a kernel that is only correct up to some number of
  threads. New FFI binding: `cuOccupancyMaxPotentialBlockSizeWithFlags`, via a
  preamble shim that drops the `CUoccupancyB2DSize` callback (a
  block-size-to-shared-memory function, not exposed) and passes NULL for it.

- `Module.get_function_attribute` queries a loaded kernel's thread limit,
  memory and register usage, and compiled architecture versions.
  New FFI binding: `cuFuncGetAttribute`.

- `Mem_pool` module (`get_default`, `get_current`, `get_attribute`,
  `set_release_threshold`) and `Graph.get_mem_attribute`: typed 64-bit unsigned
  byte-count queries for CUDA stream-ordered memory pools (`RELEASE_THRESHOLD`,
  `RESERVED_MEM_CURRENT`, `RESERVED_MEM_HIGH`, `USED_MEM_CURRENT`,
  `USED_MEM_HIGH`) and the CUDA graph asynchronous allocator (`USED_MEM_CURRENT`,
  `USED_MEM_HIGH`, `RESERVED_MEM_CURRENT`, `RESERVED_MEM_HIGH`). New FFI
  bindings: `cuDeviceGetDefaultMemPool`, `cuDeviceGetMemPool`,
  `cuMemPoolGetAttribute`, `cuMemPoolSetAttribute`, and
  `cuDeviceGetGraphMemAttribute`.

- `Host_memory` module: `Host_memory.register` and `Host_memory.unregister`
  (plus raw-pointer `register_unsafe` / `unregister_unsafe`) page-lock and
  unpin host bigarrays or slices with typed `Host_memory.register_flag` values
  (`PORTABLE`, `DEVICEMAP`, `IOMEMORY`, `READ_ONLY`). New FFI bindings:
  `cuMemHostRegister_v2` (the current ABI mapped by `cuda.h`, accepting
  non-page-aligned buffers) and `cuMemHostUnregister`.

- `Stream.destroy`: eager, idempotent stream destruction (waits for queued
  work, releases retained kernel arguments and delimited events, then calls
  `cuStreamDestroy`). A compare-and-set flag makes it safe to call repeatedly
  and to race with the GC finalizer, so it suits deterministic `at_exit`
  teardown; `Stream.get_total_live_streams` is decremented exactly once.
  Passing a destroyed stream to any other stream, event or graph function now
  raises `Use_after_free` instead of handing a dead handle to the driver. The
  exception is `Stream.mem_free` (and the finalizer of `Stream.mem_alloc`): an
  allocation that outlives its stream is freed with `cuMemFree` once the stream
  is drained (by `destroy` itself when the free arrives mid-destruction).
  Destroying `Stream.no_stream` is a no-op.

- `Use_after_free` is now exported from `Cuda` (it was raised for freed device
  pointers and destroyed graphs but could not be matched by callers).

- `Cuda.driver_get_version` (`cuDriverGetVersion`): the CUDA version the
  installed driver supports, as `1000 * major + 10 * minor`. Does not require
  `init`. New FFI binding: `cuDriverGetVersion`.

- `Nvrtc.version` (`nvrtcVersion`): the `(major, minor)` version of the NVRTC
  library the process loaded.

### Changed

- CUDA 13 support in CI: the toolkit is no longer pinned to 12.8.1. On
  Windows, CUDA 13 installs its DLLs under `bin\x64`, which must be on `PATH`
  (see README).

- Formatting is pinned to ocamlformat 0.29.0 and checked in CI; driver API
  documentation links point to NVIDIA's current `/cuda_driver_api/` pages.

### Fixed

- Contexts from `Context.create` and `Context.get_primary` are now released by
  `Gc.finalise_last` finalizers. With `Gc.finalise`, on OCaml before 5.5, a
  stream or other dependent resource could retain a wrapper whose finalizer had
  already run, so the context was released while still in use
  (`CUDA_ERROR_CONTEXT_IS_DESTROYED`, or `CUDA_ERROR_INVALID_HANDLE` on Windows).
  Found on native Windows, reproduced on Linux with OCaml 5.3.

- Windows: the build links through a junction named after the toolkit path,
  `%LOCALAPPDATA%\cuda_path_link_<sanitized CUDA_PATH>`, instead of the single
  `%LOCALAPPDATA%\cuda_path_link`. That one was created only once, so a junction
  left by an older CUDA silently won: cudajit built against CUDA 12.8 while
  `CUDA_PATH` named 13.2. Builds with different `CUDA_PATH` values now never
  share or repoint a junction.

- `test_no_device/saxpy_ptx`: also scrubs `Compiler Build ID: UNKNOWN`, which
  CUDA 13.2 NVRTC prints instead of a numeric build ID.

- `test/test_events`: no longer asserts `Delimited_event.query` before
  synchronizing (an asynchronous record may not have completed yet);
  readiness is asserted after `Delimited_event.synchronize`.

- `test/test_streams`: removed timing-dependent `Stream.is_ready` golden
  expectations that assumed queued async work was still pending on fast GPUs;
  readiness is now asserted before queuing work and after `Stream.synchronize`.

- `Module.load_data_ex` now passes scalar JIT options and log buffer capacities
  in the format CUDA expects. JIT error buffers can report diagnostics when
  loading PTX fails.

## [0.8.0] 2026-08-06

### Added

- `Module.max_active_blocks_per_multiprocessor`: how many blocks of a given
  block size can be simultaneously resident on a multiprocessor, given the
  kernel's register and shared memory usage (and the dynamic shared memory the
  launch would request). Multiplied by `multiprocessor_count` it gives the grid
  size that fills the device; divided into `max_threads_per_multiprocessor` it
  gives the theoretical occupancy of a launch. Unlaunchable configurations
  report 0 instead of raising. New FFI binding:
  `cuOccupancyMaxActiveBlocksPerMultiprocessor`.

- `Graph` module: CUDA graph capture and replay. `Graph.begin_capture` /
  `Graph.end_capture` record the work submitted to a (non-default) stream as a
  graph instead of executing it; `Graph.instantiate` builds an executable graph
  and `Graph.launch` replays the whole captured sequence as one API call.
  Handles are finalized via `cuGraphDestroy` / `cuGraphExecDestroy`, with
  idempotent eager `Graph.destroy` / `Graph.exec_destroy`. Graph and exec
  values retain the OCaml-side resources of the captured operations (kernels
  and their modules, kernel parameters, device pointers), and a launched exec
  is retained by the stream until synchronization — so neither a stream
  synchronize nor the GC can invalidate resources a replay still needs. New
  FFI bindings:
  `cuStreamBeginCapture`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags`,
  `cuGraphLaunch`, `cuGraphDestroy`, `cuGraphExecDestroy`, and the
  `CUstreamCaptureMode` enum.

- `Deviceptr.region`: a non-owning "allocated pointer + offset" device-region
  view. It is a borrow — it carries no finalizer and never frees the allocation;
  only the base `Deviceptr.t` does. Constructed via `Deviceptr.offset ptr
  ~bytes:n` or the offset-0 injection `Deviceptr.region_of ptr`.
- `Stream.kernel_param.Tensor_at of Deviceptr.region`: pass a non-zero-offset
  sub-region as a kernel argument. `launch_kernel` marshals `base + offset_bytes`
  as the `CUdeviceptr` (tinygrad's `buf.value + off` pattern); the kernel
  dereferences from index 0 of the displaced address; `check_freed` and lifetime
  bookkeeping operate on the base allocation.
- `?offset:int` on `Deviceptr.memset_d8/d16/d32` and
  `Stream.memset_d8/d16/d32`: byte offset into the allocation (default 0),
  letting memset target a sub-region of a larger allocation.
- `?dst_offset:int` / `?src_offset:int` on `Deviceptr.memcpy_peer` and
  `Stream.memcpy_peer`: byte offsets into the dst/src allocations (default 0),
  mirroring the `memcpy_D_to_D` offset shape from the prior release.
- Device-side byte offsets on the copy primitives: `?dst_offset` on
  `memcpy_H_to_D`, `?src_offset` on `memcpy_D_to_H`, and `?dst_offset` /
  `?src_offset` on `memcpy_D_to_D` (both the synchronous `Deviceptr` and
  asynchronous `Stream` variants). Offsets are in bytes, default to 0, and let a
  copy target a sub-region of a larger allocation without exposing a non-owning
  offset pointer (`Deviceptr.t` stays abstract and owning).

### Fixed

- `Stream.destroy` now synchronizes before releasing `args_lifetimes`: `cuStreamDestroy`
  returns immediately when work is pending, so without the synchronize call the GC could
  `cuMemFree` a `Tensor`/`Tensor_at` base allocation while the queued kernel still ran.
- `Device.computemode` now includes an `UNCATEGORIZED of int64` constructor so
  that unknown or legacy compute-mode values (e.g. value 1, the removed
  `CU_COMPUTEMODE_EXCLUSIVE`) are surfaced gracefully instead of raising
  `invalid_arg` and crashing `properties.exe`.

## [0.7.2] 2025-08-19

### Fixed

- Fix liveness of arguments to the NVRTC call and remove a precaution that was in itself a bug.

## [0.7.l] 2025-07-19

### Added

- A test suite, by Claude Sonnet.

### Changed

- Removed dependency on ppx_sexp_conv and ppx_expect.

## [0.7.0] 2025-04-07

### Changed

- Reverted back `cuda_debug_hook` -> `cuda_call_hook` (added complexity isn't worth it).

## [0.7.0-beta] 2025-04-06

### Added

- `Deviceptr.equal` and `Deviceptr.hash`.
- Native Windows compatibility, including CI tests.

### Changed

- Updated deprecated functions (unused): `nvrtcGetNVVMSize` -> `nvrtcGetLTOIRSize`, `nvrtcGetNVVM` -> `nvrtcGetLTOIR`.
- Breaking: `cuda_call_hook` -> `cuda_debug_hook` with both a `pre` and a `post` callback for CUDA calls.
- Major: split the package into separate libraries covering NVRTC bindings and CUDA bindings, so that `Nvrtc` doesn't need CUDA drivers to run.

### Fixed

- Documentation for `Deviceptr.mem_free`: mention it's safe to call multiple times on the same pointer.
- README was way outdated.
- Test flakiness.

## [0.6.1] 2024-12-02

### Added

- Debug number of total and unreleased events in a stream.
- Debug the total number of non-garbage-collected streams across all devices.
- Verifies that compilation options fit in a set of characters: alphanumeric and a few interpunction.

### Fixed

- Docu-comment typo.
- The flags `cu_event_wait_external` and `cu_event_wait_default` were switched around for `record ?external_` and `wait ?external_` event functions.
- Don't destroy released (destroyed) events in `Delimited_event.synchronize`.

## [0.6.0] 2024-11-01

### Added

- `get_free_and_total_mem`.
- Multiple missing `sexp_of` conversions.
- `cuda_call_hook` to help in debugging.
- `is_success` functions.
- `mem_alloc_async` i.e. `Stream.mem_alloc`, and `mem_free_async` i.e. `Stream.mem_free`. `Stream.mem_free` is attached as a finalizer by `Stream.mem_alloc` (with stream capture).

### Changed

- Removed `Module.unload`, instead `Module.load_data_ex` attaches an unload as a finalizer (with context capture).
- `Deviceptr.mem_free` is attached as a finalizer, but still available for "tight" memory management.

### Fixed

- Now detecting use-after-free for device memory pointers.

## [0.5.0] 2024-09-25

### Added

- CUDA events.
- Delimited events: they are owned by a stream they record, and are automatically destroyed after synchronization.

### Changed

- Partitioned the API into modules.
- Removed `destroy` functions from the interface, attaching them as finalizers.

### Fixed

- Fixed broken types for `can_access_peer` and `get_p2p_attributes`.

## [0.4.1] 2024-09-12

### Fixed

- Pass the $CUDA_PATH/include path to the nvrtc compiler; otherwise it will not `#include` anything.
- Work around `Ctypes.bigarray_start` and `typ_of_bigarray_kind` because `ctypes` does not support half precision.

## [0.4.0] 2024-07-21

### Added

- Previously commented out parts, that require a newer version of the CUDA API.
- Interface file `cudajit.mli` with documentation.
- Expose context limits. Print default limits in `bin/properties`.
- `sexp_of_kernel_param`

### Changed

- Dropped `JIT_` prefix for `jit_option` values.
- Self-contained types in the interface, with some corrections and renaming.
- Formatting: line length 100.

### Fixed

- A major bug, exacerbated by the asynchronous functionaliy of v0.3 -- functions performing asynchronous calls should keep the call arguments alive; the user should only forget (or free) the arguments after the calls complete (e.g. after synchronizing a stream).
  - Only `launch_kernel` needed fixing as I don't think other async functions allocate passed arguments.
  - We hanlde this internally so no API change!

## [0.3.0] 2024-07-05

### Added

- Support for streams (except `cuStreamWaitEvent` and graph capture).
- Support for asynchronous copying, including `cuMemcpyPeerAsync`.

### Changed

- Renamed `byte_size` to `size_in_bytes`.

## [0.2.0] 2024-05-18

### Added

- Support for peer-to-peer device-to-device copying.
- Support for context flags.

### Changed

- `ctx_create` properly handles context flags.

## [0.1.1] 2024-05-09

### Added

- Continuous Integration on GitHub thanks to GitHub action Jimver/cuda-toolkit, but only PTX compilation.

### Fixed

- Test target should erase compiler versions.

## [0.1.0] 2023-10-28

### Added

- Initial stand-alone release. For earlier changes, see e.g. [ocannl/cudajit @ 2 months ago](https://github.com/lukstafi/ocannl/tree/560ad1caeefe0bdfd85d0393a29a4721d11ee742/cudajit)

### Fixed

- To be defensive, pass `-I` and `-L` arguments to the compiler and linker with the default paths on linux-like systems.
