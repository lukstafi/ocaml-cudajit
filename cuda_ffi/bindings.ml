open Ctypes
open Bindings_types

module Functions (F : Ctypes.FOREIGN) = struct
  module E = Types_generated

  let cu_init = F.foreign "cuInit" F.(int @-> returning E.cu_result)
  let cu_driver_get_version = F.foreign "cuDriverGetVersion" F.(ptr int @-> returning E.cu_result)
  let cu_device_get_count = F.foreign "cuDeviceGetCount" F.(ptr int @-> returning E.cu_result)
  let cu_device_get = F.foreign "cuDeviceGet" F.(ptr E.cu_device @-> int @-> returning E.cu_result)

  (* Bound through the compat shim in the ctypes preamble (see cuda_ffi/dune): CUDA 13 changed
     cuCtxCreate's arity, the shim keeps the classic (pctx, flags, dev) signature on every
     toolkit. *)
  let cu_ctx_create =
    F.foreign "cudajit_cuCtxCreate"
      F.(ptr cu_context @-> uint @-> E.cu_device @-> returning E.cu_result)

  let cu_ctx_get_flags = F.foreign "cuCtxGetFlags" F.(ptr uint @-> returning E.cu_result)

  let cu_device_primary_ctx_retain =
    F.foreign "cudajit_cuDevicePrimaryCtxRetain"
      F.(ptr cu_context @-> E.cu_device @-> returning E.cu_result)

  let cu_device_primary_ctx_release =
    F.foreign "cuDevicePrimaryCtxRelease" F.(E.cu_device @-> returning E.cu_result)

  let cu_device_primary_ctx_reset =
    F.foreign "cuDevicePrimaryCtxReset" F.(E.cu_device @-> returning E.cu_result)

  let cu_ctx_get_device = F.foreign "cuCtxGetDevice" F.(ptr E.cu_device @-> returning E.cu_result)
  let cu_ctx_get_current = F.foreign "cuCtxGetCurrent" F.(ptr cu_context @-> returning E.cu_result)
  let cu_ctx_pop_current = F.foreign "cuCtxPopCurrent" F.(ptr cu_context @-> returning E.cu_result)
  let cu_ctx_set_current = F.foreign "cuCtxSetCurrent" F.(cu_context @-> returning E.cu_result)
  let cu_ctx_push_current = F.foreign "cuCtxPushCurrent" F.(cu_context @-> returning E.cu_result)

  let cu_module_load_data_ex =
    F.foreign "cuModuleLoadDataEx"
      F.(
        ptr cu_module @-> ptr void @-> int @-> ptr E.cu_jit_option
        @-> ptr (ptr void)
        @-> returning E.cu_result)

  let cu_module_get_function =
    F.foreign "cuModuleGetFunction"
      F.(ptr cu_function @-> cu_module @-> string @-> returning E.cu_result)

  let cu_func_get_attribute =
    F.foreign "cuFuncGetAttribute"
      F.(ptr int @-> E.cu_function_attribute @-> cu_function @-> returning E.cu_result)

  let cu_occupancy_max_active_blocks_per_multiprocessor =
    F.foreign "cuOccupancyMaxActiveBlocksPerMultiprocessor"
      F.(ptr int @-> cu_function @-> int @-> size_t @-> returning E.cu_result)

  let cu_occupancy_max_active_blocks_per_multiprocessor_with_flags =
    F.foreign "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"
      F.(ptr int @-> cu_function @-> int @-> size_t @-> uint @-> returning E.cu_result)

  (* Bound through the compat shim in the ctypes preamble (see cuda_ffi/dune): the shim drops the
     CUoccupancyB2DSize callback, passing NULL for it, so the dynamic shared memory size is the
     fixed one given here. *)
  let cu_occupancy_max_potential_block_size =
    F.foreign "cudajit_cuOccupancyMaxPotentialBlockSize_compat"
      F.(ptr int @-> ptr int @-> cu_function @-> size_t @-> int @-> uint @-> returning E.cu_result)

  let cu_mem_alloc =
    F.foreign "cuMemAlloc" F.(ptr cu_deviceptr @-> size_t @-> returning E.cu_result)

  let cu_mem_alloc_async =
    F.foreign "cuMemAllocAsync"
      F.(ptr cu_deviceptr @-> size_t @-> cu_stream @-> returning E.cu_result)

  (* Bind the _v2 symbol explicitly (what cuda.h maps cuMemHostRegister to; the legacy v1 ABI was
     documented as requiring page-aligned host buffers). *)
  let cu_mem_host_register =
    F.foreign "cuMemHostRegister_v2" F.(ptr void @-> size_t @-> uint @-> returning E.cu_result)

  let cu_mem_host_unregister =
    F.foreign "cuMemHostUnregister" F.(ptr void @-> returning E.cu_result)

  let cu_memcpy_H_to_D =
    F.foreign "cuMemcpyHtoD" F.(cu_deviceptr @-> ptr void @-> size_t @-> returning E.cu_result)

  let cu_memcpy_H_to_D_async =
    F.foreign "cuMemcpyHtoDAsync"
      F.(cu_deviceptr @-> ptr void @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_launch_kernel =
    F.foreign "cuLaunchKernel"
      F.(
        cu_function @-> uint @-> uint @-> uint @-> uint @-> uint @-> uint @-> uint @-> cu_stream
        @-> ptr (ptr void)
        @-> ptr (ptr void)
        @-> returning E.cu_result)

  (* The [*_in] and [*_of] functions write and take origins, and [ptr int] is a [closed] flag: see
     cudajit_origin.h. *)
  let cu_launch_kernel_in =
    F.foreign "cudajit_cuLaunchKernel_in"
      F.(
        cu_function @-> uint @-> uint @-> uint @-> uint @-> uint @-> uint @-> uint @-> cu_stream
        @-> ptr int
        @-> ptr (ptr void)
        @-> ptr (ptr void)
        @-> ptr uint64_t @-> returning E.cu_result)

  let cu_ctx_synchronize = F.foreign "cuCtxSynchronize" F.(void @-> returning E.cu_result)

  let cu_ctx_synchronize_in =
    F.foreign "cudajit_cuCtxSynchronize_in" F.(ptr uint64_t @-> returning E.cu_result)

  let cu_memcpy_D_to_H =
    F.foreign "cuMemcpyDtoH" F.(ptr void @-> cu_deviceptr @-> size_t @-> returning E.cu_result)

  let cu_memcpy_D_to_H_async =
    F.foreign "cuMemcpyDtoHAsync"
      F.(ptr void @-> cu_deviceptr @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_memcpy_D_to_D =
    F.foreign "cuMemcpyDtoD" F.(cu_deviceptr @-> cu_deviceptr @-> size_t @-> returning E.cu_result)

  let cu_memcpy_D_to_D_async =
    F.foreign "cuMemcpyDtoDAsync"
      F.(cu_deviceptr @-> cu_deviceptr @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_memcpy_peer =
    F.foreign "cuMemcpyPeer"
      F.(
        cu_deviceptr @-> cu_context @-> cu_deviceptr @-> cu_context @-> size_t
        @-> returning E.cu_result)

  let cu_memcpy_peer_async =
    F.foreign "cuMemcpyPeerAsync"
      F.(
        cu_deviceptr @-> cu_context @-> cu_deviceptr @-> cu_context @-> size_t @-> cu_stream
        @-> returning E.cu_result)

  let cu_ctx_disable_peer_access =
    F.foreign "cuCtxDisablePeerAccess" F.(cu_context @-> returning E.cu_result)

  let cu_ctx_enable_peer_access =
    F.foreign "cuCtxEnablePeerAccess" F.(cu_context @-> uint @-> returning E.cu_result)

  let cu_device_can_access_peer =
    F.foreign "cuDeviceCanAccessPeer"
      F.(ptr int @-> E.cu_device @-> E.cu_device @-> returning E.cu_result)

  let cu_device_get_p2p_attribute =
    F.foreign "cuDeviceGetP2PAttribute"
      F.(
        ptr int @-> E.cu_device_p2p_attribute @-> E.cu_device @-> E.cu_device
        @-> returning E.cu_result)

  let cu_mem_free = F.foreign "cuMemFree" F.(cu_deviceptr @-> returning E.cu_result)

  let cu_mem_free_async =
    F.foreign "cuMemFreeAsync" F.(cu_deviceptr @-> cu_stream @-> returning E.cu_result)

  let cu_module_unload = F.foreign "cuModuleUnload" F.(cu_module @-> returning E.cu_result)
  let cu_ctx_destroy = F.foreign "cuCtxDestroy" F.(cu_context @-> returning E.cu_result)

  let cu_memset_d8 =
    F.foreign "cuMemsetD8" F.(cu_deviceptr @-> uchar @-> size_t @-> returning E.cu_result)

  let cu_memset_d16 =
    F.foreign "cuMemsetD16" F.(cu_deviceptr @-> ushort @-> size_t @-> returning E.cu_result)

  let cu_memset_d32 =
    F.foreign "cuMemsetD32" F.(cu_deviceptr @-> uint32_t @-> size_t @-> returning E.cu_result)

  let cu_memset_d8_async =
    F.foreign "cuMemsetD8Async"
      F.(cu_deviceptr @-> uchar @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_memset_d16_async =
    F.foreign "cuMemsetD16Async"
      F.(cu_deviceptr @-> ushort @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_memset_d32_async =
    F.foreign "cuMemsetD32Async"
      F.(cu_deviceptr @-> uint32_t @-> size_t @-> cu_stream @-> returning E.cu_result)

  let cu_mem_get_info =
    F.foreign "cuMemGetInfo" F.(ptr size_t @-> ptr size_t @-> returning E.cu_result)

  let cu_module_get_global =
    F.foreign "cuModuleGetGlobal_v2"
      F.(ptr cu_deviceptr @-> ptr size_t @-> cu_module @-> string @-> returning E.cu_result)

  let cu_device_get_name =
    F.foreign "cuDeviceGetName" F.(ptr char @-> int @-> E.cu_device @-> returning E.cu_result)

  let cu_device_get_attribute =
    F.foreign "cuDeviceGetAttribute"
      F.(ptr int @-> E.cu_device_attribute @-> E.cu_device @-> returning E.cu_result)

  let cu_computemode_of_int mode =
    if mode = Int64.to_int E.cu_computemode_default then CU_COMPUTEMODE_DEFAULT
    else if mode = Int64.to_int E.cu_computemode_exclusive_process then
      CU_COMPUTEMODE_EXCLUSIVE_PROCESS
    else if mode = Int64.to_int E.cu_computemode_prohibited then CU_COMPUTEMODE_PROHIBITED
    else CU_COMPUTEMODE_UNCATEGORIZED (Int64.of_int mode)

  let cu_ctx_set_limit =
    F.foreign "cuCtxSetLimit" F.(E.cu_limit @-> size_t @-> returning E.cu_result)

  let cu_ctx_get_limit =
    F.foreign "cuCtxGetLimit" F.(ptr size_t @-> E.cu_limit @-> returning E.cu_result)

  let cu_stream_attach_mem_async =
    F.foreign "cuStreamAttachMemAsync"
      F.(cu_stream @-> cu_deviceptr @-> size_t @-> uint @-> returning E.cu_result)

  let cu_stream_attach_mem_async_open =
    F.foreign "cudajit_cuStreamAttachMemAsync_open"
      F.(cu_stream @-> ptr int @-> cu_deviceptr @-> size_t @-> uint @-> returning E.cu_result)

  let cu_stream_create_with_priority =
    F.foreign "cuStreamCreateWithPriority"
      F.(ptr cu_stream @-> uint @-> int @-> returning E.cu_result)

  let cu_stream_destroy = F.foreign "cuStreamDestroy" F.(cu_stream @-> returning E.cu_result)

  let cu_stream_get_ctx =
    F.foreign "cuStreamGetCtx" F.(cu_stream @-> ptr cu_context @-> returning E.cu_result)

  let cu_stream_get_id =
    F.foreign "cuStreamGetId" F.(cu_stream @-> ptr ullong @-> returning E.cu_result)

  let cu_stream_query = F.foreign "cuStreamQuery" F.(cu_stream @-> returning E.cu_result)

  let cu_stream_synchronize =
    F.foreign "cuStreamSynchronize" F.(cu_stream @-> returning E.cu_result)

  let cu_stream_query_in =
    F.foreign "cudajit_cuStreamQuery_in" F.(cu_stream @-> ptr uint64_t @-> returning E.cu_result)

  let cu_stream_synchronize_in =
    F.foreign "cudajit_cuStreamSynchronize_in"
      F.(cu_stream @-> ptr uint64_t @-> returning E.cu_result)

  let cu_event_create =
    F.foreign "cuEventCreate" F.(ptr cu_event @-> uint @-> returning E.cu_result)

  let cu_event_destroy = F.foreign "cuEventDestroy" F.(cu_event @-> returning E.cu_result)

  let cu_event_elapsed_time =
    F.foreign "cuEventElapsedTime" F.(ptr float @-> cu_event @-> cu_event @-> returning E.cu_result)

  let cu_event_record_with_flags =
    F.foreign "cuEventRecordWithFlags" F.(cu_event @-> cu_stream @-> uint @-> returning E.cu_result)

  let cu_event_query = F.foreign "cuEventQuery" F.(cu_event @-> returning E.cu_result)
  let cu_event_synchronize = F.foreign "cuEventSynchronize" F.(cu_event @-> returning E.cu_result)

  let cu_stream_wait_event =
    F.foreign "cuStreamWaitEvent" F.(cu_stream @-> cu_event @-> uint @-> returning E.cu_result)

  (* Bound by the public macro names so the header picks the versioned symbols (e.g.
     cuStreamBeginCapture_v2) uniformly across toolkits. *)
  let cu_stream_begin_capture =
    F.foreign "cuStreamBeginCapture"
      F.(cu_stream @-> E.cu_stream_capture_mode @-> returning E.cu_result)

  let cu_stream_end_capture =
    F.foreign "cuStreamEndCapture" F.(cu_stream @-> ptr cu_graph @-> returning E.cu_result)

  let cu_graph_destroy = F.foreign "cuGraphDestroy" F.(cu_graph @-> returning E.cu_result)

  let cu_graph_instantiate_with_flags =
    F.foreign "cuGraphInstantiateWithFlags"
      F.(ptr cu_graph_exec @-> cu_graph @-> ullong @-> returning E.cu_result)

  let cu_graph_exec_destroy =
    F.foreign "cuGraphExecDestroy" F.(cu_graph_exec @-> returning E.cu_result)

  let cu_graph_launch =
    F.foreign "cuGraphLaunch" F.(cu_graph_exec @-> cu_stream @-> returning E.cu_result)

  let cu_graph_launch_in =
    F.foreign "cudajit_cuGraphLaunch_in"
      F.(
        cu_graph_exec @-> ptr int @-> cu_stream @-> ptr int @-> ptr uint64_t
        @-> returning E.cu_result)

  let cu_device_get_default_mem_pool =
    F.foreign "cuDeviceGetDefaultMemPool"
      F.(ptr cu_memory_pool @-> E.cu_device @-> returning E.cu_result)

  let cu_device_get_mem_pool =
    F.foreign "cuDeviceGetMemPool" F.(ptr cu_memory_pool @-> E.cu_device @-> returning E.cu_result)

  let cu_mem_pool_get_attribute =
    F.foreign "cuMemPoolGetAttribute"
      F.(cu_memory_pool @-> E.cu_mem_pool_attribute @-> ptr void @-> returning E.cu_result)

  let cu_mem_pool_set_attribute =
    F.foreign "cuMemPoolSetAttribute"
      F.(cu_memory_pool @-> E.cu_mem_pool_attribute @-> ptr void @-> returning E.cu_result)

  let cu_device_get_graph_mem_attribute =
    F.foreign "cuDeviceGetGraphMemAttribute"
      F.(E.cu_device @-> E.cu_graph_mem_attribute @-> ptr void @-> returning E.cu_result)

  let ended = F.foreign "cudajit_ended" F.(ptr uint64_t @-> returning int)

  let reset_primary_ctx =
    F.foreign "cudajit_reset_primary_ctx" F.(E.cu_device @-> ptr E.cu_result @-> returning void)

  let cu_mem_alloc_in =
    F.foreign "cudajit_cuMemAlloc_in"
      F.(ptr cu_deviceptr @-> size_t @-> ptr uint64_t @-> returning E.cu_result)

  let cu_mem_alloc_async_in =
    F.foreign "cudajit_cuMemAllocAsync_in"
      F.(ptr cu_deviceptr @-> size_t @-> cu_stream @-> ptr uint64_t @-> returning E.cu_result)

  let cu_module_load_data_ex_in =
    F.foreign "cudajit_cuModuleLoadDataEx_in"
      F.(
        ptr cu_module @-> ptr void @-> int @-> ptr E.cu_jit_option
        @-> ptr (ptr void)
        @-> ptr uint64_t @-> returning E.cu_result)

  let cu_module_get_global_in =
    F.foreign "cudajit_cuModuleGetGlobal_in"
      F.(
        ptr cu_deviceptr @-> ptr size_t @-> cu_module @-> string @-> ptr uint64_t
        @-> returning E.cu_result)

  let cu_stream_create_with_priority_in =
    F.foreign "cudajit_cuStreamCreateWithPriority_in"
      F.(ptr cu_stream @-> uint @-> int @-> ptr uint64_t @-> returning E.cu_result)

  let cu_event_create_in =
    F.foreign "cudajit_cuEventCreate_in"
      F.(ptr cu_event @-> uint @-> ptr uint64_t @-> returning E.cu_result)

  let cu_stream_end_capture_in =
    F.foreign "cudajit_cuStreamEndCapture_in"
      F.(cu_stream @-> ptr cu_graph @-> ptr uint64_t @-> returning E.cu_result)

  let cu_stream_end_capture_writing =
    F.foreign "cudajit_cuStreamEndCapture_writing"
      F.(cu_stream @-> ptr cu_graph @-> ptr E.cu_result @-> ptr uint64_t @-> returning E.cu_result)

  let cu_graph_instantiate_with_flags_in =
    F.foreign "cudajit_cuGraphInstantiateWithFlags_in"
      F.(
        ptr cu_graph_exec @-> cu_graph @-> ullong @-> ptr int @-> ptr uint64_t
        @-> returning E.cu_result)

  let cu_event_record_with_flags_of =
    F.foreign "cudajit_cuEventRecordWithFlags_of"
      F.(cu_event @-> cu_stream @-> ptr int @-> uint @-> ptr uint64_t @-> returning E.cu_result)

  let cu_mem_free_of =
    F.foreign "cudajit_cuMemFree_of" F.(cu_deviceptr @-> ptr uint64_t @-> returning E.cu_result)

  let cu_module_unload_of =
    F.foreign "cudajit_cuModuleUnload_of" F.(cu_module @-> ptr uint64_t @-> returning E.cu_result)

  let cu_stream_destroy_of =
    F.foreign "cudajit_cuStreamDestroy_of" F.(cu_stream @-> ptr uint64_t @-> returning E.cu_result)

  let cu_event_destroy_of =
    F.foreign "cudajit_cuEventDestroy_of" F.(cu_event @-> ptr uint64_t @-> returning E.cu_result)

  (* Here [ptr void] is the state of a delimited event. *)
  let event_state_size = F.foreign "cudajit_event_state_size" F.(void @-> returning size_t)
  let init_event_state = F.foreign "cudajit_init_event_state" F.(ptr void @-> returning void)

  let event_is_released =
    F.foreign "cudajit_event_is_released" F.(ptr void @-> ptr uint64_t @-> returning int)

  let cu_event_query_unreleased =
    F.foreign "cudajit_cuEventQuery_unreleased"
      F.(cu_event @-> ptr void @-> ptr uint64_t @-> returning E.cu_result)

  let cu_event_synchronize_unreleased =
    F.foreign "cudajit_cuEventSynchronize_unreleased"
      F.(cu_event @-> ptr void @-> ptr uint64_t @-> returning E.cu_result)

  let cu_stream_wait_event_unreleased =
    F.foreign "cudajit_cuStreamWaitEvent_unreleased"
      F.(cu_stream @-> uint @-> cu_event @-> ptr void @-> ptr uint64_t @-> returning E.cu_result)

  let cu_event_destroy_unreleased =
    F.foreign "cudajit_cuEventDestroy_unreleased"
      F.(cu_event @-> ptr void @-> ptr uint64_t @-> returning E.cu_result)

  let cu_graph_destroy_of =
    F.foreign "cudajit_cuGraphDestroy_of" F.(cu_graph @-> ptr uint64_t @-> returning E.cu_result)

  let cu_graph_exec_destroy_of =
    F.foreign "cudajit_cuGraphExecDestroy_of"
      F.(cu_graph_exec @-> ptr uint64_t @-> returning E.cu_result)

  let cu_ctx_push_current_of =
    F.foreign "cudajit_cuCtxPushCurrent_of" F.(ptr uint64_t @-> returning E.cu_result)

  let cu_ctx_pop_current_if =
    F.foreign "cudajit_cuCtxPopCurrent_if" F.(cu_context @-> returning E.cu_result)

  let cu_stream_synchronize_of =
    F.foreign "cudajit_cuStreamSynchronize_of"
      F.(cu_stream @-> ptr uint64_t @-> returning E.cu_result)

  let close_gate = F.foreign "cudajit_close_gate" F.(ptr int @-> returning void)

  let cu_mem_free_async_of =
    F.foreign "cudajit_cuMemFreeAsync_of"
      F.(
        cu_deviceptr @-> ptr uint64_t @-> cu_stream @-> ptr uint64_t @-> ptr int
        @-> returning E.cu_result)

  let free_on_default_stream =
    F.foreign "cudajit_free_on_default_stream"
      F.(cu_deviceptr @-> ptr uint64_t @-> ptr uint64_t @-> ptr E.cu_result @-> returning int)
end
