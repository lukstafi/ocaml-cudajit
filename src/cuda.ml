module Cuda = Cuda_ffi.C.Functions
open Cuda_ffi.Bindings_types
open Sexplib0.Sexp_conv

type result = cu_result

let sexp_of_result = function
  | CUDA_SUCCESS -> Sexplib0.Sexp.Atom "CUDA_SUCCESS"
  | CUDA_ERROR_INVALID_VALUE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_VALUE"
  | CUDA_ERROR_OUT_OF_MEMORY -> Sexplib0.Sexp.Atom "CUDA_ERROR_OUT_OF_MEMORY"
  | CUDA_ERROR_NOT_INITIALIZED -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_INITIALIZED"
  | CUDA_ERROR_DEINITIALIZED -> Sexplib0.Sexp.Atom "CUDA_ERROR_DEINITIALIZED"
  | CUDA_ERROR_PROFILER_DISABLED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PROFILER_DISABLED"
  | CUDA_ERROR_PROFILER_NOT_INITIALIZED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PROFILER_NOT_INITIALIZED"
  | CUDA_ERROR_PROFILER_ALREADY_STARTED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PROFILER_ALREADY_STARTED"
  | CUDA_ERROR_PROFILER_ALREADY_STOPPED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PROFILER_ALREADY_STOPPED"
  | CUDA_ERROR_STUB_LIBRARY -> Sexplib0.Sexp.Atom "CUDA_ERROR_STUB_LIBRARY"
  | CUDA_ERROR_DEVICE_UNAVAILABLE -> Sexplib0.Sexp.Atom "CUDA_ERROR_DEVICE_UNAVAILABLE"
  | CUDA_ERROR_NO_DEVICE -> Sexplib0.Sexp.Atom "CUDA_ERROR_NO_DEVICE"
  | CUDA_ERROR_INVALID_DEVICE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_DEVICE"
  | CUDA_ERROR_DEVICE_NOT_LICENSED -> Sexplib0.Sexp.Atom "CUDA_ERROR_DEVICE_NOT_LICENSED"
  | CUDA_ERROR_INVALID_IMAGE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_IMAGE"
  | CUDA_ERROR_INVALID_CONTEXT -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_CONTEXT"
  | CUDA_ERROR_CONTEXT_ALREADY_CURRENT -> Sexplib0.Sexp.Atom "CUDA_ERROR_CONTEXT_ALREADY_CURRENT"
  | CUDA_ERROR_MAP_FAILED -> Sexplib0.Sexp.Atom "CUDA_ERROR_MAP_FAILED"
  | CUDA_ERROR_UNMAP_FAILED -> Sexplib0.Sexp.Atom "CUDA_ERROR_UNMAP_FAILED"
  | CUDA_ERROR_ARRAY_IS_MAPPED -> Sexplib0.Sexp.Atom "CUDA_ERROR_ARRAY_IS_MAPPED"
  | CUDA_ERROR_ALREADY_MAPPED -> Sexplib0.Sexp.Atom "CUDA_ERROR_ALREADY_MAPPED"
  | CUDA_ERROR_NO_BINARY_FOR_GPU -> Sexplib0.Sexp.Atom "CUDA_ERROR_NO_BINARY_FOR_GPU"
  | CUDA_ERROR_ALREADY_ACQUIRED -> Sexplib0.Sexp.Atom "CUDA_ERROR_ALREADY_ACQUIRED"
  | CUDA_ERROR_NOT_MAPPED -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_MAPPED"
  | CUDA_ERROR_NOT_MAPPED_AS_ARRAY -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_MAPPED_AS_ARRAY"
  | CUDA_ERROR_NOT_MAPPED_AS_POINTER -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_MAPPED_AS_POINTER"
  | CUDA_ERROR_ECC_UNCORRECTABLE -> Sexplib0.Sexp.Atom "CUDA_ERROR_ECC_UNCORRECTABLE"
  | CUDA_ERROR_UNSUPPORTED_LIMIT -> Sexplib0.Sexp.Atom "CUDA_ERROR_UNSUPPORTED_LIMIT"
  | CUDA_ERROR_CONTEXT_ALREADY_IN_USE -> Sexplib0.Sexp.Atom "CUDA_ERROR_CONTEXT_ALREADY_IN_USE"
  | CUDA_ERROR_PEER_ACCESS_UNSUPPORTED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED"
  | CUDA_ERROR_INVALID_PTX -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_PTX"
  | CUDA_ERROR_INVALID_GRAPHICS_CONTEXT -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT"
  | CUDA_ERROR_NVLINK_UNCORRECTABLE -> Sexplib0.Sexp.Atom "CUDA_ERROR_NVLINK_UNCORRECTABLE"
  | CUDA_ERROR_JIT_COMPILER_NOT_FOUND -> Sexplib0.Sexp.Atom "CUDA_ERROR_JIT_COMPILER_NOT_FOUND"
  | CUDA_ERROR_UNSUPPORTED_PTX_VERSION -> Sexplib0.Sexp.Atom "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"
  | CUDA_ERROR_JIT_COMPILATION_DISABLED -> Sexplib0.Sexp.Atom "CUDA_ERROR_JIT_COMPILATION_DISABLED"
  | CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY"
  | CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC -> Sexplib0.Sexp.Atom "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC"
  | CUDA_ERROR_INVALID_SOURCE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_SOURCE"
  | CUDA_ERROR_FILE_NOT_FOUND -> Sexplib0.Sexp.Atom "CUDA_ERROR_FILE_NOT_FOUND"
  | CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND"
  | CUDA_ERROR_SHARED_OBJECT_INIT_FAILED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED"
  | CUDA_ERROR_OPERATING_SYSTEM -> Sexplib0.Sexp.Atom "CUDA_ERROR_OPERATING_SYSTEM"
  | CUDA_ERROR_INVALID_HANDLE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_HANDLE"
  | CUDA_ERROR_ILLEGAL_STATE -> Sexplib0.Sexp.Atom "CUDA_ERROR_ILLEGAL_STATE"
  | CUDA_ERROR_NOT_FOUND -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_FOUND"
  | CUDA_ERROR_NOT_READY -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_READY"
  | CUDA_ERROR_ILLEGAL_ADDRESS -> Sexplib0.Sexp.Atom "CUDA_ERROR_ILLEGAL_ADDRESS"
  | CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES -> Sexplib0.Sexp.Atom "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"
  | CUDA_ERROR_LAUNCH_TIMEOUT -> Sexplib0.Sexp.Atom "CUDA_ERROR_LAUNCH_TIMEOUT"
  | CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING"
  | CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED"
  | CUDA_ERROR_PEER_ACCESS_NOT_ENABLED -> Sexplib0.Sexp.Atom "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED"
  | CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE -> Sexplib0.Sexp.Atom "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE"
  | CUDA_ERROR_CONTEXT_IS_DESTROYED -> Sexplib0.Sexp.Atom "CUDA_ERROR_CONTEXT_IS_DESTROYED"
  | CUDA_ERROR_ASSERT -> Sexplib0.Sexp.Atom "CUDA_ERROR_ASSERT"
  | CUDA_ERROR_TOO_MANY_PEERS -> Sexplib0.Sexp.Atom "CUDA_ERROR_TOO_MANY_PEERS"
  | CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED"
  | CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED"
  | CUDA_ERROR_HARDWARE_STACK_ERROR -> Sexplib0.Sexp.Atom "CUDA_ERROR_HARDWARE_STACK_ERROR"
  | CUDA_ERROR_ILLEGAL_INSTRUCTION -> Sexplib0.Sexp.Atom "CUDA_ERROR_ILLEGAL_INSTRUCTION"
  | CUDA_ERROR_MISALIGNED_ADDRESS -> Sexplib0.Sexp.Atom "CUDA_ERROR_MISALIGNED_ADDRESS"
  | CUDA_ERROR_INVALID_ADDRESS_SPACE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_ADDRESS_SPACE"
  | CUDA_ERROR_INVALID_PC -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_PC"
  | CUDA_ERROR_LAUNCH_FAILED -> Sexplib0.Sexp.Atom "CUDA_ERROR_LAUNCH_FAILED"
  | CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE"
  | CUDA_ERROR_NOT_PERMITTED -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_PERMITTED"
  | CUDA_ERROR_NOT_SUPPORTED -> Sexplib0.Sexp.Atom "CUDA_ERROR_NOT_SUPPORTED"
  | CUDA_ERROR_SYSTEM_NOT_READY -> Sexplib0.Sexp.Atom "CUDA_ERROR_SYSTEM_NOT_READY"
  | CUDA_ERROR_SYSTEM_DRIVER_MISMATCH -> Sexplib0.Sexp.Atom "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"
  | CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE"
  | CUDA_ERROR_MPS_CONNECTION_FAILED -> Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_CONNECTION_FAILED"
  | CUDA_ERROR_MPS_RPC_FAILURE -> Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_RPC_FAILURE"
  | CUDA_ERROR_MPS_SERVER_NOT_READY -> Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_SERVER_NOT_READY"
  | CUDA_ERROR_MPS_MAX_CLIENTS_REACHED -> Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED"
  | CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED"
  | CUDA_ERROR_MPS_CLIENT_TERMINATED -> Sexplib0.Sexp.Atom "CUDA_ERROR_MPS_CLIENT_TERMINATED"
  | CUDA_ERROR_CDP_NOT_SUPPORTED -> Sexplib0.Sexp.Atom "CUDA_ERROR_CDP_NOT_SUPPORTED"
  | CUDA_ERROR_CDP_VERSION_MISMATCH -> Sexplib0.Sexp.Atom "CUDA_ERROR_CDP_VERSION_MISMATCH"
  | CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED"
  | CUDA_ERROR_STREAM_CAPTURE_INVALIDATED ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED"
  | CUDA_ERROR_STREAM_CAPTURE_MERGE -> Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_MERGE"
  | CUDA_ERROR_STREAM_CAPTURE_UNMATCHED -> Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED"
  | CUDA_ERROR_STREAM_CAPTURE_UNJOINED -> Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_UNJOINED"
  | CUDA_ERROR_STREAM_CAPTURE_ISOLATION -> Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_ISOLATION"
  | CUDA_ERROR_STREAM_CAPTURE_IMPLICIT -> Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT"
  | CUDA_ERROR_CAPTURED_EVENT -> Sexplib0.Sexp.Atom "CUDA_ERROR_CAPTURED_EVENT"
  | CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD"
  | CUDA_ERROR_TIMEOUT -> Sexplib0.Sexp.Atom "CUDA_ERROR_TIMEOUT"
  | CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE ->
      Sexplib0.Sexp.Atom "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE"
  | CUDA_ERROR_EXTERNAL_DEVICE -> Sexplib0.Sexp.Atom "CUDA_ERROR_EXTERNAL_DEVICE"
  | CUDA_ERROR_INVALID_CLUSTER_SIZE -> Sexplib0.Sexp.Atom "CUDA_ERROR_INVALID_CLUSTER_SIZE"
  | CUDA_ERROR_UNKNOWN -> Sexplib0.Sexp.Atom "CUDA_ERROR_UNKNOWN"
  | CUDA_ERROR_UNCATEGORIZED i ->
      Sexplib0.Sexp.List
        [ Sexplib0.Sexp.Atom "CUDA_ERROR_UNCATEGORIZED"; Sexplib0.Sexp.Atom (Int64.to_string i) ]

exception Cuda_error of { status : result; message : string }
exception Use_after_free of { func : string; arg : string }

let cuda_error_printer = function
  | Cuda_error { status; message } ->
      Some (Format.asprintf "%s:@ %a" message Sexplib0.Sexp.pp_hum (sexp_of_result status))
  | Use_after_free { func; arg } ->
      Some (Format.sprintf "Use-after-free in %s: argument %s" func arg)
  | _ -> None

let () = Printexc.register_printer cuda_error_printer
let is_success = function CUDA_SUCCESS -> true | _ -> false
let cuda_call_hook : (message:string -> status:result -> unit) option ref = ref None

let call_hook message status =
  match !cuda_call_hook with None -> () | Some callback -> callback ~message ~status

let check message status =
  call_hook message status;
  if status <> CUDA_SUCCESS then raise @@ Cuda_error { status; message }

let check_freed ~func args =
  List.iter
    (fun (arg, freed) -> if Atomic.get freed then raise @@ Use_after_free { func; arg })
    args

(* Finalizers must never raise: a driver or hook exception would surface at an unrelated allocation,
   where there is no caller to handle it. *)
let finalize cleanup value = try cleanup value with _ -> ()

(* For a cleanup whose every step must run: [steps] passes each to its argument, which catches what
   the step raises. The first exception is raised once all are done. *)
let attempt_all steps =
  let first_error = ref None in
  steps (fun step ->
      try step ()
      with exn ->
        if !first_error = None then first_error := Some (exn, Printexc.get_raw_backtrace ()));
  match !first_error with None -> () | Some (exn, bt) -> Printexc.raise_with_backtrace exn bt

(* Finishes a constructor after its driver call: runs the call's hook, then [own], which wraps the
   handle and registers its finalizer. Until [own] returns nobody else can release what the driver
   created, so any exception before that releases it here, and still reaches the caller when
   [release] fails or its hook raises too. After a refusal there is nothing to release.

   [own] also keeps the context value it captures alive through [release]: the hook can drop the
   caller's last reference to it. Constructors look that value up before the driver call, because
   the hook can change the current context. *)
let own_created message status ~release own =
  try
    check message status;
    own ()
  with exn ->
    let bt = Printexc.get_raw_backtrace () in
    if is_success status then finalize release ();
    ignore (Sys.opaque_identity own : unit -> _);
    Printexc.raise_with_backtrace exn bt

(* The time from one reset of a context to the next. [Device.primary_ctx_reset] destroys what the
   primary context holds, but the context keeps its address, and the driver reuses those of the
   memory. So each value records the epoch it was made in, read before the driver call that made it,
   and is no longer the driver's to clean up once that epoch has ended. *)
type epoch = { context : nativeint; ended : bool Atomic.t }

(* For what no reset destroys. *)
let endless = { context = Nativeint.zero; ended = Atomic.make false }

(* The current epoch of each context that something was made in. *)
let epochs : epoch list Atomic.t = Atomic.make []

let rec epoch_of context =
  let known = Atomic.get epochs in
  match List.find_opt (fun epoch -> Nativeint.equal epoch.context context) known with
  | Some epoch -> epoch
  | None ->
      let epoch = { context; ended = Atomic.make false } in
      if Atomic.compare_and_set epochs known (epoch :: known) then epoch else epoch_of context

(* The next value made in [context] starts a new epoch. *)
let rec forget_epoch context =
  let known = Atomic.get epochs in
  let others = List.filter (fun epoch -> not (Nativeint.equal epoch.context context)) known in
  if not (Atomic.compare_and_set epochs known others) then forget_epoch context

(* Makes the driver call that cleans up a value of [epoch], unless that has ended. [call] must not
   allocate before the driver call: a finalizer could run there, and its hook could reset the
   context.

   Boundary: another thread or domain can still reset it between the test and the driver call. *)
let unless_ended epoch call = if Atomic.get epoch.ended then None else Some (call ())
let clean_up epoch message call = Option.iter (check message) (unless_ended epoch call)
let init ?(flags = 0) () = check "cu_init" @@ Cuda.cu_init flags

let driver_get_version () =
  let open Ctypes in
  let version = allocate int 0 in
  check "cu_driver_get_version" @@ Cuda.cu_driver_get_version version;
  !@version

type memptr = Unsigned.uint64

let string_of_memptr ptr = Unsigned.UInt64.to_hexstring ptr
let sexp_of_memptr ptr = Sexplib0.Sexp.Atom (string_of_memptr ptr)

type atomic_bool = bool Atomic.t

let sexp_of_atomic_bool flag = sexp_of_bool @@ Atomic.get flag

type deviceptr =
  | Deviceptr of {
      ptr : memptr;
      freed : atomic_bool;
      epoch : epoch;
          (* [endless] for memory from [Stream.mem_alloc]. CUDA documents that it belongs to no
             context, and driver 620.70 indeed keeps it allocated over a reset. *)
    }

let sexp_of_deviceptr (Deviceptr { ptr; freed; _ }) =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "ptr"; sexp_of_memptr ptr ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "freed"; sexp_of_atomic_bool freed ];
    ]

(* TODO: check if cuda detects use-after-free, if not consider adding *_safe function variants that
   check the [freed] field. *)

(* Lets go of what [Stream.no_stream] and destroyed streams retain for the work in a context, once a
   reset has ended that work. Set where they are defined. *)
let release_ended_work : (nativeint -> unit) ref = ref ignore

module Device = struct
  type t = cu_device

  let sexp_of_t = function
    | Cu_device i ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Cu_device"; Sexplib0.Sexp.Atom (Int.to_string i) ]

  let get_count () =
    let open Ctypes in
    let count = allocate int 0 in
    check "cu_device_get_count" @@ Cuda.cu_device_get_count count;
    !@count

  let get ~ordinal =
    let open Ctypes in
    let device = allocate Cuda_ffi.Types_generated.cu_device (Cu_device 0) in
    check "cu_device_get" @@ Cuda.cu_device_get device ordinal;
    !@device

  let primary_ctx_release device =
    check "cu_device_primary_ctx_release" @@ Cuda.cu_device_primary_ctx_release device

  let primary_ctx_reset device =
    let ctx = Ctypes.allocate_n cu_context ~count:1 in
    (* Only this names the primary context, which another library can have made current. *)
    let retained = Cuda.cu_device_primary_ctx_retain ctx device in
    if not (is_success retained) then check "cu_device_primary_ctx_retain" retained
    else
      let context = Ctypes.(raw_address_of_ptr @@ to_voidp !@ctx) in
      (* What was made in a context that could not be read may be this one's. *)
      let epochs = List.map epoch_of [ context; Nativeint.zero ] in
      let set_ended ended = List.iter (fun epoch -> Atomic.set epoch.ended ended) epochs in
      (* The epoch ends before the driver call, so a finalizer that runs during it, or right after,
         already leaves the driver alone. What it skips is destroyed by the reset, or leaks if the
         driver refuses that. The next epoch only starts after the call: what another thread makes
         meanwhile counts as destroyed too. *)
      set_ended true;
      let reset = Cuda.cu_device_primary_ctx_reset device in
      if is_success reset then (
        List.iter (fun epoch -> forget_epoch epoch.context) epochs;
        !release_ended_work context)
      else set_ended false;
      let released = Cuda.cu_device_primary_ctx_release device in
      attempt_all (fun attempt ->
          List.iter
            (fun (message, status) -> attempt (fun () -> check message status))
            [
              ("cu_device_primary_ctx_retain", retained);
              ("cu_device_primary_ctx_reset", reset);
              ("cu_device_primary_ctx_release", released);
            ])

  let get_free_and_total_mem () =
    let open Ctypes in
    let free = allocate size_t Unsigned.Size_t.zero in
    let total = allocate size_t Unsigned.Size_t.zero in
    check "cu_mem_get_info" @@ Cuda.cu_mem_get_info free total;
    (Unsigned.Size_t.to_int !@free, Unsigned.Size_t.to_int !@total)

  type computemode = DEFAULT | PROHIBITED | EXCLUSIVE_PROCESS | UNCATEGORIZED of int64

  let sexp_of_computemode = function
    | DEFAULT -> Sexplib0.Sexp.Atom "DEFAULT"
    | PROHIBITED -> Sexplib0.Sexp.Atom "PROHIBITED"
    | EXCLUSIVE_PROCESS -> Sexplib0.Sexp.Atom "EXCLUSIVE_PROCESS"
    | UNCATEGORIZED i ->
        Sexplib0.Sexp.List
          [ Sexplib0.Sexp.Atom "UNCATEGORIZED"; Sexplib0.Sexp.Atom (Int64.to_string i) ]

  type flush_GPU_direct_RDMA_writes_options = HOST | MEMOPS

  let sexp_of_flush_GPU_direct_RDMA_writes_options = function
    | HOST -> Sexplib0.Sexp.Atom "HOST"
    | MEMOPS -> Sexplib0.Sexp.Atom "MEMOPS"

  type p2p_attribute =
    | PERFORMANCE_RANK of int
    | ACCESS_SUPPORTED of bool
    | NATIVE_ATOMIC_SUPPORTED of bool
    | CUDA_ARRAY_ACCESS_SUPPORTED of bool

  let sexp_of_p2p_attribute = function
    | PERFORMANCE_RANK i ->
        Sexplib0.Sexp.List
          [ Sexplib0.Sexp.Atom "PERFORMANCE_RANK"; Sexplib0.Sexp.Atom (Int.to_string i) ]
    | ACCESS_SUPPORTED b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "ACCESS_SUPPORTED"; sexp_of_bool b ]
    | NATIVE_ATOMIC_SUPPORTED b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "NATIVE_ATOMIC_SUPPORTED"; sexp_of_bool b ]
    | CUDA_ARRAY_ACCESS_SUPPORTED b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "CUDA_ARRAY_ACCESS_SUPPORTED"; sexp_of_bool b ]

  let get_p2p_attributes ~dst ~src =
    let open Ctypes in
    let result = ref [] in
    let value = allocate int 0 in
    check "cu_device_get_p2p_attribute"
    @@ Cuda.cu_device_get_p2p_attribute value CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK dst src;
    result := PERFORMANCE_RANK !@value :: !result;
    check "cu_device_get_p2p_attribute"
    @@ Cuda.cu_device_get_p2p_attribute value CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED dst src;
    result := ACCESS_SUPPORTED (!@value = 1) :: !result;
    check "cu_device_get_p2p_attribute"
    @@ Cuda.cu_device_get_p2p_attribute value CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED dst
         src;
    result := NATIVE_ATOMIC_SUPPORTED (!@value = 1) :: !result;
    check "cu_device_get_p2p_attribute"
    @@ Cuda.cu_device_get_p2p_attribute value CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED
         dst src;
    result := CUDA_ARRAY_ACCESS_SUPPORTED (!@value = 1) :: !result;
    !result

  let can_access_peer ~dst ~src =
    let open Ctypes in
    let can_access_peer = allocate int 0 in
    check "cu_device_can_access_peer" @@ Cuda.cu_device_can_access_peer can_access_peer dst src;
    !@can_access_peer <> 0

  let computemode_of_cu = function
    | CU_COMPUTEMODE_DEFAULT -> DEFAULT
    | CU_COMPUTEMODE_PROHIBITED -> PROHIBITED
    | CU_COMPUTEMODE_EXCLUSIVE_PROCESS -> EXCLUSIVE_PROCESS
    | CU_COMPUTEMODE_UNCATEGORIZED i -> UNCATEGORIZED i

  let computemode_of_int i = computemode_of_cu @@ Cuda.cu_computemode_of_int i

  let int_of_flush_GPU_direct_RDMA_writes_options =
    let open Cuda_ffi.Types_generated in
    function
    | HOST -> Int64.to_int cu_flush_gpu_direct_rdma_writes_option_host
    | MEMOPS -> Int64.to_int cu_flush_gpu_direct_rdma_writes_option_memops

  (* TODO: export CUmemAllocationHandleType to use in mempool_supported_handle_types. *)

  type mem_allocation_handle_type = NONE | POSIX_FILE_DESCRIPTOR | WIN32 | WIN32_KMT | FABRIC

  let sexp_of_mem_allocation_handle_type = function
    | NONE -> Sexplib0.Sexp.Atom "NONE"
    | POSIX_FILE_DESCRIPTOR -> Sexplib0.Sexp.Atom "POSIX_FILE_DESCRIPTOR"
    | WIN32 -> Sexplib0.Sexp.Atom "WIN32"
    | WIN32_KMT -> Sexplib0.Sexp.Atom "WIN32_KMT"
    | FABRIC -> Sexplib0.Sexp.Atom "FABRIC"

  let int_of_mem_allocation_handle_type =
    let open Cuda_ffi.Types_generated in
    function
    | NONE -> Int64.to_int cu_mem_handle_type_none
    | POSIX_FILE_DESCRIPTOR -> Int64.to_int cu_mem_handle_type_posix_file_descriptor
    | WIN32 -> Int64.to_int cu_mem_handle_type_win32
    | WIN32_KMT -> Int64.to_int cu_mem_handle_type_win32_kmt
    | FABRIC -> Int64.to_int cu_mem_handle_type_fabric

  type attributes = {
    name : string;
    max_threads_per_block : int;
    max_block_dim_x : int;
    max_block_dim_y : int;
    max_block_dim_z : int;
    max_grid_dim_x : int;
    max_grid_dim_y : int;
    max_grid_dim_z : int;
    max_shared_memory_per_block : int;
    total_constant_memory : int;
    warp_size : int;
    max_pitch : int;
    max_registers_per_block : int;
    clock_rate : int;
    texture_alignment : int;
    multiprocessor_count : int;
    kernel_exec_timeout : bool;
    integrated : bool;
    can_map_host_memory : bool;
    compute_mode : computemode;
    maximum_texture1d_width : int;
    maximum_texture2d_width : int;
    maximum_texture2d_height : int;
    maximum_texture3d_width : int;
    maximum_texture3d_height : int;
    maximum_texture3d_depth : int;
    maximum_texture2d_layered_width : int;
    maximum_texture2d_layered_height : int;
    maximum_texture2d_layered_layers : int;
    surface_alignment : int;
    concurrent_kernels : bool;
    ecc_enabled : bool;
    pci_bus_id : int;
    pci_device_id : int;
    tcc_driver : bool;
    memory_clock_rate : int;
    global_memory_bus_width : int;
    l2_cache_size : int;
    max_threads_per_multiprocessor : int;
    async_engine_count : int;
    unified_addressing : bool;
    maximum_texture1d_layered_width : int;
    maximum_texture1d_layered_layers : int;
    maximum_texture2d_gather_width : int;
    maximum_texture2d_gather_height : int;
    maximum_texture3d_width_alternate : int;
    maximum_texture3d_height_alternate : int;
    maximum_texture3d_depth_alternate : int;
    pci_domain_id : int;
    texture_pitch_alignment : int;
    maximum_texturecubemap_width : int;
    maximum_texturecubemap_layered_width : int;
    maximum_texturecubemap_layered_layers : int;
    maximum_surface1d_width : int;
    maximum_surface2d_width : int;
    maximum_surface2d_height : int;
    maximum_surface3d_width : int;
    maximum_surface3d_height : int;
    maximum_surface3d_depth : int;
    maximum_surface1d_layered_width : int;
    maximum_surface1d_layered_layers : int;
    maximum_surface2d_layered_width : int;
    maximum_surface2d_layered_height : int;
    maximum_surface2d_layered_layers : int;
    maximum_surfacecubemap_width : int;
    maximum_surfacecubemap_layered_width : int;
    maximum_surfacecubemap_layered_layers : int;
    maximum_texture2d_linear_width : int;
    maximum_texture2d_linear_height : int;
    maximum_texture2d_linear_pitch : int;
    maximum_texture2d_mipmapped_width : int;
    maximum_texture2d_mipmapped_height : int;
    compute_capability_major : int;
    compute_capability_minor : int;
    maximum_texture1d_mipmapped_width : int;
    stream_priorities_supported : bool;
    global_l1_cache_supported : bool;
    local_l1_cache_supported : bool;
    max_shared_memory_per_multiprocessor : int;
    max_registers_per_multiprocessor : int;
    managed_memory : bool;
    multi_gpu_board : bool;
    multi_gpu_board_group_id : int;
    host_native_atomic_supported : bool;
    single_to_double_precision_perf_ratio : int;
    pageable_memory_access : bool;
    concurrent_managed_access : bool;
    compute_preemption_supported : bool;
    can_use_host_pointer_for_registered_mem : bool;
    cooperative_launch : bool;
    max_shared_memory_per_block_optin : int;
    can_flush_remote_writes : bool;
    host_register_supported : bool;
    pageable_memory_access_uses_host_page_tables : bool;
    direct_managed_mem_access_from_host : bool;
    virtual_memory_management_supported : bool;
    handle_type_posix_file_descriptor_supported : bool;
    handle_type_win32_handle_supported : bool;
    handle_type_win32_kmt_handle_supported : bool;
    max_blocks_per_multiprocessor : int;
    generic_compression_supported : bool;
    max_persisting_l2_cache_size : int;
    max_access_policy_window_size : int;
    gpu_direct_rdma_with_cuda_vmm_supported : bool;
    reserved_shared_memory_per_block : int;
    sparse_cuda_array_supported : bool;
    read_only_host_register_supported : bool;
    timeline_semaphore_interop_supported : bool;
    memory_pools_supported : bool;
    gpu_direct_rdma_supported : bool;
    gpu_direct_rdma_flush_writes_options : flush_GPU_direct_RDMA_writes_options list;
    gpu_direct_rdma_writes_ordering : bool;
    mempool_supported_handle_types : mem_allocation_handle_type list;
    cluster_launch : bool;
    deferred_mapping_cuda_array_supported : bool;
    can_use_64_bit_stream_mem_ops : bool;
    can_use_stream_wait_value_nor : bool;
    dma_buf_supported : bool;
    ipc_event_supported : bool;
    mem_sync_domain_count : int;
    tensor_map_access_supported : bool;
    unified_function_pointers : bool;
    multicast_supported : bool;
  }

  let sexp_of_attributes attr =
    let open Sexplib0.Sexp in
    List
      [
        List [ Atom "name"; Atom attr.name ];
        List [ Atom "max_threads_per_block"; Atom (Int.to_string attr.max_threads_per_block) ];
        List [ Atom "max_block_dim_x"; Atom (Int.to_string attr.max_block_dim_x) ];
        List [ Atom "max_block_dim_y"; Atom (Int.to_string attr.max_block_dim_y) ];
        List [ Atom "max_block_dim_z"; Atom (Int.to_string attr.max_block_dim_z) ];
        List [ Atom "max_grid_dim_x"; Atom (Int.to_string attr.max_grid_dim_x) ];
        List [ Atom "max_grid_dim_y"; Atom (Int.to_string attr.max_grid_dim_y) ];
        List [ Atom "max_grid_dim_z"; Atom (Int.to_string attr.max_grid_dim_z) ];
        List
          [
            Atom "max_shared_memory_per_block";
            Atom (Int.to_string attr.max_shared_memory_per_block);
          ];
        List [ Atom "total_constant_memory"; Atom (Int.to_string attr.total_constant_memory) ];
        List [ Atom "warp_size"; Atom (Int.to_string attr.warp_size) ];
        List [ Atom "max_pitch"; Atom (Int.to_string attr.max_pitch) ];
        List [ Atom "max_registers_per_block"; Atom (Int.to_string attr.max_registers_per_block) ];
        List [ Atom "clock_rate"; Atom (Int.to_string attr.clock_rate) ];
        List [ Atom "texture_alignment"; Atom (Int.to_string attr.texture_alignment) ];
        List [ Atom "multiprocessor_count"; Atom (Int.to_string attr.multiprocessor_count) ];
        List [ Atom "kernel_exec_timeout"; sexp_of_bool attr.kernel_exec_timeout ];
        List [ Atom "integrated"; sexp_of_bool attr.integrated ];
        List [ Atom "can_map_host_memory"; sexp_of_bool attr.can_map_host_memory ];
        List [ Atom "compute_mode"; sexp_of_computemode attr.compute_mode ];
        List
          [
            Atom "gpu_direct_rdma_flush_writes_options";
            sexp_of_list sexp_of_flush_GPU_direct_RDMA_writes_options
              attr.gpu_direct_rdma_flush_writes_options;
          ];
        List
          [
            Atom "gpu_direct_rdma_writes_ordering";
            sexp_of_bool attr.gpu_direct_rdma_writes_ordering;
          ];
        List
          [
            Atom "mempool_supported_handle_types";
            sexp_of_list sexp_of_mem_allocation_handle_type attr.mempool_supported_handle_types;
          ];
        List [ Atom "cluster_launch"; sexp_of_bool attr.cluster_launch ];
        List
          [
            Atom "deferred_mapping_cuda_array_supported";
            sexp_of_bool attr.deferred_mapping_cuda_array_supported;
          ];
        List
          [ Atom "can_use_64_bit_stream_mem_ops"; sexp_of_bool attr.can_use_64_bit_stream_mem_ops ];
        List
          [ Atom "can_use_stream_wait_value_nor"; sexp_of_bool attr.can_use_stream_wait_value_nor ];
        List [ Atom "dma_buf_supported"; sexp_of_bool attr.dma_buf_supported ];
        List [ Atom "ipc_event_supported"; sexp_of_bool attr.ipc_event_supported ];
        List [ Atom "mem_sync_domain_count"; Atom (Int.to_string attr.mem_sync_domain_count) ];
        List [ Atom "tensor_map_access_supported"; sexp_of_bool attr.tensor_map_access_supported ];
        List [ Atom "unified_function_pointers"; sexp_of_bool attr.unified_function_pointers ];
        List [ Atom "multicast_supported"; sexp_of_bool attr.multicast_supported ];
      ]

  let get_attributes device =
    let open Ctypes in
    let count = 2048 in
    let name = allocate_n char ~count in
    check "cu_device_get_name" @@ Cuda.cu_device_get_name name count device;
    let name = coerce (ptr char) string name in
    let max_threads_per_block = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_threads_per_block CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
         device;
    let max_threads_per_block = !@max_threads_per_block in
    let max_block_dim_x = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_block_dim_x CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X device;
    let max_block_dim_x = !@max_block_dim_x in
    let max_block_dim_y = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_block_dim_y CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y device;
    let max_block_dim_y = !@max_block_dim_y in
    let max_block_dim_z = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_block_dim_z CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z device;
    let max_block_dim_z = !@max_block_dim_z in
    let max_grid_dim_x = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_grid_dim_x CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X device;
    let max_grid_dim_x = !@max_grid_dim_x in
    let max_grid_dim_y = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_grid_dim_y CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y device;
    let max_grid_dim_y = !@max_grid_dim_y in
    let max_grid_dim_z = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_grid_dim_z CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z device;
    let max_grid_dim_z = !@max_grid_dim_z in
    let max_shared_memory_per_block = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_shared_memory_per_block
         CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK device;
    let max_shared_memory_per_block = !@max_shared_memory_per_block in
    let total_constant_memory = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute total_constant_memory CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY
         device;
    let total_constant_memory = !@total_constant_memory in
    let warp_size = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute warp_size CU_DEVICE_ATTRIBUTE_WARP_SIZE device;
    let warp_size = !@warp_size in
    let max_pitch = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_pitch CU_DEVICE_ATTRIBUTE_MAX_PITCH device;
    let max_pitch = !@max_pitch in
    let max_registers_per_block = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_registers_per_block
         CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK device;
    let max_registers_per_block = !@max_registers_per_block in
    let clock_rate = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute clock_rate CU_DEVICE_ATTRIBUTE_CLOCK_RATE device;
    let clock_rate = !@clock_rate in
    let texture_alignment = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute texture_alignment CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT device;
    let texture_alignment = !@texture_alignment in
    let multiprocessor_count = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute multiprocessor_count CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
         device;
    let multiprocessor_count = !@multiprocessor_count in
    let kernel_exec_timeout = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute kernel_exec_timeout CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT
         device;
    let kernel_exec_timeout = 0 <> !@kernel_exec_timeout in
    let integrated = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute integrated CU_DEVICE_ATTRIBUTE_INTEGRATED device;
    let integrated = 0 <> !@integrated in
    let can_map_host_memory = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute can_map_host_memory CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY
         device;
    let can_map_host_memory = 0 <> !@can_map_host_memory in
    let compute_mode = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute compute_mode CU_DEVICE_ATTRIBUTE_COMPUTE_MODE device;
    let compute_mode = computemode_of_cu @@ Cuda.cu_computemode_of_int !@compute_mode in
    let maximum_texture1d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture1d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH device;
    let maximum_texture1d_width = !@maximum_texture1d_width in
    let maximum_texture2d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH device;
    let maximum_texture2d_width = !@maximum_texture2d_width in
    let maximum_texture2d_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT device;
    let maximum_texture2d_height = !@maximum_texture2d_height in
    let maximum_texture3d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH device;
    let maximum_texture3d_width = !@maximum_texture3d_width in
    let maximum_texture3d_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT device;
    let maximum_texture3d_height = !@maximum_texture3d_height in
    let maximum_texture3d_depth = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_depth
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH device;
    let maximum_texture3d_depth = !@maximum_texture3d_depth in
    let maximum_texture2d_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH device;
    let maximum_texture2d_layered_width = !@maximum_texture2d_layered_width in
    let maximum_texture2d_layered_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_layered_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT device;
    let maximum_texture2d_layered_height = !@maximum_texture2d_layered_height in
    let maximum_texture2d_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS device;
    let maximum_texture2d_layered_layers = !@maximum_texture2d_layered_layers in
    let surface_alignment = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute surface_alignment CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT device;
    let surface_alignment = !@surface_alignment in
    let concurrent_kernels = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute concurrent_kernels CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS device;
    let concurrent_kernels = 0 <> !@concurrent_kernels in
    let ecc_enabled = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute ecc_enabled CU_DEVICE_ATTRIBUTE_ECC_ENABLED device;
    let ecc_enabled = 0 <> !@ecc_enabled in
    let pci_bus_id = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute pci_bus_id CU_DEVICE_ATTRIBUTE_PCI_BUS_ID device;
    let pci_bus_id = !@pci_bus_id in
    let pci_device_id = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute pci_device_id CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID device;
    let pci_device_id = !@pci_device_id in
    let tcc_driver = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute tcc_driver CU_DEVICE_ATTRIBUTE_TCC_DRIVER device;
    let tcc_driver = 0 <> !@tcc_driver in
    let memory_clock_rate = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute memory_clock_rate CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE device;
    let memory_clock_rate = !@memory_clock_rate in
    let global_memory_bus_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute global_memory_bus_width
         CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH device;
    let global_memory_bus_width = !@global_memory_bus_width in
    let l2_cache_size = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute l2_cache_size CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE device;
    let l2_cache_size = !@l2_cache_size in
    let max_threads_per_multiprocessor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_threads_per_multiprocessor
         CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR device;
    let max_threads_per_multiprocessor = !@max_threads_per_multiprocessor in
    let async_engine_count = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute async_engine_count CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT device;
    let async_engine_count = !@async_engine_count in
    let unified_addressing = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute unified_addressing CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING device;
    let unified_addressing = 0 <> !@unified_addressing in
    let maximum_texture1d_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture1d_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH device;
    let maximum_texture1d_layered_width = !@maximum_texture1d_layered_width in
    let maximum_texture1d_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture1d_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS device;
    let maximum_texture1d_layered_layers = !@maximum_texture1d_layered_layers in
    let maximum_texture2d_gather_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_gather_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH device;
    let maximum_texture2d_gather_width = !@maximum_texture2d_gather_width in
    let maximum_texture2d_gather_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_gather_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT device;
    let maximum_texture2d_gather_height = !@maximum_texture2d_gather_height in
    let maximum_texture3d_width_alternate = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_width_alternate
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE device;
    let maximum_texture3d_width_alternate = !@maximum_texture3d_width_alternate in
    let maximum_texture3d_height_alternate = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_height_alternate
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE device;
    let maximum_texture3d_height_alternate = !@maximum_texture3d_height_alternate in
    let maximum_texture3d_depth_alternate = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture3d_depth_alternate
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE device;
    let maximum_texture3d_depth_alternate = !@maximum_texture3d_depth_alternate in
    let pci_domain_id = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute pci_domain_id CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID device;
    let pci_domain_id = !@pci_domain_id in
    let texture_pitch_alignment = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute texture_pitch_alignment
         CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT device;
    let texture_pitch_alignment = !@texture_pitch_alignment in
    let maximum_texturecubemap_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texturecubemap_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH device;
    let maximum_texturecubemap_width = !@maximum_texturecubemap_width in
    let maximum_texturecubemap_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texturecubemap_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH device;
    let maximum_texturecubemap_layered_width = !@maximum_texturecubemap_layered_width in
    let maximum_texturecubemap_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texturecubemap_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS device;
    let maximum_texturecubemap_layered_layers = !@maximum_texturecubemap_layered_layers in
    let maximum_surface1d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface1d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH device;
    let maximum_surface1d_width = !@maximum_surface1d_width in
    let maximum_surface2d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface2d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH device;
    let maximum_surface2d_width = !@maximum_surface2d_width in
    let maximum_surface2d_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface2d_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT device;
    let maximum_surface2d_height = !@maximum_surface2d_height in
    let maximum_surface3d_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface3d_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH device;
    let maximum_surface3d_width = !@maximum_surface3d_width in
    let maximum_surface3d_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface3d_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT device;
    let maximum_surface3d_height = !@maximum_surface3d_height in
    let maximum_surface3d_depth = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface3d_depth
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH device;
    let maximum_surface3d_depth = !@maximum_surface3d_depth in
    let maximum_surface1d_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface1d_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH device;
    let maximum_surface1d_layered_width = !@maximum_surface1d_layered_width in
    let maximum_surface1d_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface1d_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS device;
    let maximum_surface1d_layered_layers = !@maximum_surface1d_layered_layers in
    let maximum_surface2d_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface2d_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH device;
    let maximum_surface2d_layered_width = !@maximum_surface2d_layered_width in
    let maximum_surface2d_layered_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface2d_layered_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT device;
    let maximum_surface2d_layered_height = !@maximum_surface2d_layered_height in
    let maximum_surface2d_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surface2d_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS device;
    let maximum_surface2d_layered_layers = !@maximum_surface2d_layered_layers in
    let maximum_surfacecubemap_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surfacecubemap_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH device;
    let maximum_surfacecubemap_width = !@maximum_surfacecubemap_width in
    let maximum_surfacecubemap_layered_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surfacecubemap_layered_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH device;
    let maximum_surfacecubemap_layered_width = !@maximum_surfacecubemap_layered_width in
    let maximum_surfacecubemap_layered_layers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_surfacecubemap_layered_layers
         CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS device;
    let maximum_surfacecubemap_layered_layers = !@maximum_surfacecubemap_layered_layers in
    let maximum_texture2d_linear_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_linear_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH device;
    let maximum_texture2d_linear_width = !@maximum_texture2d_linear_width in
    let maximum_texture2d_linear_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_linear_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT device;
    let maximum_texture2d_linear_height = !@maximum_texture2d_linear_height in
    let maximum_texture2d_linear_pitch = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_linear_pitch
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH device;
    let maximum_texture2d_linear_pitch = !@maximum_texture2d_linear_pitch in
    let maximum_texture2d_mipmapped_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_mipmapped_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH device;
    let maximum_texture2d_mipmapped_width = !@maximum_texture2d_mipmapped_width in
    let maximum_texture2d_mipmapped_height = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture2d_mipmapped_height
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT device;
    let maximum_texture2d_mipmapped_height = !@maximum_texture2d_mipmapped_height in
    let compute_capability_major = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute compute_capability_major
         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR device;
    let compute_capability_major = !@compute_capability_major in
    let compute_capability_minor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute compute_capability_minor
         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR device;
    let compute_capability_minor = !@compute_capability_minor in
    let maximum_texture1d_mipmapped_width = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute maximum_texture1d_mipmapped_width
         CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH device;
    let maximum_texture1d_mipmapped_width = !@maximum_texture1d_mipmapped_width in
    let stream_priorities_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute stream_priorities_supported
         CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED device;
    let stream_priorities_supported = 0 <> !@stream_priorities_supported in
    let global_l1_cache_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute global_l1_cache_supported
         CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED device;
    let global_l1_cache_supported = 0 <> !@global_l1_cache_supported in
    let local_l1_cache_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute local_l1_cache_supported
         CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED device;
    let local_l1_cache_supported = 0 <> !@local_l1_cache_supported in
    let max_shared_memory_per_multiprocessor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_shared_memory_per_multiprocessor
         CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR device;
    let max_shared_memory_per_multiprocessor = !@max_shared_memory_per_multiprocessor in
    let max_registers_per_multiprocessor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_registers_per_multiprocessor
         CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR device;
    let max_registers_per_multiprocessor = !@max_registers_per_multiprocessor in
    let managed_memory = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute managed_memory CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY device;
    let managed_memory = 0 <> !@managed_memory in
    let multi_gpu_board = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute multi_gpu_board CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD device;
    let multi_gpu_board = 0 <> !@multi_gpu_board in
    let multi_gpu_board_group_id = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute multi_gpu_board_group_id
         CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID device;
    let multi_gpu_board_group_id = !@multi_gpu_board_group_id in
    let host_native_atomic_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute host_native_atomic_supported
         CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED device;
    let host_native_atomic_supported = 0 <> !@host_native_atomic_supported in
    let single_to_double_precision_perf_ratio = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute single_to_double_precision_perf_ratio
         CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO device;
    let single_to_double_precision_perf_ratio = !@single_to_double_precision_perf_ratio in
    let pageable_memory_access = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute pageable_memory_access
         CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS device;
    let pageable_memory_access = 0 <> !@pageable_memory_access in
    let concurrent_managed_access = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute concurrent_managed_access
         CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS device;
    let concurrent_managed_access = 0 <> !@concurrent_managed_access in
    let compute_preemption_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute compute_preemption_supported
         CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED device;
    let compute_preemption_supported = 0 <> !@compute_preemption_supported in
    let can_use_host_pointer_for_registered_mem = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute can_use_host_pointer_for_registered_mem
         CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM device;
    let can_use_host_pointer_for_registered_mem = 0 <> !@can_use_host_pointer_for_registered_mem in
    let cooperative_launch = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute cooperative_launch CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH device;
    let cooperative_launch = 0 <> !@cooperative_launch in
    let max_shared_memory_per_block_optin = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_shared_memory_per_block_optin
         CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN device;
    let max_shared_memory_per_block_optin = !@max_shared_memory_per_block_optin in
    let can_flush_remote_writes = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute can_flush_remote_writes
         CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES device;
    let can_flush_remote_writes = 0 <> !@can_flush_remote_writes in
    let host_register_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute host_register_supported
         CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED device;
    let host_register_supported = 0 <> !@host_register_supported in
    let pageable_memory_access_uses_host_page_tables = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute pageable_memory_access_uses_host_page_tables
         CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES device;
    let pageable_memory_access_uses_host_page_tables =
      0 <> !@pageable_memory_access_uses_host_page_tables
    in
    let direct_managed_mem_access_from_host = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute direct_managed_mem_access_from_host
         CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST device;
    let direct_managed_mem_access_from_host = 0 <> !@direct_managed_mem_access_from_host in
    let virtual_memory_management_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute virtual_memory_management_supported
         CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED device;
    let virtual_memory_management_supported = 0 <> !@virtual_memory_management_supported in
    let handle_type_posix_file_descriptor_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute handle_type_posix_file_descriptor_supported
         CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED device;
    let handle_type_posix_file_descriptor_supported =
      0 <> !@handle_type_posix_file_descriptor_supported
    in
    let handle_type_win32_handle_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute handle_type_win32_handle_supported
         CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED device;
    let handle_type_win32_handle_supported = 0 <> !@handle_type_win32_handle_supported in
    let handle_type_win32_kmt_handle_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute handle_type_win32_kmt_handle_supported
         CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED device;
    let handle_type_win32_kmt_handle_supported = 0 <> !@handle_type_win32_kmt_handle_supported in
    let max_blocks_per_multiprocessor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_blocks_per_multiprocessor
         CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR device;
    let max_blocks_per_multiprocessor = !@max_blocks_per_multiprocessor in
    let generic_compression_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute generic_compression_supported
         CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED device;
    let generic_compression_supported = 0 <> !@generic_compression_supported in
    let max_persisting_l2_cache_size = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_persisting_l2_cache_size
         CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE device;
    let max_persisting_l2_cache_size = !@max_persisting_l2_cache_size in
    let max_access_policy_window_size = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute max_access_policy_window_size
         CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE device;
    let max_access_policy_window_size = !@max_access_policy_window_size in
    let gpu_direct_rdma_with_cuda_vmm_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute gpu_direct_rdma_with_cuda_vmm_supported
         CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED device;
    let gpu_direct_rdma_with_cuda_vmm_supported = 0 <> !@gpu_direct_rdma_with_cuda_vmm_supported in
    let reserved_shared_memory_per_block = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute reserved_shared_memory_per_block
         CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK device;
    let reserved_shared_memory_per_block = !@reserved_shared_memory_per_block in
    let sparse_cuda_array_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute sparse_cuda_array_supported
         CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED device;
    let sparse_cuda_array_supported = 0 <> !@sparse_cuda_array_supported in
    let read_only_host_register_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute read_only_host_register_supported
         CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED device;
    let read_only_host_register_supported = 0 <> !@read_only_host_register_supported in
    let timeline_semaphore_interop_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute timeline_semaphore_interop_supported
         CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED device;
    let timeline_semaphore_interop_supported = 0 <> !@timeline_semaphore_interop_supported in
    let memory_pools_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute memory_pools_supported
         CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED device;
    let memory_pools_supported = 0 <> !@memory_pools_supported in
    let gpu_direct_rdma_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute gpu_direct_rdma_supported
         CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED device;
    let gpu_direct_rdma_supported = 0 <> !@gpu_direct_rdma_supported in
    let rec unfold f flags remaining =
      let open Int in
      match remaining with
      | [] ->
          if not (equal flags zero) then
            failwith @@ "ctx_get_flags: unknown flag " ^ to_string flags
          else []
      | flag :: remaining ->
          if equal flags zero then []
          else
            let uflag = f flag in
            if equal (flags land uflag) zero then unfold f flags remaining
            else flag :: unfold f (flags lxor uflag) remaining
    in
    let gpu_direct_rdma_flush_writes_options = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute gpu_direct_rdma_flush_writes_options
         CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS device;
    let gpu_direct_rdma_flush_writes_options =
      unfold int_of_flush_GPU_direct_RDMA_writes_options
        !@gpu_direct_rdma_flush_writes_options
        [ HOST; MEMOPS ]
    in
    let gpu_direct_rdma_writes_ordering = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute gpu_direct_rdma_writes_ordering
         CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING device;
    let gpu_direct_rdma_writes_ordering = 0 <> !@gpu_direct_rdma_writes_ordering in
    let mempool_supported_handle_types = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute mempool_supported_handle_types
         CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES device;
    let mempool_supported_handle_types =
      unfold int_of_mem_allocation_handle_type !@mempool_supported_handle_types
        [ NONE; POSIX_FILE_DESCRIPTOR; WIN32; WIN32_KMT; FABRIC ]
    in

    let cluster_launch = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute cluster_launch CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH device;
    let cluster_launch = 0 <> !@cluster_launch in
    let deferred_mapping_cuda_array_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute deferred_mapping_cuda_array_supported
         CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED device;
    let deferred_mapping_cuda_array_supported = 0 <> !@deferred_mapping_cuda_array_supported in
    let can_use_64_bit_stream_mem_ops = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute can_use_64_bit_stream_mem_ops
         CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS device;
    let can_use_64_bit_stream_mem_ops = 0 <> !@can_use_64_bit_stream_mem_ops in
    let can_use_stream_wait_value_nor = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute can_use_stream_wait_value_nor
         CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR device;
    let can_use_stream_wait_value_nor = 0 <> !@can_use_stream_wait_value_nor in
    let dma_buf_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute dma_buf_supported CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED device;
    let dma_buf_supported = 0 <> !@dma_buf_supported in
    let ipc_event_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute ipc_event_supported CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED
         device;
    let ipc_event_supported = 0 <> !@ipc_event_supported in
    let mem_sync_domain_count = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute mem_sync_domain_count CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT
         device;
    let mem_sync_domain_count = !@mem_sync_domain_count in
    let tensor_map_access_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute tensor_map_access_supported
         CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED device;
    let tensor_map_access_supported = 0 <> !@tensor_map_access_supported in
    let unified_function_pointers = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute unified_function_pointers
         CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS device;
    let unified_function_pointers = 0 <> !@unified_function_pointers in
    let multicast_supported = allocate int 0 in
    check "cu_device_get_attribute"
    @@ Cuda.cu_device_get_attribute multicast_supported CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED
         device;
    let multicast_supported = 0 <> !@multicast_supported in
    {
      name;
      max_threads_per_block;
      max_block_dim_x;
      max_block_dim_y;
      max_block_dim_z;
      max_grid_dim_x;
      max_grid_dim_y;
      max_grid_dim_z;
      max_shared_memory_per_block;
      total_constant_memory;
      warp_size;
      max_pitch;
      max_registers_per_block;
      clock_rate;
      texture_alignment;
      multiprocessor_count;
      kernel_exec_timeout;
      integrated;
      can_map_host_memory;
      compute_mode;
      maximum_texture1d_width;
      maximum_texture2d_width;
      maximum_texture2d_height;
      maximum_texture3d_width;
      maximum_texture3d_height;
      maximum_texture3d_depth;
      maximum_texture2d_layered_width;
      maximum_texture2d_layered_height;
      maximum_texture2d_layered_layers;
      surface_alignment;
      concurrent_kernels;
      ecc_enabled;
      pci_bus_id;
      pci_device_id;
      tcc_driver;
      memory_clock_rate;
      global_memory_bus_width;
      l2_cache_size;
      max_threads_per_multiprocessor;
      async_engine_count;
      unified_addressing;
      maximum_texture1d_layered_width;
      maximum_texture1d_layered_layers;
      maximum_texture2d_gather_width;
      maximum_texture2d_gather_height;
      maximum_texture3d_width_alternate;
      maximum_texture3d_height_alternate;
      maximum_texture3d_depth_alternate;
      pci_domain_id;
      texture_pitch_alignment;
      maximum_texturecubemap_width;
      maximum_texturecubemap_layered_width;
      maximum_texturecubemap_layered_layers;
      maximum_surface1d_width;
      maximum_surface2d_width;
      maximum_surface2d_height;
      maximum_surface3d_width;
      maximum_surface3d_height;
      maximum_surface3d_depth;
      maximum_surface1d_layered_width;
      maximum_surface1d_layered_layers;
      maximum_surface2d_layered_width;
      maximum_surface2d_layered_height;
      maximum_surface2d_layered_layers;
      maximum_surfacecubemap_width;
      maximum_surfacecubemap_layered_width;
      maximum_surfacecubemap_layered_layers;
      maximum_texture2d_linear_width;
      maximum_texture2d_linear_height;
      maximum_texture2d_linear_pitch;
      maximum_texture2d_mipmapped_width;
      maximum_texture2d_mipmapped_height;
      compute_capability_major;
      compute_capability_minor;
      maximum_texture1d_mipmapped_width;
      stream_priorities_supported;
      global_l1_cache_supported;
      local_l1_cache_supported;
      max_shared_memory_per_multiprocessor;
      max_registers_per_multiprocessor;
      managed_memory;
      multi_gpu_board;
      multi_gpu_board_group_id;
      host_native_atomic_supported;
      single_to_double_precision_perf_ratio;
      pageable_memory_access;
      concurrent_managed_access;
      compute_preemption_supported;
      can_use_host_pointer_for_registered_mem;
      cooperative_launch;
      max_shared_memory_per_block_optin;
      can_flush_remote_writes;
      host_register_supported;
      pageable_memory_access_uses_host_page_tables;
      direct_managed_mem_access_from_host;
      virtual_memory_management_supported;
      handle_type_posix_file_descriptor_supported;
      handle_type_win32_handle_supported;
      handle_type_win32_kmt_handle_supported;
      max_blocks_per_multiprocessor;
      generic_compression_supported;
      max_persisting_l2_cache_size;
      max_access_policy_window_size;
      gpu_direct_rdma_with_cuda_vmm_supported;
      reserved_shared_memory_per_block;
      sparse_cuda_array_supported;
      read_only_host_register_supported;
      timeline_semaphore_interop_supported;
      memory_pools_supported;
      gpu_direct_rdma_supported;
      gpu_direct_rdma_flush_writes_options;
      gpu_direct_rdma_writes_ordering;
      mempool_supported_handle_types;
      cluster_launch;
      deferred_mapping_cuda_array_supported;
      can_use_64_bit_stream_mem_ops;
      can_use_stream_wait_value_nor;
      dma_buf_supported;
      ipc_event_supported;
      mem_sync_domain_count;
      tensor_map_access_supported;
      unified_function_pointers;
      multicast_supported;
    }
end

let sexp_of_voidp ptr =
  Sexplib0.Sexp.Atom
    ("@" ^ Unsigned.UInt64.to_hexstring @@ Unsigned.UInt64.of_int64 @@ Int64.of_nativeint
   @@ Ctypes.raw_address_of_ptr ptr)

let sexp_of_cu_event (event : cu_event) = sexp_of_voidp @@ Ctypes.to_voidp event

type bigstring = (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
type lifetime = Remember : 'a -> lifetime

type delimited_event = {
  event : cu_event;
  epoch : epoch;
  mutable is_released : bool;
  mutable owner : lifetime option;
      (* The stream the event was recorded on, until the event is released: that stream's finalizer
         destroys [event], which must not happen during a driver call on an event the user kept. And
         the context, which [no_stream] does not retain: its last release would destroy [event]. *)
}

(* Whether the driver no longer has the event, which can also be due to a reset. *)
let is_released event = event.is_released || Atomic.get event.epoch.ended

let sexp_of_delimited_event ({ event; epoch = _; is_released = _; owner = _ } as delimited) =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "event"; sexp_of_cu_event event ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "is_released"; sexp_of_bool (is_released delimited) ];
    ]

let destroy_event epoch event =
  clean_up epoch "cu_event_destroy" (fun () -> Cuda.cu_event_destroy event)

let sexp_of_cu_stream (cu_stream : cu_stream) = sexp_of_voidp @@ Ctypes.to_voidp cu_stream

type deferred_frees =
  | Deferred of deviceptr list
    (* The wrappers whose free found the gate closed, kept alive until the driver decides: if it
       refuses, their finalizers can still retry. *)
  | Drained (* [Stream.destroy] saw the stream's work complete. *)
  | Undrained (* [Stream.destroy] could not synchronize: the device may still be working. *)

(* What freeing an allocation needs to know about its stream. It is apart from [stream] because the
   finalizer of an allocation must not hold the stream: a launch makes the stream hold the
   allocation, and neither would ever be collected. *)
type free_gate = {
  async_frees : int Atomic.t;
      (* The gate [Stream.mem_free] passes to enqueue [cuMemFreeAsync] on the stream's handle: the
         number of such calls in flight, or [-1] once [Stream.destroy] has closed it. [destroy]
         closes it (from [0]) before it drains and destroys the handle, so no async free can reach a
         dead handle: a free that finds the gate closed is deferred instead. *)
  deferred_frees : deferred_frees Atomic.t;
      (* [Stream.destroy] takes the list after synchronization, leaving its outcome for later
         frees. *)
}

let open_gate () = { async_frees = Atomic.make 0; deferred_frees = Atomic.make (Deferred []) }

(* What a launch uses, in the context it was launched in. In [args_lifetimes] that is
   [Nativeint.zero] on every stream but [no_stream]: they each belong to one context. *)
type launch_record = { context : nativeint; serial : int; value : lifetime }

type stream = {
  args_lifetimes : (launch_record list Atomic.t[@sexp.opaque]);
      (* What the queued work uses. The finalizer of the stream holds this too: OCaml can otherwise
         finalize the arguments before the stream, when one collection finds them all, and only the
         stream's finalizer waits for the work. Nothing in it may hold the stream. *)
  mutable owned_events : delimited_event list;
  stream : cu_stream;
  keep_ctx_alive : cu_context option;
      (* Retains the OCaml value whose finalizer destroys the owning context (see
         [register_context]), so the context cannot be finalized while this stream is alive. *)
  epoch : epoch; (* Of the stream's context. [endless] for [no_stream], which has none. *)
  mutable capture_baseline : int option;
      (* The next launch's serial number as of [Graph.begin_capture]: the records in
         [args_lifetimes] from it on are the operations captured into the graph, and
         [Graph.end_capture] moves their retention onto the graph value (a stream synchronize must
         not release resources a graph replay still needs). *)
  destroyed : atomic_bool;
      (* Set exactly once, by whichever of [Stream.destroy] or the GC finalizer gets there first. It
         is set BEFORE the stream is drained: it means "destruction has started". *)
  gate : free_gate;
}

let sexp_of_stream
    {
      args_lifetimes = _;
      owned_events;
      stream;
      keep_ctx_alive = _;
      epoch = _;
      capture_baseline = _;
      destroyed;
      gate = _;
    } =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "args_lifetimes"; Sexplib0.Sexp.Atom "<opaque>" ];
      Sexplib0.Sexp.List
        [ Sexplib0.Sexp.Atom "owned_events"; sexp_of_list sexp_of_delimited_event owned_events ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "stream"; sexp_of_cu_stream stream ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "destroyed"; sexp_of_atomic_bool destroyed ];
    ]

let keep_alive value = ignore (Sys.opaque_identity value)

(* Makes a driver call on the raw handle of a stream that has not been destroyed: passing a
   destroyed handle to the driver is undefined behavior (the handle value may have been reused for a
   new stream). The stream stays reachable until the call returns, so its finalizer cannot destroy
   the handle on the caller's last use. A live allocation of the stream does not prevent that. *)
let with_live_stream ~func stream call =
  check_freed ~func [ ("stream", stream.destroyed) ];
  let status = call stream.stream in
  keep_alive stream;
  status

(* The hook has yet to hear of this call. *)
let read_stream_context stream =
  let ctx = Ctypes.allocate_n cu_context ~count:1 in
  let status = Cuda.cu_stream_get_ctx stream.stream ctx in
  keep_alive stream;
  (status, Ctypes.( !@ ) ctx)

(* Makes the driver calls of [call] with [context] current, then makes the caller's context current
   again. Returns the status of the push and, unless the driver refused that, what [call] returned
   and the status of the pop. [call] must leave the hook to the caller of this function: it can
   change the current context, so running it between the calls could make them in the wrong context
   or pop the caller's.

   Boundary: the finalizer of an unrelated value can still run between the calls, hook included. *)
let with_context context call =
  let popped = Ctypes.allocate_n cu_context ~count:1 in
  let pushed = Cuda.cu_ctx_push_current context in
  if not (is_success pushed) then (pushed, None)
  else
    match call () with
    | result -> (pushed, Some (result, Cuda.cu_ctx_pop_current popped))
    | exception exn ->
        ignore (Cuda.cu_ctx_pop_current popped : result);
        raise exn

let query_event event =
  match Cuda.cu_event_query event with
  | CUDA_SUCCESS ->
      check "cu_event_query" CUDA_SUCCESS;
      true
  | CUDA_ERROR_NOT_READY ->
      check "cu_event_query" CUDA_SUCCESS;
      false
  | error ->
      check "cu_event_query" error;
      false

(* Returns the status of the driver call, if the event needed one. The hook has yet to hear of it:
   it can release this event reentrantly, and it can raise, so success is published first. *)
let destroy_unreleased event =
  if event.is_released then None
  else
    let status = unless_ended event.epoch (fun () -> Cuda.cu_event_destroy event.event) in
    if Option.fold ~none:true ~some:is_success status then (
      event.is_released <- true;
      event.owner <- None);
    status

let release_event event = Option.iter (check "cu_event_destroy") (destroy_unreleased event)

(* Numbers the launches of the process. A number is taken after the driver accepted the launch, so a
   driver call that starts later covers it. *)
let next_serial = Atomic.make 0

let remember ~context lifetimes value =
  let record = { context; serial = Atomic.fetch_and_add next_serial 1; value = Remember value } in
  (* Atomic, since a finalizer or its hook can use the same stream at any allocation. *)
  let rec add () =
    let old = Atomic.get lifetimes in
    if not (Atomic.compare_and_set lifetimes old (record :: old)) then add ()
  in
  add ()

(* Retains [value] for a launch that the driver accepted. The hook only runs afterwards: it can
   raise, and the caller can then drop [value] while the work is queued. *)
let check_launch message status ~context stream value =
  if is_success status then remember ~context stream.args_lifetimes value;
  check message status

(* What a check of a stream's completion covers: the launches before [before], in [context], and
   [events]. None of it can be read after the check: its hook can launch again, record another
   event, or change the current context. *)
type completed = { context : nativeint; before : int; events : delimited_event list }

let rec retain_only pending lifetimes =
  let old = Atomic.get lifetimes in
  if not (Atomic.compare_and_set lifetimes old (List.filter pending old)) then
    retain_only pending lifetimes

(* Lets go of what the completed launches use. Each record says by itself whether it is covered, so
   it does not matter what a check inside this one's hook has let go already. *)
let release_lifetimes ~completed stream =
  retain_only
    (fun { context; serial; _ } ->
      serial >= completed.before || not (Nativeint.equal context completed.context))
    stream.args_lifetimes

(* No driver call: a reset has destroyed these events. *)
let release_ended =
  List.iter (fun (event : delimited_event) ->
      if Atomic.get event.epoch.ended then release_event event)

(* The events are destroyed in the stream's context, since CUDA does not document that
   [cuEventDestroy] works in another one. Every call is reported even if the hook raises or the
   driver refuses one, and the first exception is raised at the end. An event that was not destroyed
   stays with the stream, for the next synchronization. *)
let release_stream ~completed stream =
  release_lifetimes ~completed stream;
  release_ended completed.events;
  let unreleased event = not (is_released event) in
  let forget_released () = stream.owned_events <- List.filter unreleased stream.owned_events in
  let covered = List.filter unreleased completed.events in
  if covered = [] then forget_released ()
  else
    attempt_all (fun attempt ->
        let report message status = attempt (fun () -> check message status) in
        let status, context = read_stream_context stream in
        report "cu_stream_get_ctx" status;
        if is_success status then (
          let pushed, released =
            with_context context (fun () -> List.filter_map destroy_unreleased covered)
          in
          forget_released ();
          report "cu_ctx_push_current" pushed;
          Option.iter
            (fun (destroyed, restored) ->
              List.iter (report "cu_event_destroy") destroyed;
              report "cu_ctx_pop_current" restored)
            released))

let no_stream =
  {
    args_lifetimes = Atomic.make [];
    owned_events = [];
    stream = Ctypes.(coerce (ptr void) cu_stream null);
    keep_ctx_alive = None;
    epoch = endless;
    capture_baseline = None;
    destroyed = Atomic.make false;
    gate = open_gate ();
  }

(* What the launches of streams use that the driver refused to synchronize when they were destroyed.
   Nothing tells when the device is done with it, short of a reset. *)
let undrained_lifetimes : launch_record list Atomic.t = Atomic.make []

let () =
  release_ended_work :=
    fun ended ->
      let pending ({ context; _ } : launch_record) = not (Nativeint.equal context ended) in
      List.iter (retain_only pending) [ no_stream.args_lifetimes; undrained_lifetimes ];
      release_ended no_stream.owned_events;
      no_stream.owned_events <-
        List.filter (fun event -> not (is_released event)) no_stream.owned_events

(* Contexts created by this library are destroyed by a [Gc.finalise] finalizer attached to the
   specific OCaml value returned by [Context.create] / [Context.get_primary]. Dependent resources
   (streams, events, modules) must keep that exact value reachable: [Gc.finalise] guarantees a value
   referenced by a live (or not-yet-finalized) value is not finalized before it, so retention
   ensures [cuCtxDestroy] cannot invalidate child handles that still have their own finalizers
   pending. [cu_ctx_get_current] only yields a fresh wrapper that does not carry the finalizer, so
   this registry maps raw context addresses back to the registered values. Entries are weak so the
   registry itself does not keep contexts alive, and context finalizers never touch the registry
   (cleared weak pointers are pruned on registration), so they cannot corrupt it by interleaving
   with an in-progress update.

   Context finalizers use [Gc.finalise_last], not [Gc.finalise]: a [Gc.finalise] value is
   resurrected for its finalizer, and since OCaml (at least up to 5.3) does not clear weak pointers
   to resurrected values, a lookup here could hand out a wrapper whose finalizer has already
   released the context. With [finalise_last], the weak pointers are cleared before the finalizer
   runs. It also orders the release after the finalizers of dependent resources that reference the
   context: while such a resource is resurrected for its own finalizer, the context stays
   reachable. *)
let live_contexts : (nativeint * cu_context Weak.t) list Atomic.t = Atomic.make []

let register_context (ctx : cu_context) =
  let key = Ctypes.raw_address_of_ptr @@ Ctypes.to_voidp ctx in
  let weak = Weak.create 1 in
  Weak.set weak 0 (Some ctx);
  let rec loop () =
    let old_entries = Atomic.get live_contexts in
    let entries = (key, weak) :: List.filter (fun (_, w) -> Weak.check w 0) old_entries in
    if not (Atomic.compare_and_set live_contexts old_entries entries) then loop ()
  in
  loop ()

(* The current context, with the OCaml value carrying its finalizer if it was created by this
   library and that value is still reachable, and with its epoch. That value is [None] for
   externally-created contexts, and when no context is current. The hook does not see this query,
   since it could change the current context, not even when the query fails and raises. *)
let current_context () : cu_context * cu_context option * epoch =
  let open Ctypes in
  let ctx = allocate_n cu_context ~count:1 in
  let status = Cuda.cu_ctx_get_current ctx in
  if not (is_success status) then raise @@ Cuda_error { status; message = "cu_ctx_get_current" };
  let key = raw_address_of_ptr @@ to_voidp !@ctx in
  (* The same address can be registered more than once (e.g. two [Context.get_primary] calls for the
     same device), so skip entries whose weak pointer has been cleared: a dead newer wrapper must
     not shadow a live older one. *)
  let owner =
    List.find_map
      (fun (k, weak) -> if Nativeint.equal k key then Weak.get weak 0 else None)
      (Atomic.get live_contexts)
  in
  (!@ctx, owner, epoch_of key)

(* Makes a launch or a check on [stream] by a driver call that also writes the context it ran in,
   and returns that as in [launch_record]. An address says enough: no work of a context outlives
   it. *)
let in_current_context stream call =
  let context = Ctypes.allocate_n cu_context ~count:1 in
  let status = call context in
  ( status,
    if stream != no_stream then Nativeint.zero
    else Ctypes.(raw_address_of_ptr @@ to_voidp !@context) )

(* Makes a check on [stream] in the same way, and returns what it covers. *)
let check_completed stream call =
  let before = Atomic.get next_serial and events = stream.owned_events in
  let status, context = in_current_context stream call in
  (status, { context; before; events })

let keep_alive_current_context () =
  match current_context () with
  | _, owner, epoch -> (owner, epoch)
  | exception Cuda_error _ -> (None, epoch_of Nativeint.zero)

module Context = struct
  type t = cu_context

  let sexp_of_t (ctx : t) = sexp_of_voidp @@ Ctypes.to_voidp ctx

  type flag =
    | SCHED_AUTO
    | SCHED_SPIN
    | SCHED_YIELD
    | SCHED_BLOCKING_SYNC
    | SCHED_MASK
    | MAP_HOST
    | LMEM_RESIZE_TO_MAX
    | COREDUMP_ENABLE
    | USER_COREDUMP_ENABLE
    | SYNC_MEMOPS

  let sexp_of_flag = function
    | SCHED_AUTO -> Sexplib0.Sexp.Atom "SCHED_AUTO"
    | SCHED_SPIN -> Sexplib0.Sexp.Atom "SCHED_SPIN"
    | SCHED_YIELD -> Sexplib0.Sexp.Atom "SCHED_YIELD"
    | SCHED_BLOCKING_SYNC -> Sexplib0.Sexp.Atom "SCHED_BLOCKING_SYNC"
    | SCHED_MASK -> Sexplib0.Sexp.Atom "SCHED_MASK"
    | MAP_HOST -> Sexplib0.Sexp.Atom "MAP_HOST"
    | LMEM_RESIZE_TO_MAX -> Sexplib0.Sexp.Atom "LMEM_RESIZE_TO_MAX"
    | COREDUMP_ENABLE -> Sexplib0.Sexp.Atom "COREDUMP_ENABLE"
    | USER_COREDUMP_ENABLE -> Sexplib0.Sexp.Atom "USER_COREDUMP_ENABLE"
    | SYNC_MEMOPS -> Sexplib0.Sexp.Atom "SYNC_MEMOPS"

  type flags = flag list

  let sexp_of_flags = sexp_of_list sexp_of_flag

  let uint_of_flag f =
    let open Cuda_ffi.Types_generated in
    match f with
    | SCHED_AUTO -> Unsigned.UInt.of_int64 cu_ctx_sched_auto
    | SCHED_SPIN -> Unsigned.UInt.of_int64 cu_ctx_sched_spin
    | SCHED_YIELD -> Unsigned.UInt.of_int64 cu_ctx_sched_yield
    | SCHED_BLOCKING_SYNC -> Unsigned.UInt.of_int64 cu_ctx_sched_blocking_sync
    | SCHED_MASK -> Unsigned.UInt.of_int64 cu_ctx_sched_mask
    | MAP_HOST -> Unsigned.UInt.of_int64 cu_ctx_map_host
    | LMEM_RESIZE_TO_MAX -> Unsigned.UInt.of_int64 cu_ctx_lmem_resize_to_max
    | COREDUMP_ENABLE -> Unsigned.UInt.of_int64 cu_ctx_coredump_enable
    | USER_COREDUMP_ENABLE -> Unsigned.UInt.of_int64 cu_ctx_user_coredump_enable
    | SYNC_MEMOPS -> Unsigned.UInt.of_int64 cu_ctx_sync_memops

  let destroy ctx =
    (* Before the driver can reuse the address. *)
    forget_epoch Ctypes.(raw_address_of_ptr @@ to_voidp ctx);
    check "cu_ctx_destroy" @@ Cuda.cu_ctx_destroy ctx

  let create (flags : flags) device =
    let open Ctypes in
    let ctx = allocate_n cu_context ~count:1 in
    let open Unsigned.UInt in
    let flags = List.fold_left (fun flags flag -> Infix.(flags lor uint_of_flag flag)) zero flags in
    let status = Cuda.cu_ctx_create ctx flags device in
    own_created "cu_ctx_create" status
      ~release:(fun () -> destroy !@ctx)
      (fun () ->
        let ctx = !@ctx in
        register_context ctx;
        (* [finalise_last], with a closure that does not capture [ctx]: see [register_context]. *)
        let addr = raw_address_of_ptr @@ to_voidp ctx in
        Stdlib.Gc.finalise_last
          (finalize (fun () -> destroy @@ coerce (ptr void) cu_context @@ ptr_of_raw_address addr))
          ctx;
        ctx)

  let get_flags () : flags =
    let open Ctypes in
    let open Unsigned.UInt in
    let flags = allocate uint zero in
    check "cu_ctx_get_flags" @@ Cuda.cu_ctx_get_flags flags;
    let mask = Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_ctx_flags_mask in
    let rec unfold flags remaining =
      match remaining with
      | [] ->
          if not (equal flags zero) then
            failwith @@ "ctx_get_flags: unknown flag " ^ to_string flags
          else []
      | flag :: remaining ->
          if equal flags zero then []
          else
            let uflag = uint_of_flag flag in
            if equal Infix.(flags land uflag) zero then unfold flags remaining
            else flag :: unfold Infix.(flags lxor uflag) remaining
    in
    unfold
      Infix.(!@flags land mask)
      [
        SCHED_AUTO;
        SCHED_SPIN;
        SCHED_YIELD;
        SCHED_BLOCKING_SYNC;
        SCHED_MASK;
        MAP_HOST;
        LMEM_RESIZE_TO_MAX;
        COREDUMP_ENABLE;
        USER_COREDUMP_ENABLE;
        SYNC_MEMOPS;
      ]

  let get_device () =
    let open Ctypes in
    let device = allocate Cuda_ffi.Types_generated.cu_device (Cu_device 0) in
    check "cu_ctx_get_device" @@ Cuda.cu_ctx_get_device device;
    !@device

  let pop_current () =
    let open Ctypes in
    let ctx = allocate_n cu_context ~count:1 in
    check "cu_ctx_pop_current" @@ Cuda.cu_ctx_pop_current ctx;
    !@ctx

  let get_current () =
    let open Ctypes in
    let ctx = allocate_n cu_context ~count:1 in
    check "cu_ctx_get_current" @@ Cuda.cu_ctx_get_current ctx;
    !@ctx

  let push_current ctx = check "cu_ctx_push_current" @@ Cuda.cu_ctx_push_current ctx
  let set_current ctx = check "cu_ctx_set_current" @@ Cuda.cu_ctx_set_current ctx

  let get_primary device =
    let open Ctypes in
    let ctx = allocate_n cu_context ~count:1 in
    let status = Cuda.cu_device_primary_ctx_retain ctx device in
    let release () = Device.primary_ctx_release device in
    own_created "cu_device_primary_ctx_retain" status ~release (fun () ->
        let ctx = !@ctx in
        register_context ctx;
        (* [finalise_last]: see [register_context]. *)
        Stdlib.Gc.finalise_last (finalize release) ctx;
        ctx)

  let synchronize () =
    let status, completed = check_completed no_stream Cuda.cu_ctx_synchronize_in in
    check "cu_ctx_synchronize" status;
    release_stream ~completed no_stream

  let disable_peer_access ctx =
    check "cu_ctx_disable_peer_access" @@ Cuda.cu_ctx_disable_peer_access ctx

  let enable_peer_access ?(flags = Unsigned.UInt.zero) ctx =
    check "cu_ctx_enable_peer_access" @@ Cuda.cu_ctx_enable_peer_access ctx flags

  type limit =
    | STACK_SIZE
    | PRINTF_FIFO_SIZE
    | MALLOC_HEAP_SIZE
    | DEV_RUNTIME_SYNC_DEPTH
    | DEV_RUNTIME_PENDING_LAUNCH_COUNT
    | MAX_L2_FETCH_GRANULARITY
    | PERSISTING_L2_CACHE_SIZE

  let sexp_of_limit = function
    | STACK_SIZE -> Sexplib0.Sexp.Atom "STACK_SIZE"
    | PRINTF_FIFO_SIZE -> Sexplib0.Sexp.Atom "PRINTF_FIFO_SIZE"
    | MALLOC_HEAP_SIZE -> Sexplib0.Sexp.Atom "MALLOC_HEAP_SIZE"
    | DEV_RUNTIME_SYNC_DEPTH -> Sexplib0.Sexp.Atom "DEV_RUNTIME_SYNC_DEPTH"
    | DEV_RUNTIME_PENDING_LAUNCH_COUNT -> Sexplib0.Sexp.Atom "DEV_RUNTIME_PENDING_LAUNCH_COUNT"
    | MAX_L2_FETCH_GRANULARITY -> Sexplib0.Sexp.Atom "MAX_L2_FETCH_GRANULARITY"
    | PERSISTING_L2_CACHE_SIZE -> Sexplib0.Sexp.Atom "PERSISTING_L2_CACHE_SIZE"

  let cu_of_limit = function
    | STACK_SIZE -> CU_LIMIT_STACK_SIZE
    | PRINTF_FIFO_SIZE -> CU_LIMIT_PRINTF_FIFO_SIZE
    | MALLOC_HEAP_SIZE -> CU_LIMIT_MALLOC_HEAP_SIZE
    | DEV_RUNTIME_SYNC_DEPTH -> CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH
    | DEV_RUNTIME_PENDING_LAUNCH_COUNT -> CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT
    | MAX_L2_FETCH_GRANULARITY -> CU_LIMIT_MAX_L2_FETCH_GRANULARITY
    | PERSISTING_L2_CACHE_SIZE -> CU_LIMIT_PERSISTING_L2_CACHE_SIZE

  let set_limit limit value =
    check "cu_ctx_set_limit"
    @@ Cuda.cu_ctx_set_limit (cu_of_limit limit)
    @@ Unsigned.Size_t.of_int value

  let get_limit limit =
    let open Ctypes in
    let value = allocate size_t Unsigned.Size_t.zero in
    check "cu_ctx_get_limit" @@ Cuda.cu_ctx_get_limit value (cu_of_limit limit);
    Unsigned.Size_t.to_int !@value
end

(* Makes the driver call [release] by [with_context], and runs [refused] unless it succeeded. Makes
   none if [epoch] has ended. Then the hook hears of the push, the release and the pop. An exception
   from one report hides neither the other reports nor an exception that the caller of this function
   is already handling. *)
let release_in_context context epoch message ~refused release =
  let report message status = finalize (check message) status in
  if not (Atomic.get epoch.ended) then
    match with_context context (fun () -> unless_ended epoch release) with
    | pushed, Some (released, restored) ->
        if not (Option.fold ~none:false ~some:is_success released) then refused ();
        report "cu_ctx_push_current" pushed;
        Option.iter (report message) released;
        report "cu_ctx_pop_current" restored
    | pushed, None ->
        refused ();
        report "cu_ctx_push_current" pushed

let bigarray_start_not_managed arr = Ctypes_bigarray.unsafe_address arr

let get_ptr_not_managed ~reftyp arr =
  (* Work around because Ctypes.bigarray_start doesn't support half precision. *)
  Ctypes_static.CPointer (Ctypes_memory.make_unmanaged ~reftyp @@ bigarray_start_not_managed arr)

let host_ptr_at ~elem_bytes ?(host_offset = 0) arr =
  let open Ctypes in
  if host_offset = 0 then get_ptr_not_managed ~reftyp:void arr
  else
    let base = get_ptr_not_managed ~reftyp:uint8_t arr in
    coerce (ptr uint8_t) (ptr void) (base +@ (host_offset * elem_bytes))

(* Advance a device pointer by a byte [offset] for use at a single copy operation. For a zero
   [offset] the original [Deviceptr.t] is returned unchanged, so its finalizer-bearing block stays
   reachable through the copy (this is the path every existing, offset-free call site takes). For a
   non-zero [offset] the result shares the original allocation's [freed] flag -- so [check_freed]
   still observes frees -- but carries no finalizer and is never returned to callers: the offset is
   applied at the copy and does not escape as a public, separately-freeable [Deviceptr.t]. Because
   that wrapper shares only [freed] (not the owning block), callers must keep the original value
   alive across the CUDA call; the [memcpy_*_impl] helpers do so for the synchronous path via
   [Sys.opaque_identity]. This keeps [Deviceptr.t] abstract and owning while letting copies target a
   slab sub-region. See docs/proposals/device-offset-memcpy.md. *)
let offset_deviceptr dp offset =
  if offset = 0 then dp
  else
    let (Deviceptr { ptr; freed; epoch }) = dp in
    Deviceptr { ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset); freed; epoch }

let memcpy_H_to_D_impl ?host_offset ?length ?(dst_offset = 0) ~dst ~src memcpy =
  let full_size = Bigarray.Genarray.size_in_bytes src in
  let elem_bytes = Bigarray.kind_size_in_bytes @@ Bigarray.Genarray.kind src in
  let size_in_bytes =
    match (host_offset, length) with
    (* When the size is derived from the full bigarray, a non-zero device [dst_offset] reduces it so
       the copy does not write past the end of a same-sized device allocation (mirrors the
       [host_offset] size reduction in [memcpy_D_to_H_impl]; see the proposal AC 4). *)
    | None, None -> full_size - dst_offset
    | Some _, None ->
        invalid_arg "Cudajit.memcpy_H_to_D: providing offset requires providing length"
    | _, Some length -> elem_bytes * length
  in
  let open Ctypes in
  let host =
    match host_offset with
    | None -> get_ptr_not_managed ~reftyp:void src
    | Some offset ->
        let host = get_ptr_not_managed ~reftyp:uint8_t src in
        coerce (ptr uint8_t) (ptr void) @@ (host +@ (offset * elem_bytes))
  in
  let result = memcpy ~dst:(offset_deviceptr dst dst_offset) ~src:host ~size_in_bytes in
  (* Keep the owning [dst] reachable across the synchronous copy: a non-zero [dst_offset] hands the
     callback a finalizer-less wrapper that shares only [dst]'s [freed] flag, so without this the GC
     could finalize and [cuMemFree] the original allocation mid-copy. (The async variant returns a
     thunk that enqueues later; its caller must keep the allocation live until the stream
     synchronizes, as for any async device op.) *)
  ignore (Sys.opaque_identity dst : deviceptr);
  result

let memcpy_D_to_H_impl ?host_offset ?length ?(src_offset = 0) ~dst ~src memcpy =
  let full_size = Bigarray.Genarray.size_in_bytes dst in
  let elem_bytes = Bigarray.kind_size_in_bytes @@ Bigarray.Genarray.kind dst in
  let size_in_bytes =
    match (host_offset, length) with
    (* When the size is derived from the full bigarray, a non-zero device [src_offset] reduces it so
       the copy does not read past the end of a same-sized device allocation, consistently with the
       existing [host_offset] reduction (see the proposal AC 4). *)
    | None, None -> full_size - src_offset
    | Some offset, None -> full_size - (elem_bytes * offset) - src_offset
    (* [length] is a count of elements to copy, consistently with [memcpy_H_to_D_impl] and the
       documented "in numbers of elements" contract -- not an end index. The copy fills
       [dst.(host_offset .. host_offset + length)] from the device, mirroring how the H-to-D path
       reads [src.(host_offset .. host_offset + length)]. *)
    | None, Some length | Some _, Some length -> elem_bytes * length
  in
  let open Ctypes in
  let host =
    match host_offset with
    | None -> get_ptr_not_managed ~reftyp:void dst
    | Some offset ->
        let host = get_ptr_not_managed ~reftyp:uint8_t dst in
        let host = host +@ (offset * elem_bytes) in
        coerce (ptr uint8_t) (ptr void) host
  in
  let result = memcpy ~dst:host ~src:(offset_deviceptr src src_offset) ~size_in_bytes in
  (* Keep the owning [src] reachable across the synchronous copy; see [memcpy_H_to_D_impl]. *)
  ignore (Sys.opaque_identity src : deviceptr);
  result

let get_size_in_bytes ?kind ?length ?size_in_bytes provenance =
  match (size_in_bytes, kind, length) with
  | Some size, None, None -> size
  | None, Some kind, Some length ->
      let elem_bytes = Bigarray.kind_size_in_bytes kind in
      elem_bytes * length
  | Some _, Some _, Some _ ->
      invalid_arg @@ provenance
      ^ ": Too many arguments, provide either both [kind] and [length], or just [size_in_bytes]."
  | _ ->
      invalid_arg @@ provenance
      ^ ": Too few arguments, provide either both [kind] and [length], or just [size_in_bytes]."

module Deviceptr = struct
  type t = deviceptr
  type region = { base : t; offset_bytes : int }

  let offset ptr ~bytes = { base = ptr; offset_bytes = bytes }
  let region_of ptr = { base = ptr; offset_bytes = 0 }
  let sexp_of_t = sexp_of_deviceptr

  let equal (Deviceptr { ptr = ptr1; _ }) (Deviceptr { ptr = ptr2; _ }) =
    Unsigned.UInt64.equal ptr1 ptr2

  let hash (Deviceptr { ptr; _ }) = Unsigned.UInt64.to_int ptr

  let string_of (Deviceptr { ptr; freed; _ }) =
    let addr = string_of_memptr ptr in
    if Atomic.get freed then addr ^ "/FREED" else addr

  let is_freed (Deviceptr { freed; _ }) = Atomic.get freed

  let check_free (Deviceptr { freed; _ } as allocation) message status =
    (* A hook can raise even on success, so publish the driver's decision before calling it. *)
    if not (is_success status) then Atomic.set freed false;
    (* On the caller's last use, the finalizer must wait until the driver call and its hook have
       finished. *)
    Fun.protect
      ~finally:(fun () -> ignore (Sys.opaque_identity allocation))
      (fun () -> check message status)

  (* [cuMemFree] needs no current context, but the driver refuses it while a context is current that
     a reset has destroyed. A finalizer could not try again, so this sets such contexts aside for
     the call. The stack can hold more than one. *)
  let rec cu_mem_free ptr =
    match Cuda.cu_mem_free ptr with
    | CUDA_ERROR_CONTEXT_IS_DESTROYED as refused ->
        let current = Ctypes.allocate_n cu_context ~count:1 in
        if not (is_success (Cuda.cu_ctx_pop_current current)) then refused
        else
          let status = cu_mem_free ptr in
          ignore (Cuda.cu_ctx_push_current (Ctypes.( !@ ) current) : result);
          status
    | status -> status

  (* For an allocation already marked as freed. It stays so without a driver call if a reset has
     destroyed it. *)
  let free_marked (Deviceptr { ptr; epoch; _ } as allocation) =
    Option.iter (check_free allocation "cu_mem_free")
    @@ unless_ended epoch (fun () -> cu_mem_free ptr)

  let mem_free (Deviceptr { freed; _ } as allocation) =
    if Atomic.compare_and_set freed false true then free_marked allocation

  let mem_alloc ~size_in_bytes =
    let open Ctypes in
    let deviceptr = allocate_n cu_deviceptr ~count:1 in
    let keep_ctx_alive, epoch = keep_alive_current_context () in
    let status = Cuda.cu_mem_alloc deviceptr @@ Unsigned.Size_t.of_int size_in_bytes in
    let own () =
      let result = Deviceptr { ptr = !@deviceptr; freed = Atomic.make false; epoch } in
      (* The closure is a GC root until [result] is finalized, so the owning context cannot be
         destroyed while the allocation is alive. *)
      Gc.finalise
        (fun result ->
          finalize mem_free result;
          ignore (Sys.opaque_identity keep_ctx_alive))
        result;
      result
    in
    (* The wrapper's finalizer retries a free that the driver refuses. *)
    own_created "cu_mem_alloc" status ~release:(fun () -> mem_free (own ())) own

  let memcpy_H_to_D_unsafe ~dst:(Deviceptr { ptr = dst; freed; _ }) ~(src : unit Ctypes.ptr)
      ~size_in_bytes =
    check_freed ~func:"Deviceptr.memcpy_H_to_D" [ ("dst", freed) ];
    check "cu_memcpy_H_to_D" @@ Cuda.cu_memcpy_H_to_D dst src
    @@ Unsigned.Size_t.of_int size_in_bytes

  let memcpy_H_to_D ?host_offset ?length ?dst_offset ~dst ~src () =
    memcpy_H_to_D_impl ?host_offset ?length ?dst_offset ~dst ~src memcpy_H_to_D_unsafe

  let alloc_and_memcpy src =
    let size_in_bytes = Bigarray.Genarray.size_in_bytes src in
    let dst = mem_alloc ~size_in_bytes in
    memcpy_H_to_D ~dst ~src ();
    dst

  let memcpy_D_to_H_unsafe ~(dst : unit Ctypes.ptr) ~src:(Deviceptr { ptr = src; freed; _ })
      ~size_in_bytes =
    check_freed ~func:"Deviceptr.memcpy_D_to_H" [ ("src", freed) ];
    check "cu_memcpy_D_to_H" @@ Cuda.cu_memcpy_D_to_H dst src
    @@ Unsigned.Size_t.of_int size_in_bytes

  let memcpy_D_to_H ?host_offset ?length ?src_offset ~dst ~src () =
    memcpy_D_to_H_impl ?host_offset ?length ?src_offset ~dst ~src memcpy_D_to_H_unsafe

  let memcpy_D_to_D ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst; freed = dst_freed; _ })
      ~src:(Deviceptr { ptr = src; freed = src_freed; _ }) () =
    check_freed ~func:"Deviceptr.memcpy_D_to_D" [ ("dst", dst_freed); ("src", src_freed) ];
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_D_to_D" in
    let dst = Unsigned.UInt64.add dst (Unsigned.UInt64.of_int dst_offset) in
    let src = Unsigned.UInt64.add src (Unsigned.UInt64.of_int src_offset) in
    check "cu_memcpy_D_to_D" @@ Cuda.cu_memcpy_D_to_D dst src
    @@ Unsigned.Size_t.of_int size_in_bytes

  (** Provide either both [kind] and [length], or just [size_in_bytes]. *)
  let memcpy_peer ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst; freed = dst_freed; _ }) ~dst_ctx
      ~src:(Deviceptr { ptr = src; freed = src_freed; _ }) ~src_ctx () =
    check_freed ~func:"Deviceptr.memcpy_peer" [ ("dst", dst_freed); ("src", src_freed) ];
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_peer" in
    let dst = Unsigned.UInt64.add dst (Unsigned.UInt64.of_int dst_offset) in
    let src = Unsigned.UInt64.add src (Unsigned.UInt64.of_int src_offset) in
    check "cu_memcpy_peer"
    @@ Cuda.cu_memcpy_peer dst dst_ctx src src_ctx
    @@ Unsigned.Size_t.of_int size_in_bytes

  let memset_d8 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length =
    check_freed ~func:"Deviceptr.memset_d8" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d8" @@ Cuda.cu_memset_d8 ptr v @@ Unsigned.Size_t.of_int length

  let memset_d16 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length =
    check_freed ~func:"Deviceptr.memset_d16" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d16" @@ Cuda.cu_memset_d16 ptr v @@ Unsigned.Size_t.of_int length

  let memset_d32 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length =
    check_freed ~func:"Deviceptr.memset_d32" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d32" @@ Cuda.cu_memset_d32 ptr v @@ Unsigned.Size_t.of_int length
end

module Host_memory = struct
  type register_flag = PORTABLE | DEVICEMAP | IOMEMORY | READ_ONLY

  let sexp_of_register_flag = function
    | PORTABLE -> Sexplib0.Sexp.Atom "PORTABLE"
    | DEVICEMAP -> Sexplib0.Sexp.Atom "DEVICEMAP"
    | IOMEMORY -> Sexplib0.Sexp.Atom "IOMEMORY"
    | READ_ONLY -> Sexplib0.Sexp.Atom "READ_ONLY"

  let uint_of_register_flag = function
    | PORTABLE -> Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_memhostregister_portable
    | DEVICEMAP -> Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_memhostregister_devicemap
    | IOMEMORY -> Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_memhostregister_iomemory
    | READ_ONLY -> Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_memhostregister_read_only

  let uint_of_register_flags flags =
    let open Unsigned.UInt in
    List.fold_left (fun acc flag -> Infix.(acc lor uint_of_register_flag flag)) zero flags

  let elem_count arr =
    let elem_bytes = Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind arr) in
    let total_bytes = Bigarray.Genarray.size_in_bytes arr in
    (elem_bytes, total_bytes / elem_bytes)

  let register_unsafe ?(flags = []) ~ptr ~size_in_bytes () =
    if size_in_bytes < 0 then invalid_arg "Cuda.Host_memory.register_unsafe: negative size_in_bytes";
    check "cu_mem_host_register"
    @@ Cuda.cu_mem_host_register ptr
         (Unsigned.Size_t.of_int size_in_bytes)
         (uint_of_register_flags flags)

  let unregister_unsafe ~ptr = check "cu_mem_host_unregister" @@ Cuda.cu_mem_host_unregister ptr

  let register ?(flags = []) ?(host_offset = 0) ?length arr =
    let elem_bytes, total_elems = elem_count arr in
    if host_offset < 0 || (host_offset > 0 && host_offset >= total_elems) then
      invalid_arg "Cuda.Host_memory.register: host_offset out of bounds";
    let len =
      match length with
      | None -> total_elems - host_offset
      | Some len ->
          if len < 0 || len > total_elems - host_offset then
            invalid_arg "Cuda.Host_memory.register: length out of bounds";
          len
    in
    let ptr = host_ptr_at ~elem_bytes ~host_offset arr in
    let size_in_bytes = len * elem_bytes in
    let status =
      Cuda.cu_mem_host_register ptr
        (Unsigned.Size_t.of_int size_in_bytes)
        (uint_of_register_flags flags)
    in
    (* Keep the OCaml bigarray alive across the unlocked FFI call. *)
    ignore (Sys.opaque_identity arr);
    check "cu_mem_host_register" status

  let unregister ?(host_offset = 0) arr =
    let elem_bytes, total_elems = elem_count arr in
    (* Strictly require [host_offset < total_elems] so a one-past-end offset on a bigarray slice
       cannot compute the base address of an adjacent registered slice. *)
    if host_offset < 0 || host_offset >= total_elems then
      invalid_arg "Cuda.Host_memory.unregister: host_offset out of bounds";
    let ptr = host_ptr_at ~elem_bytes ~host_offset arr in
    let status = Cuda.cu_mem_host_unregister ptr in
    ignore (Sys.opaque_identity arr);
    check "cu_mem_host_unregister" status
end

module Module = struct
  type t = cu_module

  type func = {
    func : cu_function;
    keep_module_alive : t;
        (* Retains the module that owns [func], so [cuModuleUnload] cannot run while the function is
           still in use (issue #13). The module's finalizer in turn retains the context. *)
  }
  [@@warning "-69" (* [keep_module_alive] is never read: it exists only for retention. *)]

  type jit_target =
    | COMPUTE_30
    | COMPUTE_32
    | COMPUTE_35
    | COMPUTE_37
    | COMPUTE_50
    | COMPUTE_52
    | COMPUTE_53
    | COMPUTE_60
    | COMPUTE_61
    | COMPUTE_62
    | COMPUTE_70
    | COMPUTE_72
    | COMPUTE_75
    | COMPUTE_80
    | COMPUTE_86
    | COMPUTE_87
    | COMPUTE_89
    | COMPUTE_90
    | COMPUTE_90A

  let sexp_of_jit_target = function
    | COMPUTE_30 -> Sexplib0.Sexp.Atom "COMPUTE_30"
    | COMPUTE_32 -> Sexplib0.Sexp.Atom "COMPUTE_32"
    | COMPUTE_35 -> Sexplib0.Sexp.Atom "COMPUTE_35"
    | COMPUTE_37 -> Sexplib0.Sexp.Atom "COMPUTE_37"
    | COMPUTE_50 -> Sexplib0.Sexp.Atom "COMPUTE_50"
    | COMPUTE_52 -> Sexplib0.Sexp.Atom "COMPUTE_52"
    | COMPUTE_53 -> Sexplib0.Sexp.Atom "COMPUTE_53"
    | COMPUTE_60 -> Sexplib0.Sexp.Atom "COMPUTE_60"
    | COMPUTE_61 -> Sexplib0.Sexp.Atom "COMPUTE_61"
    | COMPUTE_62 -> Sexplib0.Sexp.Atom "COMPUTE_62"
    | COMPUTE_70 -> Sexplib0.Sexp.Atom "COMPUTE_70"
    | COMPUTE_72 -> Sexplib0.Sexp.Atom "COMPUTE_72"
    | COMPUTE_75 -> Sexplib0.Sexp.Atom "COMPUTE_75"
    | COMPUTE_80 -> Sexplib0.Sexp.Atom "COMPUTE_80"
    | COMPUTE_86 -> Sexplib0.Sexp.Atom "COMPUTE_86"
    | COMPUTE_87 -> Sexplib0.Sexp.Atom "COMPUTE_87"
    | COMPUTE_89 -> Sexplib0.Sexp.Atom "COMPUTE_89"
    | COMPUTE_90 -> Sexplib0.Sexp.Atom "COMPUTE_90"
    | COMPUTE_90A -> Sexplib0.Sexp.Atom "COMPUTE_90A"

  type jit_fallback = PREFER_PTX | PREFER_BINARY

  let sexp_of_jit_fallback = function
    | PREFER_PTX -> Sexplib0.Sexp.Atom "PREFER_PTX"
    | PREFER_BINARY -> Sexplib0.Sexp.Atom "PREFER_BINARY"

  type jit_cache_mode = NONE | CG | CA

  let sexp_of_jit_cache_mode = function
    | NONE -> Sexplib0.Sexp.Atom "NONE"
    | CG -> Sexplib0.Sexp.Atom "CG"
    | CA -> Sexplib0.Sexp.Atom "CA"

  (* Note: bool corresponds to C int (0=false). *)
  type jit_option =
    | MAX_REGISTERS of int
    | THREADS_PER_BLOCK of int
    | WALL_TIME of { milliseconds : float }
    | INFO_LOG_BUFFER of (bigstring[@sexp.opaque])
    | ERROR_LOG_BUFFER of (bigstring[@sexp.opaque])
    | OPTIMIZATION_LEVEL of int
    | TARGET_FROM_CUCONTEXT
    | TARGET of jit_target
    | FALLBACK_STRATEGY of jit_fallback
    | GENERATE_DEBUG_INFO of bool
    | LOG_VERBOSE of bool
    | GENERATE_LINE_INFO of bool
    | CACHE_MODE of jit_cache_mode
    | POSITION_INDEPENDENT_CODE of bool

  let sexp_of_jit_option = function
    | MAX_REGISTERS i ->
        Sexplib0.Sexp.List
          [ Sexplib0.Sexp.Atom "MAX_REGISTERS"; Sexplib0.Sexp.Atom (Int.to_string i) ]
    | THREADS_PER_BLOCK i ->
        Sexplib0.Sexp.List
          [ Sexplib0.Sexp.Atom "THREADS_PER_BLOCK"; Sexplib0.Sexp.Atom (Int.to_string i) ]
    | WALL_TIME { milliseconds } ->
        Sexplib0.Sexp.List
          [
            Sexplib0.Sexp.Atom "WALL_TIME";
            Sexplib0.Sexp.List
              [
                Sexplib0.Sexp.Atom "milliseconds"; Sexplib0.Sexp.Atom (Float.to_string milliseconds);
              ];
          ]
    | INFO_LOG_BUFFER _ ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "INFO_LOG_BUFFER"; Sexplib0.Sexp.Atom "<opaque>" ]
    | ERROR_LOG_BUFFER _ ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "ERROR_LOG_BUFFER"; Sexplib0.Sexp.Atom "<opaque>" ]
    | OPTIMIZATION_LEVEL i ->
        Sexplib0.Sexp.List
          [ Sexplib0.Sexp.Atom "OPTIMIZATION_LEVEL"; Sexplib0.Sexp.Atom (Int.to_string i) ]
    | TARGET_FROM_CUCONTEXT -> Sexplib0.Sexp.Atom "TARGET_FROM_CUCONTEXT"
    | TARGET t -> Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "TARGET"; sexp_of_jit_target t ]
    | FALLBACK_STRATEGY f ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "FALLBACK_STRATEGY"; sexp_of_jit_fallback f ]
    | GENERATE_DEBUG_INFO b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "GENERATE_DEBUG_INFO"; sexp_of_bool b ]
    | LOG_VERBOSE b -> Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "LOG_VERBOSE"; sexp_of_bool b ]
    | GENERATE_LINE_INFO b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "GENERATE_LINE_INFO"; sexp_of_bool b ]
    | CACHE_MODE c ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "CACHE_MODE"; sexp_of_jit_cache_mode c ]
    | POSITION_INDEPENDENT_CODE b ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "POSITION_INDEPENDENT_CODE"; sexp_of_bool b ]

  let cu_jit_target_of = function
    | COMPUTE_30 -> CU_TARGET_COMPUTE_30
    | COMPUTE_32 -> CU_TARGET_COMPUTE_32
    | COMPUTE_35 -> CU_TARGET_COMPUTE_35
    | COMPUTE_37 -> CU_TARGET_COMPUTE_37
    | COMPUTE_50 -> CU_TARGET_COMPUTE_50
    | COMPUTE_52 -> CU_TARGET_COMPUTE_52
    | COMPUTE_53 -> CU_TARGET_COMPUTE_53
    | COMPUTE_60 -> CU_TARGET_COMPUTE_60
    | COMPUTE_61 -> CU_TARGET_COMPUTE_61
    | COMPUTE_62 -> CU_TARGET_COMPUTE_62
    | COMPUTE_70 -> CU_TARGET_COMPUTE_70
    | COMPUTE_72 -> CU_TARGET_COMPUTE_72
    | COMPUTE_75 -> CU_TARGET_COMPUTE_75
    | COMPUTE_80 -> CU_TARGET_COMPUTE_80
    | COMPUTE_86 -> CU_TARGET_COMPUTE_86
    | COMPUTE_87 -> CU_TARGET_COMPUTE_87
    | COMPUTE_89 -> CU_TARGET_COMPUTE_89
    | COMPUTE_90 -> CU_TARGET_COMPUTE_90
    | COMPUTE_90A -> CU_TARGET_COMPUTE_90A

  let cu_jit_fallback_of = function
    | PREFER_PTX -> CU_PREFER_PTX
    | PREFER_BINARY -> CU_PREFER_BINARY

  let cu_jit_cache_mode_of = function
    | NONE -> CU_JIT_CACHE_OPTION_NONE
    | CG -> CU_JIT_CACHE_OPTION_CG
    | CA -> CU_JIT_CACHE_OPTION_CA

  let uint_of_cu_jit_target c =
    let open Cuda_ffi.Types_generated in
    match c with
    | CU_TARGET_COMPUTE_30 -> Unsigned.UInt.of_int64 cu_target_compute_30
    | CU_TARGET_COMPUTE_32 -> Unsigned.UInt.of_int64 cu_target_compute_32
    | CU_TARGET_COMPUTE_35 -> Unsigned.UInt.of_int64 cu_target_compute_35
    | CU_TARGET_COMPUTE_37 -> Unsigned.UInt.of_int64 cu_target_compute_37
    | CU_TARGET_COMPUTE_50 -> Unsigned.UInt.of_int64 cu_target_compute_50
    | CU_TARGET_COMPUTE_52 -> Unsigned.UInt.of_int64 cu_target_compute_52
    | CU_TARGET_COMPUTE_53 -> Unsigned.UInt.of_int64 cu_target_compute_53
    | CU_TARGET_COMPUTE_60 -> Unsigned.UInt.of_int64 cu_target_compute_60
    | CU_TARGET_COMPUTE_61 -> Unsigned.UInt.of_int64 cu_target_compute_61
    | CU_TARGET_COMPUTE_62 -> Unsigned.UInt.of_int64 cu_target_compute_62
    | CU_TARGET_COMPUTE_70 -> Unsigned.UInt.of_int64 cu_target_compute_70
    | CU_TARGET_COMPUTE_72 -> Unsigned.UInt.of_int64 cu_target_compute_72
    | CU_TARGET_COMPUTE_75 -> Unsigned.UInt.of_int64 cu_target_compute_75
    | CU_TARGET_COMPUTE_80 -> Unsigned.UInt.of_int64 cu_target_compute_80
    | CU_TARGET_COMPUTE_86 -> Unsigned.UInt.of_int64 cu_target_compute_86
    | CU_TARGET_COMPUTE_87 -> Unsigned.UInt.of_int64 cu_target_compute_87
    | CU_TARGET_COMPUTE_89 -> Unsigned.UInt.of_int64 cu_target_compute_89
    | CU_TARGET_COMPUTE_90 -> Unsigned.UInt.of_int64 cu_target_compute_90
    | CU_TARGET_COMPUTE_90A -> Unsigned.UInt.of_int64 cu_target_compute_90a
    | CU_TARGET_UNCATEGORIZED c -> Unsigned.UInt.of_int64 c

  let uint_of_cu_jit_fallback c =
    let open Cuda_ffi.Types_generated in
    match c with
    | CU_PREFER_PTX -> Unsigned.UInt.of_int64 cu_prefer_ptx
    | CU_PREFER_BINARY -> Unsigned.UInt.of_int64 cu_prefer_binary
    | CU_PREFER_UNCATEGORIZED c -> Unsigned.UInt.of_int64 c

  let uint_of_cu_jit_cache_mode c =
    let open Cuda_ffi.Types_generated in
    match c with
    | CU_JIT_CACHE_OPTION_NONE -> Unsigned.UInt.of_int64 cu_jit_cache_option_none
    | CU_JIT_CACHE_OPTION_CG -> Unsigned.UInt.of_int64 cu_jit_cache_option_cg
    | CU_JIT_CACHE_OPTION_CA -> Unsigned.UInt.of_int64 cu_jit_cache_option_ca
    | CU_JIT_CACHE_OPTION_UNCATEGORIZED c -> Unsigned.UInt.of_int64 c

  let load_data_ex ptx options =
    let open Ctypes in
    let cu_mod = allocate_n cu_module ~count:1 in
    (* CUDA stores scalars directly in option slots and uses addresses for log buffers. *)
    let uint_value u = ptr_of_raw_address (Int64.to_nativeint (Unsigned.UInt.to_int64 u)) in
    let int_value i = uint_value (Unsigned.UInt.of_int i) in
    let bool_value b = int_value (Bool.to_int b) in
    let log_options buffer_key size_key buffer =
      [
        (buffer_key, get_ptr_not_managed ~reftyp:void buffer);
        (size_key, int_value (Bigarray.Array1.size_in_bytes buffer));
      ]
    in
    let option_keys, option_values =
      List.split
      @@ List.concat_map
           (function
             | MAX_REGISTERS v -> [ (CU_JIT_MAX_REGISTERS, int_value v) ]
             | THREADS_PER_BLOCK v -> [ (CU_JIT_THREADS_PER_BLOCK, int_value v) ]
             | WALL_TIME _ -> [ (CU_JIT_WALL_TIME, null) ]
             | INFO_LOG_BUFFER b ->
                 log_options CU_JIT_INFO_LOG_BUFFER CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES b
             | ERROR_LOG_BUFFER b ->
                 log_options CU_JIT_ERROR_LOG_BUFFER CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES b
             | OPTIMIZATION_LEVEL i -> [ (CU_JIT_OPTIMIZATION_LEVEL, int_value i) ]
             | TARGET_FROM_CUCONTEXT -> [ (CU_JIT_TARGET_FROM_CUCONTEXT, null) ]
             | TARGET t ->
                 [ (CU_JIT_TARGET, uint_value (uint_of_cu_jit_target (cu_jit_target_of t))) ]
             | FALLBACK_STRATEGY t ->
                 [
                   ( CU_JIT_FALLBACK_STRATEGY,
                     uint_value (uint_of_cu_jit_fallback (cu_jit_fallback_of t)) );
                 ]
             | GENERATE_DEBUG_INFO b -> [ (CU_JIT_GENERATE_DEBUG_INFO, bool_value b) ]
             | LOG_VERBOSE b -> [ (CU_JIT_LOG_VERBOSE, bool_value b) ]
             | GENERATE_LINE_INFO b -> [ (CU_JIT_GENERATE_LINE_INFO, bool_value b) ]
             | CACHE_MODE t ->
                 [
                   ( CU_JIT_CACHE_MODE,
                     uint_value (uint_of_cu_jit_cache_mode (cu_jit_cache_mode_of t)) );
                 ]
             | POSITION_INDEPENDENT_CODE b -> [ (CU_JIT_POSITION_INDEPENDENT_CODE, bool_value b) ])
           options
    in
    let c_options = CArray.of_list Cuda_ffi.Types_generated.cu_jit_option option_keys in
    (* Whether to retry is the driver's decision: the hook can raise the same exception. *)
    let version_refused = ref false in
    let load () =
      (* The driver can overwrite in/out slots such as log capacities. Each attempt needs the
         original values. *)
      let c_values = CArray.of_list (ptr void) option_values in
      (* Read for each attempt: the hook of a refused one can have changed the current context. *)
      let context, keep_ctx_alive, epoch = current_context () in
      let unload cu_mod =
        release_in_context context epoch "cu_module_unload" ~refused:ignore (fun () ->
            Cuda.cu_module_unload cu_mod)
      in
      let status =
        Cuda.cu_module_load_data_ex cu_mod (to_voidp ptx.Nvrtc.ptx) (CArray.length c_options)
          (CArray.start c_options) (CArray.start c_values)
      in
      (* The Bigarrays in [options] own the storage behind the log buffer addresses. *)
      ignore (Sys.opaque_identity options);
      version_refused := status = CUDA_ERROR_UNSUPPORTED_PTX_VERSION;
      own_created "cu_module_load_data_ex" status
        ~release:(fun () -> unload !@cu_mod)
        (fun () ->
          let result = !@cu_mod in
          (* The closure is a GC root until [result] is finalized, so the owning context cannot be
             destroyed while the module is alive. *)
          Gc.finalise
            (fun result ->
              finalize unload result;
              ignore (Sys.opaque_identity keep_ctx_alive))
            result;
          result)
    in
    (* The driver's JIT rejects PTX assembled by an nvrtc newer than the driver
       (CUDA_ERROR_UNSUPPORTED_PTX_VERSION): e.g. nvrtc 13.3 emits [.version 9.3], which a CUDA 13.0
       driver does not accept. Kernels rarely use ISA features newer than what they were compiled
       for, so retry with the [.version M.m] header downgraded in place (digit for digit — the
       buffer length never changes) before giving up. On success the buffer keeps the version that
       loaded; on any failure the original header is restored so callers see the PTX exactly as
       nvrtc produced it. *)
    let version_field_offset () =
      let limit = min ptx.Nvrtc.ptx_length 512 in
      let key = ".version " in
      let klen = String.length key in
      let char_at i = !@(ptx.Nvrtc.ptx +@ i) in
      let rec matches i j = j >= klen || (char_at (i + j) = key.[j] && matches i (j + 1)) in
      let rec scan i =
        if i + klen + 3 > limit then None else if matches i 0 then Some (i + klen) else scan (i + 1)
      in
      scan 0
    in
    try load ()
    with
    | Cuda_error { status = CUDA_ERROR_UNSUPPORTED_PTX_VERSION; _ } as exn
    when !version_refused
    -> (
      match version_field_offset () with
      | None -> raise exn
      | Some off ->
          let digit i = Char.code !@(ptx.Nvrtc.ptx +@ i) - Char.code '0' in
          let set i d = ptx.Nvrtc.ptx +@ i <-@ Char.chr (d + Char.code '0') in
          (* Single-digit [M.m] fields hold for every PTX ISA 7.x-9.x; anything else is left
             untouched. *)
          let major = digit off and minor = digit (off + 2) in
          if major < 7 || major > 9 || minor < 0 || minor > 9 then raise exn
          else
            let restore () =
              set off major;
              set (off + 2) minor
            in
            let candidates =
              List.concat_map
                (fun mj ->
                  let hi = if mj = major then minor - 1 else 8 in
                  List.init (max 0 (hi + 1)) (fun i -> (mj, hi - i)))
                (List.init (major - 6) (fun i -> major - i))
            in
            let rec attempt = function
              | [] ->
                  restore ();
                  raise exn
              | (mj, mn) :: rest -> (
                  set off mj;
                  set (off + 2) mn;
                  try load () with
                  | Cuda_error { status = CUDA_ERROR_UNSUPPORTED_PTX_VERSION; _ }
                    when !version_refused ->
                      attempt rest
                  | e ->
                      restore ();
                      raise e)
            in
            attempt candidates)

  let get_function module_ ~name =
    let open Ctypes in
    let func = allocate_n cu_function ~count:1 in
    check "cu_module_get_function" @@ Cuda.cu_module_get_function func module_ name;
    { func = !@func; keep_module_alive = module_ }

  type function_attribute =
    | MAX_THREADS_PER_BLOCK
    | SHARED_SIZE_BYTES
    | CONST_SIZE_BYTES
    | LOCAL_SIZE_BYTES
    | NUM_REGS
    | PTX_VERSION
    | BINARY_VERSION

  let get_function_attribute kernel attribute =
    let open Ctypes in
    let attribute =
      match attribute with
      | MAX_THREADS_PER_BLOCK -> CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
      | SHARED_SIZE_BYTES -> CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
      | CONST_SIZE_BYTES -> CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES
      | LOCAL_SIZE_BYTES -> CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
      | NUM_REGS -> CU_FUNC_ATTRIBUTE_NUM_REGS
      | PTX_VERSION -> CU_FUNC_ATTRIBUTE_PTX_VERSION
      | BINARY_VERSION -> CU_FUNC_ATTRIBUTE_BINARY_VERSION
    in
    let value = allocate int 0 in
    check "cu_func_get_attribute" @@ Cuda.cu_func_get_attribute value attribute kernel.func;
    ignore (Sys.opaque_identity kernel);
    !@value

  let get_global module_ ~name =
    let open Ctypes in
    let devptr = allocate_n cu_deviceptr ~count:1 in
    let size_in_bytes = allocate size_t Unsigned.Size_t.zero in
    let _, epoch = keep_alive_current_context () in
    check "cu_module_get_global" @@ Cuda.cu_module_get_global devptr size_in_bytes module_ name;
    (Deviceptr { ptr = !@devptr; freed = Atomic.make false; epoch }, !@size_in_bytes)

  type occupancy_flag = DISABLE_CACHING_OVERRIDE

  let sexp_of_occupancy_flag = function
    | DISABLE_CACHING_OVERRIDE -> Sexplib0.Sexp.Atom "DISABLE_CACHING_OVERRIDE"

  let uint_of_occupancy_flag = function
    | DISABLE_CACHING_OVERRIDE ->
        Unsigned.UInt.of_int64 Cuda_ffi.Types_generated.cu_occupancy_disable_caching_override

  let uint_of_occupancy_flags flags =
    let open Unsigned.UInt in
    List.fold_left
      (fun acc flag -> Infix.(acc lor uint_of_occupancy_flag flag))
      (of_int64 Cuda_ffi.Types_generated.cu_occupancy_default)
      flags

  let max_active_blocks_per_multiprocessor ?(dynamic_smem_bytes = 0) ?(flags = []) kernel
      ~block_size =
    let open Ctypes in
    let num_blocks = allocate int 0 in
    let dynamic_smem_bytes = Unsigned.Size_t.of_int dynamic_smem_bytes in
    (* [CU_OCCUPANCY_DEFAULT] is documented to reproduce the flagless entry point exactly, but
       calling it keeps the no-flags path on the API the driver has always had. *)
    (match flags with
    | [] ->
        check "cu_occupancy_max_active_blocks_per_multiprocessor"
        @@ Cuda.cu_occupancy_max_active_blocks_per_multiprocessor num_blocks kernel.func block_size
             dynamic_smem_bytes
    | flags ->
        check "cu_occupancy_max_active_blocks_per_multiprocessor_with_flags"
        @@ Cuda.cu_occupancy_max_active_blocks_per_multiprocessor_with_flags num_blocks kernel.func
             block_size dynamic_smem_bytes (uint_of_occupancy_flags flags));
    (* Keeps [kernel] -- and via it the module -- alive across the call, so the module cannot be
       unloaded while the driver is inspecting the function. *)
    ignore (Sys.opaque_identity kernel);
    !@num_blocks

  type suggested_launch_config = { min_grid_size : int; block_size : int }

  let sexp_of_suggested_launch_config { min_grid_size; block_size } =
    Sexplib0.Sexp.List
      [
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "min_grid_size"; sexp_of_int min_grid_size ];
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "block_size"; sexp_of_int block_size ];
      ]

  let suggested_launch_config ?(dynamic_smem_bytes = 0) ?(block_size_limit = 0) ?(flags = []) kernel
      =
    let open Ctypes in
    let min_grid_size = allocate int 0 in
    let block_size = allocate int 0 in
    check "cu_occupancy_max_potential_block_size"
    @@ Cuda.cu_occupancy_max_potential_block_size min_grid_size block_size kernel.func
         (Unsigned.Size_t.of_int dynamic_smem_bytes)
         block_size_limit (uint_of_occupancy_flags flags);
    ignore (Sys.opaque_identity kernel);
    { min_grid_size = !@min_grid_size; block_size = !@block_size }
end

module Stream = struct
  type t = stream

  let sexp_of_t = sexp_of_stream

  (* Frees a stream's allocation, for [mem_free] or for its finalizer. OCaml promises no order
     between that finalizer and the stream's own, which runs [destroy], and the device may still be
     using the memory. The rule below quotes the CUDA driver API documentation of each call.

     While the gate is open, [cuMemFreeAsync] "inserts a free operation into" the stream, so the
     memory is released after the work queued there before.

     Once the gate is closed the handle must not reach the driver, which leaves [cuMemFree]. It
     "will not perform any" implicit synchronization for memory from [cuMemAllocAsync]: "callers
     must ensure that all accesses to these pointer have completed". [destroy] ensures that by a
     [cuStreamSynchronize] that succeeded. Until its outcome is known, the free is left to
     [destroy].

     If that synchronization failed, nothing tells when the memory is idle, so a finalizer never
     frees it. An explicit [mem_free] afterwards is the caller's decision.

     A reset of the stream's context, which ends [epoch], destroys the handle and ends the work but
     leaves the memory. That also leaves [cuMemFree].

     Another stream's launch can use the memory too. It retains its arguments until that stream is
     synchronized: see [args_lifetimes]. Boundary: no other operation retains its pointers, so using
     the memory for one on another stream is the caller's to order against the free. *)
  let free_ordered ~finalizer epoch handle gate allocation =
    let (Deviceptr { ptr; freed; epoch = memory_epoch }) = allocation in
    if Atomic.compare_and_set freed false true then
      (* Enter the gate (see [async_frees]) or find it closed. Checking [destroyed] instead would
         race: a free could see the stream live, then call [cuMemFreeAsync] after [destroy] on
         another domain has destroyed the handle. *)
      let rec enter () =
        let n = Atomic.get gate.async_frees in
        if n < 0 then false
        else if Atomic.compare_and_set gate.async_frees n (n + 1) then true
        else enter ()
      in
      if enter () then (
        (* Only the driver call is inside the gate: [check] runs the user's [cuda_call_hook], which
           could call [destroy] on this stream and would then wait on the gate forever. *)
        let call () = Cuda.cu_mem_free_async ptr handle in
        match unless_ended epoch (fun () -> unless_ended memory_epoch call) with
        | status -> (
            Atomic.decr gate.async_frees;
            match status with
            | None -> Deviceptr.free_marked allocation
            | Some status ->
                Option.iter (Deviceptr.check_free allocation "cu_mem_free_async") status)
        | exception e ->
            Atomic.decr gate.async_frees;
            raise e)
      else
        (* Never wait here for [destroy]: a finalizer can run inside it. *)
        let rec defer () =
          match Atomic.get gate.deferred_frees with
          | Deferred ptrs as old ->
              if
                not (Atomic.compare_and_set gate.deferred_frees old (Deferred (allocation :: ptrs)))
              then defer ()
          | Undrained when finalizer && not (Atomic.get epoch.ended) -> Atomic.set freed false
          | Drained | Undrained -> Deviceptr.free_marked allocation
        in
        defer ()

  let mem_free stream allocation =
    free_ordered ~finalizer:false stream.epoch stream.stream stream.gate allocation;
    (* On the caller's last use, a collection inside the gate would otherwise run the stream's
       finalizer, which would wait on the gate forever. A finalizer needs no such care: finalizers
       do not interrupt each other. *)
    keep_alive stream

  let mem_alloc stream ~size_in_bytes =
    let open Ctypes in
    let deviceptr = allocate_n cu_deviceptr ~count:1 in
    let free, free_dropped =
      if stream != no_stream then (
        let { stream = handle; gate; keep_ctx_alive; epoch; _ } = stream in
        ( mem_free stream,
          fun allocation ->
            free_ordered ~finalizer:true epoch handle gate allocation;
            keep_alive keep_ctx_alive ))
      else
        (* [no_stream] stands for the default stream of whichever context is current, and retains no
           context itself. It is never destroyed, so its frees need no gate. *)
        let context, keep_ctx_alive, epoch = current_context () in
        let free (Deviceptr { ptr; freed; _ } as allocation) =
          if Atomic.compare_and_set freed false true then
            if Atomic.get epoch.ended then Deviceptr.free_marked allocation
            else
              release_in_context context epoch "cu_mem_free_async"
                ~refused:(fun () -> Atomic.set freed false)
                (fun () -> Cuda.cu_mem_free_async ptr stream.stream);
          keep_alive (allocation, keep_ctx_alive)
        in
        (free, free)
    in
    let status =
      with_live_stream ~func:"Stream.mem_alloc" stream
      @@ Cuda.cu_mem_alloc_async deviceptr (Unsigned.Size_t.of_int size_in_bytes)
    in
    let own () =
      let result = Deviceptr { ptr = !@deviceptr; freed = Atomic.make false; epoch = endless } in
      (* The closure retains the owning context, but not [stream]: see [free_gate]. *)
      Gc.finalise (finalize free_dropped) result;
      result
    in
    (* The hook can destroy [stream]. [mem_free] then frees without the dead handle. The wrapper's
       finalizer retries a free that the driver refuses. *)
    own_created "cu_mem_alloc_async" status ~release:(fun () -> free (own ())) own

  let memcpy_H_to_D_unsafe ~dst:(Deviceptr { ptr = dst; freed; _ }) ~(src : unit Ctypes.ptr)
      ~size_in_bytes stream =
    check_freed ~func:"Stream.memcpy_H_to_D" [ ("dst", freed) ];
    check "cu_memcpy_H_to_D_async"
    @@ with_live_stream ~func:"Stream.memcpy_H_to_D_unsafe" stream
    @@ Cuda.cu_memcpy_H_to_D_async dst src (Unsigned.Size_t.of_int size_in_bytes)

  let memcpy_H_to_D ?host_offset ?length ?dst_offset ~dst ~src =
    memcpy_H_to_D_impl ?host_offset ?length ?dst_offset ~dst ~src memcpy_H_to_D_unsafe

  type size_t = Unsigned.size_t

  let sexp_of_size_t i = Sexplib0.Sexp.Atom (Unsigned.Size_t.to_string i)

  type kernel_param =
    | Tensor of Deviceptr.t
    | Tensor_at of Deviceptr.region
    | Int of int
    | Size_t of size_t
    | Single of float
    | Double of float

  let sexp_of_kernel_param = function
    | Tensor t -> Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Tensor"; Deviceptr.sexp_of_t t ]
    | Tensor_at { Deviceptr.base; offset_bytes } ->
        Sexplib0.Sexp.List
          [
            Sexplib0.Sexp.Atom "Tensor_at";
            Sexplib0.Sexp.List
              [
                Deviceptr.sexp_of_t base;
                Sexplib0.Sexp.List
                  [
                    Sexplib0.Sexp.Atom "offset_bytes";
                    Sexplib0.Sexp.Atom (Int.to_string offset_bytes);
                  ];
              ];
          ]
    | Int i -> Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Int"; Sexplib0.Sexp.Atom (Int.to_string i) ]
    | Size_t s -> Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Size_t"; sexp_of_size_t s ]
    | Single f ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Single"; Sexplib0.Sexp.Atom (Float.to_string f) ]
    | Double f ->
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "Double"; Sexplib0.Sexp.Atom (Float.to_string f) ]

  let no_stream = no_stream

  let total_unreleased_unfinished_delimited_events stream =
    let totals =
      List.fold_left
        (fun (tot, unr, unf) e ->
          ( tot + 1,
            (if not (is_released e) then unr + 1 else unr),
            if (not (is_released e)) && query_event e.event then unf + 1 else unf ))
        (0, 0, 0) stream.owned_events
    in
    (* The stream's finalizer destroys the events. *)
    keep_alive stream;
    totals

  let launch_kernel kernel ~grid_dim_x ?(grid_dim_y = 1) ?(grid_dim_z = 1) ~block_dim_x
      ?(block_dim_y = 1) ?(block_dim_z = 1) ~shared_mem_bytes stream kernel_params =
    Kernel_launch_sizes.check ~grid_dim_x ~grid_dim_y ~grid_dim_z ~block_dim_x ~block_dim_y
      ~block_dim_z ~shared_mem_bytes;
    let orig_params = kernel_params in
    let i2u = Unsigned.UInt.of_int in
    let open Ctypes in
    let p = ptr in
    let c_params =
      List.mapi
        (fun i -> function
          | Tensor (Deviceptr { ptr; freed; _ }) ->
              check_freed ~func:"Stream.launch_kernel"
                [ ("kernel (from 0) parameter " ^ Int.to_string i, freed) ];
              coerce (p uint64_t) (p void) @@ allocate uint64_t ptr
          | Tensor_at { Deviceptr.base = Deviceptr { ptr; freed; _ }; offset_bytes } ->
              check_freed ~func:"Stream.launch_kernel"
                [ ("kernel (from 0) parameter " ^ Int.to_string i ^ " (base)", freed) ];
              let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset_bytes) in
              coerce (p uint64_t) (p void) @@ allocate uint64_t ptr
          | Int i -> coerce (p int) (p void) @@ allocate int i
          | Size_t u -> coerce (p size_t) (p void) @@ allocate size_t u
          | Single u -> coerce (p float) (p void) @@ allocate float u
          | Double u -> coerce (p double) (p void) @@ allocate double u)
        kernel_params
    in
    let c_kernel_params = c_params |> CArray.of_list (p void) in
    let status, context =
      in_current_context stream (fun context ->
          with_live_stream ~func:"Stream.launch_kernel" stream (fun handle ->
              Cuda.cu_launch_kernel_in kernel.Module.func (i2u grid_dim_x) (i2u grid_dim_y)
                (i2u grid_dim_z) (i2u block_dim_x) (i2u block_dim_y) (i2u block_dim_z)
                (i2u shared_mem_bytes) handle (CArray.start c_kernel_params)
                (coerce (p void) (p @@ ptr void) null)
                context))
    in
    (* Remembering [kernel] keeps the module (via [keep_module_alive]) from being unloaded both
       during this call -- destructuring the record earlier would let the GC collect it while
       [c_params] is being allocated -- and while the launched kernel is still queued. *)
    check_launch "cu_launch_kernel" status ~context stream
      (kernel, orig_params, c_params, c_kernel_params)

  type attach_mem = GLOBAL | HOST | SINGLE_stream

  let sexp_of_attach_mem = function
    | GLOBAL -> Sexplib0.Sexp.Atom "GLOBAL"
    | HOST -> Sexplib0.Sexp.Atom "HOST"
    | SINGLE_stream -> Sexplib0.Sexp.Atom "SINGLE_stream"

  let uint_of_attach_mem f =
    let open Cuda_ffi.Types_generated in
    match f with
    | GLOBAL -> Unsigned.UInt.of_int64 cu_mem_attach_global
    | HOST -> Unsigned.UInt.of_int64 cu_mem_attach_host
    | SINGLE_stream -> Unsigned.UInt.of_int64 cu_mem_attach_single

  let attach_mem stream (Deviceptr { ptr; freed; _ }) length flag =
    check_freed ~func:"Stream.attach_mem" [ ("ptr", freed) ];
    check "cu_stream_attach_mem_async"
    @@ with_live_stream ~func:"Stream.attach_mem" stream (fun handle ->
        Cuda.cu_stream_attach_mem_async handle ptr (Unsigned.Size_t.of_int length)
        @@ uint_of_attach_mem flag)

  let uint_of_cu_stream_flags ~non_blocking =
    let open Cuda_ffi.Types_generated in
    match non_blocking with
    | false -> Unsigned.UInt.of_int64 cu_stream_default
    | true -> Unsigned.UInt.of_int64 cu_stream_non_blocking

  let total_live_streams = Atomic.make 0
  let get_total_live_streams () = Atomic.get total_live_streams

  let destroy stream =
    (* The compare-and-set makes destruction idempotent and race-free between an eager [destroy] and
       the GC finalizer (which may run on another domain): only the winner touches the handle or the
       live-stream counter. *)
    (* [no_stream] is the shared NULL-stream wrapper: it was never created nor counted here. *)
    if stream != no_stream && Atomic.compare_and_set stream.destroyed false true then (
      (* Even if cleanup raises, this stream can no longer be used or counted as live. *)
      Atomic.decr total_live_streams;
      (* Close the async-free gate, waiting out frees already inside it: each is one
         [cuMemFreeAsync] call that waits on nothing, so the wait is short and cannot deadlock (a
         finalizer running here, inside [destroy], finds the gate closed and defers). *)
      let rec close_gate () =
        (* No [Domain.cpu_relax]: OCaml 4.14 has no [Domain]. The recursive call is a safepoint, so
           a systhread inside the gate still gets to run. *)
        if not (Atomic.compare_and_set stream.gate.async_frees 0 (-1)) then close_gate ()
      in
      close_gate ();
      (* Destruction is one-shot. No later call can pick up a skipped cleanup step. *)
      attempt_all @@ fun attempt ->
      (* cuStreamDestroy returns immediately when work is pending, so args_lifetimes must stay alive
         until all queued GPU work completes. Ignore only the synchronization status: the hook
         itself may raise [Cuda_error]. *)
      let completed =
        { context = Nativeint.zero; before = Atomic.get next_serial; events = stream.owned_events }
      in
      let synchronized = ref CUDA_ERROR_UNKNOWN in
      attempt (fun () ->
          match unless_ended stream.epoch (fun () -> Cuda.cu_stream_synchronize stream.stream) with
          | None -> ()
          | Some status ->
              synchronized := status;
              call_hook "cu_stream_synchronize" status);
      (* Free the allocations deferred to us if the stream is drained, and publish whether it is, so
         that later frees need not wait for us: see [free_ordered]. A reset ends the work too. *)
      let drained = is_success !synchronized || Atomic.get stream.epoch.ended in
      let outcome = if drained then Drained else Undrained in
      (match Atomic.exchange stream.gate.deferred_frees outcome with
      | Drained | Undrained -> ()
      | Deferred ptrs ->
          List.iter
            (fun (Deviceptr { freed; _ } as allocation) ->
              attempt (fun () ->
                  if drained then Deviceptr.free_marked allocation
                  else (
                    Atomic.set freed false;
                    raise
                    @@ Cuda_error { status = !synchronized; message = "cu_stream_synchronize" })))
            ptrs);
      (* Nothing tells when the device is done with the arguments, and their own finalizers would
         not ask: keep them for the rest of the process. *)
      if not drained then
        remember ~context:stream.epoch.context undrained_lifetimes
          (Atomic.get stream.args_lifetimes);
      attempt (fun () -> release_stream ~completed stream);
      attempt (fun () ->
          clean_up stream.epoch "cu_stream_destroy" (fun () -> Cuda.cu_stream_destroy stream.stream)))

  let create ?(non_blocking = false) ?(lower_priority = 0) () =
    let open Ctypes in
    let stream = allocate_n cu_stream ~count:1 in
    (* The creation hook can re-enter CUDA and change the current context. *)
    let keep_ctx_alive, epoch = keep_alive_current_context () in
    let status =
      Cuda.cu_stream_create_with_priority stream
        (uint_of_cu_stream_flags ~non_blocking)
        lower_priority
    in
    let stream =
      (* The handle has never been exposed, so [release] has no queued work to drain. *)
      own_created "cu_stream_create_with_priority" status
        ~release:(fun () ->
          let handle = !@stream in
          clean_up epoch "cu_stream_destroy" (fun () -> Cuda.cu_stream_destroy handle))
        (fun () ->
          let args_lifetimes = Atomic.make [] in
          let owner =
            {
              args_lifetimes;
              owned_events = [];
              stream = !@stream;
              keep_ctx_alive;
              epoch;
              capture_baseline = None;
              destroyed = Atomic.make false;
              gate = open_gate ();
            }
          in
          Stdlib.Gc.finalise
            (fun stream ->
              finalize destroy stream;
              keep_alive args_lifetimes)
            owner;
          owner)
    in
    Atomic.incr total_live_streams;
    stream

  let get_context stream =
    check_freed ~func:"Stream.get_context" [ ("stream", stream.destroyed) ];
    let status, context = read_stream_context stream in
    check "cu_stream_get_ctx" status;
    keep_alive stream;
    context

  let get_id stream =
    let open Ctypes in
    let id = allocate ullong Unsigned.ULLong.zero in
    check "cu_stream_get_id"
    @@ with_live_stream ~func:"Stream.get_id" stream (fun handle -> Cuda.cu_stream_get_id handle id);
    Unsigned.UInt64.of_int64 @@ Unsigned.ULLong.to_int64 !@id

  let is_ready stream =
    let status, completed =
      check_completed stream (fun context ->
          with_live_stream ~func:"Stream.is_ready" stream (fun handle ->
              Cuda.cu_stream_query_in handle context))
    in
    match status with
    | CUDA_ERROR_NOT_READY ->
        check "cu_stream_query" CUDA_SUCCESS;
        false
    | e ->
        check "cu_stream_query" e;
        (* We do not destroy delimited events, but any kernel arguments no longer needed. *)
        release_lifetimes ~completed stream;
        true

  let synchronize stream =
    let status, completed =
      check_completed stream (fun context ->
          with_live_stream ~func:"Stream.synchronize" stream (fun handle ->
              Cuda.cu_stream_synchronize_in handle context))
    in
    check "cu_stream_synchronize" status;
    release_stream ~completed stream

  let memcpy_D_to_H_unsafe ~(dst : unit Ctypes.ptr) ~src:(Deviceptr { ptr = src; freed; _ })
      ~size_in_bytes stream =
    check_freed ~func:"Stream.memcpy_D_to_H" [ ("src", freed) ];
    check "cu_memcpy_D_to_H_async"
    @@ with_live_stream ~func:"Stream.memcpy_D_to_H_unsafe" stream
    @@ Cuda.cu_memcpy_D_to_H_async dst src (Unsigned.Size_t.of_int size_in_bytes)

  let memcpy_D_to_H ?host_offset ?length ?src_offset ~dst ~src =
    memcpy_D_to_H_impl ?host_offset ?length ?src_offset ~dst ~src memcpy_D_to_H_unsafe

  let memcpy_D_to_D ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst; freed = dst_freed; _ })
      ~src:(Deviceptr { ptr = src; freed = src_freed; _ }) stream =
    check_freed ~func:"Stream.memcpy_D_to_D" [ ("dst", dst_freed); ("src", src_freed) ];
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_D_to_D_async" in
    let dst = Unsigned.UInt64.add dst (Unsigned.UInt64.of_int dst_offset) in
    let src = Unsigned.UInt64.add src (Unsigned.UInt64.of_int src_offset) in
    check "cu_memcpy_D_to_D_async"
    @@ with_live_stream ~func:"Stream.memcpy_D_to_D" stream
    @@ Cuda.cu_memcpy_D_to_D_async dst src (Unsigned.Size_t.of_int size_in_bytes)

  (** Provide either both [kind] and [length], or just [size_in_bytes]. *)
  let memcpy_peer ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst; freed = dst_freed; _ }) ~dst_ctx
      ~src:(Deviceptr { ptr = src; freed = src_freed; _ }) ~src_ctx stream =
    check_freed ~func:"Stream.memcpy_peer" [ ("dst", dst_freed); ("src", src_freed) ];
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_peer_async" in
    let dst = Unsigned.UInt64.add dst (Unsigned.UInt64.of_int dst_offset) in
    let src = Unsigned.UInt64.add src (Unsigned.UInt64.of_int src_offset) in
    check "cu_memcpy_peer_async"
    @@ with_live_stream ~func:"Stream.memcpy_peer" stream
    @@ Cuda.cu_memcpy_peer_async dst dst_ctx src src_ctx (Unsigned.Size_t.of_int size_in_bytes)

  let memset_d8 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length stream =
    check_freed ~func:"Stream.memset_d8" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d8_async"
    @@ with_live_stream ~func:"Stream.memset_d8" stream
    @@ Cuda.cu_memset_d8_async ptr v (Unsigned.Size_t.of_int length)

  let memset_d16 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length stream =
    check_freed ~func:"Stream.memset_d16" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d16_async"
    @@ with_live_stream ~func:"Stream.memset_d16" stream
    @@ Cuda.cu_memset_d16_async ptr v (Unsigned.Size_t.of_int length)

  let memset_d32 ?(offset = 0) (Deviceptr { ptr; freed; _ }) v ~length stream =
    check_freed ~func:"Stream.memset_d32" [ ("ptr", freed) ];
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    check "cu_memset_d32_async"
    @@ with_live_stream ~func:"Stream.memset_d32" stream
    @@ Cuda.cu_memset_d32_async ptr v (Unsigned.Size_t.of_int length)
end

module Mem_pool = struct
  type t = cu_memory_pool

  let sexp_of_t (pool : t) = sexp_of_voidp @@ Ctypes.to_voidp pool

  let get_default device =
    let open Ctypes in
    let pool = allocate_n cu_memory_pool ~count:1 in
    check "cu_device_get_default_mem_pool" @@ Cuda.cu_device_get_default_mem_pool pool device;
    !@pool

  let get_current device =
    let open Ctypes in
    let pool = allocate_n cu_memory_pool ~count:1 in
    check "cu_device_get_mem_pool" @@ Cuda.cu_device_get_mem_pool pool device;
    !@pool

  type attribute =
    | RELEASE_THRESHOLD
    | RESERVED_MEM_CURRENT
    | RESERVED_MEM_HIGH
    | USED_MEM_CURRENT
    | USED_MEM_HIGH

  let sexp_of_attribute = function
    | RELEASE_THRESHOLD -> Sexplib0.Sexp.Atom "RELEASE_THRESHOLD"
    | RESERVED_MEM_CURRENT -> Sexplib0.Sexp.Atom "RESERVED_MEM_CURRENT"
    | RESERVED_MEM_HIGH -> Sexplib0.Sexp.Atom "RESERVED_MEM_HIGH"
    | USED_MEM_CURRENT -> Sexplib0.Sexp.Atom "USED_MEM_CURRENT"
    | USED_MEM_HIGH -> Sexplib0.Sexp.Atom "USED_MEM_HIGH"

  let cu_of_attribute = function
    | RELEASE_THRESHOLD -> CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    | RESERVED_MEM_CURRENT -> CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT
    | RESERVED_MEM_HIGH -> CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH
    | USED_MEM_CURRENT -> CU_MEMPOOL_ATTR_USED_MEM_CURRENT
    | USED_MEM_HIGH -> CU_MEMPOOL_ATTR_USED_MEM_HIGH

  let get_attribute pool attr =
    let open Ctypes in
    let value = allocate uint64_t Unsigned.UInt64.zero in
    check "cu_mem_pool_get_attribute"
    @@ Cuda.cu_mem_pool_get_attribute pool (cu_of_attribute attr)
         (coerce (ptr uint64_t) (ptr void) value);
    !@value

  let set_release_threshold pool threshold =
    let open Ctypes in
    let value = allocate uint64_t threshold in
    check "cu_mem_pool_set_attribute"
    @@ Cuda.cu_mem_pool_set_attribute pool CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
         (coerce (ptr uint64_t) (ptr void) value);
    ignore (Sys.opaque_identity value)
end

module Event = struct
  type t = cu_event

  let sexp_of_t = sexp_of_cu_event

  let uint_of_cu_event_flags ~blocking_sync ~enable_timing ~interprocess =
    let open Cuda_ffi.Types_generated in
    let open Unsigned.UInt in
    let default = Unsigned.UInt.of_int64 cu_event_default in
    let blocking_sync = if blocking_sync then of_int64 cu_event_blocking_sync else zero in
    let disable_timing = if enable_timing then zero else of_int64 cu_event_disable_timing in
    let interprocess = if interprocess then of_int64 cu_event_interprocess else zero in
    List.fold_left
      (fun flags flag -> Infix.(flags lor flag))
      default
      [ blocking_sync; disable_timing; interprocess ]

  (* [own] makes somebody responsible for destroying the event. The event is destroyed here if [own]
     raises. [epoch] is that of the current context. *)
  let create_event ?(blocking_sync = false) ?(enable_timing = false) ?(interprocess = false) epoch
      own =
    let open Ctypes in
    let event = allocate_n cu_event ~count:1 in
    let status =
      Cuda.cu_event_create event
        (uint_of_cu_event_flags ~blocking_sync ~enable_timing ~interprocess)
    in
    own_created "cu_event_create" status
      ~release:(fun () -> destroy_event epoch !@event)
      (fun () -> own !@event)

  let create ?blocking_sync ?enable_timing ?interprocess () =
    let keep_ctx_alive, epoch = keep_alive_current_context () in
    create_event ?blocking_sync ?enable_timing ?interprocess epoch (fun event ->
        (* The closure is a GC root until [event] is finalized, so the owning context cannot be
           destroyed while the event is alive. *)
        Gc.finalise
          (fun event ->
            finalize (destroy_event epoch) event;
            ignore (Sys.opaque_identity keep_ctx_alive))
          event;
        event)

  let elapsed_time ~start ~end_ =
    let open Ctypes in
    let result = allocate float 0.0 in
    check "cu_event_elapsed_time" @@ Cuda.cu_event_elapsed_time result start end_;
    !@result

  let query = query_event

  let record ?(external_ = false) event stream =
    let open Cuda_ffi.Types_generated in
    let flags =
      Unsigned.UInt.of_int64
      @@ if external_ then cu_event_record_external else cu_event_record_default
    in
    check "cu_event_record_with_flags"
    @@ with_live_stream ~func:"Event.record" stream (fun handle ->
        Cuda.cu_event_record_with_flags event handle flags)

  let synchronize event = check "cu_event_synchronize" @@ Cuda.cu_event_synchronize event

  let wait ?(external_ = false) stream event =
    let open Cuda_ffi.Types_generated in
    let flags =
      Unsigned.UInt.of_int64 @@ if external_ then cu_event_wait_external else cu_event_wait_default
    in
    check "cu_stream_wait_event"
    @@ with_live_stream ~func:"Event.wait" stream (fun handle ->
        Cuda.cu_stream_wait_event handle event flags)
end

module Delimited_event = struct
  type t = delimited_event

  let sexp_of_t = sexp_of_delimited_event

  let query event =
    is_released event
    ||
    let finished = Event.query event.event in
    (* The event keeps its stream alive, whose finalizer would destroy it. *)
    keep_alive event;
    finished

  let record ?blocking_sync ?interprocess ?external_ stream =
    check_freed ~func:"Delimited_event.record" [ ("stream", stream.destroyed) ];
    let keep_ctx_alive, epoch = keep_alive_current_context () in
    Event.create_event ?blocking_sync ~enable_timing:false ?interprocess epoch (fun event ->
        (* The creation hook can reset the context, which destroys the event. *)
        check_freed ~func:"Delimited_event.record" [ ("event", epoch.ended) ];
        Event.record ?external_ event stream;
        (* The recording hook can destroy the stream, which then no longer releases its events. *)
        check_freed ~func:"Delimited_event.record" [ ("stream", stream.destroyed) ];
        let owner = Some (Remember (stream, keep_ctx_alive)) in
        let result = { event; epoch; is_released = false; owner } in
        stream.owned_events <- result :: stream.owned_events;
        result)

  let synchronize event =
    if not (is_released event) then Event.synchronize event.event;
    release_event event

  let wait ?external_ stream event =
    if not (is_released event) then (
      Event.wait ?external_ stream event.event;
      keep_alive event)

  let is_released = is_released
end

module Graph = struct
  type t =
    | Graph of {
        graph : cu_graph;
        epoch : epoch; (* Of the context of the captured stream. *)
        destroyed : atomic_bool;
        captured_lifetimes : lifetime list;
            (* The [args_lifetimes] records of the operations captured into this graph (kernels
               retaining their modules, kernel parameters, device pointers): graph nodes reference
               them on every replay, so their retention moves from the capture stream — where a
               synchronize would release them — onto the graph and, via [instantiate], onto the
               executable graph. *)
      }

  type exec =
    | Exec of {
        exec : cu_graph_exec;
        epoch : epoch;
        destroyed : atomic_bool;
        captured_lifetimes : lifetime list;
      }

  let sexp_of_cu_graph (graph : cu_graph) = sexp_of_voidp @@ Ctypes.to_voidp graph
  let sexp_of_cu_graph_exec (exec : cu_graph_exec) = sexp_of_voidp @@ Ctypes.to_voidp exec

  let sexp_of_t (Graph { graph; destroyed; _ }) =
    Sexplib0.Sexp.List
      [
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "graph"; sexp_of_cu_graph graph ];
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "destroyed"; sexp_of_atomic_bool destroyed ];
      ]

  let sexp_of_exec (Exec { exec; destroyed; _ }) =
    Sexplib0.Sexp.List
      [
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "exec"; sexp_of_cu_graph_exec exec ];
        Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "destroyed"; sexp_of_atomic_bool destroyed ];
      ]

  type capture_mode = GLOBAL | THREAD_LOCAL | RELAXED

  let sexp_of_capture_mode = function
    | GLOBAL -> Sexplib0.Sexp.Atom "GLOBAL"
    | THREAD_LOCAL -> Sexplib0.Sexp.Atom "THREAD_LOCAL"
    | RELAXED -> Sexplib0.Sexp.Atom "RELAXED"

  let cu_of_capture_mode = function
    | GLOBAL -> CU_STREAM_CAPTURE_MODE_GLOBAL
    | THREAD_LOCAL -> CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    | RELAXED -> CU_STREAM_CAPTURE_MODE_RELAXED

  let begin_capture ?(mode = GLOBAL) stream =
    let baseline = Atomic.get next_serial in
    let status =
      with_live_stream ~func:"Graph.begin_capture" stream (fun handle ->
          Cuda.cu_stream_begin_capture handle (cu_of_capture_mode mode))
    in
    (* Before the hook, whose launches on [stream] are captured too. *)
    if is_success status then stream.capture_baseline <- Some baseline;
    check "cu_stream_begin_capture" status

  let destroy (Graph { graph; epoch; destroyed; _ }) =
    if Atomic.compare_and_set destroyed false true then
      clean_up epoch "cu_graph_destroy" (fun () -> Cuda.cu_graph_destroy graph)

  let end_capture stream =
    let open Ctypes in
    let baseline = Option.value stream.capture_baseline ~default:0 in
    stream.capture_baseline <- None;
    (* Read before the hook runs: it can synchronize the stream, which drops these records. *)
    let captured_lifetimes =
      List.filter_map
        (fun { serial; value; _ } -> if serial >= baseline then Some value else None)
        (Atomic.get stream.args_lifetimes)
    in
    let keep_ctx_alive, _ = keep_alive_current_context () in
    let epoch = stream.epoch in
    let graph = allocate_n cu_graph ~count:1 in
    let status =
      with_live_stream ~func:"Graph.end_capture" stream (fun handle ->
          Cuda.cu_stream_end_capture handle graph)
    in
    own_created "cu_stream_end_capture" status
      ~release:(fun () ->
        let graph = !@graph in
        clean_up epoch "cu_graph_destroy" (fun () -> Cuda.cu_graph_destroy graph))
      (fun () ->
        let result =
          Graph { graph = !@graph; epoch; destroyed = Atomic.make false; captured_lifetimes }
        in
        (* The closure is a GC root until [result] is finalized, so the owning context cannot be
           destroyed while the graph is alive. *)
        Gc.finalise
          (fun graph ->
            finalize destroy graph;
            ignore (Sys.opaque_identity keep_ctx_alive))
          result;
        result)

  let exec_destroy (Exec { exec; epoch; destroyed; _ }) =
    if Atomic.compare_and_set destroyed false true then
      clean_up epoch "cu_graph_exec_destroy" (fun () -> Cuda.cu_graph_exec_destroy exec)

  let instantiate (Graph { graph; epoch; destroyed; captured_lifetimes }) =
    check_freed ~func:"Graph.instantiate" [ ("graph", destroyed) ];
    let open Ctypes in
    let exec = allocate_n cu_graph_exec ~count:1 in
    let keep_ctx_alive, _ = keep_alive_current_context () in
    let status = Cuda.cu_graph_instantiate_with_flags exec graph Unsigned.ULLong.zero in
    own_created "cu_graph_instantiate_with_flags" status
      ~release:(fun () ->
        let exec = !@exec in
        clean_up epoch "cu_graph_exec_destroy" (fun () -> Cuda.cu_graph_exec_destroy exec))
      (fun () ->
        let result =
          Exec { exec = !@exec; epoch; destroyed = Atomic.make false; captured_lifetimes }
        in
        Gc.finalise
          (fun exec ->
            finalize exec_destroy exec;
            ignore (Sys.opaque_identity keep_ctx_alive))
          result;
        result)

  let launch (Exec { exec; destroyed; _ } as exec_value) stream =
    check_freed ~func:"Graph.launch" [ ("exec", destroyed) ];
    let status, context =
      in_current_context stream (fun context ->
          with_live_stream ~func:"Graph.launch" stream (fun handle ->
              Cuda.cu_graph_launch_in exec handle context))
    in
    (* Retaining [exec_value] until the stream synchronizes (mirroring [Stream.launch_kernel]'s
       argument retention) keeps the GC finalizer from destroying the executable graph — and,
       through it, the captured operations' resources — while the launch is still pending. *)
    check_launch "cu_graph_launch" status ~context stream exec_value

  type mem_attribute = USED_MEM_CURRENT | USED_MEM_HIGH | RESERVED_MEM_CURRENT | RESERVED_MEM_HIGH

  let sexp_of_mem_attribute = function
    | USED_MEM_CURRENT -> Sexplib0.Sexp.Atom "USED_MEM_CURRENT"
    | USED_MEM_HIGH -> Sexplib0.Sexp.Atom "USED_MEM_HIGH"
    | RESERVED_MEM_CURRENT -> Sexplib0.Sexp.Atom "RESERVED_MEM_CURRENT"
    | RESERVED_MEM_HIGH -> Sexplib0.Sexp.Atom "RESERVED_MEM_HIGH"

  let cu_of_mem_attribute = function
    | USED_MEM_CURRENT -> CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT
    | USED_MEM_HIGH -> CU_GRAPH_MEM_ATTR_USED_MEM_HIGH
    | RESERVED_MEM_CURRENT -> CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT
    | RESERVED_MEM_HIGH -> CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH

  let get_mem_attribute device attr =
    let open Ctypes in
    let value = allocate uint64_t Unsigned.UInt64.zero in
    check "cu_device_get_graph_mem_attribute"
    @@ Cuda.cu_device_get_graph_mem_attribute device (cu_of_mem_attribute attr)
         (coerce (ptr uint64_t) (ptr void) value);
    !@value
end
