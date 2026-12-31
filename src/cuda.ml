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
let quietly cleanup value = try cleanup value with _ -> ()

(* The captures that [Graph.begin_capture] started and that have not ended, on any thread and in any
   mode, plus the attempts to start one that the driver has not answered: the sum of the [captures]
   of all streams. Captures started by other code are unknown here. *)
let open_captures = Atomic.make 0

(* For [Gc.finalise]: releases a value by [cleanup]. [keep] stays reachable until that is done, such
   as the context that the release needs.

   During a capture the driver refuses to unload a module, to free memory, and to synchronize a
   stream or destroy an executable graph, which mostly invalidates the capture too. It refuses to
   free memory of the default stream whichever thread is capturing in whichever mode, and memory
   that a capturing stream allocated before the capture. So while any capture is open, this leaves
   the value to a later collection, unless it is [exempt].

   It does not queue the release: another finalizer can have made the value reachable again, and the
   program can then use it as before. And since the release runs in a finalizer, no other finalizer
   of the domain can begin a capture in the middle of it: OCaml does not nest them. *)
let rec finalize ?(exempt = fun _ -> false) ~keep cleanup value =
  if Atomic.get open_captures = 0 || exempt value then quietly cleanup value
  else Stdlib.Gc.finalise (finalize ~exempt ~keep cleanup) value;
  ignore (Sys.opaque_identity keep)

(* For a cleanup whose every step must run: [steps] passes each to its argument, which catches what
   the step raises. The first exception is raised once all are done. *)
let attempt_all steps =
  let first_error = ref None in
  steps (fun step ->
      try step ()
      with exn ->
        if !first_error = None then first_error := Some (exn, Printexc.get_raw_backtrace ()));
  match !first_error with None -> () | Some (exn, bt) -> Printexc.raise_with_backtrace exn bt

(* Whether the driver has written a handle there. An address on the device has 64 bits, as a pointer
   has on every platform of CUDA. *)
let is_made handle =
  let written = Ctypes.(!@(from_voidp uint64_t (to_voidp handle))) in
  not (Unsigned.UInt64.equal written Unsigned.UInt64.zero)

(* For a constructor: [make] makes the driver call, runs its hook, wraps the handle and registers
   its finalizer. Until [make] returns nobody else can release what the driver created, so any
   exception before that releases it here, and still reaches the caller when [release] fails or its
   hook raises too.

   The driver writes to [handle], which must be null before. The handle tells whether there is
   anything to release, since the status can be lost: the binding allocates it after the driver
   call, where a finalizer can raise already. After a refusal the handle is null: see
   cuda_ffi/cudajit_origin.h.

   [make] looks the context up, and so keeps it alive through [release]: the hook can drop the
   caller's last reference to it. *)
let make_or_release handle ~release make =
  try make ()
  with exn ->
    let bt = Printexc.get_raw_backtrace () in
    if is_made handle then quietly release ();
    ignore (Sys.opaque_identity make : unit -> _);
    Printexc.raise_with_backtrace exn bt

(* When and in which context the driver made something: see cuda_ffi/cudajit_origin.h.
   [Device.primary_ctx_reset] ends the origins of what it destroys. The driver must not be asked to
   clean that up again, since it can have reused the addresses. *)
type origin = Unsigned.uint64 Ctypes.ptr

let new_origin () : origin =
  Ctypes.(CArray.start (CArray.make uint64_t ~initial:Unsigned.UInt64.zero 2))

(* For what no reset destroys. *)
let endless = new_origin ()

let context_address (origin : origin) =
  Int64.to_nativeint @@ Unsigned.UInt64.to_int64 (Ctypes.( !@ ) origin)

(* Waits for a reset in progress, as every clean-up does. *)
let is_ended origin = Cuda.ended origin <> 0

(* Whether the status of a clean-up tells that there was no driver call, since the origin has ended.
   That is for good, so a clean-up can rely on it, and on [is_ended] being true. It must not rely on
   [is_ended] being false: a reset can come before what follows.

   This does not allocate, as [unless_ended] does. At any allocation another finalizer can raise, so
   none may come between a driver call and what depends on its outcome: the matching call, or the
   note that a value is released. *)
let is_skipped = function
  | CUDA_ERROR_UNCATEGORIZED 0x10000L (* CUDAJIT_ENDED *) -> true
  | _ -> false

let is_refused status = not (is_success status || is_skipped status)

(* For the [release] of [make_or_release], if the driver refuses that during a capture. [attempt]
   makes the driver call, and returns whether the driver refused it and a function that lets the
   hook hear of it. The value stays owned after a refusal: a capture can have begun since the test
   here, in a finalizer.

   The retry is left to a finalizer, where no other one can begin a capture before the driver call.
   So what the driver answers then is final. *)
let roll_back ~keep attempt value =
  let later () =
    let release value =
      let _refused, report = attempt value in
      report ()
    in
    Stdlib.Gc.finalise (finalize ~keep release) value
  in
  if Atomic.get open_captures > 0 then later ()
  else
    let refused, report = attempt value in
    (* Before the hook, which can raise. *)
    if refused then later ();
    report ()

let unless_ended status = if is_skipped status then None else Some status
let clean_up message status = if not (is_skipped status) then check message status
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
      origin : origin;
          (* [endless] for memory from [Stream.mem_alloc]. CUDA documents that it belongs to no
             context, and driver 620.70 indeed keeps it allocated over a reset. *)
      made_in : origin;
          (* The context whose default stream frees the memory on [no_stream]. Unlike [origin], a
             reset can end it for memory from [Stream.mem_alloc] too. *)
    }

let sexp_of_deviceptr (Deviceptr { ptr; freed; _ }) =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "ptr"; sexp_of_memptr ptr ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "freed"; sexp_of_atomic_bool freed ];
    ]

(* TODO: check if cuda detects use-after-free, if not consider adding *_safe function variants that
   check the [freed] field. *)

(* Lets go of what streams retain for the work that a reset has ended. Set where they are
   defined. *)
let release_ended_work : (unit -> unit) ref = ref ignore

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
    let statuses = Ctypes.CArray.make Cuda_ffi.Types_generated.cu_result ~initial:CUDA_SUCCESS 3 in
    (* What has ended stays so, so an interrupted sweep can start again. *)
    let rec sweep () =
      match !release_ended_work () with
      | () -> ()
      | exception exn ->
          (try sweep () with _ -> ());
          raise exn
    in
    Cuda.reset_primary_ctx device (Ctypes.CArray.start statuses);
    sweep ();
    let status = Ctypes.CArray.get statuses in
    let retained = status 0 in
    if not (is_success retained) then check "cu_device_primary_ctx_retain" retained
    else
      attempt_all (fun attempt ->
          List.iteri
            (fun i message -> attempt (fun () -> check message (status i)))
            [
              "cu_device_primary_ctx_retain";
              "cu_device_primary_ctx_reset";
              "cu_device_primary_ctx_release";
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
  origin : origin;
  state : unit Ctypes.ptr;
      (* Whether the event is released, with the lock that makes one step of testing this and the
         driver call: see [cudajit_event_state]. *)
  owner : lifetime option Atomic.t;
      (* The stream the event was recorded on, until the event is released: that stream's finalizer
         destroys [event], which must not happen during a driver call on an event the user kept. And
         the context, which [no_stream] does not retain: its last release would destroy [event].
         Atomic, so that whoever reads that there is none will also find the event released. *)
}

let new_event_state () =
  let size = Unsigned.Size_t.to_int (Cuda.event_state_size ()) in
  let state = Ctypes.(to_voidp (allocate_n char ~count:size)) in
  Cuda.init_event_state state;
  state

(* Every driver call on a delimited event goes through this. The event stays reachable until the
   call returns, which uses the memory of [state] and the context that the event retains. *)
let on_event (event : delimited_event) call =
  let result = call event.event event.state event.origin in
  ignore (Sys.opaque_identity event);
  result

(* Whether the driver no longer has the event, which can also be due to a reset. This is for
   good. *)
let is_released event =
  on_event event (fun _ state origin -> Cuda.event_is_released state origin) <> 0

let sexp_of_delimited_event ({ event; origin = _; state = _; owner = _ } as delimited) =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "event"; sexp_of_cu_event event ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "is_released"; sexp_of_bool (is_released delimited) ];
    ]

let destroy_event origin event = clean_up "cu_event_destroy" (Cuda.cu_event_destroy_of event origin)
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
  closed : int Ctypes.ptr;
      (* Whether [Stream.destroy] has begun to drain and destroy the stream, so that its handle can
         be dead. The driver call of a free tests this in the same step, and is deferred then. *)
  deferred_frees : deferred_frees Atomic.t;
      (* [Stream.destroy] takes the list after synchronization, leaving its outcome for later
         frees. *)
}

let open_gate () = { closed = Ctypes.(allocate int 0); deferred_frees = Atomic.make (Deferred []) }

(* What a launch uses. *)
type launch_record = { launched_in : origin; serial : int; value : lifetime }

type stream = {
  args_lifetimes : (launch_record list Atomic.t[@sexp.opaque]);
      (* What the queued work uses. The finalizer of the stream holds this too: OCaml can otherwise
         finalize the arguments before the stream, when one collection finds them all, and only the
         stream's finalizer waits for the work. Nothing in it may hold the stream. *)
  owned_events : delimited_event list Atomic.t;
  stream : cu_stream;
  keep_ctx_alive : cu_context option;
      (* Retains the OCaml value whose finalizer destroys the owning context (see
         [register_context]), so the context cannot be finalized while this stream is alive. *)
  origin : origin; (* [endless] for [no_stream], which belongs to no context. *)
  mutable capture_baseline : int option;
      (* The next launch's serial number as of [Graph.begin_capture]: the records in
         [args_lifetimes] from it on are the operations captured into the graph, and
         [Graph.end_capture] moves their retention onto the graph value (a stream synchronize must
         not release resources a graph replay still needs). *)
  captures : int Atomic.t;
      (* How many of [open_captures] are on this stream. A stream that joined another one's capture
         through an event has none. *)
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
      origin = _;
      capture_baseline = _;
      captures = _;
      destroyed;
      gate = _;
    } =
  Sexplib0.Sexp.List
    [
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "args_lifetimes"; Sexplib0.Sexp.Atom "<opaque>" ];
      Sexplib0.Sexp.List
        [
          Sexplib0.Sexp.Atom "owned_events";
          sexp_of_list sexp_of_delimited_event (Atomic.get owned_events);
        ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "stream"; sexp_of_cu_stream stream ];
      Sexplib0.Sexp.List [ Sexplib0.Sexp.Atom "destroyed"; sexp_of_atomic_bool destroyed ];
    ]

(* To the compiler, flambda included, this is a use of [value] with unknown effects, which it
   neither removes nor moves before an earlier call. *)
let keep_alive value = ignore (Sys.opaque_identity value)

(* Keeps [needed] alive until [value] is unreachable for good. The closure of a [Gc.finalise] would
   be gone after the first finalization, even if another finalizer stored [value]. *)
let retain_for value needed = Gc.finalise_last (fun () -> keep_alive needed) value
let freed_flags args = List.map (fun (arg, Deviceptr { freed; _ }) -> (arg, freed)) args

(* Makes a driver call on the addresses of device pointers that have not been freed, given with the
   names of their arguments. They stay reachable until the call returns, so their finalizers cannot
   free the memory on the caller's last use: at any allocation after an address is read, the driver
   could otherwise get one that is free, or belongs to another allocation already.

   At an allocation of [call], a finalizer's hook can free the memory that has just been checked. So
   convert the arguments of the driver call before this. Boundary: the generated binding can run a
   finalizer at its entry even without an allocation, for example when another domain asked for a
   collection.

   Every operation on a [deviceptr] goes through this or [with_live_memory_on], except for the
   frees, which mark the pointer first, so that its finalizer does nothing. *)
let with_live_memory ~func args call =
  check_freed ~func (freed_flags args);
  let status = call () in
  keep_alive args;
  status

(* Makes a driver call on the raw handle of a stream that has not been destroyed: passing a
   destroyed handle to the driver is undefined behavior (the handle value may have been reused for a
   new stream). The stream stays reachable until the call returns, so its finalizer cannot destroy
   the handle on the caller's last use. A live allocation of the stream does not prevent that.

   At an allocation of [call], a finalizer's hook can destroy the stream that has just been checked.
   So convert the arguments of the driver call before this. *)
let with_live_stream ~func stream call =
  check_freed ~func [ ("stream", stream.destroyed) ];
  let status = call stream.stream in
  keep_alive stream;
  status

(* The status of a driver call that tested the [closed] flags of [args] itself, right before it used
   their handles: see [cudajit_is_closed]. A flag is closed only after the value was marked as
   destroyed, so if there was no driver call then this raises, before anybody can take the status
   for the driver's. *)
let unless_closed ~func args status =
  (match status with
  | CUDA_ERROR_UNCATEGORIZED 0x10001L (* CUDAJIT_CLOSED *) -> check_freed ~func args
  | _ -> ());
  status

(* [with_live_memory] and [with_live_stream] by one check: a second one would allocate after the
   first. [call] may test the stream's gate itself. *)
let with_live_memory_on stream ~func args call =
  let args_freed = freed_flags args @ [ ("stream", stream.destroyed) ] in
  check_freed ~func args_freed;
  let status = call stream.stream in
  keep_alive args;
  keep_alive stream;
  unless_closed ~func args_freed status

(* Makes the driver calls of [call] with the context of [origin] current, then makes the caller's
   context current again. Returns the status of the push, unless the origin has ended, and if the
   push succeeded what [call] returned and the status of the pop. [call] must leave the hook to the
   caller of this function: it can change the current context, so running it between the calls could
   make them in the wrong context or pop the caller's.

   Boundary: the finalizer of an unrelated value can still run between the calls, hook included. *)
let with_context origin call =
  let popped = Ctypes.allocate_n cu_context ~count:1 in
  let pushed = Cuda.cu_ctx_push_current_of origin in
  if not (is_success pushed) then (unless_ended pushed, None)
  else
    match call () with
    | result ->
        let restored = Cuda.cu_ctx_pop_current popped in
        (Some pushed, Some (result, restored))
    | exception exn ->
        ignore (Cuda.cu_ctx_pop_current popped : result);
        raise exn

(* The answer of a query of an event, from its status. *)
let check_event_query = function
  | CUDA_SUCCESS ->
      check "cu_event_query" CUDA_SUCCESS;
      true
  | CUDA_ERROR_NOT_READY ->
      check "cu_event_query" CUDA_SUCCESS;
      false
  | error ->
      check "cu_event_query" error;
      false

(* Returns the status of the driver call, if the event needed one. The hook has yet to hear of
   it. *)
let destroy_unreleased event =
  let status = on_event event Cuda.cu_event_destroy_unreleased in
  if is_success status || is_skipped status then Atomic.set event.owner None;
  unless_ended status

let release_event event = Option.iter (check "cu_event_destroy") (destroy_unreleased event)

(* Numbers the launches of the process. A number is taken after the driver accepted the launch, so a
   driver call that starts later covers it. *)
let next_serial = Atomic.make 0

(* Atomic, since a finalizer or its hook can use the same stream at any allocation. *)
let rec add_to list item =
  let old = Atomic.get list in
  if not (Atomic.compare_and_set list old (item :: old)) then add_to list item

let rec retain_only pending list =
  let old = Atomic.get list in
  if not (Atomic.compare_and_set list old (List.filter pending old)) then retain_only pending list

let drop_ended lifetimes = retain_only (fun record -> not (is_ended record.launched_in)) lifetimes

let remember ~origin lifetimes value =
  let record =
    { launched_in = origin; serial = Atomic.fetch_and_add next_serial 1; value = Remember value }
  in
  add_to lifetimes record;
  (* A reset since the launch has not seen the record. *)
  if is_ended origin then drop_ended lifetimes

(* Retains [value] for a launch that the driver accepted. The hook only runs afterwards: it can
   raise, and the caller can then drop [value] while the work is queued. *)
let check_launch message status ~origin stream value =
  if is_success status then remember ~origin stream.args_lifetimes value;
  check message status

(* What a check of a stream's completion covers: the launches before [before], in the context of
   [checked_in], and [events]. None of it can be read after the check: its hook can launch again,
   record another event, or change the current context. *)
type completed = { checked_in : origin; before : int; events : delimited_event list }

(* Lets go of what the completed launches use. Each record says by itself whether it is covered, so
   it does not matter what a check inside this one's hook has let go already. *)
let release_lifetimes ~completed stream =
  let context = context_address completed.checked_in in
  retain_only
    (fun { launched_in; serial; _ } ->
      serial >= completed.before || not (Nativeint.equal context (context_address launched_in)))
    stream.args_lifetimes

(* No driver call. Only an event without an owner leaves the list, so that a value which the user
   keeps does not retain the stream. Its release can have missed that, by an exception right after
   the driver call, and a reset does not see to it. *)
let forget_released stream =
  List.iter
    (fun (event : delimited_event) -> if is_released event then Atomic.set event.owner None)
    (Atomic.get stream.owned_events);
  retain_only
    (fun (event : delimited_event) -> Option.is_some (Atomic.get event.owner))
    stream.owned_events

let no_stream =
  {
    args_lifetimes = Atomic.make [];
    owned_events = Atomic.make [];
    stream = Ctypes.(coerce (ptr void) cu_stream null);
    keep_ctx_alive = None;
    origin = endless;
    capture_baseline = None;
    captures = Atomic.make 0;
    destroyed = Atomic.make false;
    gate = open_gate ();
  }

(* Before the driver call that begins a capture, after which a finalizer can already do harm. In
   this order [open_captures] is never too low, whatever a finalizer takes off in between. *)
let count_capture stream =
  Atomic.incr open_captures;
  Atomic.incr stream.captures

(* [Atomic.fetch_and_add] allocates in OCaml 5.5, so it could raise instead of changing the count.
   This can raise only before that: on entry, or when another domain made it try again. *)
let take_off_open captures =
  while
    let open_ = Atomic.get open_captures in
    not (Atomic.compare_and_set open_captures open_ (open_ - captures))
  do
    ()
  done

(* For captures that are off the count of their stream already. If they stayed on this one, no
   finalizer would release anything anymore. So an exception waits until they are off. *)
let discount_open captures =
  try take_off_open captures
  with exn ->
    take_off_open captures;
    raise exn

(* Take one capture of the stream, or all of them, off the count. Whoever takes a capture off
   [captures] takes it off [open_captures], so none is taken off twice when a finalizer or another
   thread destroys the stream while its capture is being ended.

   An exception can come before the capture is off or after that. [counted] tells which: the stream
   can have another capture by then, which must stay on the count. *)
let discount_capture ?(counted = ref true) stream =
  let again = ref !counted in
  while !again do
    let captures = Atomic.get stream.captures in
    if captures = 0 then again := false
    else if Atomic.compare_and_set stream.captures captures (captures - 1) then (
      counted := false;
      again := false;
      discount_open 1)
  done

let discount_captures stream = discount_open (Atomic.exchange stream.captures 0)

let same_context origin (event : delimited_event) =
  Nativeint.equal (context_address origin) (context_address event.origin)

(* Destroys the events in their own contexts, since CUDA does not document that [cuEventDestroy]
   works in another one. *)
let rec destroy_events ~report stream = function
  | [] -> ()
  | (event : delimited_event) :: _ as events ->
      let here, elsewhere = List.partition (same_context event.origin) events in
      let pushed, released =
        with_context event.origin (fun () -> List.filter_map destroy_unreleased here)
      in
      forget_released stream;
      report "cu_ctx_push_current" pushed;
      Option.iter
        (fun (destroyed, restored) ->
          List.iter (fun status -> report "cu_event_destroy" (Some status)) destroyed;
          report "cu_ctx_pop_current" (Some restored))
        released;
      destroy_events ~report stream elsewhere

(* Those of the events whose work is finished. An error of the query is no failure of the caller's
   check, so the hook hears of it but nothing is raised, and the event stays. *)
let finished ~attempt events =
  let queried =
    List.filter_map
      (fun (event : delimited_event) ->
        let status = on_event event Cuda.cu_event_query_unreleased in
        Option.map (fun status -> (event, status)) (unless_ended status))
      events
  in
  List.iter
    (fun (_, status) ->
      attempt (fun () ->
          call_hook "cu_event_query"
            (match status with CUDA_ERROR_NOT_READY -> CUDA_SUCCESS | status -> status)))
    queried;
  List.filter_map (fun (event, status) -> if is_success status then Some event else None) queried

(* [completed] says nothing about the events of other contexts, which [no_stream] can have. Such an
   event is released once its own work is finished, since nobody may ever check its context again,
   and the event keeps that alive.

   The driver must not get the stream's handle here: a hook can have destroyed the stream since the
   check, and [Stream.destroy] calls this too, on a stream already marked as destroyed. The origins
   of the events name their contexts.

   Every call is reported even if the hook raises or the driver refuses one, and the first exception
   is raised at the end. An event that was not destroyed stays with the stream, for the next
   synchronization. *)
let release_stream ~completed stream =
  release_lifetimes ~completed stream;
  forget_released stream;
  (* A released event no longer retains its context, which must outlive the pushes and pops. Read
     before the test whether the event is released: another thread can release it in between. *)
  let owners =
    List.map (fun (event : delimited_event) -> Atomic.get event.owner) completed.events
  in
  let covered, others =
    List.filter (fun event -> not (is_released event)) completed.events
    |> List.partition (same_context completed.checked_in)
  in
  attempt_all (fun attempt ->
      let report message = Option.iter (fun status -> attempt (fun () -> check message status)) in
      destroy_events ~report stream covered;
      destroy_events ~report stream (finished ~attempt others);
      keep_alive owners)

(* What the launches of streams use that the driver refused to synchronize when they were destroyed.
   Nothing tells when the device is done with it, short of a reset. *)
let undrained_lifetimes : launch_record list Atomic.t = Atomic.make []

(* Values by the address of their context. The entries are weak, so this does not keep the values
   alive. Finalizers never touch it (cleared weak pointers are pruned on registration), so they
   cannot corrupt it by interleaving with an in-progress update. *)
type 'a registry = (nativeint * 'a Weak.t) list Atomic.t

(* Returns the entry of the value. *)
let register (registry : 'a registry) context value =
  let weak = Weak.create 1 in
  Weak.set weak 0 (Some value);
  let rec loop () =
    let old_entries = Atomic.get registry in
    let entries = (context, weak) :: List.filter (fun (_, w) -> Weak.check w 0) old_entries in
    if not (Atomic.compare_and_set registry old_entries entries) then loop ()
  in
  loop ();
  weak

(* For a reset to find them. Otherwise a delimited event would retain its stream, and the stream
   what its launches use, for as long as the program keeps the event. *)
let live_streams : stream registry = Atomic.make []

let () =
  release_ended_work :=
    fun () ->
      let release stream =
        drop_ended stream.args_lifetimes;
        forget_released stream
      in
      drop_ended undrained_lifetimes;
      release no_stream;
      List.iter
        (fun (_, weak) ->
          match Weak.get weak 0 with
          | Some stream when is_ended stream.origin ->
              discount_captures stream;
              release stream
          | _ -> ())
        (Atomic.get live_streams)

(* Contexts created by this library are destroyed by a [Gc.finalise] finalizer attached to the
   specific OCaml value returned by [Context.create] / [Context.get_primary]. Dependent resources
   (streams, events, modules) must keep that exact value reachable: [Gc.finalise] guarantees a value
   referenced by a live (or not-yet-finalized) value is not finalized before it, so retention
   ensures [cuCtxDestroy] cannot invalidate child handles that still have their own finalizers
   pending. The driver only yields a raw address that does not carry the finalizer, so this registry
   maps those back to the registered values.

   Context finalizers use [Gc.finalise_last], not [Gc.finalise]: a [Gc.finalise] value is
   resurrected for its finalizer, and since OCaml (at least up to 5.3) does not clear weak pointers
   to resurrected values, a lookup here could hand out a wrapper whose finalizer has already
   released the context. With [finalise_last], the weak pointers are cleared before the finalizer
   runs. It also orders the release after the finalizers of dependent resources that reference the
   context: while such a resource is resurrected for its own finalizer, the context stays
   reachable. *)
let live_contexts : cu_context registry = Atomic.make []

(* For each lookup in progress, the contexts registered since it began. Only the lookup keeps that
   list alive, so an exception that ends it leaves nothing to clean up. *)
let lookups : cu_context list Atomic.t registry = Atomic.make []

(* [Context.get_primary] calls this only once the finalizer is attached. Its wrappers share one
   address, so one whose reference was given back after an exception would be found instead of one
   that still retains the context.

   [Context.create] calls it before the finalizer is attached, where an exception still destroys the
   context, since the driver has made that current. No other wrapper has its address. *)
let register_context (ctx : cu_context) =
  let address = Ctypes.raw_address_of_ptr @@ Ctypes.to_voidp ctx in
  ignore (register live_contexts address ctx : cu_context Weak.t);
  (* In this order: a lookup that begins in between finds the context above. *)
  List.iter
    (fun (_, weak) -> Option.iter (fun registered -> add_to registered ctx) (Weak.get weak 0))
    (Atomic.get lookups)

(* For a constructor to find the OCaml value that carries the finalizer of the context which its
   driver call used. Only that call tells which one, so until the search none may be finalized:
   neither those of the beginning nor those that a hook registers until then. *)
type lookup = {
  made_in : origin; (* For the driver call to write. *)
  finish : unit -> unit; (* The contexts are retained as long as this can be called. *)
}

let begin_lookup () =
  let registered = Atomic.make [] in
  let entry = register lookups 0n registered in
  let retained = List.filter_map (fun (_, weak) -> Weak.get weak 0) (Atomic.get live_contexts) in
  let finish () =
    keep_alive retained;
    keep_alive registered;
    (* The next lookup drops the entry. *)
    Weak.set entry 0 None
  in
  { made_in = new_origin (); finish }

(* The value, if this library created the context and the value is still reachable. For [make] of
   [make_or_release]: it allocates, and what the driver made has no owner before that. *)
let find_context lookup =
  let context = context_address lookup.made_in in
  (* The same address can be registered more than once (e.g. two [Context.get_primary] calls for the
     same device), so skip entries whose weak pointer has been cleared: a dead newer wrapper must
     not shadow a live older one. *)
  let owner =
    List.find_map
      (fun (k, weak) -> if Nativeint.equal k context then Weak.get weak 0 else None)
      (Atomic.get live_contexts)
  in
  lookup.finish ();
  owner

(* Makes a launch or a check on [stream] by a driver call that also writes its origin, and returns
   that as in [launch_record]. *)
let in_current_context stream call =
  let origin = new_origin () in
  let status = call origin in
  (status, if stream != no_stream then stream.origin else origin)

(* Makes a check on [stream] in the same way, and returns what it covers. *)
let check_completed stream call =
  let before = Atomic.get next_serial and events = Atomic.get stream.owned_events in
  let status, origin = in_current_context stream call in
  (status, { checked_in = origin; before; events })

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

  let destroy ctx = check "cu_ctx_destroy" @@ Cuda.cu_ctx_destroy ctx

  let create (flags : flags) device =
    let open Ctypes in
    let created = allocate_n cu_context ~count:1 in
    let open Unsigned.UInt in
    let flags = List.fold_left (fun flags flag -> Infix.(flags lor uint_of_flag flag)) zero flags in
    let owned = ref None in
    let release () =
      match !owned with
      | Some ctx ->
          (* What the hook has made can still use the context. So this only takes it off the
             caller's stack, and leaves its destruction to the finalizer. *)
          quietly (fun () -> clean_up "cu_ctx_pop_current" (Cuda.cu_ctx_pop_current_if ctx)) ();
          keep_alive ctx
      | None -> destroy !@created
    in
    (* Unlike the other constructors, this attaches the finalizer before the hook runs: what the
       hook makes while the context is current has to find [ctx] to retain it. Boundary: what an
       unrelated finalizer makes between the driver call and [register_context] does not find it. *)
    make_or_release created ~release (fun () ->
        let status = Cuda.cu_ctx_create created flags device in
        if is_success status then (
          let ctx = !@created in
          register_context ctx;
          (* [finalise_last], with a closure that does not capture [ctx]: see [register_context].
             This does not wait for the end of a capture, since the driver allows it then. *)
          let addr = raw_address_of_ptr @@ to_voidp ctx in
          let finalizer =
            quietly (fun () -> destroy @@ coerce (ptr void) cu_context @@ ptr_of_raw_address addr)
          in
          (* No allocation from the finalizer on: an exception in between would destroy twice. *)
          let result = Some ctx in
          Stdlib.Gc.finalise_last finalizer ctx;
          owned := result);
        check "cu_ctx_create" status;
        Option.get !owned)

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

  (* Each operation on a given context keeps it alive until the hook has heard of the driver call,
     also on the caller's last use. The call lets other threads run, whose collections could destroy
     the context under it. And what the hook makes in the context has to find it to retain it. *)

  let push_current ctx =
    check "cu_ctx_push_current" @@ Cuda.cu_ctx_push_current ctx;
    keep_alive ctx

  let set_current ctx =
    check "cu_ctx_set_current" @@ Cuda.cu_ctx_set_current ctx;
    keep_alive ctx

  let get_primary device =
    let open Ctypes in
    let retained = allocate_n cu_context ~count:1 in
    let release () = Device.primary_ctx_release device in
    let owned = ref None in
    (* The finalizer comes before the hook for the reason given in [create], with the same boundary:
       the primary context can be current here although no value retained it.

       Once there is a finalizer, the release is left to it: what the hook has made can still use
       the context. *)
    make_or_release retained
      ~release:(fun () -> if Option.is_none !owned then release ())
      (fun () ->
        let status = Cuda.cu_device_primary_ctx_retain retained device in
        if is_success status then (
          let ctx = !@retained in
          let result = Some ctx in
          (* [finalise_last], and before the registration: see [register_context]. *)
          Stdlib.Gc.finalise_last (quietly release) ctx;
          owned := result;
          register_context ctx);
        check "cu_device_primary_ctx_retain" status;
        Option.get !owned)

  let synchronize () =
    let status, completed = check_completed no_stream Cuda.cu_ctx_synchronize_in in
    check "cu_ctx_synchronize" status;
    release_stream ~completed no_stream

  let disable_peer_access ctx =
    check "cu_ctx_disable_peer_access" @@ Cuda.cu_ctx_disable_peer_access ctx;
    keep_alive ctx

  let enable_peer_access ?(flags = Unsigned.UInt.zero) ctx =
    check "cu_ctx_enable_peer_access" @@ Cuda.cu_ctx_enable_peer_access ctx flags;
    keep_alive ctx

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

(* Makes the driver call [release] by [with_context]. Returns whether the driver refused, and a
   function that lets the hook hear of the calls, in the order they were made. An exception from one
   report hides neither the other reports nor an exception that is being handled already. *)
let release_in_context origin message release =
  let pushed, released = with_context origin release in
  let refused =
    match (pushed, released) with
    | None, _ -> false
    | Some _, None -> true
    | Some _, Some (status, _) -> is_refused status
  in
  let report message = Option.iter (quietly (check message)) in
  ( refused,
    fun () ->
      report "cu_ctx_push_current" pushed;
      Option.iter
        (fun (status, restored) ->
          report message (unless_ended status);
          report "cu_ctx_pop_current" (Some restored))
        released )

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

(* [memcpy] must make the driver call before it returns, not when it is given a further argument:
   the host address does not keep the bigarray alive, so this does, but only until then. *)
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
  let () = memcpy ~dst_offset ~dst ~src:host ~size_in_bytes in
  keep_alive src

(* See [memcpy_H_to_D_impl] for what [memcpy] must do. *)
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
  let () = memcpy ~dst:host ~src_offset ~src ~size_in_bytes in
  keep_alive dst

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

  (* For an allocation already marked as freed. It stays so without a driver call if a reset has
     destroyed it. *)
  let free_marked (Deviceptr { ptr; origin; _ } as allocation) =
    let status = Cuda.cu_mem_free_of ptr origin in
    if not (is_skipped status) then check_free allocation "cu_mem_free" status

  let mem_free (Deviceptr { freed; _ } as allocation) =
    if Atomic.compare_and_set freed false true then free_marked allocation

  let mem_alloc ~size_in_bytes =
    let open Ctypes in
    let deviceptr = allocate_n cu_deviceptr ~count:1 in
    let lookup = begin_lookup () in
    let origin = lookup.made_in in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    let own () =
      let keep_ctx_alive = find_context lookup in
      let result =
        Deviceptr { ptr = !@deviceptr; freed = Atomic.make false; origin; made_in = origin }
      in
      (* [result] stays valid if the driver refuses the finalizer's free, so that must not end the
         hold on the context. *)
      retain_for result keep_ctx_alive;
      Gc.finalise (finalize ~keep:keep_ctx_alive mem_free) result;
      result
    in
    (* The wrapper's finalizer retries a free that the driver refuses. *)
    make_or_release deviceptr
      ~release:(fun () -> mem_free (own ()))
      (fun () ->
        check "cu_mem_alloc" (Cuda.cu_mem_alloc_in deviceptr size origin);
        own ())

  let memcpy_H_to_D_at ~dst_offset ~dst:(Deviceptr { ptr; _ } as dst) ~(src : unit Ctypes.ptr)
      ~size_in_bytes =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int dst_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_H_to_D"
    @@ with_live_memory ~func:"Deviceptr.memcpy_H_to_D"
         [ ("dst", dst) ]
         (fun () -> Cuda.cu_memcpy_H_to_D ptr src size)

  let memcpy_H_to_D_unsafe = memcpy_H_to_D_at ~dst_offset:0

  let memcpy_H_to_D ?host_offset ?length ?dst_offset ~dst ~src () =
    memcpy_H_to_D_impl ?host_offset ?length ?dst_offset ~dst ~src memcpy_H_to_D_at

  let alloc_and_memcpy src =
    let size_in_bytes = Bigarray.Genarray.size_in_bytes src in
    let dst = mem_alloc ~size_in_bytes in
    memcpy_H_to_D ~dst ~src ();
    dst

  let memcpy_D_to_H_at ~(dst : unit Ctypes.ptr) ~src_offset ~src:(Deviceptr { ptr; _ } as src)
      ~size_in_bytes =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_D_to_H"
    @@ with_live_memory ~func:"Deviceptr.memcpy_D_to_H"
         [ ("src", src) ]
         (fun () -> Cuda.cu_memcpy_D_to_H dst ptr size)

  let memcpy_D_to_H_unsafe = memcpy_D_to_H_at ~src_offset:0

  let memcpy_D_to_H ?host_offset ?length ?src_offset ~dst ~src () =
    memcpy_D_to_H_impl ?host_offset ?length ?src_offset ~dst ~src memcpy_D_to_H_at

  let memcpy_D_to_D ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst_ptr; _ } as dst) ~src:(Deviceptr { ptr = src_ptr; _ } as src) () =
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_D_to_D" in
    let dst_ptr = Unsigned.UInt64.add dst_ptr (Unsigned.UInt64.of_int dst_offset) in
    let src_ptr = Unsigned.UInt64.add src_ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_D_to_D"
    @@ with_live_memory ~func:"Deviceptr.memcpy_D_to_D"
         [ ("dst", dst); ("src", src) ]
         (fun () -> Cuda.cu_memcpy_D_to_D dst_ptr src_ptr size)

  (** Provide either both [kind] and [length], or just [size_in_bytes]. *)
  let memcpy_peer ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst_ptr; _ } as dst) ~dst_ctx
      ~src:(Deviceptr { ptr = src_ptr; _ } as src) ~src_ctx () =
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_peer" in
    let dst_ptr = Unsigned.UInt64.add dst_ptr (Unsigned.UInt64.of_int dst_offset) in
    let src_ptr = Unsigned.UInt64.add src_ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_peer"
    @@ with_live_memory ~func:"Deviceptr.memcpy_peer"
         [ ("dst", dst); ("src", src) ]
         (fun () -> Cuda.cu_memcpy_peer dst_ptr dst_ctx src_ptr src_ctx size);
    keep_alive (dst_ctx, src_ctx)

  let memset_d8 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d8"
    @@ with_live_memory ~func:"Deviceptr.memset_d8"
         [ ("ptr", allocation) ]
         (fun () -> Cuda.cu_memset_d8 ptr v size)

  let memset_d16 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d16"
    @@ with_live_memory ~func:"Deviceptr.memset_d16"
         [ ("ptr", allocation) ]
         (fun () -> Cuda.cu_memset_d16 ptr v size)

  let memset_d32 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d32"
    @@ with_live_memory ~func:"Deviceptr.memset_d32"
         [ ("ptr", allocation) ]
         (fun () -> Cuda.cu_memset_d32 ptr v size)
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
           reachable (issue #13). The module's finalizer in turn retains the context. *)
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
      let lookup = begin_lookup () in
      let origin = lookup.made_in in
      let attempt cu_mod =
        release_in_context origin "cu_module_unload" (fun () ->
            Cuda.cu_module_unload_of cu_mod origin)
      in
      let unload cu_mod =
        let _refused, report = attempt cu_mod in
        report ()
      in
      make_or_release cu_mod
        ~release:(fun () -> roll_back ~keep:(find_context lookup) attempt !@cu_mod)
        (fun () ->
          let status =
            Cuda.cu_module_load_data_ex_in cu_mod (to_voidp ptx.Nvrtc.ptx) (CArray.length c_options)
              (CArray.start c_options) (CArray.start c_values) origin
          in
          (* The Bigarrays in [options] own the storage behind the log buffer addresses. *)
          ignore (Sys.opaque_identity options);
          version_refused := status = CUDA_ERROR_UNSUPPORTED_PTX_VERSION;
          check "cu_module_load_data_ex" status;
          let keep_ctx_alive = find_context lookup in
          (* Two OCaml values for one handle: the finalizer must not hold [result]. *)
          let result = !@cu_mod and handle = !@cu_mod in
          (* [finalise_last], since [Gc.finalise] would also unload the module of a function that
             another finalizer has just stored. The closure is a GC root until then, so the owning
             context cannot be destroyed while the module is alive. During a capture, [handle] is
             what waits for a later collection. *)
          Gc.finalise_last (fun () -> finalize ~keep:keep_ctx_alive unload handle) result;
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
    let origin = new_origin () in
    check "cu_module_get_global"
    @@ Cuda.cu_module_get_global_in devptr size_in_bytes module_ name origin;
    let result =
      Deviceptr { ptr = !@devptr; freed = Atomic.make false; origin; made_in = origin }
    in
    (* The memory is the module's. *)
    retain_for result module_;
    (result, !@size_in_bytes)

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

     A reset of the stream's context, which ends [origin], destroys the handle and ends the work but
     leaves the memory. That also leaves [cuMemFree].

     Another stream's launch can use the memory too. It retains its arguments until that stream is
     synchronized: see [args_lifetimes]. Boundary: no other operation retains its pointers, so using
     the memory for one on another stream is the caller's to order against the free. *)
  let free_ordered ~finalizer origin handle gate allocation =
    let (Deviceptr { ptr; freed; origin = memory_origin; _ }) = allocation in
    if Atomic.compare_and_set freed false true then
      match Cuda.cu_mem_free_async_of ptr memory_origin handle origin gate.closed with
      | CUDA_ERROR_UNCATEGORIZED 0x10001L (* CUDAJIT_CLOSED *) ->
          (* Never wait here for [destroy]: a finalizer can run inside it. *)
          let rec defer () =
            match Atomic.get gate.deferred_frees with
            | Deferred ptrs as old ->
                if
                  not
                    (Atomic.compare_and_set gate.deferred_frees old (Deferred (allocation :: ptrs)))
                then defer ()
            | Undrained when finalizer && not (is_ended origin) -> Atomic.set freed false
            | Drained | Undrained -> Deviceptr.free_marked allocation
          in
          defer ()
      | status when is_skipped status -> Deviceptr.free_marked allocation
      | status -> Deviceptr.check_free allocation "cu_mem_free_async" status

  (* Frees on [no_stream], for [mem_free] or for a finalizer, whichever context is current.

     The driver calls are one step in C, so that no hook of another finalizer can change the context
     between them. Nor can an exception from a finalizer come between a refusal and the note of it,
     or leave the caller without its context. *)
  let free_on_no_stream (Deviceptr { ptr; freed; origin; made_in } as allocation) =
    let statuses = Ctypes.CArray.make Cuda_ffi.Types_generated.cu_result 4 in
    let written = Ctypes.CArray.start statuses in
    if Atomic.compare_and_set freed false true then (
      if Cuda.free_on_default_stream ptr origin made_in written <> 0 then Atomic.set freed false;
      attempt_all (fun attempt ->
          List.iteri
            (fun i message -> attempt (fun () -> clean_up message (Ctypes.CArray.get statuses i)))
            [ "cu_ctx_push_current"; "cu_mem_free_async"; "cu_ctx_pop_current"; "cu_mem_free" ]));
    (* On the caller's last use, the finalizer waits until the hook has heard of the free. *)
    keep_alive allocation

  let mem_free stream allocation =
    if stream == no_stream then free_on_no_stream allocation
    else free_ordered ~finalizer:false stream.origin stream.stream stream.gate allocation;
    (* On the caller's last use, the stream's finalizer waits until the hook has heard of the
       free. *)
    keep_alive stream

  let mem_alloc stream ~size_in_bytes =
    let open Ctypes in
    let deviceptr = allocate_n cu_deviceptr ~count:1 in
    let lookup = begin_lookup () in
    let free, free_dropped, made_in, find_context =
      if stream != no_stream then
        let { stream = handle; gate; keep_ctx_alive; origin; _ } = stream in
        ( mem_free stream,
          free_ordered ~finalizer:true origin handle gate,
          origin,
          fun () -> keep_ctx_alive )
      else
        (* [no_stream] stands for the default stream of whichever context is current, and retains no
           context itself. *)
        (free_on_no_stream, free_on_no_stream, lookup.made_in, fun () -> find_context lookup)
    in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    let own () =
      let keep_ctx_alive = find_context () in
      let result =
        Deviceptr { ptr = !@deviceptr; freed = Atomic.make false; origin = endless; made_in }
      in
      (* As in [Deviceptr.mem_alloc]. Neither closure holds [stream]: see [free_gate]. *)
      retain_for result keep_ctx_alive;
      Gc.finalise (finalize ~keep:keep_ctx_alive free_dropped) result;
      result
    in
    (* The hook can destroy [stream]. [mem_free] then frees without the dead handle. The wrapper's
       finalizer retries a free that the driver refuses. *)
    make_or_release deviceptr
      ~release:(fun () -> free (own ()))
      (fun () ->
        check "cu_mem_alloc_async"
        @@ with_live_stream ~func:"Stream.mem_alloc" stream (fun handle ->
            Cuda.cu_mem_alloc_async_in deviceptr size handle lookup.made_in);
        own ())

  let memcpy_H_to_D_at ~dst_offset ~dst:(Deviceptr { ptr; _ } as dst) ~(src : unit Ctypes.ptr)
      ~size_in_bytes stream =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int dst_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_H_to_D_async"
    @@ with_live_memory_on stream ~func:"Stream.memcpy_H_to_D"
         [ ("dst", dst) ]
         (Cuda.cu_memcpy_H_to_D_async ptr src size)

  let memcpy_H_to_D_unsafe = memcpy_H_to_D_at ~dst_offset:0

  let memcpy_H_to_D ?host_offset ?length ?dst_offset ~dst ~src stream =
    memcpy_H_to_D_impl ?host_offset ?length ?dst_offset ~dst ~src
      (fun ~dst_offset ~dst ~src ~size_in_bytes ->
        memcpy_H_to_D_at ~dst_offset ~dst ~src ~size_in_bytes stream)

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
          let status = on_event e Cuda.cu_event_query_unreleased in
          if is_skipped status then (tot + 1, unr, unf)
          else (tot + 1, unr + 1, if check_event_query status then unf else unf + 1))
        (0, 0, 0) (Atomic.get stream.owned_events)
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
    let memory =
      List.concat
      @@ List.mapi
           (fun i -> function
             | Tensor ptr -> [ ("kernel (from 0) parameter " ^ Int.to_string i, ptr) ]
             | Tensor_at { Deviceptr.base; _ } ->
                 [ ("kernel (from 0) parameter " ^ Int.to_string i ^ " (base)", base) ]
             | Int _ | Size_t _ | Single _ | Double _ -> [])
           kernel_params
    in
    let c_params =
      List.map
        (function
          | Tensor (Deviceptr { ptr; _ }) -> coerce (p uint64_t) (p void) @@ allocate uint64_t ptr
          | Tensor_at { Deviceptr.base = Deviceptr { ptr; _ }; offset_bytes } ->
              let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset_bytes) in
              coerce (p uint64_t) (p void) @@ allocate uint64_t ptr
          | Int i -> coerce (p int) (p void) @@ allocate int i
          | Size_t u -> coerce (p size_t) (p void) @@ allocate size_t u
          | Single u -> coerce (p float) (p void) @@ allocate float u
          | Double u -> coerce (p double) (p void) @@ allocate double u)
        kernel_params
    in
    let c_kernel_params = c_params |> CArray.of_list (p void) in
    let grid_dim_x = i2u grid_dim_x and grid_dim_y = i2u grid_dim_y in
    let grid_dim_z = i2u grid_dim_z and block_dim_x = i2u block_dim_x in
    let block_dim_y = i2u block_dim_y and block_dim_z = i2u block_dim_z in
    let shared_mem_bytes = i2u shared_mem_bytes in
    let params = CArray.start c_kernel_params in
    let extra = coerce (p void) (p @@ ptr void) null in
    let status, origin =
      in_current_context stream (fun origin ->
          with_live_memory_on stream ~func:"Stream.launch_kernel" memory (fun handle ->
              Cuda.cu_launch_kernel_in kernel.Module.func grid_dim_x grid_dim_y grid_dim_z
                block_dim_x block_dim_y block_dim_z shared_mem_bytes handle stream.gate.closed
                params extra origin))
    in
    (* Remembering [kernel] keeps the module (via [keep_module_alive]) from being unloaded both
       during this call -- destructuring the record earlier would let the GC collect it while
       [c_params] is being allocated -- and while the launched kernel is still queued. *)
    check_launch "cu_launch_kernel" status ~origin stream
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

  let attach_mem stream (Deviceptr { ptr; _ } as allocation) length flag =
    let length = Unsigned.Size_t.of_int length in
    let flag = uint_of_attach_mem flag in
    check "cu_stream_attach_mem_async"
    @@ with_live_memory_on stream ~func:"Stream.attach_mem"
         [ ("ptr", allocation) ]
         (fun handle ->
           Cuda.cu_stream_attach_mem_async_open handle stream.gate.closed ptr length flag)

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
      Cuda.close_gate stream.gate.closed;
      (* Destruction is one-shot. No later call can pick up a skipped cleanup step. *)
      attempt_all @@ fun attempt ->
      (* cuStreamDestroy returns immediately when work is pending, so args_lifetimes must stay alive
         until all queued GPU work completes. Ignore only the synchronization status: the hook
         itself may raise [Cuda_error]. *)
      let completed =
        {
          checked_in = stream.origin;
          before = Atomic.get next_serial;
          events = Atomic.get stream.owned_events;
        }
      in
      let synchronized = ref CUDA_ERROR_UNKNOWN in
      attempt (fun () ->
          let status = Cuda.cu_stream_synchronize_of stream.stream stream.origin in
          if not (is_skipped status) then (
            synchronized := status;
            call_hook "cu_stream_synchronize" status));
      (* Free the allocations deferred to us if the stream is drained, and publish whether it is, so
         that later frees need not wait for us: see [free_ordered]. A reset ends the work too. *)
      let drained = is_success !synchronized || is_ended stream.origin in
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
        remember ~origin:stream.origin undrained_lifetimes (Atomic.get stream.args_lifetimes);
      attempt (fun () -> release_stream ~completed stream);
      attempt (fun () ->
          let status = Cuda.cu_stream_destroy_of stream.stream stream.origin in
          (* Also after a refusal: nobody can end the capture of a stream marked as destroyed. *)
          discount_captures stream;
          clean_up "cu_stream_destroy" status))

  let create ?(non_blocking = false) ?(lower_priority = 0) () =
    let open Ctypes in
    let stream = allocate_n cu_stream ~count:1 in
    let lookup = begin_lookup () in
    let origin = lookup.made_in in
    let flags = uint_of_cu_stream_flags ~non_blocking in
    (* The handle has never been exposed, so [release] has no queued work to drain. *)
    make_or_release stream
      ~release:(fun () -> clean_up "cu_stream_destroy" (Cuda.cu_stream_destroy_of !@stream origin))
      (fun () ->
        check "cu_stream_create_with_priority"
          (Cuda.cu_stream_create_with_priority_in stream flags lower_priority origin);
        let args_lifetimes = Atomic.make [] in
        let owner =
          {
            args_lifetimes;
            owned_events = Atomic.make [];
            stream = !@stream;
            keep_ctx_alive = find_context lookup;
            origin;
            capture_baseline = None;
            captures = Atomic.make 0;
            destroyed = Atomic.make false;
            gate = open_gate ();
          }
        in
        (* Nobody else can end the capture of an unreachable stream, so waiting for it would never
           finish. The driver lets the destruction end it, and spares other captures. *)
        let exempt stream = Atomic.get stream.captures > 0 in
        let destroy_dropped = finalize ~exempt ~keep:args_lifetimes destroy in
        ignore (register live_streams (context_address origin) owner : stream Weak.t);
        (* Nothing may raise from the count on. Before it, [make_or_release] destroys the handle;
           after it, the finalizer does, and takes the stream off the count. *)
        Atomic.incr total_live_streams;
        Stdlib.Gc.finalise destroy_dropped owner;
        owner)

  let get_context stream =
    let open Ctypes in
    let ctx = allocate_n cu_context ~count:1 in
    check "cu_stream_get_ctx"
    @@ with_live_stream ~func:"Stream.get_context" stream (fun handle ->
        Cuda.cu_stream_get_ctx handle ctx);
    !@ctx

  let get_id stream =
    let open Ctypes in
    let id = allocate ullong Unsigned.ULLong.zero in
    check "cu_stream_get_id"
    @@ with_live_stream ~func:"Stream.get_id" stream (fun handle -> Cuda.cu_stream_get_id handle id);
    Unsigned.UInt64.of_int64 @@ Unsigned.ULLong.to_int64 !@id

  let is_ready stream =
    let status, completed =
      check_completed stream (fun origin ->
          with_live_stream ~func:"Stream.is_ready" stream (fun handle ->
              Cuda.cu_stream_query_in handle origin))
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
      check_completed stream (fun origin ->
          with_live_stream ~func:"Stream.synchronize" stream (fun handle ->
              Cuda.cu_stream_synchronize_in handle origin))
    in
    check "cu_stream_synchronize" status;
    release_stream ~completed stream

  let memcpy_D_to_H_at ~(dst : unit Ctypes.ptr) ~src_offset ~src:(Deviceptr { ptr; _ } as src)
      ~size_in_bytes stream =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_D_to_H_async"
    @@ with_live_memory_on stream ~func:"Stream.memcpy_D_to_H"
         [ ("src", src) ]
         (Cuda.cu_memcpy_D_to_H_async dst ptr size)

  let memcpy_D_to_H_unsafe = memcpy_D_to_H_at ~src_offset:0

  let memcpy_D_to_H ?host_offset ?length ?src_offset ~dst ~src stream =
    memcpy_D_to_H_impl ?host_offset ?length ?src_offset ~dst ~src
      (fun ~dst ~src_offset ~src ~size_in_bytes ->
        memcpy_D_to_H_at ~dst ~src_offset ~src ~size_in_bytes stream)

  let memcpy_D_to_D ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst_ptr; _ } as dst) ~src:(Deviceptr { ptr = src_ptr; _ } as src)
      stream =
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_D_to_D_async" in
    let dst_ptr = Unsigned.UInt64.add dst_ptr (Unsigned.UInt64.of_int dst_offset) in
    let src_ptr = Unsigned.UInt64.add src_ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_D_to_D_async"
    @@ with_live_memory_on stream ~func:"Stream.memcpy_D_to_D"
         [ ("dst", dst); ("src", src) ]
         (Cuda.cu_memcpy_D_to_D_async dst_ptr src_ptr size)

  (** Provide either both [kind] and [length], or just [size_in_bytes]. *)
  let memcpy_peer ?kind ?length ?size_in_bytes ?(dst_offset = 0) ?(src_offset = 0)
      ~dst:(Deviceptr { ptr = dst_ptr; _ } as dst) ~dst_ctx
      ~src:(Deviceptr { ptr = src_ptr; _ } as src) ~src_ctx stream =
    let size_in_bytes = get_size_in_bytes ?kind ?length ?size_in_bytes "memcpy_peer_async" in
    let dst_ptr = Unsigned.UInt64.add dst_ptr (Unsigned.UInt64.of_int dst_offset) in
    let src_ptr = Unsigned.UInt64.add src_ptr (Unsigned.UInt64.of_int src_offset) in
    let size = Unsigned.Size_t.of_int size_in_bytes in
    check "cu_memcpy_peer_async"
    @@ with_live_memory_on stream ~func:"Stream.memcpy_peer"
         [ ("dst", dst); ("src", src) ]
         (Cuda.cu_memcpy_peer_async dst_ptr dst_ctx src_ptr src_ctx size);
    keep_alive (dst_ctx, src_ctx)

  let memset_d8 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length stream =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d8_async"
    @@ with_live_memory_on stream ~func:"Stream.memset_d8"
         [ ("ptr", allocation) ]
         (Cuda.cu_memset_d8_async ptr v size)

  let memset_d16 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length stream =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d16_async"
    @@ with_live_memory_on stream ~func:"Stream.memset_d16"
         [ ("ptr", allocation) ]
         (Cuda.cu_memset_d16_async ptr v size)

  let memset_d32 ?(offset = 0) (Deviceptr { ptr; _ } as allocation) v ~length stream =
    let ptr = Unsigned.UInt64.add ptr (Unsigned.UInt64.of_int offset) in
    let size = Unsigned.Size_t.of_int length in
    check "cu_memset_d32_async"
    @@ with_live_memory_on stream ~func:"Stream.memset_d32"
         [ ("ptr", allocation) ]
         (Cuda.cu_memset_d32_async ptr v size)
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

  (* [own] makes somebody responsible for destroying the event, whose handle its first argument
     points to. If anything raises before [own] returns, [release] destroys the event. *)
  let create_event ?(blocking_sync = false) ?(enable_timing = false) ?(interprocess = false)
      ~release own =
    let open Ctypes in
    let event = allocate_n cu_event ~count:1 in
    let lookup = begin_lookup () in
    let origin = lookup.made_in in
    let flags = uint_of_cu_event_flags ~blocking_sync ~enable_timing ~interprocess in
    make_or_release event
      ~release:(fun () -> release origin !@event)
      (fun () ->
        check "cu_event_create" (Cuda.cu_event_create_in event flags origin);
        own event origin (find_context lookup))

  let create ?blocking_sync ?enable_timing ?interprocess () =
    create_event ?blocking_sync ?enable_timing ?interprocess ~release:destroy_event
      (fun event origin keep_ctx_alive ->
        (* Two OCaml values for one handle, and [finalise_last]: see [Module.load_data_ex]. *)
        let result = Ctypes.( !@ ) event and handle = Ctypes.( !@ ) event in
        Gc.finalise_last
          (fun () -> finalize ~keep:keep_ctx_alive (destroy_event origin) handle)
          result;
        result)

  (* Each operation below keeps its events alive until the driver call has returned, also on the
     caller's last use. The call lets other threads run, and one minor collection is enough to
     finalize an event that was made since the previous one. *)

  let elapsed_time ~start ~end_ =
    let open Ctypes in
    let result = allocate float 0.0 in
    check "cu_event_elapsed_time" @@ Cuda.cu_event_elapsed_time result start end_;
    keep_alive (start, end_);
    !@result

  let query event =
    let finished = check_event_query (Cuda.cu_event_query event) in
    keep_alive event;
    finished

  let uint_of_cu_event_record_flags ~external_ =
    let open Cuda_ffi.Types_generated in
    Unsigned.UInt.of_int64
    @@ if external_ then cu_event_record_external else cu_event_record_default

  let record ?(external_ = false) event stream =
    let flags = uint_of_cu_event_record_flags ~external_ in
    check "cu_event_record_with_flags"
    @@ with_live_stream ~func:"Event.record" stream (fun handle ->
        Cuda.cu_event_record_with_flags event handle flags);
    keep_alive event

  let synchronize event =
    check "cu_event_synchronize" @@ Cuda.cu_event_synchronize event;
    keep_alive event

  let uint_of_cu_event_wait_flags ~external_ =
    let open Cuda_ffi.Types_generated in
    Unsigned.UInt.of_int64 @@ if external_ then cu_event_wait_external else cu_event_wait_default

  let wait ?(external_ = false) stream event =
    let flags = uint_of_cu_event_wait_flags ~external_ in
    check "cu_stream_wait_event"
    @@ with_live_stream ~func:"Event.wait" stream (fun handle ->
        Cuda.cu_stream_wait_event handle event flags);
    keep_alive event
end

module Delimited_event = struct
  type t = delimited_event

  let sexp_of_t = sexp_of_delimited_event

  let query event =
    let status = on_event event Cuda.cu_event_query_unreleased in
    is_skipped status || check_event_query status

  let record ?blocking_sync ?interprocess ?(external_ = false) stream =
    check_freed ~func:"Delimited_event.record" [ ("stream", stream.destroyed) ];
    let state = new_event_state () in
    (* Through [state], since the event can be on the stream's list already: whoever synchronizes
       the stream must not destroy it again, and may have destroyed it before. *)
    let release origin event =
      let status = Cuda.cu_event_destroy_unreleased event state origin in
      forget_released stream;
      clean_up "cu_event_destroy" status
    in
    Event.create_event ?blocking_sync ~enable_timing:false ?interprocess ~release
      (fun event origin keep_ctx_alive ->
        let event = Ctypes.( !@ ) event in
        let flags = Event.uint_of_cu_event_record_flags ~external_ in
        let recorded =
          with_live_stream ~func:"Event.record" stream (fun handle ->
              Cuda.cu_event_record_with_flags_of event handle stream.gate.closed flags origin)
          |> unless_closed ~func:"Delimited_event.record" [ ("stream", stream.destroyed) ]
        in
        (match unless_ended recorded with
        | Some status -> check "cu_event_record_with_flags" status
        | None ->
            (* The creation hook can reset the context. *)
            raise @@ Use_after_free { func = "Delimited_event.record"; arg = "event" });
        let owner = Atomic.make (Some (Remember (stream, keep_ctx_alive))) in
        let result = { event; origin; state; owner } in
        add_to stream.owned_events result;
        (* A reset since the driver call has not seen the event. *)
        if is_ended origin then forget_released stream;
        (* The recording hook or a finalizer can have destroyed the stream. Checked only now that
           the event is on the list: a destruction from here on finds it there. *)
        check_freed ~func:"Delimited_event.record" [ ("stream", stream.destroyed) ];
        result)

  let synchronize event =
    clean_up "cu_event_synchronize" (on_event event Cuda.cu_event_synchronize_unreleased);
    release_event event

  let wait ?(external_ = false) stream event =
    if not (is_released event) then
      let flags = Event.uint_of_cu_event_wait_flags ~external_ in
      clean_up "cu_stream_wait_event"
      @@ on_event event (fun cu_event state origin ->
          with_live_stream ~func:"Event.wait" stream (fun handle ->
              Cuda.cu_stream_wait_event_unreleased handle flags cu_event state origin))

  let is_released = is_released
end

module Graph = struct
  type t =
    | Graph of {
        graph : cu_graph;
        origin : origin; (* Of the captured stream. *)
        destroyed : atomic_bool;
        closed : int Ctypes.ptr;
            (* As [destroyed], for driver calls to test: see [unless_closed]. *)
        mutable captured_lifetimes : lifetime list;
            (* The [args_lifetimes] records of the operations captured into this graph (kernels
               retaining their modules, kernel parameters, device pointers): graph nodes reference
               them on every replay, so their retention moves from the capture stream — where a
               synchronize would release them — onto the graph and, via [instantiate], onto the
               executable graph. Once a reset has ended every replay, [destroy] lets go of them. *)
      }

  type exec =
    | Exec of {
        exec : cu_graph_exec;
        origin : origin;
        destroyed : atomic_bool;
        closed : int Ctypes.ptr;
        mutable captured_lifetimes : lifetime list;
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
    let mode = cu_of_capture_mode mode in
    let began = ref false in
    count_capture stream;
    Fun.protect
      ~finally:(fun () -> if not !began then discount_capture stream)
      (fun () ->
        let status =
          with_live_stream ~func:"Graph.begin_capture" stream (fun handle ->
              Cuda.cu_stream_begin_capture handle mode)
        in
        began := is_success status;
        (* Before the hook, whose launches on [stream] are captured too. *)
        if !began then stream.capture_baseline <- Some baseline;
        check "cu_stream_begin_capture" status)

  let destroy (Graph ({ graph; origin; destroyed; closed; _ } as value)) =
    let was_destroyed = not (Atomic.compare_and_set destroyed false true) in
    if not was_destroyed then Cuda.close_gate closed;
    let status = if was_destroyed then CUDA_SUCCESS else Cuda.cu_graph_destroy_of graph origin in
    (* Only after the driver call, which a reset could otherwise still precede. *)
    if is_ended origin then value.captured_lifetimes <- [];
    if not was_destroyed then clean_up "cu_graph_destroy" status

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
    let origin = stream.origin in
    let graph = allocate_n cu_graph ~count:1 in
    let lookup = begin_lookup () in
    let counted = ref true in
    let discount_ended = function
      | CUDA_SUCCESS | CUDA_ERROR_STREAM_CAPTURE_INVALIDATED | CUDA_ERROR_STREAM_CAPTURE_UNJOINED
      | CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD ->
          discount_capture ~counted stream
      | _ -> (* The stream has no capture, or joined another stream's. *) ()
    in
    make_or_release graph
      ~release:(fun () -> clean_up "cu_graph_destroy" (Cuda.cu_graph_destroy_of !@graph origin))
      (fun () ->
        let status =
          try
            let status =
              with_live_stream ~func:"Graph.end_capture" stream (fun handle ->
                  Cuda.cu_stream_end_capture_in handle graph lookup.made_in)
            in
            discount_ended status;
            status
          with exn ->
            (* A graph tells that the driver has ended the capture, also if its status was lost.
               Boundary: after a refusal that ended the capture there is none. *)
            if is_made graph then discount_capture ~counted stream;
            raise exn
        in
        check "cu_stream_end_capture" status;
        let keep_ctx_alive = find_context lookup in
        let result =
          Graph
            {
              graph = !@graph;
              origin;
              destroyed = Atomic.make false;
              closed = allocate int 0;
              captured_lifetimes;
            }
        in
        (* The closure is a GC root until [result] is finalized, so the owning context cannot be
           destroyed while the graph is alive. *)
        Gc.finalise (finalize ~keep:keep_ctx_alive destroy) result;
        result)

  let exec_destroy (Exec ({ exec; origin; destroyed; closed; _ } as value)) =
    let was_destroyed = not (Atomic.compare_and_set destroyed false true) in
    if not was_destroyed then Cuda.close_gate closed;
    let status =
      if was_destroyed then CUDA_SUCCESS else Cuda.cu_graph_exec_destroy_of exec origin
    in
    if is_ended origin then value.captured_lifetimes <- [];
    if not was_destroyed then clean_up "cu_graph_exec_destroy" status

  let instantiate (Graph { graph; origin; destroyed; closed; captured_lifetimes } as template) =
    let args = [ ("graph", destroyed) ] in
    check_freed ~func:"Graph.instantiate" args;
    let open Ctypes in
    let exec = allocate_n cu_graph_exec ~count:1 in
    let lookup = begin_lookup () in
    make_or_release exec
      ~release:(fun () ->
        let attempt exec =
          let status = Cuda.cu_graph_exec_destroy_of exec origin in
          (is_refused status, fun () -> clean_up "cu_graph_exec_destroy" status)
        in
        roll_back ~keep:(find_context lookup, captured_lifetimes) attempt !@exec)
      (fun () ->
        let status =
          Cuda.cu_graph_instantiate_with_flags_in exec graph Unsigned.ULLong.zero closed
            lookup.made_in
          |> unless_closed ~func:"Graph.instantiate" args
        in
        (* On the caller's last use, the graph's finalizer could otherwise destroy it during the
           call. *)
        keep_alive template;
        check "cu_graph_instantiate_with_flags" status;
        let keep_ctx_alive = find_context lookup in
        let result =
          Exec
            {
              exec = !@exec;
              origin;
              destroyed = Atomic.make false;
              closed = allocate int 0;
              captured_lifetimes;
            }
        in
        Gc.finalise (finalize ~keep:keep_ctx_alive exec_destroy) result;
        result)

  let launch (Exec { exec; destroyed; closed; _ } as exec_value) stream =
    let args = [ ("exec", destroyed); ("stream", stream.destroyed) ] in
    check_freed ~func:"Graph.launch" args;
    let status, origin =
      in_current_context stream (fun origin ->
          with_live_stream ~func:"Graph.launch" stream (fun handle ->
              Cuda.cu_graph_launch_in exec closed handle stream.gate.closed origin)
          |> unless_closed ~func:"Graph.launch" args)
    in
    (* Retaining [exec_value] until the stream synchronizes (mirroring [Stream.launch_kernel]'s
       argument retention) keeps the GC finalizer from destroying the executable graph — and,
       through it, the captured operations' resources — while the launch is still pending. *)
    check_launch "cu_graph_launch" status ~origin stream exec_value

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
