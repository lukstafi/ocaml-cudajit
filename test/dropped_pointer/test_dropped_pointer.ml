(* An operation on the last use of a device pointer keeps it alive until its driver call has
   returned: a collection inside the operation does not free the memory. *)
open Cuda

let source = {|extern "C" __global__ void touch(unsigned *data) { data[0] += 1; }|}

let compile () =
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"touch" ~options:[] ~with_debug:false in
  Module.get_function (Module.load_data_ex ptx []) ~name:"touch"

let free_async = "cu_mem_free_async"

(* Collects at every allocation of [f], also between reading a pointer's address and the driver call
   that uses it. OCaml 5.0 to 5.2 lack Memprof. *)
let collecting_at_allocations f =
  let on_alloc _ =
    Gc.full_major ();
    None
  in
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  match ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:0 tracker) with
  | exception Failure _ -> f ()
  | () -> Fun.protect ~finally:Gc.Memprof.stop f

let failed = ref false

let () =
  init ();
  let ctx = Context.get_primary (Device.get ~ordinal:0) in
  Context.set_current ctx;
  let kernel = compile () in
  let stream = Stream.create () in
  let size_in_bytes = 32 in
  let kept = Stream.mem_alloc stream ~size_in_bytes in
  let host =
    Bigarray.genarray_of_array1 (Bigarray.Array1.create Bigarray.char Bigarray.c_layout 16)
  in
  (* Runs [run] on the last use of a pointer, and tells whether the driver call [operation] or the
     free came first. The memory comes from the stream's pool, which keeps it mapped until a
     synchronization, so that a failing case does no harm to those after it. *)
  let last_use ?(refused = false) name operation run =
    let returned = ref false and freed = ref false and freed_first = ref false in
    (* Allocates nothing: a collection here could finalize the pointer, which is fine once the call
       has returned. *)
    let hook ~message ~status:_ =
      if message = operation then returned := true
      else if message = free_async then (
        freed := true;
        if not !returned then freed_first := true)
    in
    let[@inline never] run () =
      let ptr = Stream.mem_alloc stream ~size_in_bytes in
      collecting_at_allocations (fun () -> run ptr)
    in
    cuda_call_hook := Some hook;
    let outcome =
      match run () with
      | () -> None
      | exception Cuda_error { message; _ } -> Some message
      | exception Use_after_free { func; _ } -> Some func
    in
    (* Lets go of what a launch retains. *)
    Stream.synchronize stream;
    Gc.full_major ();
    Gc.full_major ();
    cuda_call_hook := None;
    let verdict =
      if !freed_first then "FAIL, freed before the call returned"
      else if outcome <> if refused then Some operation else None then
        "FAIL, unexpected outcome of the call"
      else if not (!returned && !freed) then "FAIL, a missing call"
      else "PASS"
    in
    if verdict <> "PASS" then failed := true;
    Printf.printf "%s: %s\n%!" name verdict
  in
  let zero8 = Unsigned.UChar.zero
  and zero16 = Unsigned.UShort.zero
  and zero32 = Unsigned.UInt32.zero in
  let half = 16 in
  last_use "Stream.memset_d8" "cu_memset_d8_async" (fun ptr ->
      Stream.memset_d8 ptr zero8 ~length:16 stream);
  last_use "Stream.memset_d16" "cu_memset_d16_async" (fun ptr ->
      Stream.memset_d16 ptr zero16 ~length:8 stream);
  last_use "Stream.memset_d32" "cu_memset_d32_async" (fun ptr ->
      Stream.memset_d32 ptr zero32 ~length:4 stream);
  last_use "Stream.memcpy_H_to_D" "cu_memcpy_H_to_D_async" (fun dst ->
      Stream.memcpy_H_to_D ~dst ~src:host stream);
  last_use "Stream.memcpy_H_to_D at an offset" "cu_memcpy_H_to_D_async" (fun dst ->
      Stream.memcpy_H_to_D ~length:16 ~dst_offset:half ~dst ~src:host stream);
  last_use "Stream.memcpy_D_to_H" "cu_memcpy_D_to_H_async" (fun src ->
      Stream.memcpy_D_to_H ~dst:host ~src stream);
  last_use "Stream.memcpy_D_to_H at an offset" "cu_memcpy_D_to_H_async" (fun src ->
      Stream.memcpy_D_to_H ~length:16 ~src_offset:half ~dst:host ~src stream);
  last_use "Stream.memcpy_D_to_D, destination" "cu_memcpy_D_to_D_async" (fun dst ->
      Stream.memcpy_D_to_D ~size_in_bytes ~dst ~src:kept stream);
  last_use "Stream.memcpy_D_to_D, source" "cu_memcpy_D_to_D_async" (fun src ->
      Stream.memcpy_D_to_D ~size_in_bytes ~dst:kept ~src stream);
  last_use "Stream.memcpy_peer, destination" "cu_memcpy_peer_async" (fun dst ->
      Stream.memcpy_peer ~size_in_bytes ~dst ~dst_ctx:ctx ~src:kept ~src_ctx:ctx stream);
  last_use "Stream.memcpy_peer, source" "cu_memcpy_peer_async" (fun src ->
      Stream.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx:ctx ~src ~src_ctx:ctx stream);
  (* The driver only takes managed memory here, which the library cannot allocate. *)
  last_use "Stream.attach_mem" "cu_stream_attach_mem_async" ~refused:true (fun ptr ->
      Stream.attach_mem stream ptr size_in_bytes Stream.GLOBAL);
  last_use "Stream.launch_kernel" "cu_launch_kernel" (fun ptr ->
      Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
        [ Stream.Tensor ptr ]);
  last_use "Stream.launch_kernel at an offset" "cu_launch_kernel" (fun ptr ->
      Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
        [ Stream.Tensor_at (Deviceptr.offset ptr ~bytes:half) ]);
  last_use "Deviceptr.memset_d8" "cu_memset_d8" (fun ptr ->
      Deviceptr.memset_d8 ptr zero8 ~length:16);
  last_use "Deviceptr.memset_d16" "cu_memset_d16" (fun ptr ->
      Deviceptr.memset_d16 ptr zero16 ~length:8);
  last_use "Deviceptr.memset_d32" "cu_memset_d32" (fun ptr ->
      Deviceptr.memset_d32 ptr zero32 ~length:4);
  last_use "Deviceptr.memcpy_H_to_D" "cu_memcpy_H_to_D" (fun dst ->
      Deviceptr.memcpy_H_to_D ~dst ~src:host ());
  last_use "Deviceptr.memcpy_H_to_D at an offset" "cu_memcpy_H_to_D" (fun dst ->
      Deviceptr.memcpy_H_to_D ~length:16 ~dst_offset:half ~dst ~src:host ());
  last_use "Deviceptr.memcpy_D_to_H" "cu_memcpy_D_to_H" (fun src ->
      Deviceptr.memcpy_D_to_H ~dst:host ~src ());
  last_use "Deviceptr.memcpy_D_to_H at an offset" "cu_memcpy_D_to_H" (fun src ->
      Deviceptr.memcpy_D_to_H ~length:16 ~src_offset:half ~dst:host ~src ());
  last_use "Deviceptr.memcpy_D_to_D, destination" "cu_memcpy_D_to_D" (fun dst ->
      Deviceptr.memcpy_D_to_D ~size_in_bytes ~dst ~src:kept ());
  last_use "Deviceptr.memcpy_D_to_D, source" "cu_memcpy_D_to_D" (fun src ->
      Deviceptr.memcpy_D_to_D ~size_in_bytes ~dst:kept ~src ());
  last_use "Deviceptr.memcpy_peer, destination" "cu_memcpy_peer" (fun dst ->
      Deviceptr.memcpy_peer ~size_in_bytes ~dst ~dst_ctx:ctx ~src:kept ~src_ctx:ctx ());
  last_use "Deviceptr.memcpy_peer, source" "cu_memcpy_peer" (fun src ->
      Deviceptr.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx:ctx ~src ~src_ctx:ctx ());
  (* The asynchronous copies used them. *)
  ignore (Sys.opaque_identity (host, kept));
  Stream.destroy stream;
  if !failed then exit 1
