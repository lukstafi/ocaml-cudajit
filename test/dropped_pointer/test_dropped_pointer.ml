(* An operation on the last use of a device pointer keeps it alive until its driver call has
   returned: a collection inside the operation does not free the memory. A failing case ends the
   program, so run them one by one, giving the name, to see which ones fail. *)
open Cuda

let source =
  {|__device__ unsigned counter[8];
extern "C" __global__ void touch(unsigned *data) { data[0] += counter[0]; }|}

let compile () = Nvrtc.compile_to_ptx ~cu_src:source ~name:"touch" ~options:[] ~with_debug:false
let load ptx = Module.load_data_ex ptx []
let[@inline never] get_global ptx = fst (Module.get_global (load ptx) ~name:"counter")

(* A finalizer makes the pointer to a global reachable again. The module must stay loaded for as
   long as the pointer is stored, and be unloaded after that. *)
let test_stored_by_finalizer name ptx =
  (* Whether the driver accepted each unload, latest first. *)
  let unloads = ref [] in
  let hook ~message ~status =
    if message = "cu_module_unload" then unloads := is_success status :: !unloads
  in
  let stored = ref None in
  let[@inline never] get_and_drop () =
    Gc.finalise (fun ptr -> stored := Some ptr) (get_global ptx)
  in
  let collect () =
    Gc.full_major ();
    Gc.full_major ()
  in
  cuda_call_hook := Some hook;
  get_and_drop ();
  collect ();
  let was_stored = Option.is_some !stored and early = !unloads <> [] in
  stored := None;
  collect ();
  cuda_call_hook := None;
  if not was_stored then failwith (name ^ ": the pointer's own finalizer did not run");
  if early then failwith (name ^ ": the module was unloaded under its pointer");
  if !unloads <> [ true ] then failwith (name ^ ": no single successful unload after the drop");
  Printf.printf "%s: PASS\n%!" name

let free_async = "cu_mem_free_async"

(* The one case to run, if given. *)
let only = if Array.length Sys.argv > 1 then Some Sys.argv.(1) else None

let () =
  init ();
  let ctx = Context.get_primary (Device.get ~ordinal:0) in
  Context.set_current ctx;
  let ptx = compile () in
  let kernel = Module.get_function (load ptx) ~name:"touch" in
  let stream = Stream.create () in
  let size_in_bytes = 32 in
  let kept = Stream.mem_alloc stream ~size_in_bytes in
  let host =
    Bigarray.genarray_of_array1 (Bigarray.Array1.create Bigarray.char Bigarray.c_layout 16)
  in
  let alloc () = Stream.mem_alloc stream ~size_in_bytes in
  (* Runs [run] on the last use of the pointer from [make], and checks that the driver call
     [operation] comes before [release], the one that ends the memory. *)
  let last_use ?(refused = false) ?(make = alloc) ?(release = free_async) name operation run =
    let returned = ref false and released = ref false in
    (* Allocates nothing unless it fails: a collection here could finalize the pointer, which is
       fine once the call has returned. *)
    let hook ~message ~status:_ =
      if message = operation then returned := true
      else if message = release then
        if !returned then released := true
        else (
          (* The operation must not reach the driver now: the address is dead. *)
          prerr_endline (name ^ ": FAIL, released before the call returned");
          exit 2)
    in
    let[@inline never] run () =
      let ptr = make () in
      Test_support.collecting_at_allocations (fun () -> run ptr)
    in
    if Option.fold only ~none:true ~some:(String.equal name) then (
      cuda_call_hook := Some hook;
      let refusal =
        match run () with () -> None | exception Cuda_error { message; _ } -> Some message
      in
      (* Lets go of what a launch retains. *)
      Stream.synchronize stream;
      Gc.full_major ();
      Gc.full_major ();
      cuda_call_hook := None;
      if refusal <> if refused then Some operation else None then
        failwith (name ^ ": unexpected outcome of the call");
      if not (!returned && !released) then failwith (name ^ ": a missing call");
      Printf.printf "%s: PASS\n%!" name)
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
  (* The module owns this memory, and nothing else holds it. *)
  let last_use_of_global = last_use ~make:(fun () -> get_global ptx) ~release:"cu_module_unload" in
  last_use_of_global "Stream.memset_d8 of a global" "cu_memset_d8_async" (fun ptr ->
      Stream.memset_d8 ptr zero8 ~length:16 stream);
  last_use_of_global "Deviceptr.memset_d8 of a global" "cu_memset_d8" (fun ptr ->
      Deviceptr.memset_d8 ptr zero8 ~length:16);
  let name = "Module.get_global, stored by a finalizer" in
  if Option.fold only ~none:true ~some:(String.equal name) then test_stored_by_finalizer name ptx;
  (* The asynchronous copies used [host] and [kept]. The unloading of the kernel's module would look
     like that of a global's. *)
  ignore (Sys.opaque_identity (host, kept, kernel));
  Stream.destroy stream
