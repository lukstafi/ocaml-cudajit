(* An operation on the last use of a device pointer, an event or a context keeps it alive until its
   driver call has returned: a collection inside the operation does not free the memory or destroy
   the event or the context. A failing case ends the program, so run them one by one, giving the
   name, to see which ones fail.

   Also, a value that a finalizer has made reachable again keeps what it needs, or is marked as
   released. *)
open Cuda

let source =
  {|__device__ unsigned counter[8];
extern "C" __global__ void touch(unsigned *data) { data[0] += counter[0]; }|}

let compile () = Nvrtc.compile_to_ptx ~cu_src:source ~name:"touch" ~options:[] ~with_debug:false
let load ptx = Module.load_data_ex ptx []
let[@inline never] get_global ptx = fst (Module.get_global (load ptx) ~name:"counter")

(* A finalizer makes the value from [make] reachable again. What the driver call [release] ends must
   stay for as long as the value is stored, and be released after that. [during] runs the drop and
   the collection that stores the value. With [~free:(call, run)], the driver must refuse the [call]
   of the library's finalizer then, and accept the one that [run] makes later. *)
let test_stored_by_finalizer ?(during = fun collect -> collect ()) ?free name ~release make =
  let refused = Option.map fst free in
  (* What the driver answered to these two calls, latest first. *)
  let calls = ref [] in
  let hook ~message ~status =
    if message = release || Some message = refused then
      calls := (message ^ if is_success status then "" else " refused") :: !calls
  in
  let expect moment expected =
    if List.rev !calls <> expected then
      failwith
        (Printf.sprintf "%s: %s the driver calls were [%s], not [%s]" name moment
           (String.concat "; " (List.rev !calls))
           (String.concat "; " expected))
  in
  let while_stored, after =
    match refused with
    | None -> ([], [ release ])
    | Some call -> ([ call ^ " refused" ], [ call ^ " refused"; call; release ])
  in
  let held = ref None and stored = ref None in
  let[@inline never] make_and_hold () =
    let value = make () in
    Gc.finalise (fun value -> stored := Some value) value;
    held := Some value
  in
  let collect () =
    Gc.full_major ();
    Gc.full_major ()
  in
  let[@inline never] check_stored () =
    match !stored with
    | None -> failwith (name ^ ": the value's own finalizer did not run")
    | Some value ->
        expect "while the value was stored" while_stored;
        Option.iter (fun (_, free) -> free value) free
  in
  cuda_call_hook := Some hook;
  make_and_hold ();
  during (fun () ->
      held := None;
      collect ());
  check_stored ();
  stored := None;
  collect ();
  cuda_call_hook := None;
  expect "after the drop" after;
  Printf.printf "%s: PASS\n%!" name

(* Runs [f] during a capture that the library does not know of, so its finalizers do not wait, and
   the driver refuses their frees. *)
let during_foreign_capture f =
  let module Driver = Cuda_ffi.C.Functions in
  let check message status =
    if status <> Cuda_ffi.Bindings_types.CUDA_SUCCESS then failwith (message ^ " failed")
  in
  let stream = Ctypes.allocate_n Cuda_ffi.Bindings_types.cu_stream ~count:1 in
  check "cuStreamCreate" (Driver.cu_stream_create_with_priority stream Unsigned.UInt.zero 0);
  let stream = Ctypes.( !@ ) stream in
  check "cuStreamBeginCapture"
    (Driver.cu_stream_begin_capture stream Cuda_ffi.Bindings_types.CU_STREAM_CAPTURE_MODE_GLOBAL);
  f ();
  (* This also ends the capture, which the refusals can have invalidated. *)
  check "cuStreamDestroy" (Driver.cu_stream_destroy stream)

(* The same for a pointer to memory in a context of its own, when the driver refuses the free of the
   library's finalizer, a call of [message]. *)
let test_refused_free name device ~message alloc free =
  let size_in_bytes = 32 in
  let make () =
    let own = Context.create [] device in
    let ptr = alloc ~size_in_bytes in
    ignore (Context.pop_current () : Context.t);
    ignore (Sys.opaque_identity own);
    ptr
  in
  test_stored_by_finalizer name ~release:"cu_ctx_destroy" ~during:during_foreign_capture
    ~free:(message, free) make

(* A finalizer makes a delimited event reachable again, and the stream that owns it is finalized
   with it. That destroys the event, which must then say so and not reach the driver again. *)
let test_stored_delimited_event name =
  let event_calls = ref [] in
  let hook ~message ~status:_ =
    if
      List.mem message
        [ "cu_event_query"; "cu_event_synchronize"; "cu_stream_wait_event"; "cu_event_destroy" ]
    then event_calls := message :: !event_calls
  in
  let stored = ref None in
  let[@inline never] make_and_drop () =
    let event = Delimited_event.record (Stream.create ()) in
    Gc.finalise (fun event -> stored := Some event) event
  in
  cuda_call_hook := Some hook;
  make_and_drop ();
  Gc.full_major ();
  Gc.full_major ();
  (match !stored with
  | None -> failwith (name ^ ": the event's own finalizer did not run")
  | Some event ->
      if not (Delimited_event.is_released event) then failwith (name ^ ": not marked as released");
      if not (Delimited_event.query event) then failwith (name ^ ": still pending");
      Delimited_event.wait Stream.no_stream event;
      Delimited_event.synchronize event);
  cuda_call_hook := None;
  if !event_calls <> [ "cu_event_destroy" ] then
    failwith (name ^ ": the driver calls were [" ^ String.concat "; " (List.rev !event_calls) ^ "]");
  Printf.printf "%s: PASS\n%!" name

let free_async = "cu_mem_free_async"

(* The one case to run, if given. *)
let only = if Array.length Sys.argv > 1 then Some Sys.argv.(1) else None
let selected name = Option.fold only ~none:true ~some:(String.equal name)

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let ctx = Context.get_primary device in
  Context.set_current ctx;
  let ptx = compile () in
  let kernel = Module.get_function (load ptx) ~name:"touch" in
  let stream = Stream.create () in
  let size_in_bytes = 32 in
  let kept = Stream.mem_alloc stream ~size_in_bytes in
  let host =
    Bigarray.genarray_of_array1 (Bigarray.Array1.create Bigarray.char Bigarray.c_layout 16)
  in
  (* Runs [run] on the last use of the value from [make], and checks that the driver call
     [operation] comes before [release], the one that ends the memory, the event or the context. *)
  let last_use_of ~make ~release ?(refused = false) name operation run =
    let returned = ref false and released = ref false in
    (* Allocates nothing unless it fails: a collection here could finalize the value, which is fine
       once the call has returned. *)
    let hook ~message ~status:_ =
      if message = operation then returned := true
      else if message = release then
        if !returned then released := true
        else (
          (* The operation must not reach the driver now: what it was given is dead. *)
          prerr_endline (name ^ ": FAIL, released before the call returned");
          exit 2)
    in
    let[@inline never] run () =
      let value = make () in
      (* [make] can call the operation too. *)
      returned := false;
      Test_support.collecting_at_allocations (fun () -> run value)
    in
    if selected name then (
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
  let last_use ?refused =
    last_use_of
      ~make:(fun () -> Stream.mem_alloc stream ~size_in_bytes)
      ~release:free_async ?refused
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
  let last_use_of_global name =
    last_use_of ~make:(fun () -> get_global ptx) ~release:"cu_module_unload" name
  in
  last_use_of_global "Stream.memset_d8 of a global" "cu_memset_d8_async" (fun ptr ->
      Stream.memset_d8 ptr zero8 ~length:16 stream);
  last_use_of_global "Deviceptr.memset_d8 of a global" "cu_memset_d8" (fun ptr ->
      Deviceptr.memset_d8 ptr zero8 ~length:16);
  let recorded_event () =
    let event = Event.create ~enable_timing:true () in
    Event.record event stream;
    Stream.synchronize stream;
    event
  in
  let other_event = recorded_event () in
  let last_use_of_event name = last_use_of ~make:recorded_event ~release:"cu_event_destroy" name in
  last_use_of_event "Event.query" "cu_event_query" (fun event -> ignore (Event.query event : bool));
  last_use_of_event "Event.synchronize" "cu_event_synchronize" Event.synchronize;
  last_use_of_event "Event.record" "cu_event_record_with_flags" (fun event ->
      Event.record event stream);
  last_use_of_event "Event.wait" "cu_stream_wait_event" (fun event -> Event.wait stream event);
  last_use_of_event "Event.elapsed_time, start" "cu_event_elapsed_time" (fun start ->
      ignore (Event.elapsed_time ~start ~end_:other_event : float));
  last_use_of_event "Event.elapsed_time, end" "cu_event_elapsed_time" (fun end_ ->
      ignore (Event.elapsed_time ~start:other_event ~end_ : float));
  let other = Stream.mem_alloc stream ~size_in_bytes in
  let popped_context () =
    let context = Context.create [] device in
    ignore (Context.pop_current () : Context.t);
    context
  in
  let last_use_of_context ?refused name =
    last_use_of ~make:popped_context ~release:"cu_ctx_destroy" ?refused name
  in
  (* If the context is current when it is destroyed, the driver pops it: [ctx] is current again. *)
  last_use_of_context "Context.push_current" "cu_ctx_push_current" Context.push_current;
  last_use_of_context "Context.set_current" "cu_ctx_set_current" (fun context ->
      Context.push_current ctx;
      Context.set_current context);
  (* The driver refuses these two for contexts of the same device. *)
  last_use_of_context "Context.enable_peer_access" "cu_ctx_enable_peer_access" ~refused:true
    (fun context -> Context.enable_peer_access context);
  last_use_of_context "Context.disable_peer_access" "cu_ctx_disable_peer_access" ~refused:true
    Context.disable_peer_access;
  (* The context of the copied memory, by a value that the memory does not retain. *)
  let last_use_of_primary name =
    last_use_of
      ~make:(fun () -> Context.get_primary device)
      ~release:"cu_device_primary_ctx_release" name
  in
  last_use_of_primary "Deviceptr.memcpy_peer, destination context" "cu_memcpy_peer" (fun dst_ctx ->
      Deviceptr.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx ~src:other ~src_ctx:ctx ());
  last_use_of_primary "Deviceptr.memcpy_peer, source context" "cu_memcpy_peer" (fun src_ctx ->
      Deviceptr.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx:ctx ~src:other ~src_ctx ());
  last_use_of_primary "Stream.memcpy_peer, destination context" "cu_memcpy_peer_async"
    (fun dst_ctx ->
      Stream.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx ~src:other ~src_ctx:ctx stream);
  last_use_of_primary "Stream.memcpy_peer, source context" "cu_memcpy_peer_async" (fun src_ctx ->
      Stream.memcpy_peer ~size_in_bytes ~dst:kept ~dst_ctx:ctx ~src:other ~src_ctx stream);
  let stored name test = if selected name then test name in
  let release = "cu_module_unload" in
  stored "Module.get_global, stored by a finalizer" (fun name ->
      test_stored_by_finalizer name ~release (fun () -> get_global ptx));
  stored "Module.get_function, stored by a finalizer" (fun name ->
      test_stored_by_finalizer name ~release (fun () ->
          Module.get_function (load ptx) ~name:"touch"));
  stored "Event.create, stored by a finalizer" (fun name ->
      test_stored_by_finalizer name ~release:"cu_event_destroy" (fun () -> Event.create ()));
  stored "Delimited_event.record, stored by a finalizer" test_stored_delimited_event;
  stored "Deviceptr.mem_alloc, stored when its free is refused" (fun name ->
      test_refused_free name device ~message:"cu_mem_free" Deviceptr.mem_alloc Deviceptr.mem_free);
  stored "Stream.mem_alloc on no_stream, stored when its free is refused" (fun name ->
      test_refused_free name device ~message:free_async
        (fun ~size_in_bytes ->
          let ptr = Stream.mem_alloc Stream.no_stream ~size_in_bytes in
          Context.synchronize ();
          ptr)
        (Stream.mem_free Stream.no_stream));
  (* The destruction of the stream leaves [cuMemFree] to the finalizer, which any capture
     forbids. *)
  stored "Stream.mem_alloc, stored when its free is refused" (fun name ->
      test_refused_free name device ~message:"cu_mem_free"
        (fun ~size_in_bytes ->
          let stream = Stream.create () in
          let ptr = Stream.mem_alloc stream ~size_in_bytes in
          Stream.destroy stream;
          ptr)
        Deviceptr.mem_free);
  (* The asynchronous copies used [host], [kept] and [other]. The unloading of the kernel's module
     would look like that of a global's. *)
  ignore (Sys.opaque_identity (host, kept, other, kernel, other_event));
  Stream.destroy stream
