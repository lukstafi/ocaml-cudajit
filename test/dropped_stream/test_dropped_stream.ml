(* Streams and their allocations are cleaned up by the collector, in either order, and memory is
   freed only once the stream's work is known to be done with it. *)
open Cuda

let size_in_bytes = 1 lsl 20

(* Long enough that the kernel is normally still running when its stream is dropped. *)
let source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 20000000; ++i) x = x * 1664525u + 1013904223u;
  data[0] = x;
}|}

let compile () =
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"spin" ~options:[] ~with_debug:false in
  Module.get_function (Module.load_data_ex ptx []) ~name:"spin"

let launch kernel stream ptrs =
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    (List.map (fun ptr -> Stream.Tensor ptr) ptrs)

let sync = "cu_stream_synchronize"
let destroy = "cu_stream_destroy"
let event_destroy = "cu_event_destroy"
let free_async = "cu_mem_free_async"
let free = "cu_mem_free"

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let collect_without_context () =
  let current = Context.pop_current () in
  Fun.protect ~finally:(fun () -> Context.push_current current) collect

(* The pool gives unused memory back at each synchronization. Its count of used memory would not do:
   driver 620.70 does not lower it on [cuMemFree]. *)
let holds_memory () =
  let pool = Mem_pool.get_current (Device.get ~ordinal:0) in
  Mem_pool.get_attribute pool Mem_pool.RESERVED_MEM_CURRENT <> Unsigned.UInt64.zero

(* Runs [f], collects, and compares the clean-up calls, which the driver accepted or refused. *)
let test name ?(on_call = fun _ -> ()) ?(leaks = false) ~accept f =
  let calls = ref [] in
  let live = Stream.get_total_live_streams () in
  let hook ~message ~status =
    if List.mem message [ sync; destroy; event_destroy; free_async; free ] then
      calls := (if is_success status then message else message ^ " refused") :: !calls;
    on_call message
  in
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect
    ~finally:(fun () -> cuda_call_hook := previous)
    (fun () ->
      try
        f ();
        collect ()
      with exn -> failwith (name ^ ": " ^ Printexc.to_string exn));
  let calls = List.rev !calls in
  if not (List.mem calls accept) then
    failwith (Printf.sprintf "%s: unexpected clean-up [%s]" name (String.concat "; " calls));
  if Stream.get_total_live_streams () <> live then failwith (name ^ ": wrong live count");
  if holds_memory () <> leaks then failwith (name ^ ": wrong memory use");
  Printf.printf "%s: PASS\n%!" name

(* The kernel uses the allocation of [other], if given. *)
let[@inline never] drop_both ?kernel ?other () =
  let stream = Stream.create () in
  let ptrs = List.map (Stream.mem_alloc ~size_in_bytes) (Option.to_list other @ [ stream ]) in
  Option.iter Stream.synchronize other;
  Option.iter (fun kernel -> launch kernel stream ptrs) kernel

let[@inline never] drop_after kernel finish =
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  launch kernel stream [ ptr ];
  finish stream ptr;
  (* A collection inside [finish] must not find it dropped already. *)
  ignore (Sys.opaque_identity ptr)

let[@inline never] launch_and_drop_stream kernel =
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  launch kernel stream [ ptr ];
  ptr

let[@inline never] collect_between kernel collect =
  let live = Stream.get_total_live_streams () in
  let[@inline never] stream_only () =
    let ptr = launch_and_drop_stream kernel in
    collect ();
    if Stream.get_total_live_streams () <> live then failwith "an allocation keeps its stream";
    ignore (Sys.opaque_identity ptr)
  in
  stream_only ();
  collect ()

let[@inline never] record_and_drop kernel =
  let stream = Stream.create () in
  launch kernel stream [ Stream.mem_alloc stream ~size_in_bytes ];
  Delimited_event.record stream

(* Collects at every allocation of [f], also between reading a stream's handle and the driver call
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

let () =
  init ();
  let ctx = Context.get_primary (Device.get ~ordinal:0) in
  Context.set_current ctx;
  let kernel = compile () in
  (* The stream orders a free on itself after its own work, so it can also come first. *)
  let either_order = [ [ sync; destroy; free ]; [ free_async; sync; destroy ] ] in
  test "both dropped after a launch" ~accept:either_order (fun () -> drop_both ~kernel ());
  test "both dropped without a launch" ~accept:either_order (fun () -> drop_both ());
  (* The launch must finish before the free on the other stream, which does not wait for it. *)
  test "another stream's allocation dropped after a launch"
    ~accept:
      [
        [ sync; sync; destroy; free_async; free; sync; destroy ];
        [ sync; sync; destroy; free; free_async; sync; destroy ];
      ]
    (fun () ->
      let other = Stream.create () in
      drop_both ~kernel ~other ();
      collect ();
      Stream.destroy other);
  test "stream dropped before its allocation"
    ~accept:[ [ sync; destroy; free ] ]
    (fun () -> collect_between kernel collect);
  test "collected without a current context"
    ~accept:[ [ sync; destroy; free ] ]
    (fun () -> collect_between kernel collect_without_context);
  test "allocation dropped after destroy"
    ~accept:[ [ sync; destroy; free ] ]
    (fun () -> drop_after kernel (fun stream _ -> Stream.destroy stream));
  test "allocation dropped after synchronize"
    ~accept:(List.map (List.cons sync) either_order)
    (fun () -> drop_after kernel (fun stream _ -> Stream.synchronize stream));
  test "explicit free, then both dropped"
    ~accept:[ [ free_async; sync; destroy ] ]
    (fun () -> drop_after kernel Stream.mem_free);
  test "explicit free before destroy"
    ~accept:[ [ free_async; sync; destroy ] ]
    (fun () ->
      drop_after kernel (fun stream ptr ->
          Stream.mem_free stream ptr;
          Stream.destroy stream));
  test "explicit free after destroy"
    ~accept:[ [ sync; destroy; free ] ]
    (fun () ->
      drop_after kernel (fun stream ptr ->
          Stream.destroy stream;
          Stream.mem_free stream ptr));
  test "event dropped with both"
    ~accept:[ [ sync; event_destroy; destroy; free ] ]
    (fun () -> ignore (record_and_drop kernel));
  (* Its stream's finalizer would destroy the event, so it waits until the event is released. *)
  test "event kept when both are dropped"
    ~accept:[ [ event_destroy; sync; destroy; free ] ]
    (fun () ->
      let live = Stream.get_total_live_streams () in
      let event = record_and_drop kernel in
      collect ();
      ignore (Delimited_event.query event);
      Delimited_event.synchronize event;
      collect ();
      if Stream.get_total_live_streams () <> live then failwith "a released event keeps its stream";
      ignore (Sys.opaque_identity event));
  let kept_stream = ref None and kept_ptr = ref None in
  let[@inline never] keep () =
    let stream = Stream.create () in
    kept_stream := Some stream;
    kept_ptr := Some (Stream.mem_alloc stream ~size_in_bytes)
  in
  let drop_ptr () =
    kept_ptr := None;
    collect ()
  in
  let destroy_kept () = Stream.destroy (Option.get !kept_stream) in
  test "allocation dropped, stream kept"
    ~accept:[ [ free_async; sync; destroy ] ]
    (fun () ->
      keep ();
      drop_ptr ();
      destroy_kept ());
  test "allocation dropped during destroy"
    ~accept:[ [ sync; free; destroy ] ]
    ~on_call:(fun message -> if message = sync then drop_ptr ())
    (fun () ->
      keep ();
      destroy_kept ());
  let ptr = Deviceptr.mem_alloc ~size_in_bytes:16 in
  let host = Bigarray.(Array1.create char c_layout 16) in
  let host = Bigarray.genarray_of_array1 host in
  let event = Event.create () in
  let zero8 = Unsigned.UChar.zero and zero16 = Unsigned.UShort.zero in
  let on_last_use ?(clean_up = [ sync; destroy ]) ?(of_ = "a stream") operation run =
    let name = Printf.sprintf "%s on the last use of %s" operation of_ in
    let returned = ref false in
    let on_call message =
      (* Allocates nothing: a collection here could finalize the stream, which is fine once the call
         has returned. *)
      if message = operation then returned := true
      else if message = destroy && not !returned then (
        (* The driver could crash on the dead handle. *)
        prerr_endline (name ^ ": the stream was destroyed first");
        exit 2)
    in
    let[@inline never] run () =
      let stream = Stream.create () in
      collecting_at_allocations (fun () -> run stream)
    in
    test name ~on_call ~accept:[ clean_up ] run;
    if not !returned then failwith (name ^ ": no such call")
  in
  on_last_use "cu_stream_get_id" (fun stream -> ignore (Stream.get_id stream));
  on_last_use "cu_stream_get_ctx" (fun stream -> ignore (Stream.get_context stream));
  on_last_use "cu_stream_query" (fun stream -> ignore (Stream.is_ready stream));
  on_last_use "cu_memset_d8_async" (Stream.memset_d8 ptr zero8 ~length:16);
  on_last_use "cu_memset_d16_async" (Stream.memset_d16 ptr zero16 ~length:8);
  on_last_use "cu_memset_d32_async" (Stream.memset_d32 ptr Unsigned.UInt32.zero ~length:4);
  on_last_use "cu_memcpy_H_to_D_async" (fun stream ->
      Stream.memcpy_H_to_D ~dst:ptr ~src:host stream);
  on_last_use "cu_memcpy_D_to_H_async" (fun stream ->
      Stream.memcpy_D_to_H ~dst:host ~src:ptr stream);
  on_last_use "cu_memcpy_D_to_D_async" (fun stream ->
      Stream.memcpy_D_to_D ~size_in_bytes:8 ~dst_offset:8 ~dst:ptr ~src:ptr stream);
  on_last_use "cu_event_record_with_flags" (Event.record event);
  on_last_use "cu_stream_wait_event" (fun stream -> Event.wait stream event);
  on_last_use free_async ~clean_up:[ free_async; sync; destroy ] (fun stream ->
      Stream.mem_free stream (Stream.mem_alloc stream ~size_in_bytes));
  let clean_up = [ sync; event_destroy; destroy ] in
  on_last_use "cu_event_query" ~clean_up (fun stream ->
      ignore (Delimited_event.record stream);
      ignore (Stream.total_unreleased_unfinished_delimited_events stream));
  (* An event kept its stream alive until then. *)
  let of_ = "an event" in
  on_last_use "cu_event_query" ~clean_up ~of_ (fun stream ->
      ignore (Delimited_event.query (Delimited_event.record stream)));
  let waiting = Stream.create () in
  on_last_use "cu_stream_wait_event" ~clean_up ~of_ (fun stream ->
      Delimited_event.wait waiting (Delimited_event.record stream));
  Stream.destroy waiting;
  (* The driver refuses to synchronize a stream during its capture, which leaves no way to tell when
     the memory is idle. These cases come last, since they leave memory in the pool. *)
  let destroy_capturing () =
    keep ();
    Graph.begin_capture (Option.get !kept_stream);
    destroy_kept ()
  in
  test "allocation dropped after a refused synchronization" ~leaks:true
    ~accept:[ [ sync ^ " refused"; destroy ] ]
    (fun () ->
      destroy_capturing ();
      drop_ptr ());
  let destroy_refused () =
    match destroy_capturing () with
    | () -> failwith "expected the refusal of the synchronization"
    | exception Cuda_error { message; _ } when message = sync -> ()
  in
  test "allocation dropped during a refused synchronization" ~leaks:true
    ~accept:[ [ sync ^ " refused"; destroy ] ]
    ~on_call:(fun message -> if message = sync then drop_ptr ())
    destroy_refused;
  test "explicit free during a refused synchronization" ~leaks:true
    ~accept:[ [ sync ^ " refused"; destroy ] ]
    ~on_call:(fun message ->
      if message = sync then Stream.mem_free (Option.get !kept_stream) (Option.get !kept_ptr))
    destroy_refused;
  if Deviceptr.is_freed (Option.get !kept_ptr) then failwith "a free that did not happen";
  kept_ptr := None;
  kept_stream := None;
  ignore (Sys.opaque_identity (ctx, ptr, host, event))
