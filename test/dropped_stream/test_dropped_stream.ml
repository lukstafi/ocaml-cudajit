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
let exec_destroy = "cu_graph_exec_destroy"
let context_sync = "cu_ctx_synchronize"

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

(* Runs [f], collects, and compares the clean-up calls, which the driver accepted or refused. After
   the first case that [leaks], the pool says nothing about later ones: they pass [None]. *)
let test name ?(on_call = fun _ -> ()) ?(leaks = Some false) ~accept f =
  let calls = ref [] in
  let live = Stream.get_total_live_streams () in
  let hook ~message ~status =
    if
      List.mem message
        [ sync; destroy; event_destroy; free_async; free; exec_destroy; context_sync ]
    then calls := (if is_success status then message else message ^ " refused") :: !calls;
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
  Option.iter
    (fun leaks -> if holds_memory () <> leaks then failwith (name ^ ": wrong memory use"))
    leaks;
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
  (* A launch retains its arguments whatever the hook does. The allocation is another stream's,
     whose free would not wait for the launch, and it is dropped by the end of [launch]. *)
  let test_retained name ?(stream = fun () -> Stream.create ()) ?(finish = Stream.destroy) ?on_call
      ~accept launch =
    let on_call = Option.map (fun on_call message -> on_call !kept_ptr message) on_call in
    test name ?on_call
      ~accept:(List.map (fun calls -> (sync :: calls) @ [ sync; destroy ]) accept)
      (fun () ->
        let other = Stream.create () in
        let stream = stream () in
        kept_ptr := Some (Stream.mem_alloc other ~size_in_bytes);
        Stream.synchronize other;
        launch stream;
        drop_ptr ();
        finish stream;
        collect ();
        Stream.destroy other)
  in
  let exception Hook in
  let raise_at operation _ message = if message = operation then raise Hook in
  let expect_hook f = match f () with () -> failwith "missing exception" | exception Hook -> () in
  let launch_kept stream = launch kernel stream [ Option.get !kept_ptr ] in
  test_retained "hook raising on a kernel launch" ~on_call:(raise_at "cu_launch_kernel")
    ~accept:[ [ sync; destroy; free_async ] ]
    (fun stream -> expect_hook (fun () -> launch_kept stream));
  let capture stream launch =
    Graph.begin_capture stream;
    launch ();
    let graph = Graph.end_capture stream in
    (* Leaves the graph alone to retain what it captured. *)
    Stream.synchronize stream;
    Graph.instantiate graph
  in
  test_retained "hook raising on a graph launch" ~on_call:(raise_at "cu_graph_launch")
    ~accept:
      [
        [ sync; sync; destroy; exec_destroy; free_async ];
        [ sync; sync; destroy; free_async; exec_destroy ];
      ]
    (fun stream ->
      let exec = capture stream (fun () -> launch_kept stream) in
      expect_hook (fun () -> Graph.launch exec stream));
  (* Launches once, from the hook of [operation]. *)
  let launching_at operation stream =
    let launched = ref false in
    fun ptr message ->
      if message = operation && Option.is_some ptr && Option.is_some !stream && not !launched then (
        launched := true;
        launch_kept (Option.get !stream))
  in
  let launching name operation ?finish ?stream ~accept run =
    let launching_stream = ref None in
    test_retained name ?finish ?stream ~accept ~on_call:(launching_at operation launching_stream)
      (fun stream ->
        launching_stream := Some stream;
        run stream;
        launching_stream := None)
  in
  launching "hook launching on a synchronization" sync
    ~accept:[ [ sync; sync; destroy; free_async ] ]
    Stream.synchronize;
  launching "hook launching on a query" "cu_stream_query"
    ~accept:[ [ sync; destroy; free_async ] ]
    (fun stream -> if not (Stream.is_ready stream) then failwith "an idle stream is not ready");
  launching "hook launching on a context synchronization" context_sync
    ~stream:(fun () -> Stream.no_stream)
    ~finish:(fun _ -> Context.synchronize ())
    ~accept:[ [ context_sync; context_sync; free_async ] ]
    (fun _ -> Context.synchronize ());
  launching "hook launching on the start of a capture" "cu_stream_begin_capture"
    ~accept:
      [
        [ sync; sync; exec_destroy; free_async; sync; destroy ];
        [ sync; sync; free_async; exec_destroy; sync; destroy ];
      ]
    (fun stream ->
      let exec = capture stream ignore in
      drop_ptr ();
      (* Shows in the calls that the graph retained the allocation until here. *)
      Stream.synchronize stream;
      ignore (Sys.opaque_identity exec));
  (* [no_stream] is the default stream of each context in turn. A check in [idle] lets go of nothing
     launched in the test's own context, not even from a hook. *)
  let idle = Context.create [] (Device.get ~ordinal:0) in
  let idle_kernel = compile () and idle_ptr = Deviceptr.mem_alloc ~size_in_bytes:16 in
  let launch_idle () = launch idle_kernel Stream.no_stream [ idle_ptr ] in
  ignore (Context.pop_current ());
  let in_idle f =
    Context.push_current idle;
    f ();
    ignore (Context.pop_current ())
  in
  let marker = Stream.create () in
  let on_no_stream name ?hook ?(before_marker = []) ?(after_marker = []) ~check run =
    let armed = ref false in
    let on_call _ message =
      match hook with
      | Some (operation, hook) when message = operation && !armed ->
          armed := false;
          hook ()
      | _ -> ()
    in
    test_retained name ~on_call
      ~stream:(fun () -> Stream.no_stream)
      ~finish:(fun _ -> check ())
      ~accept:
        (List.map
           (fun last -> before_marker @ (sync :: after_marker) @ last)
           [ [ free_async ]; [ exec_destroy; free_async ]; [ free_async; exec_destroy ] ])
      (fun stream ->
        armed := true;
        run stream;
        drop_ptr ();
        (* What was let go by now is freed before this call. *)
        Stream.synchronize marker)
  in
  let rec wait_ready () = if not (Stream.is_ready Stream.no_stream) then wait_ready () in
  let checks =
    [
      ("Context.synchronize", [ context_sync ], Context.synchronize);
      ("Stream.synchronize", [ sync ], fun () -> Stream.synchronize Stream.no_stream);
      ("Stream.is_ready", [], wait_ready);
    ]
  in
  List.iter
    (fun (name, calls, check) ->
      on_no_stream (name ^ " in another context") ~check ~before_marker:calls ~after_marker:calls
        (fun stream ->
          launch_kept stream;
          in_idle check);
      on_no_stream
        (name ^ " in another context from the launch's hook")
        ~hook:("cu_launch_kernel", fun () -> in_idle check)
        ~check ~before_marker:calls ~after_marker:calls launch_kept)
    checks;
  let calls = [ context_sync ] and check = Context.synchronize in
  let source = Stream.create () in
  on_no_stream "graph launch, synchronizing another context" ~check ~before_marker:(sync :: calls)
    ~after_marker:calls (fun stream ->
      let exec = capture source (fun () -> launch_kept source) in
      Graph.launch exec stream;
      in_idle check);
  Stream.destroy source;
  (* The inner check takes the idle context's record out from under the outer check. *)
  let launch_then_check_idle launch () =
    launch ();
    in_idle check
  in
  on_no_stream "launch and inner check from the hook of an outer check" ~check
    ~hook:(context_sync, launch_then_check_idle (fun () -> launch_kept Stream.no_stream))
    ~before_marker:(calls @ calls) ~after_marker:calls
    (fun _ ->
      in_idle launch_idle;
      check ());
  test_retained "launch before an outer check with an inner check in its hook"
    ~stream:(fun () -> Stream.no_stream)
    ~finish:(fun _ -> Stream.synchronize marker)
    ~on_call:
      (let armed = ref true in
       fun _ message ->
         if message = context_sync && !armed then (
           armed := false;
           in_idle check))
    ~accept:[ [ context_sync; context_sync; free_async; sync ] ]
    (fun stream ->
      in_idle launch_idle;
      launch_kept stream;
      check ());
  Stream.destroy marker;
  (* The driver refuses to synchronize a stream during its capture, which leaves no way to tell when
     the memory is idle. These cases come last, since they leave memory in the pool. *)
  let refused = sync ^ " refused" in
  let destroy_capturing () =
    keep ();
    Graph.begin_capture (Option.get !kept_stream);
    destroy_kept ()
  in
  let destroy_refused () =
    match destroy_capturing () with
    | () -> failwith "expected the refusal of the synchronization"
    | exception Cuda_error { message; _ } when message = sync -> ()
  in
  test "explicit free during a refused synchronization"
    ~accept:[ [ refused; destroy; free ] ]
    ~on_call:(fun message ->
      if message = sync then Stream.mem_free (Option.get !kept_stream) (Option.get !kept_ptr))
    (fun () ->
      destroy_refused ();
      if Deviceptr.is_freed (Option.get !kept_ptr) then failwith "a free that did not happen";
      Stream.mem_free (Option.get !kept_stream) (Option.get !kept_ptr);
      kept_ptr := None);
  test "allocation dropped after a refused synchronization" ~leaks:(Some true)
    ~accept:[ [ refused; destroy ] ]
    (fun () ->
      destroy_capturing ();
      drop_ptr ());
  test "allocation dropped during a refused synchronization" ~leaks:None
    ~accept:[ [ refused; destroy ] ]
    ~on_call:(fun message -> if message = sync then drop_ptr ())
    destroy_refused;
  (* Launches with another stream's allocation, and drops both during a capture. *)
  let[@inline never] drop_capturing ?(before_capture = ignore) other =
    let stream = Stream.create () in
    let ptr = Stream.mem_alloc other ~size_in_bytes in
    Stream.synchronize other;
    launch kernel stream [ ptr ];
    before_capture other;
    Graph.begin_capture stream
  in
  test "another stream's allocation after a refused synchronization" ~leaks:None
    ~accept:[ [ sync; refused; destroy; sync; destroy ] ]
    (fun () ->
      let other = Stream.create () in
      drop_capturing other;
      collect ();
      Stream.destroy other);
  test "a destroyed stream's allocation after a refused synchronization" ~leaks:None
    ~accept:[ [ sync; sync; destroy; refused; destroy ] ]
    (fun () ->
      let other = Stream.create () in
      drop_capturing ~before_capture:Stream.destroy other);
  kept_stream := None;
  ignore (Sys.opaque_identity (ctx, ptr, host, event, idle, idle_ptr))
