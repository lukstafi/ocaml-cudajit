(* What [Device.primary_ctx_reset] destroyed is cleaned up without the driver, by a finalizer and by
   an explicit call. A mistake can crash the process, so each case has one of its own. *)
open Cuda

let expect what condition = if not condition then failwith what

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

(* The driver calls during [f] and a collection after it. A value of the primary context is left
   out: the driver counts these over a reset, so each is still released. *)
let calls_of f =
  let calls = ref [] in
  let hook ~message ~status =
    if message <> "cu_device_primary_ctx_release" then
      calls := (if is_success status then message else message ^ " refused") :: !calls
  in
  with_hook hook (fun () ->
      f ();
      collect ());
  List.rev !calls

let expect_calls expected f =
  let calls = calls_of f in
  if calls <> expected then failwith ("driver calls: " ^ String.concat "; " calls)

let device = lazy (Device.get ~ordinal:0)

let use_primary () =
  let ctx = Context.get_primary (Lazy.force device) in
  Context.set_current ctx;
  ctx

let reset () = Device.primary_ctx_reset (Lazy.force device)

(* The context has to be retained again before use, and has the same address. *)
let reset_and_reuse () =
  reset ();
  use_primary ()

let source = {|extern "C" __global__ void set_one(float *x) { *x = 1.0f; }|}

let compile () =
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"set_one" ~options:[] ~with_debug:false in
  Module.load_data_ex ptx []

let launch module_ stream ptr =
  let kernel = Module.get_function module_ ~name:"set_one" in
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    [ Stream.Tensor ptr ]

let size_in_bytes = 1 lsl 20

(* The driver keeps the memory of [Stream.mem_alloc] over a reset. The pool gives back what is freed
   at each synchronization. *)
let expect_no_leak () =
  Context.synchronize ();
  let pool = Mem_pool.get_current (Lazy.force device) in
  expect "the memory pool still holds memory"
    (Mem_pool.get_attribute pool Mem_pool.RESERVED_MEM_CURRENT = Unsigned.UInt64.zero)

let alloc_async stream =
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  Stream.synchronize stream;
  ptr

(* Tells when a value was let go of. *)
let watch value =
  let collected = ref false in
  Gc.finalise (fun _ -> collected := true) value;
  collected

let memory () = (Deviceptr.mem_alloc ~size_in_bytes, Deviceptr.mem_free)

(* [make] returns a value and what to call on it. The value from before a reset is dropped, or
   passed to the call and dropped then: only the calls [expected] follow. *)
let cleaned_up ?(explicit = false) ?(expected = []) make () =
  let ctx = use_primary () in
  let kept = ref None in
  let[@inline never] keep () = kept := Some (make ()) in
  keep ();
  let again = reset_and_reuse () in
  expect_calls expected (fun () ->
      let[@inline never] clean_up () =
        let value, call = Option.get !kept in
        if explicit then (
          call value;
          (* Every one of these calls can be repeated. *)
          call value)
      in
      clean_up ();
      kept := None);
  (* What is made after the reset is the driver's again. *)
  expect_calls [ "cu_mem_alloc"; "cu_mem_free" ] (fun () -> ignore (memory ()));
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again))

let event () =
  let event = Event.create () in
  Event.record event Stream.no_stream;
  (event, ignore)

let module_ () = (compile (), ignore)
let memory_freed_on_a_stream () = (fst (memory ()), fun ptr -> Stream.mem_free Stream.no_stream ptr)
let default_stream_memory () = (alloc_async Stream.no_stream, Stream.mem_free Stream.no_stream)

let capture () =
  let stream = Stream.create () in
  let ptr = Deviceptr.mem_alloc ~size_in_bytes in
  let module_ = compile () in
  Graph.begin_capture stream;
  launch module_ stream ptr;
  let graph = Graph.end_capture stream in
  Stream.destroy stream;
  graph

let graph () = (capture (), Graph.destroy)
let exec () = (Graph.instantiate (capture ()), Graph.exec_destroy)

let stream_with_work () =
  let stream = Stream.create () in
  launch (compile ()) stream (Stream.mem_alloc stream ~size_in_bytes);
  ignore (Delimited_event.record stream);
  (stream, Stream.destroy)

let stream_memory () =
  let stream = Stream.create () in
  (alloc_async stream, Stream.mem_free stream)

let destroyed_stream_memory () =
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  Stream.destroy stream;
  (ptr, Stream.mem_free stream)

let delimited_event () =
  let event = Delimited_event.record (Stream.create ()) in
  ( event,
    fun event ->
      Delimited_event.synchronize event;
      expect "the event is not released" (Delimited_event.is_released event) )

(* New memory at the address of memory from before the reset survives the clean-up of the latter. *)
let reused_address ?(explicit = false) make () =
  let ctx = use_primary () in
  let old = ref (Some (make ())) in
  let again = reset_and_reuse () in
  let[@inline never] same_address () =
    let old, _ = Option.get !old in
    let rec search tries others =
      let ptr, _ = make () in
      if Deviceptr.equal ptr old then Some ptr
      else if tries = 0 then None
      else search (tries - 1) (ptr :: others)
    in
    search 100 []
  in
  (match same_address () with
  | None -> prerr_endline "Not tested: the driver did not reuse the address"
  | Some fresh ->
      let[@inline never] clean_up () =
        let old, free = Option.get !old in
        if explicit then free old
      in
      clean_up ();
      old := None;
      collect ();
      Deviceptr.memset_d8 fresh Unsigned.UChar.one ~length:size_in_bytes;
      Context.synchronize ();
      Deviceptr.mem_free fresh);
  ignore (Sys.opaque_identity (ctx, again))

(* The reset ended the launch, and [no_stream] itself is never cleaned up. *)
let launch_on_no_stream () =
  let ctx = use_primary () in
  let[@inline never] launch () =
    let ptr = Deviceptr.mem_alloc ~size_in_bytes in
    launch (compile ()) Stream.no_stream ptr;
    watch ptr
  in
  let released = launch () in
  collect ();
  expect "released while the launch can be pending" (not !released);
  reset ();
  expect_calls [] ignore;
  expect "the reset did not let go of the launch's memory" !released;
  ignore (Sys.opaque_identity ctx)

let stream_lets_go ?(explicit = false) () =
  let ctx = use_primary () in
  let live = Stream.get_total_live_streams () in
  let stream = ref (Some (Stream.create ())) in
  let[@inline never] launch () =
    let stream = Option.get !stream in
    let ptr = Stream.mem_alloc stream ~size_in_bytes in
    launch (compile ()) stream ptr;
    (watch ptr, Delimited_event.record stream)
  in
  let released, event = launch () in
  let again = reset_and_reuse () in
  expect_calls [ "cu_mem_free" ] (fun () ->
      if explicit then Stream.destroy (Option.get !stream)
      else (
        (* Otherwise the event keeps its stream. *)
        Delimited_event.synchronize event;
        stream := None));
  expect "the stream did not let go of the launch's memory" !released;
  expect "the event is not released" (Delimited_event.is_released event);
  expect "the stream is counted as live" (Stream.get_total_live_streams () = live);
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again, stream))

(* What a stream uses stays with the process if the driver refuses to synchronize it. *)
let undrained_stream () =
  let ctx = use_primary () in
  let[@inline never] launch () =
    let stream = Stream.create () in
    let ptr = Stream.mem_alloc stream ~size_in_bytes in
    launch (compile ()) stream ptr;
    Graph.begin_capture stream;
    Stream.destroy stream;
    watch ptr
  in
  let released = launch () in
  collect ();
  expect "the stream was synchronized" (not !released);
  let again = reset_and_reuse () in
  expect_calls [ "cu_mem_free" ] ignore;
  expect "the reset did not let go of the launch's memory" !released;
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again))

(* The driver refuses most calls while a destroyed context is current. *)
let memory_without_context () =
  let ctx = use_primary () in
  let created = Context.create [] (Lazy.force device) in
  let old = ref [ fst (memory ()) ] in
  Context.set_current ctx;
  old := fst (stream_memory ()) :: fst (default_stream_memory ()) :: !old;
  reset ();
  expect_calls [ "cu_mem_free"; "cu_mem_free"; "cu_mem_free" ] (fun () -> old := []);
  (* The reset context is current again. *)
  let again = Context.get_primary (Lazy.force device) in
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, created, again))

(* [no_stream] is not a value from before the reset, so every use of it stays safe. *)
let event_on_no_stream () =
  let ctx = use_primary () in
  let event = Delimited_event.record Stream.no_stream in
  let again = reset_and_reuse () in
  expect_calls [ "cu_ctx_synchronize"; "cu_stream_synchronize" ] (fun () ->
      expect "no_stream still has the event"
        (Stream.total_unreleased_unfinished_delimited_events Stream.no_stream = (0, 0, 0));
      expect "the event is not released" (Delimited_event.is_released event);
      expect "the event is not finished" (Delimited_event.query event);
      Delimited_event.wait Stream.no_stream event;
      Context.synchronize ();
      Stream.synchronize Stream.no_stream);
  ignore (Sys.opaque_identity (ctx, again))

(* The driver also resets the context once its last reference is released. *)
let last_release () =
  let[@inline never] record_and_drop () =
    ignore (use_primary ());
    ignore (Delimited_event.record Stream.no_stream)
  in
  record_and_drop ();
  collect ();
  let again = use_primary () in
  Context.synchronize ();
  ignore (Sys.opaque_identity again)

exception Hook

(* What the driver created is gone when the hook raises, or returns. Only memory of
   [Stream.mem_alloc] is still there to be freed. *)
let reset_in_constructor () =
  let kept = ref [ use_primary () ] in
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"set_one" ~options:[] ~with_debug:false in
  let test ?(expected = []) ?(raising = Hook) call construct =
    let raised = ref false and calls = ref [] in
    let hook ~message ~status:_ =
      if !raised then calls := message :: !calls
      else if message = call then (
        kept := reset_and_reuse () :: !kept;
        raised := true;
        if raising = Hook then raise Hook)
    in
    with_hook hook (fun () ->
        (match construct () with
        | () -> failwith (call ^ ": no exception")
        | exception exn when exn = raising -> ());
        collect ());
    if !calls <> expected then failwith (call ^ ": driver calls: " ^ String.concat "; " !calls)
  in
  let on_stream f =
    let stream = Stream.create () in
    fun () -> f stream
  in
  let captured f =
    on_stream (fun stream ->
        Graph.begin_capture stream;
        f (Graph.end_capture stream))
  in
  test "cu_event_create" (fun () -> ignore (Event.create ()));
  test "cu_event_create"
    ~raising:(Use_after_free { func = "Delimited_event.record"; arg = "event" })
    (fun () -> ignore (Delimited_event.record Stream.no_stream));
  test "cu_event_record_with_flags" (fun () -> ignore (Delimited_event.record Stream.no_stream));
  test "cu_mem_alloc" (fun () -> ignore (Deviceptr.mem_alloc ~size_in_bytes));
  test "cu_mem_alloc_async" ~expected:[ "cu_mem_free" ] (fun () ->
      ignore (Stream.mem_alloc Stream.no_stream ~size_in_bytes));
  test "cu_mem_alloc_async" ~expected:[ "cu_mem_free" ]
    (on_stream (fun stream -> ignore (Stream.mem_alloc stream ~size_in_bytes)));
  test "cu_stream_create_with_priority" (fun () -> ignore (Stream.create ()));
  test "cu_module_load_data_ex" (fun () -> ignore (Module.load_data_ex ptx []));
  test "cu_stream_end_capture" (captured ignore);
  test "cu_graph_instantiate_with_flags" (captured (fun graph -> ignore (Graph.instantiate graph)));
  ignore (Sys.opaque_identity !kept)

(* The free is left to [Stream.destroy], which then finds the context reset. *)
let reset_in_destroy () =
  let ctx = use_primary () in
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  launch (compile ()) stream ptr;
  ignore (Delimited_event.record stream);
  let again = ref None and calls = ref [] in
  let hook ~message ~status:_ =
    if !again <> None then calls := message :: !calls
    else if message = "cu_stream_synchronize" then (
      Stream.mem_free stream ptr;
      again := Some (reset_and_reuse ()))
  in
  with_hook hook (fun () -> Stream.destroy stream);
  expect ("driver calls: " ^ String.concat "; " !calls) (!calls = [ "cu_mem_free" ]);
  expect "the memory is not marked as freed" (Deviceptr.is_freed ptr);
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again))

(* Another thread runs finalizers whenever the reset lets go of the runtime lock, so also while the
   driver destroys the context. It has more events than it can finalize meanwhile. The driver
   refuses to destroy one from then on, until the context is used again: then it crashes. *)
let finalizers_during_reset () =
  let ctx = use_primary () in
  let events = ref (List.init 20_000 (fun _ -> fst (event ()))) in
  let resetting = ref false and finished = ref false and during = ref 0 in
  let rec finalize_events () =
    match !events with
    | _ :: rest when not !finished ->
        events := rest;
        Gc.full_major ();
        if !resetting then incr during;
        Thread.yield ();
        finalize_events ()
    | _ -> ()
  in
  let thread = Thread.create finalize_events () in
  Thread.delay 0.05;
  let refused = ref false in
  let hook ~message ~status =
    if message = "cu_event_destroy" && not (is_success status) then refused := true
  in
  with_hook hook (fun () ->
      resetting := true;
      reset ();
      finished := true;
      Thread.join thread);
  expect "a finalizer called the driver after the context was destroyed" (not !refused);
  expect "no finalizer ran during the reset" (!during > 0);
  expect "too few events" (!events <> []);
  let again = use_primary () in
  events := [];
  collect ();
  ignore (Sys.opaque_identity (ctx, again))

let captured_nothing () =
  let stream = Stream.create () in
  Graph.begin_capture stream;
  let graph = Graph.end_capture stream in
  Stream.destroy stream;
  graph

(* The reset leaves a context of [Context.create] alone. *)
let created_context () =
  let ctx = use_primary () in
  let created = Context.create [] (Lazy.force device) in
  let in_context release = [ "cu_ctx_push_current"; release; "cu_ctx_pop_current" ] in
  let keep make =
    let kept = ref (Some (make ())) in
    fun () -> kept := None
  in
  let cases =
    [
      (keep event, [ "cu_event_destroy" ]);
      (keep memory, [ "cu_mem_free" ]);
      (keep default_stream_memory, in_context "cu_mem_free_async");
      (keep module_, in_context "cu_module_unload");
      (keep captured_nothing, [ "cu_graph_destroy" ]);
      (keep (fun () -> Graph.instantiate (captured_nothing ())), [ "cu_graph_exec_destroy" ]);
      ( keep (fun () ->
            let stream = Stream.create () in
            ignore (Delimited_event.record stream);
            stream),
        [ "cu_stream_synchronize"; "cu_stream_get_ctx" ]
        @ in_context "cu_event_destroy" @ [ "cu_stream_destroy" ] );
    ]
  in
  collect ();
  let again = reset_and_reuse () in
  List.iter (fun (drop, expected) -> expect_calls expected drop) cases;
  ignore (Sys.opaque_identity (ctx, created, again))

let cases =
  [
    ("event finalized", cleaned_up event);
    ("memory finalized", cleaned_up memory);
    ("memory freed", cleaned_up ~explicit:true memory);
    ("memory freed on a stream", cleaned_up ~explicit:true memory_freed_on_a_stream);
    ("no_stream's memory finalized", cleaned_up ~expected:[ "cu_mem_free" ] default_stream_memory);
    ( "no_stream's memory freed",
      cleaned_up ~explicit:true ~expected:[ "cu_mem_free_async" ] default_stream_memory );
    ("a stream's memory finalized", cleaned_up ~expected:[ "cu_mem_free" ] stream_memory);
    ("a stream's memory freed", cleaned_up ~explicit:true ~expected:[ "cu_mem_free" ] stream_memory);
    ( "a destroyed stream's memory finalized",
      cleaned_up ~expected:[ "cu_mem_free" ] destroyed_stream_memory );
    ( "a destroyed stream's memory freed",
      cleaned_up ~explicit:true ~expected:[ "cu_mem_free" ] destroyed_stream_memory );
    ("module finalized", cleaned_up module_);
    ("graph finalized", cleaned_up graph);
    ("graph destroyed", cleaned_up ~explicit:true graph);
    ("executable graph finalized", cleaned_up exec);
    ("executable graph destroyed", cleaned_up ~explicit:true exec);
    ("stream finalized", cleaned_up ~expected:[ "cu_mem_free" ] stream_with_work);
    ("stream destroyed", cleaned_up ~explicit:true ~expected:[ "cu_mem_free" ] stream_with_work);
    ("delimited event synchronized", cleaned_up ~explicit:true delimited_event);
    ("memory finalized after its address was reused", reused_address memory);
    ("memory freed after its address was reused", reused_address ~explicit:true memory);
    ("a launch on no_stream lets go", launch_on_no_stream);
    ("a finalized stream lets go", fun () -> stream_lets_go ());
    ("a destroyed stream lets go", stream_lets_go ~explicit:true);
    ("a stream that was not synchronized lets go", undrained_stream);
    ("memory finalized before the context is used again", memory_without_context);
    ("no_stream after an event", event_on_no_stream);
    ("no_stream after the last release of the context", last_release);
    ("reset in a constructor's hook", reset_in_constructor);
    ("reset in the hook of Stream.destroy", reset_in_destroy);
    ("finalizers during the reset", finalizers_during_reset);
    ("values of a created context", created_context);
  ]

let () =
  match Sys.argv with
  | [| _; name |] ->
      init ();
      (List.assoc name cases) ()
  | _ ->
      let passes (name, _) =
        let status = Sys.command (Filename.quote_command Sys.executable_name [ name ]) in
        if status = 0 then Printf.printf "%s: PASS\n%!" name
        else Printf.eprintf "%s: FAIL, exit status %d\n%!" name status;
        status = 0
      in
      if List.mem false (List.map passes cases) then exit 1
