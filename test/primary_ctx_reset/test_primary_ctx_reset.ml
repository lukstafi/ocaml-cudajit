(* What [Device.primary_ctx_reset] destroyed is cleaned up without the driver, by a finalizer and by
   an explicit call. A mistake can crash the process, so each case has one of its own. *)
open Cuda

let expect what condition = if not condition then failwith what

(* For a case that could not make happen what it is about. *)
exception Not_tested of string

(* For a case that this version of OCaml cannot run. *)
exception Skipped of string

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

(* An action of [at_allocation] can run between reading and writing the list, and add to it too. *)
let rec add_to list item =
  let old = Atomic.get list in
  if not (Atomic.compare_and_set list old (item :: old)) then add_to list item

(* The driver calls during [f] and a collection after it. A value of the primary context is left
   out: the driver counts these over a reset, so each is still released. *)
let calls_of f =
  let calls = Atomic.make [] in
  let hook ~message ~status =
    if message <> "cu_device_primary_ctx_release" then
      add_to calls (if is_success status then message else message ^ " refused")
  in
  with_hook hook (fun () ->
      f ();
      collect ());
  List.rev (Atomic.get calls)

let expect_calls expected f =
  let calls = calls_of f in
  if calls <> expected then failwith ("driver calls: " ^ String.concat "; " calls)

let device = lazy (Device.get ~ordinal:0)

let use_primary () =
  let ctx = Context.get_primary (Lazy.force device) in
  Context.set_current ctx;
  ctx

(* Pops the whole stack of contexts, and returns it. *)
let rec unwind () =
  match Context.pop_current () with ctx -> ctx :: unwind () | exception Cuda_error _ -> []

let reset () = Device.primary_ctx_reset (Lazy.force device)

(* The context has to be retained again before use, and has the same address. *)
let reset_and_reuse () =
  reset ();
  use_primary ()

let source =
  {|extern "C" __global__ void set_one(float *x) { *x = 1.0f; }
extern "C" __global__ void spin(volatile float *x, int n) { for (int i = 0; i < n; ++i) *x = i; }|}

let ptx = lazy (Nvrtc.compile_to_ptx ~cu_src:source ~name:"kernels" ~options:[] ~with_debug:false)
let compile () = Module.load_data_ex (Lazy.force ptx) []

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

let[@inline never] watched_launch stream =
  let ptr = Deviceptr.mem_alloc ~size_in_bytes in
  launch (compile ()) stream ptr;
  watch ptr

let memory () = (Deviceptr.mem_alloc ~size_in_bytes, Deviceptr.mem_free)

(* Runs [f], and [action] at its [n]th allocation, as the hook of an unrelated finalizer could.
   [later] runs at each one after that. Without [binding], the allocations of the generated binding
   do not count: it allocates the status of a driver call before the library can see it. Returns
   whether [f] got that far, and its result. *)
let at_allocation ?(later = ignore) ?(binding = true) n action f =
  let allocations = ref 0 in
  let in_binding (allocation : Gc.Memprof.allocation) =
    match Printexc.backtrace_slots allocation.callstack with
    | Some slots when Array.length slots > 0 -> (
        match Printexc.Slot.location slots.(0) with
        | Some { filename; _ } -> Filename.basename (Filename.dirname filename) = "cuda_ffi"
        | None -> false)
    | _ -> false
  in
  let on_alloc allocation =
    if binding || not (in_binding allocation) then (
      incr allocations;
      if !allocations = n then action () else if !allocations > n then later ());
    None
  in
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  (match Scanf.sscanf Sys.ocaml_version "%d.%d" (fun major minor -> (major, minor)) with
  | 5, (0 | 1 | 2) -> raise (Skipped "OCaml 5.0 to 5.2 lack Gc.Memprof")
  | _ -> ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:1 tracker));
  let result = Fun.protect ~finally:Gc.Memprof.stop f in
  (!allocations >= n, result)

(* Runs [test 1], [test 2] and so on, as long as they reach that allocation. *)
let at_each_allocation test =
  let rec loop n = if test n then loop (n + 1) else expect "no allocations" (n > 1) in
  loop 1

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

let stream_with_event () =
  let stream = Stream.create () in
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
      if Deviceptr.equal ptr old then ptr
      else if tries = 0 then raise (Not_tested "the driver did not reuse the address")
      else search (tries - 1) (ptr :: others)
    in
    search 100 []
  in
  let fresh = same_address () in
  let[@inline never] clean_up () =
    let old, free = Option.get !old in
    if explicit then free old;
    watch old
  in
  let collected = clean_up () in
  old := None;
  collect ();
  expect "the old memory was not finalized" !collected;
  Deviceptr.memset_d8 fresh Unsigned.UChar.one ~length:size_in_bytes;
  Context.synchronize ();
  Deviceptr.mem_free fresh;
  ignore (Sys.opaque_identity (ctx, again))

(* The reset ended the launch, and [no_stream] itself is never cleaned up. *)
let launch_on_no_stream () =
  let ctx = use_primary () in
  let released = watched_launch Stream.no_stream in
  collect ();
  expect "released while the launch can be pending" (not !released);
  reset ();
  expect_calls [] ignore;
  expect "the reset did not let go of the launch's memory" !released;
  ignore (Sys.opaque_identity ctx)

(* The program keeps what counts as released: the event, and the stream if that is destroyed. *)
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
      if explicit then Stream.destroy (Option.get !stream) else stream := None);
  expect "the stream did not let go of the launch's memory" !released;
  expect "the event is not released" (Delimited_event.is_released event);
  expect "the stream is counted as live" (Stream.get_total_live_streams () = live);
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again, stream, event))

let[@inline never] watched_graph () =
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  let module_ = compile () in
  Graph.begin_capture stream;
  launch module_ stream ptr;
  let graph = Graph.end_capture stream in
  Stream.destroy stream;
  (watch ptr, graph)

(* The graph and the executable graph each let go of what was captured. *)
let graphs_let_go () =
  let ctx = use_primary () in
  let released, graph = watched_graph () in
  let exec = Graph.instantiate graph in
  let again = reset_and_reuse () in
  expect_calls [] (fun () -> Graph.destroy graph);
  expect "the executable graph does not retain the memory" (not !released);
  expect_calls [ "cu_mem_free" ] (fun () -> Graph.exec_destroy exec);
  expect "the graphs did not let go of the launch's memory" !released;
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again, graph, exec))

(* What a stream uses stays with the process if the driver refuses to synchronize it. *)
let[@inline never] undrained_launch () =
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  launch (compile ()) stream ptr;
  Graph.begin_capture stream;
  Stream.destroy stream;
  watch ptr

let undrained_stream () =
  let ctx = use_primary () in
  let released = undrained_launch () in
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
  test "cu_module_load_data_ex" (fun () -> ignore (compile ()));
  test "cu_stream_end_capture" (captured ignore);
  test "cu_graph_instantiate_with_flags" (captured (fun graph -> ignore (Graph.instantiate graph)));
  ignore (Sys.opaque_identity !kept)

(* The hook can return, too. *)
let reset_while_recording () =
  let ctx = use_primary () in
  let again = ref None in
  let hook ~message ~status:_ =
    if message = "cu_event_record_with_flags" then again := Some (reset_and_reuse ())
  in
  let event = with_hook hook (fun () -> Delimited_event.record Stream.no_stream) in
  expect "the event is not released" (Delimited_event.is_released event);
  expect "no_stream has the event"
    (Stream.total_unreleased_unfinished_delimited_events Stream.no_stream = (0, 0, 0));
  ignore (Sys.opaque_identity (ctx, again))

(* The free is left to [Stream.destroy], which then finds the context reset. *)
let reset_in_destroy call expected () =
  let ctx = use_primary () in
  let stream = Stream.create () in
  let ptr = Stream.mem_alloc stream ~size_in_bytes in
  launch (compile ()) stream ptr;
  ignore (Delimited_event.record stream);
  let again = ref None and calls = ref [] in
  let hook ~message ~status:_ =
    if !again <> None then calls := message :: !calls
    else (
      if message = "cu_stream_synchronize" then Stream.mem_free stream ptr;
      if message = call then again := Some (reset_and_reuse ()))
  in
  with_hook hook (fun () -> Stream.destroy stream);
  expect ("driver calls: " ^ String.concat "; " !calls) (!calls = expected);
  expect "the memory is not marked as freed" (Deviceptr.is_freed ptr);
  expect_no_leak ();
  ignore (Sys.opaque_identity (ctx, again))

(* What the clean-up of a value from before the reset, or from another context, does wrong: the
   driver refuses it, or crashes. *)
let expect_accepted calls =
  let refused = List.filter (fun call -> String.contains call ' ') calls in
  if refused <> [] then failwith (String.concat "; " refused)

(* A finalizer's hook makes another context current, or resets this one, at each allocation of a
   constructor. The value belongs to the context that the driver used, as it was then. [context_of]
   asks the driver for that, if it can tell. *)
let constructor_interrupted ?context_of make switch () =
  let primary = use_primary () in
  let created = Context.create [] (Lazy.force device) in
  let kept = ref [ primary ] and cleaned = ref 0 and skipped = ref 0 in
  ignore (Sys.opaque_identity (make ()));
  collect ();
  let make_at n ~first action =
    Context.set_current first;
    let reached, value = at_allocation n action make in
    (reached, ref (Some value))
  in
  let in_created value =
    Option.map (fun context_of -> context_of (Option.get !value) = created) context_of
  in
  let check (value, survives) =
    let calls = calls_of (fun () -> value := None) in
    expect_accepted calls;
    incr (if calls = [] then skipped else cleaned);
    Option.iter
      (fun survives -> expect "cleaned up if and only if it survived" (survives = (calls <> [])))
      survives
  in
  let values = ref [] in
  let check_all () =
    if switch <> `Reset then kept := [ reset_and_reuse () ];
    List.iter check !values;
    values := []
  in
  at_each_allocation (fun n ->
      let switched first second =
        let reached, value = make_at n ~first (fun () -> Context.set_current second) in
        (reached, value, in_created value)
      in
      let reached, value, survives =
        match switch with
        | `To_primary -> switched created primary
        | `To_created -> switched primary created
        | `Reset ->
            (* What a switch puts in the other context is made after the interruption. *)
            let _, _, after = switched primary created in
            let reached, value =
              make_at n ~first:primary (fun () -> kept := [ reset_and_reuse () ])
            in
            (reached, value, if reached then after else Some true)
      in
      values := (value, survives) :: !values;
      (* A reset takes long, and a stream much memory. *)
      if switch = `Reset || n mod 16 = 0 then check_all ();
      reached);
  check_all ();
  expect "the driver call was never on both sides" (!cleaned > 0 && !skipped > 0);
  ignore (Sys.opaque_identity (primary, created, !kept))

(* Another finalizer raises at each allocation of [Stream.create]. *)
let exception_in_stream_create () =
  let ctx = use_primary () in
  let live = Stream.get_total_live_streams () and destroyed = ref 0 in
  at_each_allocation (fun n ->
      let reached = ref true in
      let[@inline never] create () =
        match at_allocation n (fun () -> raise Exit) Stream.create with
        | reached_n, stream ->
            reached := reached_n;
            ignore (Sys.opaque_identity stream)
        | exception Exit -> ()
      in
      let calls = calls_of create in
      expect_accepted calls;
      let destructions = List.length (List.filter (( = ) "cu_stream_destroy") calls) in
      expect "the stream was destroyed twice" (destructions <= 1);
      if !reached then destroyed := !destroyed + destructions;
      expect "the live streams are miscounted" (Stream.get_total_live_streams () = live);
      !reached);
  expect "never after the stream was created" (!destroyed > 0);
  ignore (Sys.opaque_identity ctx)

(* Another finalizer raises at each allocation of [release]. The caller's stack of contexts must
   stay as it was, and no event may be destroyed twice. *)
let exception_in_release release () =
  let make () = Context.create [] (Lazy.force device) in
  let context = make () in
  let below = make () in
  let caller = make () in
  ignore (unwind ());
  at_each_allocation (fun n ->
      Context.push_current context;
      let stream = Stream.create () in
      let events = List.init 2 (fun _ -> Delimited_event.record stream) in
      ignore (Context.pop_current ());
      List.iter Context.push_current [ below; caller ];
      let reached =
        match at_allocation ~binding:false n (fun () -> raise Exit) (fun () -> release stream) with
        | reached, () -> reached
        | exception Exit -> true
      in
      expect "the stack of contexts changed" (unwind () = [ caller; below ]);
      expect_accepted (calls_of (fun () -> Stream.destroy stream));
      ignore (Sys.opaque_identity events);
      reached);
  ignore (Sys.opaque_identity (context, below, caller))

(* Another finalizer raises at each allocation of a reset. If the driver has made the reset, what
   the launches used is let go of. And the last wrapper of the context still releases it, so the
   reset has given back its own reference. *)
let exception_in_reset () =
  let ended = ref 0 in
  at_each_allocation (fun n ->
      let[@inline never] interrupted () =
        let ctx = use_primary () in
        let released = undrained_launch () in
        let stream = Stream.create () in
        let released_too = watched_launch stream in
        let witness = Delimited_event.record stream in
        collect ();
        expect "a stream was synchronized" (not (!released || !released_too));
        let reached =
          match at_allocation n (fun () -> raise Exit) reset with
          | reached, () -> reached
          | exception Exit -> true
        in
        if Delimited_event.is_released witness then (
          if reached then incr ended;
          collect ();
          expect "the reset did not let go of a launch's memory" (!released && !released_too))
        else reset ();
        ignore (Sys.opaque_identity (ctx, stream));
        reached
      in
      let reached = interrupted () in
      let[@inline never] use_again () = ignore (Sys.opaque_identity (use_primary ())) in
      use_again ();
      collect ();
      (match Context.synchronize () with
      | () -> failwith "the context is still retained"
      | exception Cuda_error _ -> ());
      reached);
  expect "never after the driver's reset" (!ended > 0)

(* The hook of [Event.create] retains the context once more, and another finalizer raises at each
   allocation of that. The event still retains the context. This goes from the last allocation to
   the first: an exception just after the driver's retain loses that reference, which would then
   keep the context in all that follows. *)
let exception_in_get_primary () =
  let create_event n action =
    let reached = ref None in
    let retain () = ignore (Sys.opaque_identity (Context.get_primary (Lazy.force device))) in
    let hook ~message ~status:_ =
      if message = "cu_event_create" && !reached = None then
        reached :=
          Some
            (match at_allocation n action retain with
            | reached, () -> reached
            | exception Exit -> true)
    in
    let[@inline never] make () =
      let ctx = use_primary () in
      let event = with_hook hook Event.create in
      ignore (Sys.opaque_identity ctx);
      event
    in
    let event = ref (Some (make ())) in
    collect ();
    (* The driver refuses this once the last reference to the context is gone. *)
    Context.synchronize ();
    expect_accepted (calls_of (fun () -> event := None));
    Option.get !reached
  in
  let last = ref 0 in
  at_each_allocation (fun n ->
      let reached = create_event n ignore in
      if reached then last := n;
      reached);
  for n = !last downto 1 do
    ignore (create_event n (fun () -> raise Exit))
  done

(* Another finalizer raises at each allocation of [Context.create], once the driver has made the new
   context. That must not stay current: nothing retains it, so a collection would destroy it under
   what is made in it. An exception in the generated binding can still leave it current. *)
let exception_in_context_create () =
  let caller = Context.create [] (Lazy.force device) in
  let interrupted = ref 0 in
  at_each_allocation (fun n ->
      let raise_exit () = if Context.get_current () <> caller then raise Exit in
      let make () = Context.create [] (Lazy.force device) in
      let[@inline never] create () =
        match at_allocation ~binding:false n raise_exit make with
        | reached, ctx -> (reached, unwind () = [ ctx; caller ])
        | exception Exit ->
            incr interrupted;
            (true, unwind () = [ caller ])
      in
      let reached, unchanged = create () in
      expect "the stack of contexts changed" unchanged;
      collect ();
      Context.push_current caller;
      reached);
  expect "never interrupted" (!interrupted > 0);
  ignore (Sys.opaque_identity caller)

(* A finalizer's hook makes a context, and makes it current, at each allocation of [Stream.create].
   The program drops it at once, and there is a collection at each later allocation. The stream
   retains the context if the driver used it. The driver tells: it can also be gone before that. *)
let context_made_in_constructor make_context () =
  let first = Context.create [] (Lazy.force device) in
  let used = ref 0 and unused = ref 0 in
  at_each_allocation (fun n ->
      let made = ref None and released = ref false in
      let[@inline never] switch () =
        let ctx = make_context () in
        Context.set_current ctx;
        (* This does not retain it. *)
        made := Some (Context.sexp_of_t ctx)
      in
      let[@inline never] create () =
        Context.set_current first;
        match at_allocation ~later:Gc.full_major n switch Stream.create with
        | exception Cuda_error { status; _ }
          when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_CONTEXT_IS_DESTROYED" ->
            true
        | false, _ -> false
        | true, stream ->
            collect ();
            let is_used = !made = Some (Context.sexp_of_t (Stream.get_context stream)) in
            incr (if is_used then used else unused);
            expect "the context was released if and only if the stream did not use it"
              (!released <> is_used);
            ignore (Sys.opaque_identity stream);
            true
      in
      (* It must not allocate: a collection there runs it again, in the middle of an update. *)
      let hook ~message ~status:_ =
        if message = "cu_ctx_destroy" || message = "cu_device_primary_ctx_release" then
          released := true
      in
      let reached = with_hook hook create in
      expect_accepted (calls_of ignore);
      reached);
  expect "the driver call was never on both sides" (!used > 0 && !unused > 0);
  ignore (Sys.opaque_identity first)

let interrupted =
  let stream = constructor_interrupted ~context_of:Stream.get_context Stream.create in
  [
    ("Stream.create interrupted by a switch to the primary context", stream `To_primary);
    ("Stream.create interrupted by a switch from the primary context", stream `To_created);
    ("Stream.create interrupted by a reset", stream `Reset);
    ( "Event.create interrupted by a switch to the primary context",
      constructor_interrupted Event.create `To_primary );
    ( "Deviceptr.mem_alloc interrupted by a switch to the primary context",
      constructor_interrupted memory `To_primary );
    ( "Module.load_data_ex interrupted by a switch to the primary context",
      constructor_interrupted compile `To_primary );
  ]

(* A finalizer's hook resets the context at each allocation of a reset, and uses it again. The event
   and the launch from between the two are of one origin: both survive, or neither. *)
let reset_in_reset () =
  let ctx = use_primary () in
  let kept = ref [] and survived = ref 0 and ended = ref 0 in
  at_each_allocation (fun n ->
      let inner = ref None in
      let[@inline never] nested () =
        kept := [ reset_and_reuse () ];
        let ptr = Deviceptr.mem_alloc ~size_in_bytes in
        launch (compile ()) Stream.no_stream ptr;
        inner := Some (Event.create (), Delimited_event.record Stream.no_stream, watch ptr)
      in
      let reached, () = at_allocation n nested reset in
      kept := use_primary () :: !kept;
      let[@inline never] check () =
        match !inner with
        | None -> ()
        | Some (_, delimited, released) ->
            collect ();
            let is_ended = Delimited_event.is_released delimited in
            incr (if is_ended then ended else survived);
            expect "the launch and the event disagree" (!released = is_ended)
      in
      check ();
      expect_accepted
        (calls_of (fun () ->
             inner := None;
             Context.synchronize ()));
      reached);
  expect "the outer reset was never on both sides" (!survived > 0 && !ended > 0);
  ignore (Sys.opaque_identity (ctx, !kept))

(* A finalizer's hook resets the context once the driver has accepted a launch, before that is
   recorded on [no_stream]. *)
let reset_after_launch () =
  let ctx = use_primary () in
  let created = Context.create [] (Lazy.force device) in
  let kept = ref [ ctx ] and tested = ref 0 in
  let[@inline never] launch_at n action =
    Context.set_current ctx;
    let ptr = Deviceptr.mem_alloc ~size_in_bytes in
    let kernel = Module.get_function (compile ()) ~name:"set_one" in
    let released = watch ptr in
    let run () =
      Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 Stream.no_stream
        [ Stream.Tensor ptr ]
    in
    match at_allocation n action run with
    | reached, () -> Some (reached, released)
    | exception Cuda_error _ -> None
  in
  at_each_allocation (fun n ->
      (* In another context the driver refuses the kernel, so this tells whether the launch comes
         first. A reset before it would destroy the kernel. *)
      match launch_at n (fun () -> Context.set_current created) with
      | None -> true
      | Some (false, _) -> false
      | Some (true, _) -> (
          match launch_at n (fun () -> kept := reset_and_reuse () :: !kept) with
          | Some (true, released) ->
              collect ();
              expect "the launch's memory is still retained" !released;
              incr tested;
              true
          | _ -> failwith "the launch took another course"));
  expect "never after the launch" (!tested > 0);
  ignore (Sys.opaque_identity (created, !kept))

(* [calls_of] has every call of an action that runs at an allocation, also at one of its hook. *)
let calls_of_nested_action () =
  let ctx = use_primary () in
  at_each_allocation (fun n ->
      let reached = ref false in
      let calls =
        calls_of (fun () ->
            let synchronize () = Stream.synchronize Stream.no_stream in
            reached := fst (at_allocation n Context.synchronize synchronize))
      in
      let nested = if !reached then [ "cu_ctx_synchronize" ] else [] in
      expect
        ("driver calls: " ^ String.concat "; " calls)
        (List.sort compare calls = nested @ [ "cu_stream_synchronize" ]);
      !reached);
  ignore (Sys.opaque_identity ctx)

(* A finalizer's hook resets the context at each allocation of a clean-up. *)
let clean_up_interrupted make () =
  let kept = ref [ use_primary () ] in
  at_each_allocation (fun n ->
      let reached = ref false in
      let calls =
        calls_of (fun () ->
            let value, clean_up = make () in
            let action () = kept := reset_and_reuse () :: !kept in
            reached := fst (at_allocation n action (fun () -> clean_up value)))
      in
      expect_accepted calls;
      expect_no_leak ();
      !reached);
  ignore (Sys.opaque_identity !kept)

(* A finalizer's hook destroys the stream at each allocation of a free on it. *)
let destroy_in_free () =
  let ctx = use_primary () in
  at_each_allocation (fun n ->
      let stream = Stream.create () in
      let ptr = Stream.mem_alloc stream ~size_in_bytes in
      let action () = Stream.destroy stream in
      let reached, () = at_allocation n action (fun () -> Stream.mem_free stream ptr) in
      expect "the memory is not marked as freed" (Deviceptr.is_freed ptr);
      Stream.destroy stream;
      reached);
  expect_no_leak ();
  ignore (Sys.opaque_identity ctx)

(* A finalizer's hook destroys the stream at each allocation of an allocation on it. The driver must
   not get the handle after that. *)
let destroy_in_alloc () =
  let ctx = use_primary () in
  let refused = ref 0 and made = ref 0 in
  at_each_allocation (fun n ->
      let stream = Stream.create () in
      let action () = Stream.destroy stream in
      let make () = Stream.mem_alloc stream ~size_in_bytes in
      let reached =
        match at_allocation n action make with
        | reached, ptr ->
            if reached then incr made;
            Stream.mem_free stream ptr;
            reached
        | exception Use_after_free _ ->
            incr refused;
            true
      in
      Stream.destroy stream;
      (* The entry of a lookup that did not finish would add allocations to the next. *)
      collect ();
      reached);
  expect "never both before and after the driver call" (!refused > 0 && !made > 0);
  expect_no_leak ();
  ignore (Sys.opaque_identity ctx)

(* A finalizer's hook destroys a value at each allocation of [call], which uses it. [make] returns
   the value and what to call. The call either reaches the driver, which accepts it, or is refused
   by the library without the hook hearing of [message]. *)
let destroy_in_call ~message ~func ~arg ~destroy make () =
  let ctx = use_primary () in
  let run n =
    let value, call = make () in
    let reports = ref [] in
    let hook ~message:reported ~status =
      if reported = message then reports := is_success status :: !reports
    in
    let outcome =
      with_hook hook (fun () ->
          match at_allocation n (fun () -> destroy value) call with
          | reached, () -> `Made reached
          | exception Use_after_free refused when refused.func = func && refused.arg = arg ->
              `Refused)
    in
    expect "the hook did not hear of the call as it should"
      (!reports = if outcome = `Refused then [] else [ true ]);
    destroy value;
    (* The device can meet a freed address after the driver accepted the call. *)
    Context.synchronize ();
    (* The entry of a lookup that did not finish would add allocations to the next. *)
    collect ();
    outcome
  in
  (* Uninterrupted. *)
  expect "the call fails by itself" (run 0 = `Made true);
  let refused = ref 0 and made = ref 0 in
  at_each_allocation (fun n ->
      match run n with
      | `Refused ->
          incr refused;
          true
      | `Made reached ->
          if reached then incr made;
          reached);
  expect "never both before and after the driver call" (!refused > 0 && !made > 0);
  ignore (Sys.opaque_identity ctx)

let destroy_stream_in_launch =
  destroy_in_call ~message:"cu_launch_kernel" ~func:"Stream.launch_kernel" ~arg:"stream"
    ~destroy:Stream.destroy (fun () ->
      let stream = Stream.create () in
      let kernel = Module.get_function (compile ()) ~name:"set_one" in
      let ptr = Deviceptr.mem_alloc ~size_in_bytes in
      ( stream,
        fun () ->
          Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
            [ Stream.Tensor ptr ] ))

(* The driver attaches managed memory only, which this library does not allocate. *)
let destroy_stream_in_attach_mem () =
  let ptx =
    Nvrtc.compile_to_ptx ~cu_src:"__managed__ int shared[4];" ~name:"managed" ~options:[]
      ~with_debug:false
  in
  destroy_in_call ~message:"cu_stream_attach_mem_async" ~func:"Stream.attach_mem" ~arg:"stream"
    ~destroy:Stream.destroy
    (fun () ->
      let stream = Stream.create () in
      let ptr, _size = Module.get_global (Module.load_data_ex ptx []) ~name:"shared" in
      (stream, fun () -> Stream.attach_mem stream ptr 0 Stream.GLOBAL))
    ()

(* For the calls that check the memory and the stream together. *)
let destroy_stream_in_memset =
  destroy_in_call ~message:"cu_memset_d8_async" ~func:"Stream.memset_d8" ~arg:"stream"
    ~destroy:Stream.destroy (fun () ->
      let stream = Stream.create () in
      let ptr = Deviceptr.mem_alloc ~size_in_bytes in
      (stream, fun () -> Stream.memset_d8 ptr (Unsigned.UChar.of_int 1) ~length:4 stream))

let destroy_stream_in_get_context =
  destroy_in_call ~message:"cu_stream_get_ctx" ~func:"Stream.get_context" ~arg:"stream"
    ~destroy:Stream.destroy (fun () ->
      let stream = Stream.create () in
      (stream, fun () -> ignore (Stream.get_context stream)))

(* With an event to release, the synchronization goes on after its driver call. The destruction by a
   finalizer's hook releases the event too. *)
let destroy_stream_in_synchronize () =
  let ctx = use_primary () in
  let refused = ref 0 and made = ref 0 in
  at_each_allocation (fun n ->
      let stream = Stream.create () in
      let event = Delimited_event.record stream in
      let events = ref 0 and streams = ref 0 and errors = ref 0 in
      (* It must not allocate: the destruction would run in the middle of it. *)
      let hook ~message ~status =
        if not (is_success status) then incr errors;
        if message = "cu_event_destroy" then incr events
        else if message = "cu_stream_destroy" then incr streams
      in
      let action () = Stream.destroy stream in
      let reached =
        with_hook hook (fun () ->
            let reached =
              match at_allocation n action (fun () -> Stream.synchronize stream) with
              | reached, () ->
                  if reached then incr made;
                  reached
              | exception Use_after_free _ ->
                  incr refused;
                  true
            in
            Stream.destroy stream;
            reached)
      in
      expect "the driver refused a call" (!errors = 0);
      expect "the event was not destroyed once" (!events = 1);
      expect "the stream was not destroyed once" (!streams = 1);
      expect "the event is not released" (Delimited_event.is_released event);
      reached);
  expect "never both before and after the driver call" (!refused > 0 && !made > 0);
  ignore (Sys.opaque_identity ctx)

let destroy_graph_in_instantiate =
  destroy_in_call ~message:"cu_graph_instantiate_with_flags" ~func:"Graph.instantiate" ~arg:"graph"
    ~destroy:Graph.destroy (fun () ->
      let graph = capture () in
      (graph, fun () -> ignore (Graph.instantiate graph)))

let graph_launch () =
  let exec = Graph.instantiate (capture ()) and stream = Stream.create () in
  (exec, stream, fun () -> Graph.launch exec stream)

(* An executable graph may be destroyed only once its launches are finished. *)
let destroy_exec_in_graph_launch =
  destroy_in_call ~message:"cu_graph_launch" ~func:"Graph.launch" ~arg:"exec"
    ~destroy:(fun (exec, stream) ->
      Stream.synchronize stream;
      Graph.exec_destroy exec)
    (fun () ->
      let exec, stream, call = graph_launch () in
      ((exec, stream), call))

let destroy_stream_in_graph_launch =
  destroy_in_call ~message:"cu_graph_launch" ~func:"Graph.launch" ~arg:"stream"
    ~destroy:Stream.destroy (fun () ->
      let _exec, stream, call = graph_launch () in
      (stream, call))

(* The calls that take the address of memory, and the argument that is freed in each. *)
let free_memory_in_calls =
  let host = Bigarray.(Array1.create char c_layout) size_in_bytes in
  let host = Bigarray.genarray_of_array1 host in
  let current () = Context.get_current () in
  let u8 = Unsigned.UChar.of_int 1 and u16 = Unsigned.UShort.of_int 1 in
  let u32 = Unsigned.UInt32.of_int 1 in
  let case ?(arg = "ptr") func message call =
    ( Printf.sprintf "Deviceptr.mem_free of %s in %s" arg func,
      destroy_in_call ~message ~func ~arg ~destroy:Deviceptr.mem_free (fun () ->
          (* The driver puts small allocations into one block, where a freed address stays mapped
             and a kernel can still write to it. *)
          let ptr = Deviceptr.mem_alloc ~size_in_bytes:(16 * size_in_bytes) in
          let other = Deviceptr.mem_alloc ~size_in_bytes in
          (ptr, call ptr other (Stream.create ()))) )
  in
  let launch suffix param =
    case ~arg:("kernel (from 0) parameter 0" ^ suffix) "Stream.launch_kernel" "cu_launch_kernel"
      (fun ptr _ stream ->
        let kernel = Module.get_function (compile ()) ~name:"set_one" in
        fun () ->
          Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
            [ param ptr ])
  in
  [
    case ~arg:"dst" "Deviceptr.memcpy_H_to_D" "cu_memcpy_H_to_D" (fun ptr _ _ () ->
        Deviceptr.memcpy_H_to_D ~dst:ptr ~src:host ());
    case ~arg:"src" "Deviceptr.memcpy_D_to_H" "cu_memcpy_D_to_H" (fun ptr _ _ () ->
        Deviceptr.memcpy_D_to_H ~dst:host ~src:ptr ());
    case ~arg:"dst" "Deviceptr.memcpy_D_to_D" "cu_memcpy_D_to_D" (fun ptr other _ () ->
        Deviceptr.memcpy_D_to_D ~size_in_bytes ~dst:ptr ~src:other ());
    case ~arg:"src" "Deviceptr.memcpy_D_to_D" "cu_memcpy_D_to_D" (fun ptr other _ () ->
        Deviceptr.memcpy_D_to_D ~size_in_bytes ~dst:other ~src:ptr ());
    case ~arg:"dst" "Deviceptr.memcpy_peer" "cu_memcpy_peer" (fun ptr other _ ->
        let dst_ctx = current () and src_ctx = current () in
        fun () -> Deviceptr.memcpy_peer ~size_in_bytes ~dst:ptr ~dst_ctx ~src:other ~src_ctx ());
    case "Deviceptr.memset_d8" "cu_memset_d8" (fun ptr _ _ () ->
        Deviceptr.memset_d8 ptr u8 ~length:4);
    case "Deviceptr.memset_d16" "cu_memset_d16" (fun ptr _ _ () ->
        Deviceptr.memset_d16 ptr u16 ~length:4);
    case "Deviceptr.memset_d32" "cu_memset_d32" (fun ptr _ _ () ->
        Deviceptr.memset_d32 ptr u32 ~length:4);
    case ~arg:"dst" "Stream.memcpy_H_to_D" "cu_memcpy_H_to_D_async" (fun ptr _ stream () ->
        Stream.memcpy_H_to_D ~dst:ptr ~src:host stream);
    case ~arg:"src" "Stream.memcpy_D_to_H" "cu_memcpy_D_to_H_async" (fun ptr _ stream () ->
        Stream.memcpy_D_to_H ~dst:host ~src:ptr stream);
    case ~arg:"dst" "Stream.memcpy_D_to_D" "cu_memcpy_D_to_D_async" (fun ptr other stream () ->
        Stream.memcpy_D_to_D ~size_in_bytes ~dst:ptr ~src:other stream);
    case ~arg:"dst" "Stream.memcpy_peer" "cu_memcpy_peer_async" (fun ptr other stream ->
        let dst_ctx = current () and src_ctx = current () in
        fun () -> Stream.memcpy_peer ~size_in_bytes ~dst:ptr ~dst_ctx ~src:other ~src_ctx stream);
    case "Stream.memset_d8" "cu_memset_d8_async" (fun ptr _ stream () ->
        Stream.memset_d8 ptr u8 ~length:4 stream);
    case "Stream.memset_d16" "cu_memset_d16_async" (fun ptr _ stream () ->
        Stream.memset_d16 ptr u16 ~length:4 stream);
    case "Stream.memset_d32" "cu_memset_d32_async" (fun ptr _ stream () ->
        Stream.memset_d32 ptr u32 ~length:4 stream);
    launch "" (fun ptr -> Stream.Tensor ptr);
    launch " (base)" (fun ptr -> Stream.Tensor_at (Deviceptr.offset ptr ~bytes:4));
  ]

(* A finalizer frees a stream's memory at each allocation of the stream's destruction, which finds
   the context reset. *)
let free_in_destroy () =
  let kept = ref [ use_primary () ] and streams = ref [] in
  let next () =
    (* A reset takes long. *)
    if !streams = [] then (
      let make _ =
        let stream = Stream.create () in
        (stream, Stream.mem_alloc stream ~size_in_bytes)
      in
      streams := List.init 16 make;
      kept := reset_and_reuse () :: !kept);
    let stream = List.hd !streams in
    streams := List.tl !streams;
    stream
  in
  at_each_allocation (fun n ->
      let stream, ptr = next () in
      let action () = Stream.mem_free stream ptr in
      let reached, () = at_allocation n action (fun () -> Stream.destroy stream) in
      Stream.mem_free stream ptr;
      expect "the memory is not marked as freed" (Deviceptr.is_freed ptr);
      reached);
  List.iter (fun (stream, ptr) -> Stream.mem_free stream ptr) !streams;
  expect_no_leak ();
  ignore (Sys.opaque_identity !kept)

(* A finalizer's hook records another event at each allocation of a synchronization. *)
let record_in_synchronize () =
  let ctx = use_primary () in
  let stream = Stream.create () in
  at_each_allocation (fun n ->
      let first = Delimited_event.record stream and second = ref None in
      let action () = second := Some (Delimited_event.record stream) in
      let reached, () = at_allocation n action (fun () -> Stream.synchronize stream) in
      Stream.synchronize stream;
      List.iter
        (fun event ->
          expect "the stream does not have the event" (Delimited_event.is_released event))
        (first :: Option.to_list !second);
      reached);
  ignore (Sys.opaque_identity ctx)

(* A finalizer's hook resets the context at each allocation of [clean_up]. The program keeps the
   value. If the driver was not asked to make [call], the value has let go of what it retained. *)
let lets_go_interrupted call clean_up make () =
  let kept = ref [ use_primary () ] in
  let[@inline never] test n =
    let released, value = make () in
    let reached = ref false in
    let calls =
      calls_of (fun () ->
          let action () = kept := reset_and_reuse () :: !kept in
          reached := fst (at_allocation n action (fun () -> clean_up value)))
    in
    expect_accepted calls;
    if !reached && not (List.mem call calls) then
      expect "the value did not let go of the launch's memory" !released;
    ignore (Sys.opaque_identity value);
    !reached
  in
  at_each_allocation test;
  ignore (Sys.opaque_identity !kept)

let[@inline never] watched_event () =
  let stream = Stream.create () in
  let ptr = Deviceptr.mem_alloc ~size_in_bytes in
  launch (compile ()) stream ptr;
  (watch ptr, Delimited_event.record stream)

let watched_exec () =
  let released, graph = watched_graph () in
  let exec = Graph.instantiate graph in
  (released, exec)

(* The driver's reset waits for a running kernel, and meanwhile another thread collects. The
   [Gc.finalise_last] functions of one collection run in the reverse order of their attachment: that
   of [started], the event's, that of [ended]. So the markers tell that finalizers started while the
   reset ran, and that the library's clean-up of the event ended after it. They do not tell what it
   waited for. The memory is dropped later: its finalizer is a [Gc.finalise] one, which would run
   before all of these. *)
let finalizers_during_reset () =
  let ctx = use_primary () in
  let kernel = Module.get_function (compile ()) ~name:"spin" in
  let stream = Stream.create () in
  let time () = Unix.gettimeofday () in
  let marker () =
    let marker = ref nan and finalized = ref nan in
    Gc.finalise_last (fun () -> finalized := time ()) marker;
    (marker, finalized)
  in
  let[@inline never] make () =
    let ptr = Stream.mem_alloc stream ~size_in_bytes in
    let last, ended = marker () in
    let event = event () in
    let first, started = marker () in
    (ref (Some ptr), ref (Some (last, event, first)), started, ended)
  in
  let memory, kept, started, ended = make () in
  let[@inline never] launch n =
    Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
      [ Stream.Tensor (Deviceptr.mem_alloc ~size_in_bytes); Stream.Int n ]
  in
  let seconds n =
    let start = time () in
    launch n;
    Stream.synchronize stream;
    time () -. start
  in
  let n = 10_000_000 in
  ignore (seconds n);
  let n = int_of_float (float_of_int n /. seconds n) in
  (* The finalizers of what these launches used would run first. *)
  collect ();
  let calls = ref [] in
  let finalize_all () =
    Thread.delay 0.3;
    kept := None;
    collect ();
    memory := None;
    collect ()
  in
  let hook ~message ~status:_ =
    if message = "cu_event_destroy" || message = "cu_mem_free" || message = "cu_mem_free_async" then
      calls := message :: !calls
  in
  launch n;
  let thread = Thread.create finalize_all () in
  let start = time () in
  let finish =
    with_hook hook (fun () ->
        reset ();
        let finish = time () in
        Thread.join thread;
        finish)
  in
  if not (start < !started && !started +. 0.2 < finish) then
    raise (Not_tested "no finalizer started during the reset");
  (* After the reset the other thread can be the first to go on. *)
  expect "the event's clean-up ended during the reset" (finish -. 0.1 < !ended);
  expect ("driver calls: " ^ String.concat "; " !calls) (!calls = [ "cu_mem_free" ]);
  let again = use_primary () in
  collect ();
  ignore (Sys.opaque_identity (ctx, again, stream))

(* A registration belongs to an address, not to an OCaml value. So the driver is asked. *)
let host_memory () =
  let ctx = use_primary () in
  let host = Bigarray.(Genarray.create char c_layout [| size_in_bytes |]) in
  Host_memory.register host;
  let again = reset_and_reuse () in
  (match Host_memory.unregister host with
  | () -> failwith "the memory is still registered"
  | exception Cuda_error { status; _ }
    when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED" ->
      ());
  Host_memory.register host;
  Host_memory.unregister host;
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
        [ "cu_stream_synchronize" ] @ in_context "cu_event_destroy" @ [ "cu_stream_destroy" ] );
    ]
  in
  let released = watched_launch Stream.no_stream in
  collect ();
  let again = reset_and_reuse () in
  collect ();
  expect "the reset let go of a launch in another context" (not !released);
  List.iter (fun (drop, expected) -> expect_calls expected drop) cases;
  ignore (Sys.opaque_identity (ctx, created, again))

(* [run] returns the exit status of a case. What passed is not listed, so that the expected output
   does not depend on the version. *)
let suite run cases =
  let passes (name, _) =
    match run name with
    | 0 -> true
    | 4 ->
        Printf.eprintf "%s: NOT TESTED\n%!" name;
        false
    | 5 ->
        Printf.eprintf "%s: SKIPPED\n%!" name;
        true
    | status ->
        Printf.eprintf "%s: FAIL, exit status %d\n%!" name status;
        false
  in
  (* All of them run, also after a failure. *)
  if List.for_all Fun.id (List.map passes cases) then
    print_endline "Every case that this version of OCaml can run passed."
  else exit 1

let case_without_status () =
  match suite (fun _ -> raise Exit) [ ("no status", ()) ] with
  | () -> failwith "the suite reports success"
  | exception Exit -> ()

let cases =
  [
    ("event finalized", cleaned_up event);
    ("memory finalized", cleaned_up memory);
    ("memory freed", cleaned_up ~explicit:true memory);
    ("memory freed on a stream", cleaned_up ~explicit:true memory_freed_on_a_stream);
    ("no_stream's memory finalized", cleaned_up ~expected:[ "cu_mem_free" ] default_stream_memory);
    ( "no_stream's memory freed",
      cleaned_up ~explicit:true ~expected:[ "cu_mem_free" ] default_stream_memory );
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
    ("destroyed graphs let go", graphs_let_go);
    ("memory finalized before the context is used again", memory_without_context);
    ("no_stream after an event", event_on_no_stream);
    ("no_stream after the last release of the context", last_release);
    ("reset in a constructor's hook", reset_in_constructor);
    ("reset in a recording hook that returns", reset_while_recording);
    ( "reset in the synchronization hook of Stream.destroy",
      reset_in_destroy "cu_stream_synchronize" [ "cu_mem_free" ] );
    ( "reset in the context hook of Stream.destroy",
      reset_in_destroy "cu_ctx_push_current" [ "cu_ctx_pop_current"; "cu_event_destroy" ] );
    ("reset in a reset", reset_in_reset);
    ("reset after a launch", reset_after_launch);
    ("driver calls of a nested action", calls_of_nested_action);
    ("reset in Stream.destroy", clean_up_interrupted stream_with_event);
    ("reset in Stream.mem_free", clean_up_interrupted default_stream_memory);
    ( "reset in Delimited_event.synchronize",
      lets_go_interrupted "cu_event_destroy" Delimited_event.synchronize watched_event );
    ("reset in Graph.destroy", lets_go_interrupted "cu_graph_destroy" Graph.destroy watched_graph);
    ( "reset in Graph.exec_destroy",
      lets_go_interrupted "cu_graph_exec_destroy" Graph.exec_destroy watched_exec );
    ("Stream.destroy in Stream.mem_free", destroy_in_free);
    ("Stream.destroy in Stream.mem_alloc", destroy_in_alloc);
    ("Stream.destroy in Stream.launch_kernel", destroy_stream_in_launch);
    ("Stream.destroy in Stream.attach_mem", destroy_stream_in_attach_mem);
    ("Stream.destroy in Stream.memset_d8", destroy_stream_in_memset);
    ("Stream.destroy in Stream.get_context", destroy_stream_in_get_context);
    ("Stream.destroy in Stream.synchronize", destroy_stream_in_synchronize);
    ("Graph.destroy in Graph.instantiate", destroy_graph_in_instantiate);
    ("Graph.exec_destroy in Graph.launch", destroy_exec_in_graph_launch);
    ("Stream.destroy in Graph.launch", destroy_stream_in_graph_launch);
    ("Stream.mem_free in Stream.destroy after a reset", free_in_destroy);
    ("Delimited_event.record in Stream.synchronize", record_in_synchronize);
    ("finalizers during the reset", finalizers_during_reset);
    ("exception in Stream.create", exception_in_stream_create);
    ("exception in Stream.synchronize", exception_in_release Stream.synchronize);
    ("exception in Stream.destroy", exception_in_release Stream.destroy);
    ("exception in a reset", exception_in_reset);
    ("exception in Context.get_primary", exception_in_get_primary);
    ("exception in Context.create", exception_in_context_create);
    ( "Stream.create in a context created meanwhile",
      context_made_in_constructor (fun () -> Context.create [] (Lazy.force device)) );
    ( "Stream.create in a primary context retained meanwhile",
      context_made_in_constructor (fun () -> Context.get_primary (Lazy.force device)) );
    ("registered host memory", host_memory);
    ("values of a created context", created_context);
    ("a case that raises before it returns a status", case_without_status);
  ]
  @ free_memory_in_calls @ interrupted

let () =
  match Sys.argv with
  | [| _; name |] -> (
      (* A mistake can also be a deadlock. The longest case takes 10 seconds alone, but the driver
         makes one reset at a time, also those of other processes. *)
      let give_up () =
        Thread.delay 300.;
        prerr_endline "Timeout";
        Unix._exit 3
      in
      ignore (Thread.create give_up ());
      init ();
      try (List.assoc name cases) () with
      | Not_tested why ->
          prerr_endline ("Not tested: " ^ why);
          exit 4
      | Skipped why ->
          prerr_endline ("Skipped: " ^ why);
          exit 5)
  | _ ->
      (* A second case of the same name would never run. *)
      let names = List.map fst cases in
      expect "two cases have the same name"
        (List.compare_lengths (List.sort_uniq compare names) names = 0);
      suite (fun name -> Sys.command (Filename.quote_command Sys.executable_name [ name ])) cases
