(* [Stream.no_stream] is the default stream of whichever context is current. What a launch on it
   uses stays retained until a check in the context of that launch, or a reset of it. Memory freed
   on it is freed on the default stream of the memory's own context. *)
open Cuda

(* The shift keeps the compiler from shortening the loop. *)
let source =
  {|extern "C" __global__ void spin(unsigned *data, int n) {
  unsigned x = data[0];
  for (int i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  data[0] = x;
}|}

(* How long a launch lasts. A case whose launch ends too early to test anything doubles this. *)
let iterations = ref (1 lsl 20)

let compile () =
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"spin" ~options:[] ~with_debug:false in
  Module.get_function (Module.load_data_ex ptx []) ~name:"spin"

let launch kernel stream ptr =
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    [ Stream.Tensor ptr; Stream.Int !iterations ]

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let in_context context f =
  Context.push_current context;
  Fun.protect ~finally:(fun () -> ignore (Context.pop_current ())) f

let untested =
  lazy (prerr_endline "Not tested: a context switch during a call, which needs Gc.Memprof")

(* Runs [f] in the context [first], and [action] at the [n]th allocation, as the hook of an
   unrelated finalizer could. Returns whether [f] got that far. OCaml 5.0 to 5.2 lack Memprof: there
   [action] comes before [f]. *)
let at_allocation ~first n action f =
  let allocations = ref 0 in
  let on_alloc _ =
    incr allocations;
    if !allocations = n then action ();
    None
  in
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  in_context first (fun () ->
      match ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:0 tracker) with
      | exception Failure _ ->
          Lazy.force untested;
          action ();
          f ()
      | () -> Fun.protect ~finally:Gc.Memprof.stop f);
  !allocations >= n

let switching ~first ~second n = at_allocation ~first n (fun () -> Context.set_current second)

let rec pop_all () =
  match Context.pop_current () with
  | context -> context :: pop_all ()
  | exception Cuda_error _ -> []

(* The first allocation after the driver call of [f]: a switch there no longer changes which context
   the call uses. The driver refuses the call if no context is current. *)
let first_after_call f =
  let rec search n =
    let popped = ref [] and refused = ref false in
    let reached =
      at_allocation ~first:(Context.get_current ()) n
        (fun () -> popped := pop_all ())
        (fun () ->
          (try f () with Cuda_error _ -> refused := true);
          List.iter Context.push_current (List.rev !popped))
    in
    if not !refused then n else if reached then search (n + 1) else n + 1
  in
  let n = search 1 in
  if n = 1 then failwith "no allocation comes before the driver call";
  n

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let ctx = Context.get_primary device in
  Context.set_current ctx;
  let kernel = compile () in
  let owner = Stream.create ~non_blocking:true () in
  let event = Event.create () in
  let idle = Context.create [] device in
  let idle_kernel = compile () and idle_event = Event.create () in
  ignore (Context.pop_current ());
  let alloc () =
    let ptr = Stream.mem_alloc owner ~size_in_bytes:16 in
    (* No other stream waits for the allocation. *)
    Stream.synchronize owner;
    ptr
  in
  let freed = ref 0 and running = ref "" in
  let last_event = ref event in
  let pending () = not (Event.query !last_event) in
  (* The free on [owner] does not wait for the launch. *)
  let hook ~message ~status =
    if (message = "cu_mem_free_async" || message = "cu_graph_exec_destroy") && is_success status
    then (
      incr freed;
      if pending () then (
        prerr_endline ("Failure: " ^ !running ^ ": released while the launch is pending");
        exit 2))
  in
  (* [run n] makes a launch on the default stream of a context, lets go of what it uses, and returns
     whether a switch at the [n]th allocation still happened, what is to be freed, and whether that
     may be released at once. If it may not, only a launch that is still pending after the first
     collection shows that it was not: otherwise the same [n] is tried again with a longer one. *)
  let test name run =
    running := name;
    Printf.printf "%s: %!" name;
    let rec loop n =
      freed := 0;
      cuda_call_hook := Some hook;
      let[@inline never] run () = run n in
      let reached, expected, releasable = run () in
      collect ();
      let tested = releasable || pending () in
      Context.synchronize ();
      in_context idle Context.synchronize;
      collect ();
      cuda_call_hook := None;
      if !freed <> expected then failwith (name ^ ": not released by its own context's check");
      if not tested then (
        if !iterations >= 1 lsl 27 then failwith (name ^ ": the launch does not last");
        iterations := 2 * !iterations;
        loop n)
      else if reached then loop (n + 1)
    in
    loop 1;
    print_endline "PASS"
  in
  let record_on event =
    last_event := event;
    Event.record event Stream.no_stream
  in
  let record () = record_on event in
  (* Until its event is recorded, the hook cannot tell that a launch is pending. *)
  let record_launch event =
    record_on event;
    if !freed > 0 then failwith (!running ^ ": released before the event is recorded")
  in
  List.iter
    (fun (name, waits, check) ->
      let after_call = first_after_call check in
      test (name ^ " while the context changes") (fun n ->
          launch kernel Stream.no_stream (alloc ());
          record_launch event;
          let began = pending () in
          let reached = switching ~first:ctx ~second:idle n check in
          (reached, 1, waits && began && n >= after_call)))
    [
      ("Context.synchronize", true, Context.synchronize);
      ("Stream.synchronize", true, fun () -> Stream.synchronize Stream.no_stream);
      ("Stream.is_ready", false, fun () -> ignore (Stream.is_ready Stream.no_stream));
    ];
  (* A check of the default stream in the other context than that of the launch lets go of a record
     that names the wrong one. [Context.synchronize] there could wait for the launch: a graph's work
     belongs to the context of the capture, wherever the graph is launched. *)
  let check_elsewhere launched_in =
    let context, event, other =
      match launched_in with `Ctx -> (ctx, event, idle) | `Idle -> (idle, idle_event, ctx)
    in
    in_context context (fun () -> record_launch event);
    in_context other (fun () -> Stream.synchronize Stream.no_stream)
  in
  let launched = ref false in
  test "Stream.launch_kernel while the context changes" (fun n ->
      let ptr = alloc () and refused = ref false in
      (* The driver refuses the launch unless the switch to [ctx] came before it. *)
      let reached =
        switching ~first:idle ~second:ctx n (fun () ->
            try launch kernel Stream.no_stream ptr with Cuda_error _ -> refused := true)
      in
      if not !refused then (
        launched := true;
        check_elsewhere `Ctx);
      (reached, 1, !refused));
  if not !launched then failwith "no kernel launch succeeded";
  let capture = Stream.create () in
  let captured_launch () =
    let ptr = alloc () in
    Graph.begin_capture capture;
    launch kernel capture ptr;
    let graph = Graph.end_capture capture in
    Stream.synchronize capture;
    Graph.instantiate graph
  in
  (* The driver accepts the launch of a graph in either context. *)
  let[@inline never] after_graph_launch () =
    let exec = captured_launch () in
    in_context idle (fun () -> first_after_call (fun () -> Graph.launch exec Stream.no_stream))
  in
  let after_call = after_graph_launch () in
  in_context idle Context.synchronize;
  collect ();
  test "Graph.launch while the context changes" (fun n ->
      let exec = captured_launch () in
      let reached =
        switching ~first:idle ~second:ctx n (fun () -> Graph.launch exec Stream.no_stream)
      in
      check_elsewhere (if n < after_call then `Ctx else `Idle);
      (reached, 2, false));
  (* An allocation of [ctx] is freed at once, though launches on the default stream there still
     write to it. The default stream of [idle] has nothing to wait for: a free that is ordered there
     lets the next allocation there have the memory. *)
  let launches = ref 4 in
  let test_free name alloc =
    Printf.printf "%s, freed on no_stream while the context changes: %!" name;
    let size_in_bytes = 1 lsl 21 in
    in_context idle (fun () ->
        let current () = Sexplib0.Sexp.to_string (Context.sexp_of_t (Context.get_current ())) in
        let before = current () in
        let ptr = in_context ctx (fun () -> alloc ~size_in_bytes) in
        let accepted = ref 0 in
        cuda_call_hook :=
          Some
            (fun ~message ~status ->
              if message = "cu_mem_free_async" && is_success status then incr accepted);
        Stream.mem_free Stream.no_stream ptr;
        cuda_call_hook := None;
        if !accepted <> 1 || not (Deviceptr.is_freed ptr) then
          failwith (name ^ ": the memory is not freed");
        if current () <> before then failwith (name ^ ": the free changes the current context"));
    let rec free_and_reuse ~first ~second n =
      Context.synchronize ();
      let ptr = alloc ~size_in_bytes in
      for _ = 1 to !launches do
        launch kernel Stream.no_stream ptr
      done;
      record ();
      let reached = switching ~first ~second n (fun () -> Stream.mem_free Stream.no_stream ptr) in
      let lasted, unsafe =
        in_context idle (fun () ->
            let next = Stream.mem_alloc Stream.no_stream ~size_in_bytes in
            let lasted = pending () in
            (* The driver may also reuse the memory by making this stream wait for the launches. *)
            Stream.synchronize Stream.no_stream;
            let unsafe = Deviceptr.equal next ptr && pending () in
            Stream.mem_free Stream.no_stream next;
            (lasted, unsafe))
      in
      if unsafe then failwith (name ^ ": the memory is reused while the launches are pending");
      if lasted then reached
      else if !launches > 1000 then failwith (name ^ ": the launches do not last")
      else (
        (* On a slow or busy machine they can end before the memory could be reused. *)
        launches := 2 * !launches;
        free_and_reuse ~first ~second n)
    in
    let rec loop ~first ~second n =
      if free_and_reuse ~first ~second n then loop ~first ~second (n + 1)
    in
    loop ~first:ctx ~second:idle 1;
    loop ~first:idle ~second:ctx 1;
    print_endline "PASS"
  in
  test_free "Memory of no_stream" (Stream.mem_alloc Stream.no_stream);
  test_free "Memory of a stream" (fun ~size_in_bytes ->
      (* It belongs to the stream's context, not to the current one. *)
      let ptr = in_context idle (fun () -> Stream.mem_alloc owner ~size_in_bytes) in
      Stream.synchronize owner;
      ptr);
  Context.synchronize ();
  let ctx_released = ref false and idle_released = ref false in
  let[@inline never] launch_released kernel released =
    let ptr = Deviceptr.mem_alloc ~size_in_bytes:16 in
    Gc.finalise (fun _ -> released := true) ptr;
    launch kernel Stream.no_stream ptr
  in
  launch_released kernel ctx_released;
  in_context idle (fun () -> launch_released idle_kernel idle_released);
  let expect step expected =
    collect ();
    if (!ctx_released, !idle_released) <> expected then failwith ("reset: wrong release " ^ step)
  in
  Device.primary_ctx_reset device;
  expect "by the reset" (true, false);
  (* The reset leaves the context unusable until it is retained again. *)
  (match Context.synchronize () with
  | () -> failwith "reset: the context is still usable"
  | exception Cuda_error _ -> ());
  expect "by a refused check" (true, false);
  let again = Context.get_primary device in
  Context.set_current again;
  Context.synchronize ();
  expect "by a check after it" (true, false);
  in_context idle Context.synchronize;
  expect "by the other context's check" (true, true);
  print_endline "launches from before a reset of the primary context: PASS";
  ignore (Sys.opaque_identity (ctx, again, idle, kernel, idle_kernel, owner, event, capture))
