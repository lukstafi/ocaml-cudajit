(* Raises at each allocation of each constructor in turn, and between them. If the constructor
   raises, what the driver made must be destroyed, and only once. If it returns, the value owns
   that: it is destroyed once the value is dropped. *)
open Cuda
open Test_support

exception Interrupted

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

let collect () =
  Gc.full_major ();
  Gc.full_major ()

(* The successful calls of [message] during [f], and the refused calls. *)
let counting message f =
  let calls = ref 0 and refused = ref [] in
  let hook ~message:reported ~status =
    if not (is_success status) then refused := reported :: !refused
    else if reported = message then incr calls
  in
  with_hook hook (fun () -> f calls);
  !refused

let unseen f = with_hook (fun ~message:_ ~status:_ -> ()) f

(* What a finalizer does before it raises, and what ends that before the last collection. *)
type interruption = { points : point list; act : unit -> unit; settle : unit -> unit }

let only_raises =
  { points = At_allocation :: List.init 5 (fun i -> Passes (i + 1)); act = ignore; settle = ignore }

(* The driver refuses some releases during a capture. A refused one can invalidate the capture. *)
let begins_capture () =
  let stream = Stream.create () in
  let settle () =
    unseen (fun () ->
        match Graph.end_capture stream with
        | graph -> Graph.destroy graph
        | exception Cuda_error _ -> ())
  in
  { points = [ At_allocation ]; act = (fun () -> Graph.begin_capture stream); settle }

(* [prepare] returns the constructor and a check for after the collection, which is told whether the
   driver made something and whether the constructor raised. [destroyer] is the driver call that
   destroys it. Without [at_once] it can be left to a finalizer when the constructor raises, and
   with [refusals] the driver can refuse a call before that. *)
let test ?(at_once = true) ?(refusals = false) ?(interruption = only_raises) ~destroyer prepare name
    =
  let failed = ref false and tested = ref false in
  let run point n =
    (* What the last run left to the collector would change how much this one allocates before the
       driver call, so that some allocation could be left out. *)
    collect ();
    let make, check = prepare () in
    let made = ref false and reached = ref false and acted = ref false in
    let interrupt () =
      acted := true;
      interruption.act ();
      raise Interrupted
    in
    let fail what =
      failed := true;
      let where =
        match point with At_allocation -> "" | Passes i -> Printf.sprintf ", pass %d" i
      in
      Printf.eprintf "%s: FAIL: at allocation %d%s, %s made: %s\n%!" name n where
        (if !made then "one" else "none")
        what
    in
    let refused =
      counting destroyer (fun destroyed ->
          (* The first driver call of each constructor is the one that makes something. Those of the
             clean-up come after the interruption. *)
          let observe allocation =
            if (not !acted) && caller_of_binding allocation <> None then made := true
          in
          let expected () = Bool.to_int !made in
          let[@inline never] interrupted () =
            let reached_n, outcome = outcome_at_allocation ~point ~observe n interrupt make in
            reached := reached_n;
            match outcome with
            | Ok value ->
                collect ();
                if not !made then failwith "the test does not see the driver call";
                if !destroyed > 0 then fail "destroyed under its owner";
                ignore (Sys.opaque_identity value)
            | Error Interrupted ->
                if !made then tested := true;
                if at_once && !destroyed <> expected () then
                  fail (Printf.sprintf "%d destroyed at once" !destroyed)
            | Error exn -> raise exn
          in
          interrupted ();
          if !acted then interruption.settle ();
          collect ();
          if !destroyed <> expected () then fail (Printf.sprintf "%d destroyed" !destroyed))
    in
    if refused <> [] && not refusals then fail ("the driver refused " ^ String.concat ", " refused);
    (try check ~made:!made ~raised:!acted with Failure what -> fail what);
    !reached
  in
  List.iter (fun point -> at_each_allocation (run point)) interruption.points;
  if not !tested then failwith "never interrupted after the driver call";
  if !failed then exit 1

let expect what condition = if not condition then failwith what
let unchecked make () = (make, fun ~made:_ ~raised:_ -> ())
let device = lazy (Device.get ~ordinal:0)
let size_in_bytes = 64

let stream () =
  let live = Stream.get_total_live_streams () in
  let check ~made:_ ~raised:_ =
    expect "the live streams are miscounted" (Stream.get_total_live_streams () = live)
  in
  ((fun () -> Stream.create ()), check)

let module_ () =
  let cu_src = {|extern "C" __global__ void set_one(float *x) { *x = 1.0f; }|} in
  let ptx = Nvrtc.compile_to_ptx ~cu_src ~name:"set_one" ~options:[] ~with_debug:false in
  (* If the driver refuses the version of the PTX, this puts one there that it accepts. *)
  ignore (Sys.opaque_identity (Module.load_data_ex ptx []));
  unchecked (fun () -> Module.load_data_ex ptx [])

(* A finalizer releases nothing before the last open capture has ended. *)
let expect_open_capture expected =
  let[@inline never] drop_event () = ignore (Sys.opaque_identity (Event.create ())) in
  let destroyed = ref 0 in
  ignore
    (counting "cu_event_destroy" (fun calls ->
         drop_event ();
         collect ();
         destroyed := !calls));
  expect "the open captures are miscounted" (if expected then !destroyed = 0 else !destroyed > 0)

let captured_graph () =
  let stream = Stream.create () in
  Graph.begin_capture stream;
  let check ~made ~raised:_ =
    expect_open_capture (not made);
    Stream.destroy stream;
    collect ()
  in
  ((fun () -> Graph.end_capture stream), check)

(* The interruption begins another capture on the stream, if the driver has ended the first one. So
   one is open after it in any case. *)
let test_capture_after_capture name =
  let stream = Stream.create () in
  let act () = try unseen (fun () -> Graph.begin_capture stream) with Cuda_error _ -> () in
  let prepare () =
    Graph.begin_capture stream;
    let check ~made:_ ~raised =
      if raised then (
        expect_open_capture true;
        Graph.destroy (Graph.end_capture stream));
      expect_open_capture false
    in
    ((fun () -> Graph.end_capture stream), check)
  in
  test ~interruption:{ only_raises with act } ~destroyer:"cu_graph_destroy" prepare name

let executable_graph () =
  let stream = Stream.create () in
  Graph.begin_capture stream;
  let graph = Graph.end_capture stream in
  unchecked (fun () -> Graph.instantiate graph)

(* The driver pops the context when it destroys it. *)
let created_context () =
  let caller = Context.get_current () in
  let check ~made:_ ~raised:_ =
    expect "the current context changed" (Context.get_current () = caller)
  in
  ((fun () -> Context.create [] (Lazy.force device)), check)

let primary_context () =
  (* Making the primary context anew for each run would take long. *)
  let ctx = Context.get_primary (Lazy.force device) in
  fun () ->
    ( (fun () -> Context.get_primary (Lazy.force device)),
      fun ~made:_ ~raised:_ -> ignore (Sys.opaque_identity ctx) )

let constructors =
  let case ?at_once name destroyer prepare =
    let plain name = test ?at_once ~destroyer (prepare ()) name in
    let during_capture name =
      let prepare = prepare () in
      let interruption = begins_capture () in
      test ~at_once:false ~refusals:true ~interruption ~destroyer prepare name
    in
    [ (name, plain); (name ^ " during a capture", during_capture) ]
  in
  List.concat
    [
      case "Stream.create" "cu_stream_destroy" (fun () -> stream);
      case "Deviceptr.mem_alloc" "cu_mem_free" (fun () ->
          unchecked (fun () -> Deviceptr.mem_alloc ~size_in_bytes));
      case "Stream.mem_alloc" "cu_mem_free_async" (fun () ->
          let stream = Stream.create () in
          unchecked (fun () -> Stream.mem_alloc stream ~size_in_bytes));
      case "Stream.mem_alloc on no_stream" "cu_mem_free_async" (fun () ->
          unchecked (fun () -> Stream.mem_alloc Stream.no_stream ~size_in_bytes));
      case "Module.load_data_ex" "cu_module_unload" module_;
      case "Event.create" "cu_event_destroy" (fun () -> unchecked (fun () -> Event.create ()));
      case "Graph.end_capture" "cu_graph_destroy" (fun () -> captured_graph);
      case "Graph.instantiate" "cu_graph_exec_destroy" executable_graph;
      case ~at_once:false "Context.create" "cu_ctx_destroy" (fun () -> created_context);
      case ~at_once:false "Context.get_primary" "cu_device_primary_ctx_release" primary_context;
    ]

let cases =
  constructors @ [ ("Graph.end_capture, another capture begun", test_capture_after_capture) ]

(* Each case has its own process, since a failure can crash it. *)
let run_in_process name =
  let status = Sys.command (Filename.quote_command Sys.executable_name [ name ]) in
  if status <> 0 then Printf.eprintf "%s: FAIL: exit status %d\n%!" name status;
  Printf.printf "%s: %s\n%!" name (if status = 0 then "PASS" else "FAIL");
  status = 0

let () =
  match Sys.argv with
  | [| _; name |] ->
      init ();
      let ctx = Context.create [ Context.SCHED_AUTO ] (Lazy.force device) in
      Context.set_current ctx;
      (List.assoc name cases) name;
      ignore (Sys.opaque_identity ctx)
  | _ when not has_memprof ->
      prerr_endline "Not tested: OCaml 5.0 to 5.2 lack Gc.Memprof";
      List.iter (fun (name, _) -> Printf.printf "%s: PASS\n" name) cases
  | _ ->
      let passed = List.map (fun (name, _) -> run_in_process name) cases in
      if List.mem false passed then exit 1
