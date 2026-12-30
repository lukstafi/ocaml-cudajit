(* What the collector finalizes while a graph is captured is released when the last open capture
   ends, whichever way it ends, and that capture is none the worse for it. *)
open Cuda

(* The clean-up calls that the driver accepted or refused since this was last cleared, latest
   first. *)
let calls = ref []

let watched =
  [
    "cu_module_unload";
    "cu_mem_free";
    "cu_mem_free_async";
    "cu_stream_synchronize";
    "cu_stream_destroy";
    "cu_event_destroy";
    "cu_graph_destroy";
    "cu_graph_exec_destroy";
    "cu_ctx_destroy";
    "cu_device_primary_ctx_release";
    "cu_ctx_push_current";
    "cu_ctx_pop_current";
  ]

let record_call ~message ~status =
  if List.mem message watched then
    calls := (if is_success status then message else message ^ " refused") :: !calls

let with_hook hook f =
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := Some record_call) f

let collect () =
  Gc.full_major ();
  Gc.full_major ()

(* Values that only this list keeps, and how many of them were finalized since they were made. *)
type value = Value : 'a -> value

let values = ref []
let finalized = ref 0

(* [Gc.finalise_last], since the binding's finalizer of a context is one too. *)
let[@inline never] keep value =
  Gc.finalise_last (fun () -> incr finalized) value;
  values := Value value :: !values

(* A kind of value: how to make and keep one, and what the driver receives when one is released. *)
type kind = { make : unit -> unit; releases : string list }

let size_in_bytes = 64
let failed = ref false

(* What went wrong in the current case. *)
let problems = ref []
let require what ok = if not ok then problems := what :: !problems
let show calls = "[" ^ String.concat "; " (List.rev calls) ^ "]"

let drop_and_collect () =
  values := [];
  collect ()

(* A held value stays reachable, so whether it is finalized shows only afterwards. *)
let collect_during_capture ?(at_once = []) () =
  drop_and_collect ();
  require
    ("released during the capture: " ^ show !calls)
    (List.sort compare !calls = List.sort compare at_once)

(* The destruction of the graph is not a clean-up of the case. *)
let end_capture stream =
  match Graph.end_capture stream with
  | graph -> with_hook (fun ~message:_ ~status:_ -> ()) (fun () -> Graph.destroy graph)
  | exception exn -> require ("the capture failed: " ^ Printexc.to_string exn) false

let error_name status = Sexplib0.Sexp.to_string (sexp_of_result status)

let refused error f =
  match f () with
  | _ -> require ("expected " ^ error) false
  | exception Cuda_error { status; _ } ->
      let name = error_name status in
      require (Printf.sprintf "expected %s, got %s" error name) (name = "CUDA_ERROR_" ^ error)

(* Runs [scenario], which drops one value of each kind and ends every capture that it begins, and
   compares the clean-up calls: those of the values and [own], the scenario's. Several values can be
   finalized in any order. *)
let run_case ~own kinds scenario =
  values := [];
  collect ();
  finalized := 0;
  List.iter (fun kind -> kind.make ()) kinds;
  collect ();
  calls := [];
  scenario ();
  let released = !calls in
  let expected = List.rev (own @ List.concat_map (fun kind -> kind.releases) kinds) in
  let comparable = match kinds with [ _ ] -> Fun.id | _ -> List.sort compare in
  require
    (Printf.sprintf "expected the calls %s, saw %s" (show expected) (show released))
    (comparable released = comparable expected);
  collect ();
  require "the dropped values were not collected" (!finalized = List.length kinds);
  require ("released again: " ^ show !calls) (!calls = released)

let report label run =
  (* Before running, so that a crash in the driver names its case. *)
  Printf.printf "%s: %!" label;
  problems := [];
  (try run () with exn -> require ("raised " ^ Printexc.to_string exn) false);
  match !problems with
  | [] -> print_endline "PASS"
  | problems ->
      failed := true;
      Printf.printf "FAIL, %s\n%!" (String.concat ", " (List.rev problems))

let case label ?(own = []) kinds scenario = report label (fun () -> run_case ~own kinds scenario)

(* Runs [call] with [nested] in a finalizer that a minor collection starts during it, once [offset]
   more words are allocated. Whether it did. *)
let with_nested_at offset ~nested call =
  let inside = ref false and ran = ref false in
  let[@inline never] arm () =
    Gc.finalise_last
      (fun () ->
        if !inside then (
          ran := true;
          nested ()))
      (ref 0)
  in
  Gc.minor ();
  arm ();
  while Gc.get_minor_free () > offset do
    ignore (Sys.opaque_identity (ref 0))
  done;
  inside := true;
  call ();
  inside := false;
  !ran

(* [scenario ~overlap] passes its call to [overlap], which runs [nested] at a later allocation of
   the call each time, until the call has no more. [nested] tells whether it met what the case is
   about. *)
let overlapping label kind ~nested scenario =
  report label (fun () ->
      let hits = ref 0 in
      let rec from offset =
        let ran = ref false in
        run_case ~own:[] [ kind ]
          (scenario ~overlap:(fun call ->
               let before = !hits in
               ran := with_nested_at offset ~nested:(fun () -> if nested () then incr hits) call;
               !hits > before));
        if !ran && !problems = [] then from (offset + 5)
      in
      from 0;
      require "the call was never overlapped as intended" (!hits > 0))

let begins stream =
  match Graph.begin_capture stream with () -> true | exception Cuda_error _ -> false

let on_another_thread f =
  let result = ref (Ok ()) in
  Thread.join (Thread.create (fun () -> try f () with exn -> result := Error exn) ());
  Result.iter_error raise !result

(* What a scenario uses is kept, so that its clean-up is not among the calls of a case. *)
let kept = ref []

let keep_for_good value =
  kept := Value value :: !kept;
  value

let new_stream () = keep_for_good (Stream.create ())
let[@inline never] begin_and_drop () = Graph.begin_capture (Stream.create ())

let () =
  init ();
  cuda_call_hook := Some record_call;
  let device = Device.get ~ordinal:0 in
  let ctx = Context.get_primary device in
  Context.set_current ctx;
  let ptx =
    Nvrtc.compile_to_ptx ~cu_src:{|extern "C" __global__ void probe() {}|} ~name:"probe.cu"
      ~options:[] ~with_debug:false
  in
  let in_its_context call = [ "cu_ctx_push_current"; call; "cu_ctx_pop_current" ] in
  let module_ =
    {
      make = (fun () -> keep (Module.load_data_ex ptx []));
      releases = in_its_context "cu_module_unload";
    }
  in
  let memory =
    { make = (fun () -> keep (Deviceptr.mem_alloc ~size_in_bytes)); releases = [ "cu_mem_free" ] }
  in
  let pool_memory of_stream =
    {
      make =
        (fun () ->
          keep (Stream.mem_alloc of_stream ~size_in_bytes);
          Stream.synchronize of_stream);
      releases =
        (if of_stream == Stream.no_stream then in_its_context "cu_mem_free_async"
         else [ "cu_mem_free_async" ]);
    }
  in
  let idle_stream =
    {
      make = (fun () -> keep (Stream.create ()));
      releases = [ "cu_stream_synchronize"; "cu_stream_destroy" ];
    }
  in
  let event = { make = (fun () -> keep (Event.create ())); releases = [ "cu_event_destroy" ] } in
  let captured = new_stream () in
  let make_graph () =
    Graph.begin_capture captured;
    Graph.end_capture captured
  in
  let graph = { make = (fun () -> keep (make_graph ())); releases = [ "cu_graph_destroy" ] } in
  let executable_graph =
    {
      make =
        (fun () ->
          let graph = make_graph () in
          keep (Graph.instantiate graph);
          Graph.destroy graph);
      releases = [ "cu_graph_exec_destroy" ];
    }
  in
  let both = [ module_; memory ] in
  List.iter
    (fun mode ->
      let name = Sexplib0.Sexp.to_string (Graph.sexp_of_capture_mode mode) in
      let capture ?(stream = new_stream ()) ?(on_thread = fun f -> f ()) label kinds =
        case
          (name ^ ", " ^ label)
          kinds
          (fun () ->
            Graph.begin_capture ~mode stream;
            on_thread (fun () -> collect_during_capture ());
            end_capture stream)
      in
      capture "module and memory" both;
      capture "collected on another thread" ~on_thread:on_another_thread both;
      capture "idle stream" [ idle_stream ];
      capture "event" [ event ];
      capture "graph" [ graph ];
      capture "executable graph" [ executable_graph ];
      let stream = new_stream () in
      capture "pool memory of the capturing stream" ~stream [ pool_memory stream ];
      capture "pool memory of another stream" [ pool_memory (new_stream ()) ];
      capture "pool memory of the default stream" [ pool_memory Stream.no_stream ])
    Graph.[ GLOBAL; THREAD_LOCAL; RELAXED ];
  let stream = new_stream () and other = new_stream () in
  case "last of two captures" both (fun () ->
      Graph.begin_capture stream;
      Graph.begin_capture other;
      collect_during_capture ();
      end_capture stream;
      require "released before the second capture ended" (!calls = []);
      end_capture other);
  (* Unlike HIP, CUDA ends the capture with this answer. *)
  let stream = new_stream () in
  case "end refused on the wrong thread" both (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      on_another_thread (fun () ->
          refused "STREAM_CAPTURE_WRONG_THREAD" (fun () -> Graph.end_capture stream)));
  let stream = new_stream () in
  case "second begin and second end refused" both (fun () ->
      Graph.begin_capture stream;
      refused "ILLEGAL_STATE" (fun () -> Graph.begin_capture stream);
      collect_during_capture ();
      end_capture stream;
      let released = !calls in
      refused "ILLEGAL_STATE" (fun () -> Graph.end_capture stream);
      (* Neither refusal counts: the next capture holds a release too. *)
      memory.make ();
      Graph.begin_capture stream;
      drop_and_collect ();
      require "released during the next capture" (!calls = released);
      end_capture stream;
      require "not released after the next capture" (!calls = "cu_mem_free" :: released);
      decr finalized;
      calls := released);
  (* The stream takes part in the capture of another one, which alone can end it. *)
  let stream = new_stream () and joined = new_stream () in
  let fork = keep_for_good (Event.create ()) in
  case "begin and end refused on a joined stream" both (fun () ->
      Graph.begin_capture stream;
      Event.record fork stream;
      Event.wait joined fork;
      refused "ILLEGAL_STATE" (fun () -> Graph.begin_capture joined);
      refused "STREAM_CAPTURE_UNMATCHED" (fun () -> Graph.end_capture joined);
      collect_during_capture ();
      refused "STREAM_CAPTURE_INVALIDATED" (fun () -> Graph.end_capture stream));
  let stream = new_stream () and forked = new_stream () in
  let fork = keep_for_good (Event.create ()) in
  let target = keep_for_good (Deviceptr.mem_alloc ~size_in_bytes) in
  case "unjoined capture" both (fun () ->
      Graph.begin_capture stream;
      Event.record fork stream;
      Event.wait forked fork;
      Stream.memset_d8 target Unsigned.UChar.zero ~length:size_in_bytes forked;
      collect_during_capture ();
      refused "STREAM_CAPTURE_UNJOINED" (fun () -> Graph.end_capture stream));
  let stream = new_stream () in
  overlapping "begin overlapped by a begin and an end" memory
    ~nested:(fun () ->
      let began = begins stream in
      if began then end_capture stream;
      began)
    (fun ~overlap () ->
      ignore (overlap (fun () -> Graph.begin_capture stream));
      collect_during_capture ();
      end_capture stream);
  (* The refused end finds an attempt to begin, and must not take it for a capture that ended. *)
  let stream = new_stream () in
  let ended = ref false in
  overlapping "begin overlapped by a refused end" memory
    ~nested:(fun () ->
      match Graph.end_capture stream with
      | graph ->
          ended := true;
          with_hook (fun ~message:_ ~status:_ -> ()) (fun () -> Graph.destroy graph);
          false
      | exception Cuda_error _ -> true)
    (fun ~overlap () ->
      ended := false;
      ignore (overlap (fun () -> Graph.begin_capture stream));
      if !ended then drop_and_collect ()
      else (
        collect_during_capture ();
        end_capture stream));
  let stream = new_stream () in
  overlapping "end overlapped by a begin" memory
    ~nested:(fun () -> begins stream)
    (fun ~overlap () ->
      Graph.begin_capture stream;
      if overlap (fun () -> end_capture stream) then (
        collect_during_capture ();
        end_capture stream)
      else drop_and_collect ());
  (* The capture is taken off the count once: otherwise the next one does not hold the release. *)
  let next = new_stream () in
  let current = ref next in
  overlapping "end overlapped by the stream's destruction" memory
    ~nested:(fun () ->
      Stream.destroy !current;
      true)
    (fun ~overlap () ->
      current := Stream.create ();
      Graph.begin_capture !current;
      ignore
        (overlap (fun () ->
             match Graph.end_capture !current with
             | graph -> Graph.destroy graph
             | exception (Cuda_error _ | Use_after_free _) -> ()));
      Stream.destroy !current;
      calls := [];
      Graph.begin_capture next;
      collect_during_capture ();
      end_capture next);
  (* Destroying a context can pop the context stack of the thread, so it does not move to another
     one, and CUDA allows it. *)
  let context =
    {
      make =
        (fun () ->
          keep (Context.create [] device);
          ignore (Context.pop_current ()));
      releases = [ "cu_ctx_destroy" ];
    }
  in
  let primary_context =
    {
      make = (fun () -> keep (Context.get_primary device));
      releases = [ "cu_device_primary_ctx_release" ];
    }
  in
  let stream = new_stream () in
  case "contexts are not held" [ context; primary_context ] (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ~at_once:[ "cu_ctx_destroy"; "cu_device_primary_ctx_release" ] ();
      end_capture stream);
  (* A held release retains the context that it needs. *)
  List.iter
    (fun (label, kind) ->
      let stream = new_stream () in
      let in_its_own_context =
        {
          make =
            (fun () ->
              let own = Context.create [] device in
              kind.make ();
              ignore (Context.pop_current ());
              ignore (Sys.opaque_identity own));
          releases = kind.releases @ [ "cu_ctx_destroy" ];
        }
      in
      case
        ("the context of " ^ label ^ " outlives it")
        [ in_its_own_context ]
        (fun () ->
          Graph.begin_capture stream;
          collect_during_capture ();
          (* The driver can crash on a release after the destruction of its context. *)
          if !problems <> [] then failwith "the capture was not ended";
          end_capture stream;
          collect ()))
    [
      ("a module", module_);
      ("memory", memory);
      ("pool memory of the default stream", pool_memory Stream.no_stream);
      ("a stream", idle_stream);
      ("an event", event);
    ];
  case "begin refused" both (fun () ->
      refused "STREAM_CAPTURE_UNSUPPORTED" (fun () -> Graph.begin_capture Stream.no_stream);
      drop_and_collect ());
  let stream = new_stream () in
  let raising ~message:_ ~status:_ = raise Exit in
  let lost_in call =
    match with_hook raising call with
    | () -> require "the hook's exception was lost" false
    | exception Exit -> ()
  in
  case "hook raised after the begin and after the end" both (fun () ->
      lost_in (fun () -> Graph.begin_capture stream);
      collect_during_capture ();
      let hook ~message ~status =
        record_call ~message ~status;
        raise Exit
      in
      (match with_hook hook (fun () -> Graph.end_capture stream) with
      | _ -> require "the hook's exception was lost" false
      | exception Exit -> ());
      require "the graph was not destroyed first"
        (match List.rev !calls with "cu_graph_destroy" :: _ -> true | _ -> false);
      calls := List.filter (( <> ) "cu_graph_destroy") !calls);
  (* A capture that a held release's hook begins holds the releases after it. *)
  let stream = new_stream () in
  case "a held release begins a capture" both (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      let began = ref false in
      let hook ~message ~status =
        record_call ~message ~status;
        if (message = "cu_mem_free" || message = "cu_ctx_pop_current") && not !began then (
          began := true;
          Graph.begin_capture stream)
      in
      with_hook hook (fun () -> ignore (keep_for_good (Graph.end_capture stream)));
      let released = !calls in
      require "all was released" (List.length released < 4);
      end_capture stream);
  let explicit = Deviceptr.mem_alloc ~size_in_bytes in
  let stream = new_stream () in
  case "invalidated capture" ~own:[ "cu_mem_free refused" ] both (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      (* An explicit free is not held. *)
      refused "STREAM_CAPTURE_UNSUPPORTED" (fun () -> Deviceptr.mem_free explicit);
      refused "STREAM_CAPTURE_INVALIDATED" (fun () -> Graph.end_capture stream));
  Deviceptr.mem_free explicit;
  let destroyed_capturing = [ "cu_stream_synchronize refused"; "cu_stream_destroy" ] in
  let stream = new_stream () in
  case "capturing stream destroyed" ~own:destroyed_capturing both (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      Stream.destroy stream);
  (* The dropped stream does not wait for the other capture, and leaves it valid. *)
  let stream = new_stream () in
  case "capturing stream collected" ~own:destroyed_capturing both (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      begin_and_drop ();
      collect ();
      require
        ("the dropped stream was not destroyed alone: " ^ show !calls)
        (List.rev !calls = destroyed_capturing);
      end_capture stream);
  case "only capture's stream collected" ~own:destroyed_capturing both (fun () ->
      begin_and_drop ();
      drop_and_collect ());
  (* The reset destroys the capturing stream, but not what belongs to another context. *)
  let own = Context.create [] device in
  Context.set_current ctx;
  let stream = new_stream () in
  let memory_of_own_context =
    {
      memory with
      make =
        (fun () ->
          Context.set_current own;
          memory.make ();
          Context.set_current ctx);
    }
  in
  case "primary context reset" ~own:[ "cu_device_primary_ctx_release" ] [ memory_of_own_context ]
    (fun () ->
      Graph.begin_capture stream;
      collect_during_capture ();
      Device.primary_ctx_reset device);
  Context.set_current own;
  (* The process can exit during a capture that holds a release. *)
  report "exit during a capture" (fun () ->
      memory.make ();
      calls := [];
      Graph.begin_capture (new_stream ());
      collect_during_capture ());
  ignore (Sys.opaque_identity (ctx, own));
  if !failed then exit 1
