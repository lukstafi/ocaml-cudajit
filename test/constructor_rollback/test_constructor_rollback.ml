(* What each constructor releases when [cuda_call_hook] raises after the driver created something,
   by the driver calls that the hook sees. [Stream.create] has its own test. *)
open Cuda

exception Create_hook
exception Release_hook

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

(* Finalizers of what an earlier case dropped must not add calls to the next one. *)
let start_calls () =
  Gc.full_major ();
  ref []

(* A failure also goes to stderr at once: a leaked or doubly released resource can crash the process
   later, which would lose the golden's diff. *)
let verdict ?(detail = "") label passed =
  Printf.printf "%s: %s\n" label (if passed then "PASS" else "FAIL");
  if not passed then Printf.eprintf "FAIL: %s%s\n%!" label detail

let entry message status = if is_success status then message else message ^ " refused"
let show calls = Printf.sprintf ": saw [%s]" (String.concat "; " calls)

let expect label ~expected calls passed =
  let calls = List.rev !calls in
  verdict label (passed && calls = expected) ~detail:(show calls)

(* The hook raises on the successful [call], after running [on_create]. Every later driver call's
   hook collects garbage and raises too, so a rollback that lets its own failure through, or a
   dependency go, is caught. [expected] is what happened before the exception reached the caller,
   and [later] what a collection adds: a finalizer is no rollback, and must not release again. *)
let rolls_back ?(on_create = ignore) ?(later = []) label ~call ~expected f =
  let calls = start_calls () in
  let created = ref false in
  let raising = ref false in
  let hook ~message ~status =
    if !created then calls := entry message status :: !calls;
    if !raising then (
      Gc.full_major ();
      raise Release_hook);
    if (not !created) && message = call && is_success status then (
      created := true;
      on_create ();
      raising := true;
      raise Create_hook)
  in
  let take () =
    let taken = List.rev !calls in
    calls := [];
    taken
  in
  with_hook hook (fun () ->
      let saw_original =
        match f () with
        | _ -> false
        | exception Create_hook -> true
        | exception exn ->
            Printf.eprintf "%s: raised %s\n" label (Printexc.to_string exn);
            false
      in
      let at_once = take () in
      Gc.full_major ();
      let collected = take () in
      verdict label
        (saw_original && at_once = expected && collected = later)
        ~detail:(show at_once ^ ", then" ^ show collected))

(* The refused driver call is the last one: nothing is released, then or by a finalizer. *)
let refusal_releases_nothing label ~call f =
  let calls = start_calls () in
  let refused = ref false in
  let hook ~message ~status =
    if message = call && not (is_success status) then refused := true
    else if !refused then calls := entry message status :: !calls
  in
  let saw_refusal =
    with_hook hook (fun () ->
        let saw_refusal =
          match f () with
          | _ -> false
          | exception Cuda_error { message; status } -> message = call && not (is_success status)
        in
        Gc.full_major ();
        saw_refusal)
  in
  expect
    (label ^ " refused by the driver releases nothing")
    ~expected:[] calls (saw_refusal && !refused)

let kernel_name = "set_one"
let kernel_source = {|extern "C" __global__ void set_one(float *x) { *x = 1.0f; }|}

let compile () =
  Nvrtc.compile_to_ptx ~cu_src:kernel_source ~name:kernel_name ~options:[] ~with_debug:false

let[@inline never] capture_kernel ptx stream buffer =
  let func = Module.get_function (Module.load_data_ex ptx []) ~name:kernel_name in
  Graph.begin_capture stream;
  Stream.launch_kernel func ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    [ Stream.Tensor buffer ]

let[@inline never] empty_graph stream =
  Graph.begin_capture stream;
  Graph.end_capture stream

let test_refusals ptx =
  (* A fresh process has no current context. *)
  refusal_releases_nothing "Context.create" ~call:"cu_ctx_create" (fun () ->
      Context.create [ Context.SCHED_MASK ] (Device.get ~ordinal:0));
  refusal_releases_nothing "Module.load_data_ex" ~call:"cu_module_load_data_ex" (fun () ->
      Module.load_data_ex ptx []);
  refusal_releases_nothing "Event.create" ~call:"cu_event_create" Event.create;
  refusal_releases_nothing "Deviceptr.mem_alloc" ~call:"cu_mem_alloc" (fun () ->
      Deviceptr.mem_alloc ~size_in_bytes:64)

let test_stream_refusals stream =
  refusal_releases_nothing "Stream.mem_alloc" ~call:"cu_mem_alloc_async" (fun () ->
      Stream.mem_alloc stream ~size_in_bytes:(1 lsl 50));
  refusal_releases_nothing "Graph.end_capture" ~call:"cu_stream_end_capture" (fun () ->
      Graph.end_capture stream);
  (* The driver allows one executable at a time of a graph that allocates memory. *)
  Graph.begin_capture stream;
  Stream.mem_free stream (Stream.mem_alloc stream ~size_in_bytes:64);
  let graph = Graph.end_capture stream in
  let exec = Graph.instantiate graph in
  refusal_releases_nothing "Graph.instantiate" ~call:"cu_graph_instantiate_with_flags" (fun () ->
      Graph.instantiate graph);
  Graph.exec_destroy exec;
  Graph.destroy graph

let name ctx = Sexplib0.Sexp.to_string (Context.sexp_of_t ctx)
let current () = name (Context.get_current ())
let unseen f = with_hook (fun ~message:_ ~status:_ -> ()) f

let test_contexts ctx device =
  let before = current () in
  (* What the hook made can still use the context, so that waits for a collection. *)
  rolls_back "Context.create" ~call:"cu_ctx_create" ~expected:[ "cu_ctx_pop_current" ]
    ~later:[ "cu_ctx_destroy" ] (fun () -> Context.create [ Context.SCHED_AUTO ] device);
  verdict "Context.create leaves the previous context current" (current () = before);
  Context.set_current ctx;
  rolls_back "Context.get_primary" ~call:"cu_device_primary_ctx_retain" ~expected:[]
    ~later:[ "cu_device_primary_ctx_release" ] (fun () -> Context.get_primary device)

let unload_calls = [ "cu_ctx_push_current"; "cu_module_unload"; "cu_ctx_pop_current" ]

let test_module ptx =
  rolls_back "Module.load_data_ex" ~call:"cu_module_load_data_ex" ~expected:unload_calls (fun () ->
      Module.load_data_ex ptx [])

(* The loader retries with an older version when the driver refuses the PTX's. *)
let refused_version () =
  let ptx = compile () in
  let version = Str.search_forward (Str.regexp "\\.version [0-9]") (Nvrtc.string_from_ptx ptx) 0 in
  let set_version i c = Ctypes.(ptx.Nvrtc.ptx +@ (version + String.length ".version " + i) <-@ c) in
  set_version 0 '9';
  set_version 2 '9';
  ptx

(* The hook raises the driver's own error after the retry succeeded. *)
let test_module_retry () =
  let ptx = refused_version () in
  let header = Nvrtc.string_from_ptx ptx in
  let load = "cu_module_load_data_ex" in
  let calls = start_calls () in
  let refusal = ref None in
  let hook ~message ~status =
    if message = load && not (is_success status) then refusal := Some status
    else if !refusal <> None then (
      calls := entry message status :: !calls;
      if message = load then
        Option.iter (fun status -> raise (Cuda_error { status; message = "hook" })) !refusal)
  in
  let saw_original =
    with_hook hook (fun () ->
        match Module.load_data_ex ptx [] with
        | _ -> false
        | exception Cuda_error { message; _ } -> message = "hook")
  in
  expect "Module.load_data_ex does not take the hook's exception for a refused PTX version"
    ~expected:(load :: unload_calls) calls
    (saw_original && Nvrtc.string_from_ptx ptx = header)

(* The hook of the refused load makes another context current, so the retry loads there. The other
   context's own destruction shows whether the module held on to it or to the first one. *)
let test_module_context_switch ctx device =
  let load = "cu_module_load_data_ex" in
  let ptx = refused_version () in
  let[@inline never] switching ~on_success f =
    let other = ref (Some (Context.create [ Context.SCHED_AUTO ] device)) in
    Context.set_current ctx;
    let hook ~message ~status =
      if message = load then
        if is_success status then (
          Context.set_current ctx;
          other := None;
          on_success ())
        else Option.iter Context.set_current !other
    in
    with_hook hook f
  in
  let calls = start_calls () in
  let on_success () =
    cuda_call_hook := Some (fun ~message ~status -> calls := entry message status :: !calls);
    Gc.full_major ();
    raise Create_hook
  in
  let saw_original =
    switching ~on_success (fun () ->
        match Module.load_data_ex ptx [] with _ -> false | exception Create_hook -> true)
  in
  expect
    "Module.load_data_ex unloads before the context that a refused load's hook switched to dies"
    ~expected:unload_calls calls saw_original;
  let calls = start_calls () in
  let module_ = switching ~on_success:ignore (fun () -> Module.load_data_ex ptx []) in
  with_hook (fun ~message ~status -> calls := entry message status :: !calls) Gc.full_major;
  expect "Module.load_data_ex retains the context that a refused load's hook switched to"
    ~expected:[] calls true;
  ignore (Sys.opaque_identity module_)

let test_events stream =
  let event_create = "cu_event_create" and event_record = "cu_event_record_with_flags" in
  let expected = [ "cu_event_destroy" ] in
  rolls_back "Event.create" ~call:event_create ~expected Event.create;
  rolls_back "Delimited_event.record, creation" ~call:event_create ~expected (fun () ->
      Delimited_event.record stream);
  rolls_back "Delimited_event.record, recording" ~call:event_record ~expected (fun () ->
      Delimited_event.record stream);
  let destroyed_by step ~call ~expected =
    let calls = start_calls () in
    let doomed = Stream.create () in
    let hook ~message ~status =
      calls := entry message status :: !calls;
      if message = call then Stream.destroy doomed
    in
    let saw_dead_stream =
      with_hook hook (fun () ->
          match Delimited_event.record doomed with _ -> false | exception Use_after_free _ -> true)
    in
    expect
      (Printf.sprintf "Delimited_event.record on a stream that the %s hook destroyed" step)
      ~expected:(expected @ [ "cu_stream_synchronize"; "cu_stream_destroy"; "cu_event_destroy" ])
      calls saw_dead_stream
  in
  destroyed_by "creation" ~call:event_create ~expected:[ event_create ];
  destroyed_by "recording" ~call:event_record ~expected:[ event_create; event_record ]

let test_graphs stream =
  Graph.begin_capture stream;
  rolls_back "Graph.end_capture" ~call:"cu_stream_end_capture" ~expected:[ "cu_graph_destroy" ]
    (fun () -> Graph.end_capture stream);
  (* The driver refuses to synchronize a capturing stream, or to start a second capture on it. *)
  let graph =
    match
      Stream.synchronize stream;
      empty_graph stream
    with
    | graph -> Some graph
    | exception Cuda_error _ -> None
  in
  verdict "Graph.end_capture leaves the stream ready for work and another capture" (graph <> None);
  let graph = Option.get graph in
  rolls_back "Graph.instantiate" ~call:"cu_graph_instantiate_with_flags"
    ~expected:[ "cu_graph_exec_destroy" ] (fun () -> Graph.instantiate graph);
  Graph.destroy graph

let test_allocations stream =
  let size_in_bytes = 64 in
  rolls_back "Deviceptr.mem_alloc" ~call:"cu_mem_alloc" ~expected:[ "cu_mem_free" ] (fun () ->
      Deviceptr.mem_alloc ~size_in_bytes);
  rolls_back "Stream.mem_alloc" ~call:"cu_mem_alloc_async" ~expected:[ "cu_mem_free_async" ]
    (fun () -> Stream.mem_alloc stream ~size_in_bytes);
  let doomed = Stream.create () in
  rolls_back "Stream.mem_alloc on a stream that the hook destroyed" ~call:"cu_mem_alloc_async"
    ~on_create:(fun () -> Stream.destroy doomed)
    ~expected:[ "cu_stream_synchronize"; "cu_stream_destroy"; "cu_mem_free" ]
    (fun () -> Stream.mem_alloc doomed ~size_in_bytes)

(* [no_stream] is the default stream of the current context, and the hook pops the context that the
   allocation belongs to. *)
let test_default_stream_allocation device =
  let before = current () in
  let ctx = Context.create [ Context.SCHED_AUTO ] device in
  rolls_back "Stream.mem_alloc on the default stream of a context that the hook popped"
    ~call:"cu_mem_alloc_async"
    ~on_create:(fun () -> ignore (Context.pop_current () : Context.t))
    ~expected:
      [ "cu_ctx_pop_current"; "cu_ctx_push_current"; "cu_mem_free_async"; "cu_ctx_pop_current" ]
    (fun () -> Stream.mem_alloc Stream.no_stream ~size_in_bytes:64);
  verdict "Stream.mem_alloc leaves the context current that the hook exposed" (current () = before);
  ignore (Sys.opaque_identity ctx)

(* The hook pops the current context at one of the three reports of a release that needs its own
   context, and raises at each. It must find the caller's context there, not the release's. *)
let test_hook_pops_during_release ptx ctx device =
  let before = current () in
  let case label ~call ~release create =
    let pops_at report =
      let caller = Context.create [ Context.SCHED_AUTO ] device in
      let owner = Context.create [ Context.SCHED_AUTO ] device in
      let pop () = unseen (fun () -> name (Context.pop_current ())) in
      let calls = start_calls () in
      let created = ref false in
      let popped = ref "" in
      let hook ~message ~status =
        if !created then (
          calls := entry message status :: !calls;
          if message = report then popped := pop ();
          raise Release_hook)
        else if message = call && is_success status then (
          created := true;
          ignore (pop () : string);
          raise Create_hook)
      in
      let saw_original =
        with_hook hook (fun () -> match create () with _ -> false | exception Create_hook -> true)
      in
      expect
        (Printf.sprintf "%s, hook popping at %s" label report)
        ~expected:[ "cu_ctx_push_current"; release; "cu_ctx_pop_current" ]
        calls
        (saw_original && !popped = name caller && current () = before);
      Context.set_current ctx;
      ignore (Sys.opaque_identity (caller, owner))
    in
    List.iter pops_at [ "cu_ctx_push_current"; release; "cu_ctx_pop_current" ]
  in
  case "Stream.mem_alloc on the default stream" ~call:"cu_mem_alloc_async"
    ~release:"cu_mem_free_async" (fun () ->
      ignore (Stream.mem_alloc Stream.no_stream ~size_in_bytes:64 : Deviceptr.t));
  case "Module.load_data_ex" ~call:"cu_module_load_data_ex" ~release:"cu_module_unload" (fun () ->
      ignore (Module.load_data_ex ptx [] : Module.t))

(* While any stream is capturing, the driver refuses [cuMemFree]. *)
let test_refused_rollback capture =
  let retries label ?(before_capture = ignore) ~call ~expected f =
    let calls = start_calls () in
    let raised = ref false in
    let hook ~message ~status =
      if !raised then calls := entry message status :: !calls
      else if message = call then (
        before_capture ();
        Graph.begin_capture capture;
        raised := true;
        raise Create_hook)
    in
    let saw_original =
      with_hook hook (fun () -> match f () with _ -> false | exception Create_hook -> true)
    in
    (* The refused free can invalidate the capture. *)
    (match Graph.end_capture capture with
    | graph -> Graph.destroy graph
    | exception Cuda_error _ -> ());
    with_hook hook Gc.full_major;
    expect label ~expected calls saw_original
  in
  let size_in_bytes = 64 in
  let expected = [ "cu_mem_free refused"; "cu_mem_free" ] in
  retries "Deviceptr.mem_alloc retries a refused rollback" ~call:"cu_mem_alloc" ~expected (fun () ->
      Deviceptr.mem_alloc ~size_in_bytes);
  retries "Stream.mem_alloc on the default stream retries a refused rollback"
    ~call:"cu_mem_alloc_async"
    ~expected:
      [
        "cu_ctx_push_current";
        "cu_mem_free_async refused";
        "cu_ctx_pop_current";
        "cu_ctx_push_current";
        "cu_mem_free_async";
        "cu_ctx_pop_current";
      ] (fun () -> Stream.mem_alloc Stream.no_stream ~size_in_bytes);
  let doomed = Stream.create () in
  retries "Stream.mem_alloc retries a refused rollback" ~call:"cu_mem_alloc_async" ~expected
    ~before_capture:(fun () -> Stream.destroy doomed)
    (fun () -> Stream.mem_alloc doomed ~size_in_bytes)

(* The hook drops the caller's last reference to the context, then raises. Unloading a module takes
   several driver calls, and the hook of each collects garbage. *)
let test_context_outlives_rollback ptx device =
  let ctx = ref (Some (Context.create [ Context.SCHED_AUTO ] device)) in
  rolls_back "The context outlives a rollback"
    ~on_create:(fun () -> ctx := None)
    ~call:"cu_module_load_data_ex" ~expected:unload_calls ~later:[ "cu_ctx_destroy" ]
    (fun () -> Module.load_data_ex ptx [])

(* The hook does not raise, but pops the context that the new resource belongs to. *)
let test_context_retention device =
  let retains label ~call prepare create =
    let calls = start_calls () in
    let hook ~message ~status =
      calls := entry message status :: !calls;
      if message = call then ignore (Context.pop_current () : Context.t)
    in
    let[@inline never] build () =
      let ctx = Context.create [ Context.SCHED_AUTO ] device in
      let input = prepare () in
      let resource = with_hook hook (fun () -> create input) in
      ignore (Sys.opaque_identity ctx);
      resource
    in
    let resource = build () in
    with_hook hook Gc.full_major;
    let kept = not (List.mem "cu_ctx_destroy" !calls) in
    ignore (Sys.opaque_identity resource);
    verdict (label ^ " retains the context it was created in") kept
  in
  retains "Deviceptr.mem_alloc" ~call:"cu_mem_alloc" ignore (fun () ->
      Deviceptr.mem_alloc ~size_in_bytes:64);
  retains "Stream.mem_alloc on the default stream" ~call:"cu_mem_alloc_async" ignore (fun () ->
      Stream.mem_alloc Stream.no_stream ~size_in_bytes:64);
  retains "Event.create" ~call:"cu_event_create" ignore (fun () -> Event.create ());
  (* The stream would retain the context by itself. *)
  let[@inline never] graph () = empty_graph (Stream.create ()) in
  let[@inline never] capturing () =
    let stream = Stream.create () in
    Graph.begin_capture stream;
    stream
  in
  retains "Graph.end_capture" ~call:"cu_stream_end_capture" capturing Graph.end_capture;
  retains "Graph.instantiate" ~call:"cu_graph_instantiate_with_flags" graph Graph.instantiate

let test_captured_resources ptx stream =
  let buffer = Deviceptr.mem_alloc ~size_in_bytes:4 in
  capture_kernel ptx stream buffer;
  let calls = start_calls () in
  let hook ~message ~status =
    calls := entry message status :: !calls;
    if message = "cu_stream_end_capture" then Stream.synchronize stream
  in
  let graph =
    with_hook hook (fun () ->
        let graph = Graph.end_capture stream in
        Gc.full_major ();
        graph)
  in
  verdict "Graph.end_capture keeps the captured module when the hook synchronizes the stream"
    (not (List.mem "cu_module_unload" !calls));
  Graph.destroy graph

let () =
  init ();
  let ptx = compile () in
  test_refusals ptx;
  let device = Device.get ~ordinal:0 in
  let ctx = Context.create [ Context.SCHED_AUTO ] device in
  let stream = Stream.create () in
  test_stream_refusals stream;
  test_contexts ctx device;
  test_module ptx;
  test_module_retry ();
  test_module_context_switch ctx device;
  test_events stream;
  test_graphs stream;
  test_allocations stream;
  test_default_stream_allocation device;
  test_hook_pops_during_release ptx ctx device;
  test_refused_rollback stream;
  test_captured_resources ptx stream;
  test_context_outlives_rollback ptx device;
  test_context_retention device;
  ignore (Sys.opaque_identity (stream, ctx))
