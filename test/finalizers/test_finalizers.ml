open Cuda

exception Hook of string

let[@inline never] drop create = ignore (Sys.opaque_identity (create ()))

let test name expected ?destroy create =
  let calls = ref [] in
  let hook ~message ~status =
    if List.mem message expected then (
      calls := (message, is_success status) :: !calls;
      raise (Hook message))
  in
  (* Check outside the hook, whose own failures the finalizer must suppress. *)
  let check_calls () =
    if List.rev !calls <> List.map (fun message -> (message, true)) expected then
      failwith (name ^ ": incomplete or failed cleanup");
    calls := []
  in
  let previous = !cuda_call_hook in
  Fun.protect
    ~finally:(fun () -> cuda_call_hook := previous)
    (fun () ->
      cuda_call_hook := Some hook;
      drop create;
      Gc.full_major ();
      check_calls ();
      Option.iter
        (fun destroy ->
          let resource = create () in
          (match destroy resource with
          | () -> failwith (name ^ ": direct cleanup suppressed the hook")
          | exception Hook message when message = List.hd expected -> ());
          check_calls ())
        destroy);
  Printf.printf "%s: PASS\n" name

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let ctx = Context.create [] device in
  let live = Stream.get_total_live_streams () in
  test "stream" [ "cu_stream_synchronize"; "cu_event_destroy"; "cu_stream_destroy" ]
    ~destroy:Stream.destroy (fun () ->
      let stream = Stream.create () in
      ignore (Delimited_event.record stream);
      stream);
  if Stream.get_total_live_streams () <> live then failwith "stream still counted";
  test "event" [ "cu_event_destroy" ] (fun () -> Event.create ());
  let stream = Stream.create () in
  let capture () =
    Graph.begin_capture stream;
    Graph.end_capture stream
  in
  test "graph" [ "cu_graph_destroy" ] ~destroy:Graph.destroy capture;
  test "executable graph" [ "cu_graph_exec_destroy" ] ~destroy:Graph.exec_destroy (fun () ->
      Graph.instantiate (capture ()));
  Stream.destroy stream;
  let image =
    Nvrtc.compile_to_ptx ~cu_src:"extern \"C\" __global__ void probe() {}" ~name:"probe" ~options:[]
      ~with_debug:false
  in
  test "module" [ "cu_ctx_push_current"; "cu_module_unload"; "cu_ctx_pop_current" ] (fun () ->
      Module.load_data_ex image []);
  test "context" [ "cu_ctx_destroy" ] (fun () ->
      let context = Context.create [] device in
      ignore (Context.pop_current ());
      context);
  test "primary context" [ "cu_device_primary_ctx_release" ] (fun () -> Context.get_primary device);
  ignore (Sys.opaque_identity ctx)
