(* The delimited events that a stream counts as unfinished are those whose work is still pending. *)
open Cuda

let report name stream =
  let total, unreleased, unfinished = Stream.total_unreleased_unfinished_delimited_events stream in
  Printf.printf "%s: total %d, unreleased %d, unfinished %d\n%!" name total unreleased unfinished

let with_hook hook f =
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := None) f

(* Runs [f] and prints how many queries reached the hook, and how many of them as successes. *)
let report_queries f =
  let queries = ref [] in
  with_hook
    (fun ~message ~status ->
      if message = "cu_event_query" || message = "cu_stream_query" then
        queries := is_success status :: !queries)
    f;
  Printf.printf "queries reported: %d, as successes: %d\n%!" (List.length !queries)
    (List.length (List.filter Fun.id !queries))

let () =
  init ();
  let context = Context.create [] (Device.get ~ordinal:0) in
  Context.set_current context;
  let ptx =
    Nvrtc.compile_to_ptx ~cu_src:Test_support.spin_source ~name:"spin" ~options:[] ~with_debug:false
  in
  let kernel = Module.get_function (Module.load_data_ex ptx []) ~name:"spin" in
  let data = Deviceptr.mem_alloc ~size_in_bytes:4 in
  let stream = Stream.create () in
  let launch () =
    Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
      [ Stream.Tensor data ]
  in
  report "no events" stream;
  let released = Delimited_event.record stream in
  Delimited_event.synchronize released;
  ignore (Delimited_event.record stream : Delimited_event.t);
  (* Finishes the second event without releasing it. *)
  Context.synchronize ();
  launch ();
  (* One more than the finished events, so that the two cannot be mistaken for each other. *)
  let first = Delimited_event.record stream in
  ignore (Delimited_event.record stream : Delimited_event.t);
  (* The count queries the three unreleased events, and the check makes two more queries. *)
  report_queries (fun () ->
      report "one released, one finished, two pending" stream;
      (* Still pending now, so also during the count. *)
      if Delimited_event.query first || Stream.is_ready stream then
        failwith "the kernel ended before the events were counted");
  Context.synchronize ();
  report "one released, three finished" stream;
  Stream.synchronize stream;
  report "after Stream.synchronize" stream;
  launch ();
  let event = Delimited_event.record stream in
  (* The event counts as what it was when it was queried, unreleased as well as unfinished. *)
  with_hook
    (fun ~message ~status:_ -> if message = "cu_event_query" then Delimited_event.synchronize event)
    (fun () -> report "a hook of the query that releases the pending event" stream);
  if not (Delimited_event.is_released event) then failwith "the hook did not release the event";
  Stream.destroy stream;
  Deviceptr.mem_free data;
  ignore (Sys.opaque_identity (context, kernel))
