(* The delimited events that a stream counts as unfinished are those whose work is still pending. *)
open Cuda

(* Runs for long enough that the count which follows a launch finds it pending. The shift keeps the
   compiler from shortening the loop. *)
let source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 100000000; ++i) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  data[0] = x;
}|}

let report name stream =
  let total, unreleased, unfinished = Stream.total_unreleased_unfinished_delimited_events stream in
  Printf.printf "%s: total %d, unreleased %d, unfinished %d\n%!" name total unreleased unfinished

(* Runs [f] and prints how many queries reached the hook, and how many of them as successes. *)
let report_queries f =
  let queries = ref [] in
  cuda_call_hook :=
    Some
      (fun ~message ~status ->
        if message = "cu_event_query" || message = "cu_stream_query" then
          queries := is_success status :: !queries);
  Fun.protect ~finally:(fun () -> cuda_call_hook := None) f;
  Printf.printf "queries reported: %d, as successes: %d\n%!" (List.length !queries)
    (List.length (List.filter Fun.id !queries))

let () =
  init ();
  let context = Context.create [] (Device.get ~ordinal:0) in
  Context.set_current context;
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"spin" ~options:[] ~with_debug:false in
  let kernel = Module.get_function (Module.load_data_ex ptx []) ~name:"spin" in
  let data = Deviceptr.mem_alloc ~size_in_bytes:4 in
  let stream = Stream.create () in
  report "no events" stream;
  let released = Delimited_event.record stream in
  Delimited_event.synchronize released;
  ignore (Delimited_event.record stream : Delimited_event.t);
  (* Finishes the second event without releasing it. *)
  Context.synchronize ();
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    [ Stream.Tensor data ];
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
  Stream.destroy stream;
  Deviceptr.mem_free data;
  ignore (Sys.opaque_identity (context, kernel))
