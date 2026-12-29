(* [Stream.no_stream] is the default stream of whichever context is current. What a launch on it
   uses stays retained until a check in the context of that launch. *)
open Cuda

(* Long enough to outlast the collections that follow a launch. *)
let source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 60000000; ++i) x = x * 1664525u + 1013904223u;
  data[0] = x;
}|}

let compile () =
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"spin" ~options:[] ~with_debug:false in
  Module.get_function (Module.load_data_ex ptx []) ~name:"spin"

let launch kernel stream ptr =
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream
    [ Stream.Tensor ptr ]

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let in_context context f =
  Context.push_current context;
  Fun.protect ~finally:(fun () -> ignore (Context.pop_current ())) f

let untested =
  lazy (prerr_endline "Not tested: a context switch during a call, which needs Gc.Memprof")

(* Runs [f] in the context [first] and makes [second] current at the [n]th allocation, as the hook
   of an unrelated finalizer could. Returns whether [f] got that far. OCaml 5.0 to 5.2 lack Memprof:
   there the switch comes before [f]. *)
let switching ~first ~second n f =
  let allocations = ref 0 in
  let on_alloc _ =
    incr allocations;
    if !allocations = n then Context.set_current second;
    None
  in
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  in_context first (fun () ->
      match ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:0 tracker) with
      | exception Failure _ ->
          Lazy.force untested;
          Context.set_current second;
          f ()
      | () -> Fun.protect ~finally:Gc.Memprof.stop f);
  !allocations >= n

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let ctx = Context.get_primary device in
  Context.set_current ctx;
  let kernel = compile () in
  let owner = Stream.create ~non_blocking:true () in
  let event = Event.create () in
  let idle = Context.create [] device in
  let idle_kernel = compile () in
  ignore (Context.pop_current ());
  let alloc () =
    let ptr = Stream.mem_alloc owner ~size_in_bytes:16 in
    (* No other stream waits for the allocation. *)
    Stream.synchronize owner;
    ptr
  in
  let freed = ref 0 and running = ref "" in
  (* The free on [owner] does not wait for the launch. *)
  let hook ~message ~status =
    if (message = "cu_mem_free_async" || message = "cu_graph_exec_destroy") && is_success status
    then (
      incr freed;
      if not (Event.query event) then (
        prerr_endline ("Failure: " ^ !running ^ ": released while the launch is pending");
        exit 2))
  in
  (* [run n] makes a launch on the default stream of [ctx], lets go of what it uses, and returns
     whether a switch at the [n]th allocation still happened, and what is to be freed. *)
  let test name run =
    running := name;
    Printf.printf "%s: %!" name;
    let rec loop n =
      freed := 0;
      cuda_call_hook := Some hook;
      let[@inline never] run () = run n in
      let reached, expected = run () in
      collect ();
      Context.synchronize ();
      collect ();
      cuda_call_hook := None;
      if !freed <> expected then failwith (name ^ ": not released by its own context's check");
      if reached then loop (n + 1)
    in
    loop 1;
    print_endline "PASS"
  in
  let record () = Event.record event Stream.no_stream in
  List.iter
    (fun (name, check) ->
      test (name ^ " while the context changes") (fun n ->
          launch kernel Stream.no_stream (alloc ());
          record ();
          (switching ~first:ctx ~second:idle n check, 1)))
    [
      ("Context.synchronize", Context.synchronize);
      ("Stream.synchronize", fun () -> Stream.synchronize Stream.no_stream);
      ("Stream.is_ready", fun () -> ignore (Stream.is_ready Stream.no_stream));
    ];
  (* The driver refuses the launch unless the switch to [ctx] came before it. A record that names
     [idle] is let go by the check there. *)
  let launched = ref 0 in
  let switching_launch n launch =
    let reached =
      switching ~first:idle ~second:ctx n (fun () ->
          match launch () with () -> incr launched | exception Cuda_error _ -> ())
    in
    record ();
    in_context idle Context.synchronize;
    reached
  in
  test "Stream.launch_kernel while the context changes" (fun n ->
      let ptr = alloc () in
      (switching_launch n (fun () -> launch kernel Stream.no_stream ptr), 1));
  if !launched = 0 then failwith "no kernel launch succeeded";
  launched := 0;
  let capture = Stream.create () in
  test "Graph.launch while the context changes" (fun n ->
      let ptr = alloc () in
      Graph.begin_capture capture;
      launch kernel capture ptr;
      let graph = Graph.end_capture capture in
      Stream.synchronize capture;
      let exec = Graph.instantiate graph in
      (switching_launch n (fun () -> Graph.launch exec Stream.no_stream), 2));
  if !launched = 0 then failwith "no graph launch succeeded";
  (* Comes last: destroying one of the events or streams above after the reset is not safe. *)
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
  expect "by the reset" (false, false);
  (* The reset leaves the context unusable until it is retained again. *)
  (match Context.synchronize () with
  | () -> failwith "reset: the context is still usable"
  | exception Cuda_error _ -> ());
  expect "by a refused check" (false, false);
  let again = Context.get_primary device in
  Context.set_current again;
  Context.synchronize ();
  expect "by the check after it" (true, false);
  in_context idle Context.synchronize;
  expect "by the other context's check" (true, true);
  print_endline "launches from before a reset of the primary context: PASS";
  ignore (Sys.opaque_identity (ctx, again, idle, kernel, idle_kernel, owner, event, capture))
