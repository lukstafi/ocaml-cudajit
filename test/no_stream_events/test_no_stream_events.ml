(* [Stream.no_stream] is the default stream of whichever context is current. A synchronization in
   one context must not release the delimited events of another while their work is pending, since
   waiting for a released event does nothing. Nor may it leave them there for good. *)
open Cuda

(* Runs for long enough that the checks which follow a launch find it pending. *)
let source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 100000000; ++i) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  data[0] = x;
}|}

let expect what condition = if not condition then failwith what

let in_context context f =
  Context.push_current context;
  Fun.protect ~finally:(fun () -> ignore (Context.pop_current ())) f

let with_hook hook f =
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := None) f

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let fail reason =
  print_endline ("FAIL: " ^ reason);
  exit 1

let test name f =
  Printf.printf "%s: %!" name;
  match f () with () -> print_endline "PASS" | exception exn -> fail (Printexc.to_string exn)

let address context = Sexplib0.Sexp.to_string (Context.sexp_of_t context)

(* Empties the context stack, and returns what it held. *)
let rec unwind () =
  match Context.pop_current () with
  | context ->
      let popped = address context in
      popped :: unwind ()
  | exception Cuda_error _ -> []

let kept () =
  let total, _, _ = Stream.total_unreleased_unfinished_delimited_events Stream.no_stream in
  total

(* Repeats [step] until [condition] holds, for far longer than the work takes. *)
let rec wait_until ?(deadline = Sys.time () +. 20.) what condition step =
  if not (condition ()) then (
    expect ("never " ^ what) (Sys.time () < deadline);
    step ();
    wait_until ~deadline what condition step)

let synchronizations =
  [
    ("Context.synchronize", Context.synchronize);
    ("Stream.synchronize", fun () -> Stream.synchronize Stream.no_stream);
  ]

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let here = Context.create [] device in
  let elsewhere = Context.create [] device in
  Context.set_current here;
  let ptx = Nvrtc.compile_to_ptx ~cu_src:source ~name:"spin" ~options:[] ~with_debug:false in
  let kernel = Module.get_function (Module.load_data_ex ptx []) ~name:"spin" in
  let ptr = Deviceptr.mem_alloc ~size_in_bytes:16 in
  let launch () =
    Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 Stream.no_stream
      [ Stream.Tensor ptr ]
  in
  let still_pending event =
    expect "released while its work is pending" (not (Delimited_event.is_released event));
    expect "the work finished too early to test this" (not (Delimited_event.query event))
  in
  List.iter
    (fun (name, check) ->
      test (name ^ " in another context") (fun () ->
          launch ();
          let event = Delimited_event.record Stream.no_stream in
          in_context elsewhere check;
          still_pending event;
          (* A waiting stream waits for the work. *)
          let waiting = Stream.create () in
          Delimited_event.wait waiting event;
          expect "a stream did not wait for the event" (not (Stream.is_ready waiting));
          Context.synchronize ();
          expect "not released by its own context" (Delimited_event.is_released event);
          expect "no_stream keeps the event" (kept () = 0);
          Stream.destroy waiting))
    (("Stream.is_ready", fun () -> ignore (Stream.is_ready Stream.no_stream)) :: synchronizations);
  List.iter
    (fun (name, synchronize) ->
      test (name ^ " in another context until the work is finished") (fun () ->
          launch ();
          let event = Delimited_event.record Stream.no_stream in
          in_context elsewhere (fun () ->
              wait_until "released" (fun () -> Delimited_event.is_released event) synchronize);
          expect "released before its work was finished" (Stream.is_ready Stream.no_stream);
          expect "no_stream keeps the event" (kept () = 0)))
    synchronizations;
  List.iter
    (fun (name, synchronize) ->
      List.iter
        (fun (where, synchronized) ->
          test (Printf.sprintf "event recorded in the hook of %s in %s" name where) (fun () ->
              let recorded = ref None in
              let hook ~message ~status:_ =
                if
                  !recorded = None
                  && (message = "cu_ctx_synchronize" || message = "cu_stream_synchronize")
                then
                  in_context here (fun () ->
                      launch ();
                      recorded := Some (Delimited_event.record Stream.no_stream))
              in
              in_context synchronized (fun () -> with_hook hook synchronize);
              let event = Option.get !recorded in
              still_pending event;
              Context.synchronize ();
              expect "not released by the next synchronization" (Delimited_event.is_released event)))
        [ ("the same context", here); ("another context", elsewhere) ])
    synchronizations;
  List.iter
    (fun (name, synchronize) ->
      List.iter
        (fun (what, left) ->
          test (Printf.sprintf "%s with a hook that leaves %s current" name what) (fun () ->
              let event = Delimited_event.record Stream.no_stream in
              let hook ~message ~status:_ =
                if message = "cu_ctx_synchronize" || message = "cu_stream_synchronize" then (
                  ignore (unwind ());
                  List.iter Context.push_current left)
              in
              with_hook hook synchronize;
              expect "not released" (Delimited_event.is_released event);
              let stack = unwind () in
              Context.push_current here;
              expect "the context stack changed" (stack = List.map address left)))
        [ ("another context", [ elsewhere ]); ("no context", []) ])
    synchronizations;
  test "a raising hook of the query" (fun () ->
      let events = List.init 2 (fun _ -> Delimited_event.record Stream.no_stream) in
      wait_until "finished" (fun () -> List.for_all Delimited_event.query events) ignore;
      let hook ~message ~status:_ = if message = "cu_event_query" then failwith message in
      (match in_context elsewhere (fun () -> with_hook hook Context.synchronize) with
      | () -> failwith "the hook's exception was lost"
      | exception Failure message when message = "cu_event_query" -> ());
      expect "not released" (List.for_all Delimited_event.is_released events));
  let destroyed = ref 0 in
  let count_destroyed ~message ~status =
    if message = "cu_ctx_destroy" && is_success status then incr destroyed
  in
  let[@inline never] record_in_dropped_context () =
    let dropped = Context.create [] device in
    let event = Delimited_event.record Stream.no_stream in
    ignore (Context.pop_current ());
    ignore (Sys.opaque_identity dropped);
    event
  in
  test "a dropped context" (fun () ->
      ignore (record_in_dropped_context ());
      with_hook count_destroyed (fun () ->
          collect ();
          expect "an unreleased event lost its context" (!destroyed = 0);
          wait_until "released" (fun () -> kept () = 0) Context.synchronize;
          collect ();
          expect "the event keeps the context" (!destroyed = 1)));
  test "a hook of the query that releases the event" (fun () ->
      destroyed := 0;
      let event = record_in_dropped_context () in
      wait_until "finished" (fun () -> Delimited_event.query event) ignore;
      let hook ~message ~status =
        count_destroyed ~message ~status;
        if message = "cu_event_query" then (
          Delimited_event.synchronize event;
          collect ();
          (* An exception would only come after the driver call that crashes. *)
          if !destroyed > 0 then fail "the context is gone during the release")
      in
      with_hook hook Context.synchronize;
      with_hook count_destroyed collect;
      expect "the released event keeps the context" (!destroyed = 1));
  ignore (Sys.opaque_identity (here, elsewhere, kernel, ptr))
