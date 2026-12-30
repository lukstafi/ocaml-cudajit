open Cuda

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

(* Synchronization runs with the async-free gate closed and the deferred list still open. Re-enter
   here to queue several frees on one thread, without racing the driver. *)
let allocations stream = List.init 3 (fun _ -> Stream.mem_alloc stream ~size_in_bytes:1)

(* Compare the original raise site without depending on debug information. *)
let raise_site () = Printexc.get_raw_backtrace_slot (Printexc.get_raw_backtrace ()) 0

let test_hook ?(cuda_error = false) at =
  let stream = Stream.create () in
  let ptrs = allocations stream in
  let events = List.init 3 (fun _ -> Delimited_event.record stream) in
  let first = ref None in
  let frees = ref 0 and releases = ref 0 and destroys = ref 0 in
  let hook ~message ~status =
    (match message with
    | "cu_stream_synchronize" when is_success status -> List.iter (Stream.mem_free stream) ptrs
    | "cu_mem_free" when is_success status -> incr frees
    | "cu_event_destroy" when is_success status -> incr releases
    | "cu_stream_destroy" when is_success status -> incr destroys
    | _ -> ());
    if message = at && !first = None then (
      let exn = if cuda_error then Cuda_error { status; message } else Failure message in
      try raise exn
      with exn ->
        first := Some (exn, raise_site ());
        raise exn)
    else if message = "cu_stream_destroy" then failwith "later error"
  in
  let fail reason = failwith (at ^ " hook: " ^ reason) in
  with_hook hook (fun () ->
      (match Stream.destroy stream with
      | () -> fail "missing exception"
      | exception exn -> (
          let site = raise_site () in
          match !first with
          | Some (expected, original) when exn == expected ->
              if site <> original then fail "lost original backtrace"
          | _ -> fail "wrong exception"));
      Stream.destroy stream);
  if !frees <> 3 || not (List.for_all Deviceptr.is_freed ptrs) then fail "incomplete frees";
  if !releases <> 3 || not (List.for_all Delimited_event.is_released events) then
    fail "incomplete event release";
  if !destroys <> 1 then fail "expected one stream destroy";
  Printf.printf "%s hook%s: PASS\n" at (if cuda_error then " raising Cuda_error" else "")

let test_nested_release () =
  let stream = Stream.create () in
  let event = Delimited_event.record stream in
  let releases = ref 0 and published = ref false in
  let exception Nested in
  let hook ~message ~status =
    match message with
    | "cu_stream_synchronize" -> Delimited_event.synchronize event
    | "cu_event_destroy" ->
        incr releases;
        published := is_success status && Delimited_event.is_released event;
        raise Nested
    | _ -> ()
  in
  with_hook hook (fun () ->
      match Stream.destroy stream with
      | () -> failwith "missing nested hook exception"
      | exception Nested -> ());
  if !releases <> 1 then failwith "nested event release: not one release";
  if not !published then failwith "nested event release: the hook finds the event unreleased";
  print_endline "nested event release: PASS"

let test_refusal () =
  let stream = Stream.create () and capture = Stream.create () in
  let ptrs = allocations stream in
  let refused = ref [] and successes = ref 0 and destroys = ref 0 in
  let hook ~message ~status =
    match message with
    | "cu_stream_synchronize" ->
        List.iter (Stream.mem_free stream) ptrs;
        Graph.begin_capture capture
    | "cu_mem_free" when not (is_success status) -> (
        refused := List.filter (fun ptr -> not (Deviceptr.is_freed ptr)) ptrs;
        match Graph.end_capture capture with
        | graph -> Graph.destroy graph
        | exception Cuda_error { status; _ }
          when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED" ->
            ())
    | "cu_mem_free" -> incr successes
    | "cu_stream_destroy" when is_success status -> incr destroys
    | _ -> ()
  in
  with_hook hook (fun () ->
      (match Stream.destroy stream with
      | () -> failwith "expected a deferred free refusal"
      | exception Cuda_error { message = "cu_mem_free"; status }
        when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED" ->
          ());
      Stream.destroy stream;
      if !successes <> 2 || !destroys <> 1 then failwith "incomplete cleanup after refusal";
      match !refused with
      | [ ptr ] when not (Deviceptr.is_freed ptr) ->
          Stream.mem_free stream ptr;
          if !successes <> 3 || not (List.for_all Deviceptr.is_freed ptrs) then
            failwith "retry failed"
      | _ -> failwith "refusal must clear one flag before the hook");
  Stream.destroy capture;
  print_endline "deferred refusal and retry: PASS"

let () =
  Printexc.record_backtrace true;
  init ();
  let ctx = Context.create [ Context.SCHED_AUTO ] (Device.get ~ordinal:0) in
  Context.set_current ctx;
  test_hook "cu_mem_free";
  test_hook "cu_stream_synchronize";
  test_hook ~cuda_error:true "cu_stream_synchronize";
  test_hook "cu_ctx_push_current";
  test_hook "cu_event_destroy";
  test_hook "cu_ctx_pop_current";
  test_hook "cu_stream_destroy";
  test_nested_release ();
  test_refusal ()
