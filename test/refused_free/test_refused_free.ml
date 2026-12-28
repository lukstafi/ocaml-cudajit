open Cuda

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

let end_capture capture =
  match Graph.end_capture capture with
  | graph -> Graph.destroy graph
  | exception Cuda_error { status; _ }
    when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED" ->
      ()

let test_last_use capture ~name ~message ~refusal alloc free =
  let saved = ref None in
  let free_on_last_use () =
    let ptr = alloc () in
    (* The observer keeps the wrapper available for cleanup even when it finalizes too soon. *)
    Gc.finalise (fun ptr -> saved := Some ptr) ptr;
    Graph.begin_capture capture;
    free ptr
  in
  let saw_refusal = ref false in
  let finalized_in_hook = ref false in
  let collect_in_hook ~message:call ~status =
    if call = message && (not !saw_refusal) && not (is_success status) then (
      saw_refusal := true;
      Gc.full_major ();
      finalized_in_hook := Option.is_some !saved)
  in
  with_hook collect_in_hook (fun () ->
      match free_on_last_use () with
      | () -> failwith (name ^ " succeeded during capture")
      | exception Cuda_error { message = call; status }
        when call = message && sexp_of_result status = Sexplib0.Sexp.Atom refusal ->
          ());
  end_capture capture;
  Gc.full_major ();
  (match !saved with
  | Some ptr -> free ptr
  | None -> failwith (name ^ " wrapper did not finalize after the refusal"));
  Context.synchronize ();
  if not !saw_refusal then failwith (name ^ " hook did not observe the expected refusal");
  if !finalized_in_hook then Printf.printf "%s finalized during the refusal hook: FAIL\n" name
  else Printf.printf "%s keeps the wrapper alive through refusal: PASS\n" name;
  not !finalized_in_hook

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  Context.set_current (Context.get_primary device);
  let capture = Stream.create () in
  let sync_refusal = "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED" in
  let synchronous =
    test_last_use capture ~name:"Deviceptr.mem_free" ~message:"cu_mem_free" ~refusal:sync_refusal
      (fun () -> Deviceptr.mem_alloc ~size_in_bytes:1)
      Deviceptr.mem_free
  in
  let asynchronous =
    let stream = Stream.no_stream in
    let alloc () =
      let ptr = Stream.mem_alloc stream ~size_in_bytes:1 in
      Context.synchronize ();
      ptr
    in
    test_last_use capture ~name:"Stream.mem_free on the default stream" ~message:"cu_mem_free_async"
      ~refusal:"CUDA_ERROR_STREAM_CAPTURE_IMPLICIT" alloc (Stream.mem_free stream)
  in
  let fallback =
    let stream = Stream.create () in
    let alloc () =
      let ptr = Stream.mem_alloc stream ~size_in_bytes:1 in
      Stream.destroy stream;
      ptr
    in
    test_last_use capture ~name:"Stream.mem_free after stream destruction" ~message:"cu_mem_free"
      ~refusal:sync_refusal alloc (Stream.mem_free stream)
  in
  Stream.destroy capture;
  if not (synchronous && asynchronous && fallback) then exit 1
