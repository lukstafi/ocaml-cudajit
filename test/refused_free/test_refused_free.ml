open Cuda

let with_hook hook f =
  let previous = !cuda_call_hook in
  Fun.protect
    ~finally:(fun () -> cuda_call_hook := previous)
    (fun () ->
      cuda_call_hook := Some hook;
      f ())

let end_capture capture =
  match Graph.end_capture capture with
  | graph -> Graph.destroy graph
  | exception Cuda_error { status; _ }
    when sexp_of_result status = Sexplib0.Sexp.Atom "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED" ->
      ()

let with_free_hook ?(on_first_refusal = fun () -> ())
    ?(on_success = fun message -> failwith (message ^ " hook raised on a successful free")) message
    calls f =
  let hook ~message:call ~status =
    if call = message then (
      let first = !calls = [] in
      calls := sexp_of_result status :: !calls;
      if is_success status then on_success message;
      if first then on_first_refusal ())
  in
  with_hook hook f

let expect_calls name message calls expected =
  let observed = List.rev !calls in
  let expected = List.map (fun status -> Sexplib0.Sexp.Atom status) expected in
  if observed <> expected then
    failwith
      (Printf.sprintf "%s: %s reported %s, expected %s" name message
         (Sexplib0.Sexp.to_string_hum (Sexplib0.Sexp.List observed))
         (Sexplib0.Sexp.to_string_hum (Sexplib0.Sexp.List expected)))

let collect name =
  match Gc.full_major () with
  | () -> ()
  | exception exn -> failwith (name ^ ": finalizer raised " ^ Printexc.to_string exn)

let test_retry capture ~name ~message ~refusal alloc free =
  let finalized = ref false in
  let[@inline never] free_on_last_use () =
    let ptr = alloc () in
    (* The observer can detect early finalization without retaining the wrapper for cleanup. *)
    Gc.finalise (fun _ -> finalized := true) ptr;
    Graph.begin_capture capture;
    free ptr
  in
  let calls = ref [] in
  let collect_in_hook () =
    Gc.full_major ();
    if !finalized then failwith (name ^ ": finalized during the refusal hook")
  in
  with_free_hook ~on_first_refusal:collect_in_hook message calls (fun () ->
      (match free_on_last_use () with
      | () -> failwith (name ^ ": expected an explicit free refusal during capture")
      | exception Cuda_error { message = call; status }
        when call = message && sexp_of_result status = Sexplib0.Sexp.Atom refusal ->
          ());
      end_capture capture;
      collect name;
      expect_calls name message calls [ refusal; "CUDA_SUCCESS" ]);
  Context.synchronize ();
  Printf.printf "%s: PASS\n" name

let[@inline never] drop_during_capture capture alloc =
  let ptr = alloc () in
  Graph.begin_capture capture;
  ignore (Sys.opaque_identity ptr : Deviceptr.t)

(* The driver would refuse the finalizer's only attempt during the capture. *)
let test_wait capture ~name ~message alloc =
  let calls = ref [] in
  let error =
    match Graph.begin_capture Stream.no_stream with
    | () -> failwith (name ^ ": expected a refusal to capture the default stream")
    | exception (Cuda_error _ as error) -> error
  in
  with_free_hook
    ~on_success:(fun _ -> raise error)
    message calls
    (fun () ->
      drop_during_capture capture alloc;
      collect name;
      expect_calls name message calls [];
      Graph.destroy (Graph.end_capture capture);
      collect name;
      expect_calls name message calls [ "CUDA_SUCCESS" ]);
  Printf.printf "%s: PASS\n" name

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  Context.set_current (Context.get_primary device);
  let capture = Stream.create () in
  let sync_refusal = "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED" in
  let async_refusal = "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT" in
  let alloc_deviceptr () = Deviceptr.mem_alloc ~size_in_bytes:1 in
  let alloc_default () =
    let ptr = Stream.mem_alloc Stream.no_stream ~size_in_bytes:1 in
    Context.synchronize ();
    ptr
  in
  let stream = Stream.create () in
  let alloc_destroyed_stream () =
    let ptr = Stream.mem_alloc stream ~size_in_bytes:1 in
    Stream.destroy stream;
    ptr
  in
  test_retry capture ~name:"Deviceptr.mem_free finalizer retry" ~message:"cu_mem_free"
    ~refusal:sync_refusal alloc_deviceptr Deviceptr.mem_free;
  test_retry capture ~name:"Stream.mem_free on the default stream finalizer retry"
    ~message:"cu_mem_free_async" ~refusal:async_refusal alloc_default
    (Stream.mem_free Stream.no_stream);
  test_retry capture ~name:"Stream.mem_free after stream destruction finalizer retry"
    ~message:"cu_mem_free" ~refusal:sync_refusal alloc_destroyed_stream (Stream.mem_free stream);
  test_wait capture ~name:"Deviceptr.mem_free finalizer wait" ~message:"cu_mem_free" alloc_deviceptr;
  test_wait capture ~name:"Stream.mem_free on the default stream finalizer wait"
    ~message:"cu_mem_free_async" alloc_default;
  Stream.destroy capture
