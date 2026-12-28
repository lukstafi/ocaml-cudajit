open Cuda

let create_call = "cu_stream_create_with_priority"
let destroy_call = "cu_stream_destroy"

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

let verdict label passed = Printf.printf "%s: %s\n" label (if passed then "PASS" else "FAIL")

let test_refusal () =
  let before = Stream.get_total_live_streams () in
  let calls = ref [] in
  let hook ~message ~status = calls := (message, status) :: !calls in
  (* A fresh process has no current context after cuInit. *)
  let saw_refusal =
    with_hook hook (fun () ->
        match Stream.create () with
        | stream ->
            Stream.destroy stream;
            false
        | exception Cuda_error { message; status } ->
            message = create_call && (not (is_success status)) && !calls = [ (create_call, status) ])
  in
  verdict "driver refusal reaches the hook without a destroy" saw_refusal;
  verdict "driver refusal leaves the live count unchanged"
    (Stream.get_total_live_streams () = before)

let test_raising_hook () =
  let before = Stream.get_total_live_streams () in
  let calls = ref [] in
  let exception Create_hook in
  let exception Destroy_hook in
  let hook ~message ~status =
    if message = create_call || message = destroy_call then
      calls := (message, is_success status) :: !calls;
    if message = create_call && is_success status then raise Create_hook;
    if message = destroy_call then raise Destroy_hook
  in
  with_hook hook (fun () ->
      let saw_original =
        match Stream.create () with
        | _ -> false
        | exception Create_hook -> true
        | exception Destroy_hook -> false
      in
      verdict "creation exception survives a raising cleanup hook" saw_original;
      verdict "creation exception leaves the live count unchanged"
        (Stream.get_total_live_streams () = before);
      verdict "creation exception destroys the stream before returning"
        (!calls = [ (destroy_call, true); (create_call, true) ]))

let () =
  init ();
  test_refusal ();
  let ctx = Context.create [ Context.SCHED_AUTO ] (Device.get ~ordinal:0) in
  test_raising_hook ();
  ignore (Sys.opaque_identity ctx)
