(* What the interface lets several domains do at once with delimited events: use them, release them
   by synchronizing them or their stream, and destroy the stream.

   The test cannot choose where the domains meet. It looks for a crash, for a refusal by the driver,
   and for an event that is destroyed twice or never. Each case runs in a process of its own, so
   that a crash has a name. *)
open Cuda

let failf format = Printf.ksprintf failwith format
let expect what condition = if not condition then failwith what

(* Runs [first] and [second] at once, each in a domain of its own with its own current context. *)
let together (first_ctx, first) (second_ctx, second) =
  let arrived = Atomic.make 0 in
  let run (ctx, f) () =
    Context.set_current ctx;
    Atomic.incr arrived;
    while Atomic.get arrived < 2 do
      Domain.cpu_relax ()
    done;
    f ()
  in
  let other = Domain.spawn (run (second_ctx, second)) in
  let result = try Ok (run (first_ctx, first) ()) with exn -> Error exn in
  Domain.join other;
  Result.iter_error raise result

let use_every_way ~waiting events =
  List.iteri
    (fun i event ->
      ignore (Delimited_event.query event : bool);
      Delimited_event.wait waiting event;
      if i mod 3 = 0 then Delimited_event.synchronize event)
    events

let rec repeat_until deadline f =
  f ();
  if Unix.gettimeofday () < deadline then repeat_until deadline f

let record_on stream = List.init 20 (fun _ -> Delimited_event.record stream)
let all_released events = List.for_all Delimited_event.is_released events

(* The domains share nothing but [no_stream]. *)
let contexts_of_their_own ctx deadline =
  let other_ctx = Context.create [] (Device.get ~ordinal:0) in
  let use synchronize () =
    let waiting = Stream.create () in
    repeat_until deadline (fun () ->
        let events = record_on Stream.no_stream in
        use_every_way ~waiting events;
        ignore (Stream.total_unreleased_unfinished_delimited_events Stream.no_stream);
        synchronize ();
        expect "not released by its own context" (all_released events));
    Stream.destroy waiting
  in
  together
    (ctx, use Context.synchronize)
    (other_ctx, use (fun () -> Stream.synchronize Stream.no_stream));
  ignore (Sys.opaque_identity other_ctx)

(* Each domain uses the events of both. *)
let one_stream stream ctx deadline =
  let latest = Atomic.make [] in
  let use () =
    let waiting = Stream.create () in
    repeat_until deadline (fun () ->
        let events = record_on stream in
        let others = Atomic.exchange latest events in
        use_every_way ~waiting others;
        use_every_way ~waiting events;
        Stream.synchronize stream;
        expect "not released by its stream" (all_released events));
    Stream.destroy waiting
  in
  together (ctx, use) (ctx, use)

let destroyed_stream ctx deadline =
  let waiting = Stream.create () in
  repeat_until deadline (fun () ->
      let stream = Stream.create () in
      let events = record_on stream in
      together (ctx, fun () -> Stream.destroy stream) (ctx, fun () -> use_every_way ~waiting events);
      expect "not released by the destruction" (all_released events));
  Stream.destroy waiting

let cases =
  [
    ("no_stream in two contexts", contexts_of_their_own);
    ("no_stream in one context", one_stream Stream.no_stream);
    ("one stream", fun ctx deadline -> one_stream (Stream.create ()) ctx deadline);
    ("a stream that is destroyed", destroyed_stream);
  ]

let run case =
  (* A damaged driver can hang too. *)
  if not Sys.win32 then ignore (Unix.alarm 20 : int);
  init ();
  let ctx = Context.create [] (Device.get ~ordinal:0) in
  let created = Atomic.make 0 and destroyed = Atomic.make 0 and refused = Atomic.make None in
  cuda_call_hook :=
    Some
      (fun ~message ~status ->
        if not (is_success status) then Atomic.set refused (Some message)
        else if message = "cu_event_create" then Atomic.incr created
        else if message = "cu_event_destroy" then Atomic.incr destroyed);
  case ctx (Unix.gettimeofday () +. 1.);
  cuda_call_hook := None;
  Option.iter (failf "the driver refused %s") (Atomic.get refused);
  let created = Atomic.get created and destroyed = Atomic.get destroyed in
  if Array.mem "--report" Sys.argv then Printf.eprintf "%d events\n%!" created;
  if created <> destroyed then failf "%d events destroyed of %d" destroyed created;
  ignore (Sys.opaque_identity ctx)

(* Returns whether the case passed. *)
let run_in_process name =
  let arguments = Array.append [| Sys.executable_name; name |] Sys.argv in
  let pid = Unix.create_process Sys.executable_name arguments Unix.stdin Unix.stdout Unix.stderr in
  let verdict =
    match snd (Unix.waitpid [] pid) with
    | WEXITED 0 -> "PASS"
    | WEXITED code -> Printf.sprintf "FAIL: exit %d" code
    | WSIGNALED _ | WSTOPPED _ -> "FAIL: it crashed or hung"
  in
  Printf.printf "%s: %s\n%!" name verdict;
  verdict = "PASS"

let () =
  match List.assoc_opt (if Array.length Sys.argv > 1 then Sys.argv.(1) else "") cases with
  | Some case -> run case
  | None ->
      let passed = List.map (fun (name, _) -> run_in_process name) cases in
      if not (List.for_all Fun.id passed) then exit 1
