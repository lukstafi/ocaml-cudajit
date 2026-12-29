(* Releasing the delimited events of a stream needs the stream's context. The caller's own context,
   or none, must be current again afterwards, and whenever the hook runs. *)
open Cuda

let current () = Sexplib0.Sexp.to_string (Context.sexp_of_t (Context.get_current ()))

(* The current context and those below it on the stack, down to the empty stack. *)
let rec unwind () =
  match Context.pop_current () with
  | _ ->
      let below = current () in
      below :: unwind ()
  | exception Cuda_error _ -> []

let release_calls =
  [
    "cu_stream_get_ctx";
    "cu_ctx_push_current";
    "cu_event_destroy";
    "cu_event_destroy";
    "cu_ctx_pop_current";
  ]

let failed = ref false

let verdict name = function
  | None -> Printf.printf "%s: PASS\n%!" name
  | Some reason ->
      failed := true;
      Printf.printf "%s: FAIL: %s\n%!" name reason

let[@inline never] stream_with_events context =
  Context.push_current context;
  let stream = Stream.create () in
  let events = List.init 2 (fun _ -> Delimited_event.record stream) in
  ignore (Context.pop_current ());
  (stream, events)

(* Runs [release] on a stream of [context], under the given stack of the caller's contexts, with the
   hook raising at the calls in [raising]. *)
let test name ?(raising = []) ~context ~stack release =
  ignore (unwind ());
  let enter () = List.iter Context.push_current stack in
  enter ();
  let caller = current () in
  let expected_stack = unwind () in
  enter ();
  let calls = ref [] and reported_elsewhere = ref false in
  let hook ~message ~status =
    if List.mem message ("cu_ctx_set_current" :: release_calls) then (
      calls := (if is_success status then message else message ^ " refused") :: !calls;
      let elsewhere =
        (* The hook must not see its own query. *)
        let hook = !cuda_call_hook in
        cuda_call_hook := None;
        Fun.protect ~finally:(fun () -> cuda_call_hook := hook) (fun () -> current () <> caller)
      in
      if elsewhere then reported_elsewhere := true;
      if List.mem message raising then failwith message)
  in
  let previous = !cuda_call_hook in
  let raised =
    Fun.protect
      ~finally:(fun () -> cuda_call_hook := previous)
      (fun () ->
        match release context (fun () -> cuda_call_hook := Some hook) with
        | () -> None
        | exception Failure message -> Some message)
  in
  let after = current () in
  let stack_after = unwind () in
  verdict name
    (if after <> caller then Some "another context is current"
     else if stack_after <> expected_stack then Some "the context stack changed"
     else if List.rev !calls <> release_calls then
       Some ("unexpected calls " ^ String.concat "; " (List.rev !calls))
     else if !reported_elsewhere then Some "the hook ran in another context"
     else
       match (raised, raising) with
       | None, [] -> None
       | Some message, first :: _ when message = first -> None
       | Some message, _ -> Some ("raised " ^ message)
       | None, _ -> Some "the hook's exception was lost")

let explicit f context start =
  let stream, events = stream_with_events context in
  start ();
  Fun.protect
    ~finally:(fun () ->
      if not (List.for_all Delimited_event.is_released events) then
        verdict "event release" (Some "an event is left"))
    (fun () -> f stream)

let finalizer context start =
  (* The streams of earlier cases must not count. *)
  Gc.full_major ();
  let live = Stream.get_total_live_streams () in
  ignore (Sys.opaque_identity (stream_with_events context));
  start ();
  Gc.full_major ();
  Gc.full_major ();
  if Stream.get_total_live_streams () <> live then
    verdict "finalizer" (Some "the stream was not collected")

(* A synchronization does not cover an event that a hook records during it. *)
let record_at message ~context stream synchronize =
  Context.push_current context;
  let recorded = ref None in
  let hook ~message:called ~status:_ =
    if called = message && !recorded = None then recorded := Some (Delimited_event.record stream)
  in
  let released () = Option.map Delimited_event.is_released !recorded in
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) synchronize;
  let at_first = released () in
  synchronize ();
  verdict
    ("event recorded in the hook of " ^ message)
    (if at_first <> Some false then Some "released by the synchronization before it"
     else if released () <> Some true then Some "not released by the next synchronization"
     else None);
  ignore (Context.pop_current ())

let () =
  init ();
  let device = Device.get ~ordinal:0 in
  let context = Context.create [] device in
  let below = Context.create [] device in
  let caller = Context.create [] device in
  let paths =
    [
      ("Stream.synchronize", explicit Stream.synchronize);
      ("Stream.destroy", explicit Stream.destroy);
      ("finalizer", finalizer);
    ]
  in
  List.iter
    (fun (name, release) ->
      test (name ^ " in another context") ~context ~stack:[ below; caller ] release;
      test (name ^ " in no context") ~context ~stack:[] release)
    paths;
  (* What the pop reports must not hide the exception that came first. *)
  List.iter
    (fun (name, release) ->
      test (name ^ " with a raising hook")
        ~raising:[ "cu_event_destroy"; "cu_ctx_pop_current" ]
        ~context ~stack:[ below; caller ] (explicit release))
    [ ("Stream.synchronize", Stream.synchronize); ("Stream.destroy", Stream.destroy) ];
  List.iter
    (fun message ->
      let stream, _ = stream_with_events context in
      record_at message ~context stream (fun () -> Stream.synchronize stream);
      Stream.destroy stream)
    [ "cu_stream_synchronize"; "cu_stream_get_ctx" ];
  record_at "cu_ctx_synchronize" ~context Stream.no_stream Context.synchronize;
  ignore (Sys.opaque_identity [ context; below; caller ]);
  if !failed then exit 1
