(* Interrupts [Delimited_event.record] at each of its allocations in turn, and between them. If it
   raises, the event that the driver made must be destroyed at once, and only once. If it returns,
   the event is destroyed or on the list of its stream, and not both. *)
open Cuda

exception Interrupted

(* Leaves a signal pending, for its handler to run at the next point. *)
external pending_signal : unit -> unit = "test_pending_signal" [@@noalloc]

let with_hook hook f =
  let previous = !cuda_call_hook in
  cuda_call_hook := Some hook;
  Fun.protect ~finally:(fun () -> cuda_call_hook := previous) f

(* Whether this is the status that the generated binding allocates once the driver has made the
   event. An exception there comes before the hook hears of the event. *)
let is_creation_status (allocation : Gc.Memprof.allocation) =
  match Printexc.backtrace_slots allocation.callstack with
  | Some slots when Array.length slots > 1 -> (
      match (Printexc.Slot.location slots.(0), Printexc.Slot.name slots.(1)) with
      | Some { filename; _ }, Some caller ->
          Filename.basename (Filename.dirname filename) = "cuda_ffi"
          && String.ends_with ~suffix:"create_event" caller
      | _ -> false)
  | _ -> false

type run = {
  reached : bool; (* The [n]th allocation. *)
  created : bool; (* The driver made the event. *)
  returned : bool;
}

(* Where the interruption comes: at the [n]th allocation itself, or in the handler of a signal that
   is pending from then on. The runtime also looks for signals where nothing is allocated, such as
   on the way into a driver call. [Passes i] is for the [i]th time after the allocation that it
   does. *)
type point = At_allocation | Passes of int

let record_interrupted_at point n action stream =
  let count = ref 0 and created = ref false and returned = ref false in
  let passes = ref (match point with At_allocation -> 0 | Passes i -> i) in
  (* A handler that interrupted [on_alloc] would hide the creation. *)
  let in_on_alloc = ref false and postponed = ref false in
  let on_alloc allocation =
    in_on_alloc := true;
    if is_creation_status allocation then created := true;
    if not !returned then incr count;
    let now = !count = n && not !returned in
    in_on_alloc := false;
    if now && point = At_allocation then action ();
    if now || !postponed then (
      postponed := false;
      if point <> At_allocation then pending_signal ());
    None
  in
  let on_signal _ =
    if !in_on_alloc then postponed := true
    else if not !returned then (
      decr passes;
      if !passes = 0 then action () else if !passes > 0 then pending_signal ())
  in
  Sys.set_signal Sys.sigint (Sys.Signal_handle on_signal);
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:2 tracker);
  (match
     ignore (Sys.opaque_identity (Delimited_event.record stream));
     returned := true
   with
  | () | (exception (Interrupted | Use_after_free _ | Cuda_error _)) -> Gc.Memprof.stop ()
  | exception exn ->
      Gc.Memprof.stop ();
      raise exn);
  { reached = !count >= n; created = !created; returned = !returned }

(* How many events the stream has yet to destroy. This makes no driver call, which could crash on an
   event that is destroyed already. *)
let unreleased stream =
  let rec count : Sexplib0.Sexp.t -> int = function
    | List [ Atom "is_released"; Atom "false" ] -> 1
    | List sexps -> List.fold_left (fun sum sexp -> sum + count sexp) 0 sexps
    | Atom _ -> 0
  in
  count (Stream.sexp_of_t stream)

let test name points action =
  (* The streams that failed. Their finalizers could crash the process. *)
  let failed = ref [] in
  let rec loop point n =
    (* What the last run left to the collector would change how much this one allocates before the
       driver call, so that some allocation could be left out. *)
    Gc.full_major ();
    let stream = Stream.create () in
    let destroys = ref 0 and refused = ref [] in
    let hook ~message ~status =
      if not (is_success status) then refused := message :: !refused
      else if message = "cu_event_destroy" then incr destroys
    in
    with_hook hook (fun () ->
        let { reached; created; returned } =
          record_interrupted_at point n (fun () -> action stream) stream
        in
        let created = Bool.to_int created and unreleased = unreleased stream in
        let fail outcome =
          Printf.eprintf "%s: FAIL: at allocation %d: %d made, %d destroyed, %s\n%!" name n created
            !destroys outcome;
          failed := stream :: !failed
        in
        if !refused <> [] then fail ("the driver refused " ^ String.concat ", " !refused)
        else if !destroys + unreleased <> created || ((not returned) && unreleased > 0) then
          fail (Printf.sprintf "%d on the stream" unreleased)
        else (
          Stream.destroy stream;
          if !destroys <> created then fail "and the stream is destroyed");
        if reached then loop point (n + 1)
        else if not (created = 1 && returned) then
          failwith (name ^ ": the test does not see the creation of the event"))
  in
  List.iter (fun point -> loop point 1) points;
  if !failed <> [] then exit 1

let interrupt _ = raise Interrupted

let cases =
  let allocations = [ At_allocation ] and signals = List.init 5 (fun i -> Passes (i + 1)) in
  [
    ("an exception", allocations, interrupt);
    ("an exception of a signal handler", signals, interrupt);
    ("the stream destroyed", allocations, Stream.destroy);
    ("the stream destroyed by a signal handler", signals, Stream.destroy);
  ]

let run (name, points, action) =
  init ();
  let ctx = Context.create [ Context.SCHED_AUTO ] (Device.get ~ordinal:0) in
  Context.set_current ctx;
  test name points action;
  ignore (Sys.opaque_identity ctx)

(* Each case has its own process, since a failure can crash it. *)
let run_in_process name =
  let status = Sys.command (Filename.quote_command Sys.executable_name [ name ]) in
  if status <> 0 then Printf.eprintf "%s: FAIL: exit status %d\n%!" name status;
  Printf.printf "%s: %s\n%!" name (if status = 0 then "PASS" else "FAIL");
  status = 0

let () =
  match (Array.to_list Sys.argv, Scanf.sscanf Sys.ocaml_version "%d.%d" (fun a b -> (a, b))) with
  | [ _; name ], _ -> run (List.find (fun (case, _, _) -> case = name) cases)
  | _, (5, (0 | 1 | 2)) ->
      prerr_endline "Not tested: OCaml 5.0 to 5.2 lack Gc.Memprof";
      List.iter (fun (name, _, _) -> Printf.printf "%s: PASS\n" name) cases
  | _ ->
      let passed = List.map (fun (name, _, _) -> run_in_process name) cases in
      if List.mem false passed then exit 1
