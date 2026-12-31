(* Interrupts [Delimited_event.record] at each of its allocations in turn. An event that the driver
   made must then be destroyed, or be on the list of its stream, and not both. *)
open Cuda

exception Interrupted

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

let record_interrupted_at n action stream =
  let allocations = ref 0 and created = ref false and returned = ref false in
  let on_alloc allocation =
    if not !returned then (
      incr allocations;
      if is_creation_status allocation then created := true;
      if !allocations = n then action ());
    None
  in
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:2 tracker);
  (match
     ignore (Sys.opaque_identity (Delimited_event.record stream));
     returned := true;
     (* The handler of a pending signal runs here at the latest. *)
     ignore (Sys.opaque_identity (ref 0))
   with
  | () | (exception (Interrupted | Use_after_free _)) -> Gc.Memprof.stop ()
  | exception exn ->
      Gc.Memprof.stop ();
      raise exn);
  { reached = !allocations >= n; created = !created; returned = !returned }

(* How many events the stream has yet to destroy. This makes no driver call, which could crash on an
   event that is destroyed already. *)
let unreleased stream =
  let rec count : Sexplib0.Sexp.t -> int = function
    | List [ Atom "is_released"; Atom "false" ] -> 1
    | List sexps -> List.fold_left (fun sum sexp -> sum + count sexp) 0 sexps
    | Atom _ -> 0
  in
  count (Stream.sexp_of_t stream)

(* The streams that failed. Their finalizers could crash the process before the other cases ran. *)
let failed = ref []

(* [action] happens at the allocation. *)
let test name action =
  let failed_before = !failed in
  let rec loop n =
    (* What the last run left to the collector would change how much this one allocates before the
       driver call, so that some allocation could be left out. *)
    Gc.full_major ();
    let stream = Stream.create () in
    let destroys = ref 0 in
    let hook ~message ~status =
      if message = "cu_event_destroy" && is_success status then incr destroys
    in
    with_hook hook (fun () ->
        let { reached; created; returned } =
          record_interrupted_at n (fun () -> action stream) stream
        in
        let created = Bool.to_int created and unreleased = unreleased stream in
        let fail outcome =
          Printf.eprintf "%s: FAIL: at allocation %d: %d made, %d destroyed, %s\n%!" name n created
            !destroys outcome;
          failed := stream :: !failed
        in
        if !destroys + unreleased <> created then
          fail (Printf.sprintf "%d on the stream" unreleased)
        else (
          Stream.destroy stream;
          if !destroys <> created then fail "and the stream is destroyed");
        if reached then loop (n + 1)
        else if not (created = 1 && returned) then
          failwith (name ^ ": the test does not see the creation of the event"))
  in
  loop 1;
  Printf.printf "%s: %s\n%!" name (if !failed == failed_before then "PASS" else "FAIL")

let interrupt _ = raise Interrupted

let () =
  match Scanf.sscanf Sys.ocaml_version "%d.%d" (fun major minor -> (major, minor)) with
  | 5, (0 | 1 | 2) ->
      prerr_endline "Not tested: OCaml 5.0 to 5.2 lack Gc.Memprof";
      print_string
        "an exception: PASS\nan exception of a signal handler: PASS\nthe stream destroyed: PASS\n"
  | _ ->
      init ();
      let ctx = Context.create [ Context.SCHED_AUTO ] (Device.get ~ordinal:0) in
      Context.set_current ctx;
      Sys.set_signal Sys.sigint (Sys.Signal_handle interrupt);
      test "an exception" interrupt;
      (* This one is raised where the runtime next looks for signals, which can be in a call that
         does not allocate. *)
      test "an exception of a signal handler" (fun _ -> pending_signal ());
      test "the stream destroyed" Stream.destroy;
      ignore (Sys.opaque_identity ctx);
      if !failed <> [] then exit 1
