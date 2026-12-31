(* The kernel [spin] runs for long enough that the checks which follow a launch find it pending. The
   shift keeps the compiler from shortening the loop. *)
let spin_source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 100000000; ++i) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  data[0] = x;
}|}

(* Not in OCaml 5.0 to 5.2. *)
let has_memprof =
  match Scanf.sscanf Sys.ocaml_version "%d.%d" (fun major minor -> (major, minor)) with
  | 5, (0 | 1 | 2) -> false
  | _ -> true

(* Collects at every allocation of [f], also between reading a handle or an address and the driver
   call that uses it. Without Memprof this only runs [f]. *)
let collecting_at_allocations f =
  if not has_memprof then f ()
  else
    let on_alloc _ =
      Gc.full_major ();
      None
    in
    let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
    ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:0 tracker);
    Fun.protect ~finally:Gc.Memprof.stop f

(* The function that called the generated binding which makes this allocation, if one does. The
   binding allocates the status of a driver call once the driver has returned, and before the
   library can see it. *)
let caller_of_binding (allocation : Gc.Memprof.allocation) =
  match Printexc.backtrace_slots allocation.callstack with
  | Some slots when Array.length slots > 0 -> (
      match Printexc.Slot.location slots.(0) with
      | Some { filename; _ } when Filename.basename (Filename.dirname filename) = "cuda_ffi" ->
          let caller = if Array.length slots > 1 then Printexc.Slot.name slots.(1) else None in
          Some (Option.value caller ~default:"")
      | _ -> None)
  | _ -> None

(* Leaves a signal pending, for its handler to run at the next point. *)
external pending_signal : unit -> unit = "test_pending_signal" [@@noalloc]

(* Where an action comes: at the [n]th allocation itself, as the hook of an unrelated finalizer
   could, or in the handler of a signal that is pending from then on. The runtime also looks for
   signals where nothing is allocated, such as on the way into a driver call. [Passes i] is for the
   [i]th time after the allocation that it does. *)
type point = At_allocation | Passes of int

(* Runs [f], and [action] at the [point] of its [n]th allocation. [observe] sees every allocation
   first, and [later] runs at each one after the [n]th. Without [binding], the allocations of the
   generated binding do not count. Returns whether [f] got to the [n]th, and what it returned or
   raised. Needs Memprof. *)
let outcome_at_allocation ?(point = At_allocation) ?(observe = ignore) ?(later = ignore)
    ?(binding = true) n action f =
  let count = ref 0 and returned = ref false in
  let passes = ref (match point with At_allocation -> 0 | Passes i -> i) in
  (* A handler that interrupted [on_alloc] would hide the allocation from [observe]. *)
  let in_on_alloc = ref false and postponed = ref false in
  let on_alloc allocation =
    in_on_alloc := true;
    observe allocation;
    let counted = (not !returned) && (binding || caller_of_binding allocation = None) in
    if counted then incr count;
    let now = counted && !count = n in
    in_on_alloc := false;
    (match point with
    | At_allocation -> if now then action () else if counted && !count > n then later ()
    | Passes _ ->
        if now || !postponed then (
          postponed := false;
          pending_signal ()));
    None
  in
  let on_signal _ =
    if !in_on_alloc then postponed := true
    else if not !returned then (
      decr passes;
      if !passes = 0 then action () else if !passes > 0 then pending_signal ())
  in
  if point <> At_allocation then Sys.set_signal Sys.sigint (Sys.Signal_handle on_signal);
  let tracker = { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc } in
  ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:2 tracker);
  let outcome =
    match
      let result = f () in
      returned := true;
      result
    with
    | result -> Ok result
    | exception exn -> Error exn
  in
  Gc.Memprof.stop ();
  (!count >= n, outcome)

(* The same for an [f] that returns. What it raises is raised. *)
let at_allocation ?later ?binding n action f =
  match outcome_at_allocation ?later ?binding n action f with
  | reached, Ok result -> (reached, result)
  | _, Error exn -> raise exn

(* Runs [test 1], [test 2] and so on, as long as they reach that allocation. *)
let at_each_allocation test =
  let rec loop n = if test n then loop (n + 1) else if n = 1 then failwith "no allocations" in
  loop 1
