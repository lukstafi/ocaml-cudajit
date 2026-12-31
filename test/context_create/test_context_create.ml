(* What [cuda_call_hook] makes while [Context.create] reports the new context, or
   [Context.get_primary] the retained one, retains that context, also if the hook then raises. A
   mistake can crash the process, so each case has one of its own. *)
open Cuda

exception Hook

let expect what condition = if not condition then failwith what

let collect () =
  Gc.full_major ();
  Gc.full_major ()

let destroyed = ref 0

let hooked action ~message ~status =
  (match message with
  | ("cu_ctx_destroy" | "cu_device_primary_ctx_release") when is_success status -> incr destroyed
  | _ -> ());
  action message

let current () = Sexplib0.Sexp.to_string (Context.sexp_of_t (Context.get_current ()))

let compile () =
  let cu_src = {|extern "C" __global__ void set_one(float *x) { *x = 1.0f; }|} in
  Nvrtc.compile_to_ptx ~cu_src ~name:"set_one" ~options:[] ~with_debug:false

(* Each case makes something in the hook, and returns how to use it and then let go of it. The use
   fails, or crashes, if the context is gone. *)

let event_on_no_stream () =
  let event = Delimited_event.record Stream.no_stream in
  fun () ->
    Context.synchronize ();
    (* The synchronized context is another one, so this can take until the event is finished. *)
    let deadline = Sys.time () +. 20. in
    while not (Delimited_event.is_released event) do
      expect "the event is never released" (Sys.time () < deadline);
      Stream.synchronize Stream.no_stream
    done

let stream () =
  let stream = Stream.create () in
  fun () ->
    Context.push_current (Stream.get_context stream);
    ignore (Delimited_event.record stream);
    ignore (Context.pop_current ());
    Stream.synchronize stream;
    Stream.destroy stream

let event () =
  let event = Event.create () in
  Event.record event Stream.no_stream;
  fun () ->
    Event.synchronize event;
    expect "the event is not finished" (Event.query event)

let module_ ptx () =
  let module_ = Module.load_data_ex ptx [] in
  fun () -> ignore (Sys.opaque_identity (Module.get_function module_ ~name:"set_one"))

let memory () =
  let ptr = Deviceptr.mem_alloc ~size_in_bytes:16 in
  fun () -> Deviceptr.mem_free ptr

type constructor = {
  call : string; (* The hook makes something when it hears of this. *)
  arrange : Device.t -> unit;
  construct : Device.t -> Context.t;
  stays_current : raises:bool -> bool; (* The context is current after the call. *)
}

let create =
  {
    call = "cu_ctx_create";
    arrange = ignore;
    construct = Context.create [];
    stays_current = (fun ~raises -> not raises);
  }

(* Only a context that is already current can be used in the hook, and only one that no value
   retains depends on the new value. So this makes the primary context current, and drops its last
   value. *)
let get_primary =
  let arrange device =
    let[@inline never] retain () = Context.push_current (Context.get_primary device) in
    (* First, since a collection can release the context as soon as it is dropped. *)
    cuda_call_hook := Some (hooked ignore);
    retain ();
    collect ();
    expect "the primary context is still retained" (!destroyed = 1);
    destroyed := 0
  in
  {
    call = "cu_device_primary_ctx_retain";
    arrange;
    construct = Context.get_primary;
    stays_current = (fun ~raises:_ -> true);
  }

let run { call; arrange; construct; stays_current } make ~raises =
  init ();
  let device = Device.get ~ordinal:0 in
  let caller = Context.create [] device in
  let before = current () in
  arrange device;
  let use = ref ignore in
  let made = ref false in
  let[@inline never] create () =
    let action message =
      if message = call && not !made then (
        made := true;
        use := make ();
        if raises then raise Hook)
    in
    cuda_call_hook := Some (hooked action);
    match construct device with
    | ctx ->
        expect "the hook's exception was lost" (not raises);
        expect "the new context is not current" (current () <> before);
        ignore (Sys.opaque_identity ctx)
    | exception Hook -> expect "raised without the hook" raises
  in
  create ();
  if stays_current ~raises then ignore (Context.pop_current ());
  cuda_call_hook := Some (hooked ignore);
  expect "the previous context is not current" (current () = before);
  collect ();
  expect "the context was destroyed under what the hook made" (!destroyed = 0);
  let[@inline never] finish () =
    !use ();
    use := ignore
  in
  finish ();
  collect ();
  expect "the context was not destroyed once" (!destroyed = 1);
  expect "the previous context is not current at the end" (current () = before);
  ignore (Sys.opaque_identity caller)

let makers =
  [
    ("a delimited event on no_stream", event_on_no_stream);
    ("a stream", stream);
    ("an event", event);
    ("a module", fun () -> module_ (compile ()) ());
    ("memory", memory);
  ]

let cases_of prefix constructor =
  List.concat_map
    (fun (name, make) ->
      [
        (prefix ^ name ^ ", hook returns", fun () -> run constructor make ~raises:false);
        (prefix ^ name ^ ", hook raises", fun () -> run constructor make ~raises:true);
      ])
    makers

let cases = cases_of "" create @ cases_of "primary context, " get_primary

let () =
  match Sys.argv with
  | [| _; name |] -> (List.assoc name cases) ()
  | _ ->
      let passes (name, _) =
        let status = Sys.command (Filename.quote_command Sys.executable_name [ name ]) in
        if status <> 0 then Printf.eprintf "%s: exit status %d\n%!" name status;
        Printf.printf "%s: %s\n%!" name (if status = 0 then "PASS" else "FAIL");
        status = 0
      in
      (* All of them run, also after a failure. *)
      if not (List.for_all Fun.id (List.map passes cases)) then exit 1
