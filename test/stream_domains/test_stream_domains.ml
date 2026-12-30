(* What the interface of {!Cuda.Stream} lets several domains do with one stream: use it, and, while
   one of them destroys it, free its memory, by [Stream.mem_free] or by a finalizer, and destroy it
   too.

   [Stream.destroy] first closes the stream to direct frees, then synchronizes, and then frees what
   was deferred to it. [test_held] meets the window before the deferred frees on purpose: a kernel
   keeps the synchronization waiting until the other domain is done. [test_race] cannot choose where
   its frees land: [--report] prints how often they met that window. It looks for a crash, and for a
   free that is lost or done twice. *)
open Cuda

(* The bound, in clock cycles, ends the kernel should the test fail to: it is about a second, and
   Windows resets a display device after two. *)
let source =
  {|extern "C" __global__ void hold(unsigned *released) {
  long long start = clock64();
  while (!atomicOr(released, 0u) && clock64() - start < 1500000000LL);
}
extern "C" __global__ void release(unsigned *released) { atomicExch(released, 1u); }
extern "C" __global__ void count(unsigned *total) { ++*total; }|}

let failf format = Printf.ksprintf failwith format

let wait_until what condition =
  let deadline = Unix.gettimeofday () +. 10. in
  while not (condition ()) do
    if Unix.gettimeofday () > deadline then failf "timed out: %s" what;
    Domain.cpu_relax ()
  done

(* The frees that the hook heard of in one domain, which is the one that made the driver call. *)
type heard = { async : int Atomic.t; sync : int Atomic.t }

let hear () = { async = Atomic.make 0; sync = Atomic.make 0 }

(* Runs [free] in another domain and, once that is ready, [destroy] in this one. Returns what each
   heard. *)
let race ctx ~free ~destroy =
  let destroyer = Domain.self () in
  let by_destroyer = hear () and by_other = hear () in
  let refused = Atomic.make None in
  let hook ~message ~status =
    let heard = if Domain.self () = destroyer then by_destroyer else by_other in
    (match message with
    | "cu_mem_free_async" -> Atomic.incr heard.async
    | "cu_mem_free" -> Atomic.incr heard.sync
    | _ -> ());
    if not (is_success status) then Atomic.set refused (Some message)
  in
  let ready = Atomic.make false in
  let get_ready () = Atomic.set ready true in
  cuda_call_hook := Some hook;
  Fun.protect
    ~finally:(fun () -> cuda_call_hook := None)
    (fun () ->
      let other =
        Domain.spawn (fun () ->
            Fun.protect ~finally:get_ready (fun () ->
                Context.set_current ctx;
                free ~get_ready by_destroyer by_other))
      in
      wait_until "the other domain is ready" (fun () -> Atomic.get ready);
      let destroyed = try Ok (destroy by_other) with exn -> Error exn in
      Domain.join other;
      Result.iter_error raise destroyed);
  Option.iter (failf "the driver refused %s") (Atomic.get refused);
  (by_destroyer, by_other)

let launch kernel stream ptr =
  Stream.launch_kernel kernel ~grid_dim_x:1 ~block_dim_x:1 ~shared_mem_bytes:0 stream [ Tensor ptr ]

(* The kernel would lose counts if two of its launches ran at once. *)
let test_shared ctx kernel =
  let stream = Stream.create () in
  let total = Stream.mem_alloc stream ~size_in_bytes:4 in
  Stream.memset_d32 total Unsigned.UInt32.zero ~length:1 stream;
  let launches = 1000 in
  let use () =
    for i = 1 to launches do
      launch kernel stream total;
      if i mod 100 = 0 then Stream.synchronize stream
    done
  in
  let other =
    Domain.spawn (fun () ->
        Context.set_current ctx;
        use ())
  in
  Fun.protect ~finally:(fun () -> Domain.join other) use;
  let result = Bigarray.(Array1.create int32 c_layout 1) in
  Stream.memcpy_D_to_H ~dst:(Bigarray.genarray_of_array1 result) ~src:total stream;
  Stream.synchronize stream;
  if result.{0} <> Int32.of_int (2 * launches) then
    failf "%ld launches of %d" result.{0} (2 * launches);
  (* Explicitly: a finalizer could add to the frees that the next cases count. *)
  Stream.mem_free stream total;
  Stream.destroy stream;
  Printf.printf "launches from two domains: PASS\n%!"

let test_held ctx ~hold ~release =
  let stream = Stream.create () and releasing = Stream.create () in
  let released = Deviceptr.mem_alloc ~size_in_bytes:4 in
  Stream.memset_d32 released Unsigned.UInt32.zero ~length:1 releasing;
  Stream.synchronize releasing;
  let ptrs = List.init 200 (fun _ -> Stream.mem_alloc stream ~size_in_bytes:4) in
  launch hold stream released;
  let live = Stream.get_total_live_streams () in
  let free ~get_ready by_destroyer by_other =
    Fun.protect ~finally:(fun () -> launch release releasing released) @@ fun () ->
    (* Allocated here, since a finalizer runs in the domain that attached it. *)
    let dropped = ref (Some (Stream.mem_alloc stream ~size_in_bytes:4)) in
    let finalized = ref false in
    Option.iter (Gc.finalise (fun _ -> finalized := true)) !dropped;
    get_ready ();
    wait_until "the destruction starts" (fun () -> Stream.get_total_live_streams () < live);
    (* The count goes down just before the stream closes, so the first frees can still be direct. *)
    let rec free_until_deferred = function
      | [] -> failwith "no free was deferred"
      | ptr :: ptrs ->
          let direct = Atomic.get by_other.async in
          Stream.mem_free stream ptr;
          if Atomic.get by_other.async > direct then (
            Unix.sleepf 0.001;
            free_until_deferred ptrs)
          else ptrs
    in
    let rest = free_until_deferred ptrs in
    let direct = Atomic.get by_other.async in
    List.iter (Stream.mem_free stream) rest;
    (* Reachable until here, so its finalizer cannot have made one of the direct frees. *)
    ignore (Sys.opaque_identity !dropped);
    dropped := None;
    Gc.full_major ();
    Gc.full_major ();
    if not !finalized then failwith "the dropped allocation is not finalized";
    Stream.destroy stream;
    if Atomic.get by_other.async <> direct then failwith "a direct free after a deferred one";
    if Atomic.get by_other.sync + Atomic.get by_destroyer.sync <> 0 then
      failwith "a free before the stream was synchronized"
  in
  let by_destroyer, by_other = race ctx ~free ~destroy:(fun _ -> Stream.destroy stream) in
  if not (List.for_all Deviceptr.is_freed ptrs) then failwith "a free is not marked";
  let deferred = Atomic.get by_destroyer.sync in
  (* The dropped allocation is one more. *)
  if deferred <> List.length ptrs - Atomic.get by_other.async + 1 then
    failwith "a deferred free is lost";
  Stream.destroy releasing;
  Deviceptr.mem_free released;
  Printf.printf "frees while the stream is synchronized: PASS\n%!"

let test_race ctx =
  let trials = 1000 and frees = 200 in
  let deadline = Unix.gettimeofday () +. 5. in
  let hits = ref 0 and direct = ref 0 and deferred = ref 0 and late = ref 0 in
  let rec run trial =
    if trial < trials && Unix.gettimeofday () < deadline then (
      let stream = Stream.create () in
      let alloc () = List.init (frees / 2) (fun _ -> Stream.mem_alloc stream ~size_in_bytes:4) in
      let first = alloc () in
      let second = alloc () in
      (* From two domains, so that they also race for the list of deferred frees. *)
      let freeing = Atomic.make true in
      let free ~get_ready _ _ =
        let other = Domain.spawn (fun () -> List.iter (Stream.mem_free stream) second) in
        get_ready ();
        Fun.protect
          ~finally:(fun () ->
            Atomic.set freeing false;
            Domain.join other)
          (fun () -> List.iter (Stream.mem_free stream) first)
      in
      let destroy by_other =
        wait_until "the frees start" (fun () ->
            (not (Atomic.get freeing)) || Atomic.get by_other.async >= trial mod frees);
        Stream.destroy stream
      in
      let by_destroyer, by_other = race ctx ~free ~destroy in
      if not (List.for_all Deviceptr.is_freed (first @ second)) then failwith "a free is not marked";
      let async = Atomic.get by_other.async in
      let by_destroyer = Atomic.get by_destroyer.sync and by_other = Atomic.get by_other.sync in
      if async + by_destroyer + by_other <> frees then
        failf "%d frees of %d" (async + by_destroyer + by_other) frees;
      if by_destroyer > 0 then incr hits;
      direct := !direct + async;
      deferred := !deferred + by_destroyer;
      late := !late + by_other;
      run (trial + 1))
    else trial
  in
  let started = Unix.gettimeofday () in
  let ran = run 0 in
  if Array.mem "--report" Sys.argv then
    Printf.eprintf
      "%d trials in %.2f s, %d with a deferred free. Frees: %d direct, %d deferred, %d after the \
       synchronization.\n"
      ran
      (Unix.gettimeofday () -. started)
      !hits !direct !deferred !late;
  Printf.printf "frees racing the destruction: PASS\n%!"

let () =
  init ();
  let ctx = Context.create [ Context.SCHED_AUTO ] (Device.get ~ordinal:0) in
  Context.set_current ctx;
  let ptx =
    Nvrtc.compile_to_ptx ~cu_src:source ~name:"stream_domains" ~options:[] ~with_debug:false
  in
  let kernels = Module.load_data_ex ptx [] in
  test_shared ctx (Module.get_function kernels ~name:"count");
  test_held ctx
    ~hold:(Module.get_function kernels ~name:"hold")
    ~release:(Module.get_function kernels ~name:"release");
  test_race ctx
