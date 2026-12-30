(* The kernel [spin] runs for long enough that the checks which follow a launch find it pending. The
   shift keeps the compiler from shortening the loop. *)
let spin_source =
  {|extern "C" __global__ void spin(unsigned *data) {
  unsigned x = data[0];
  for (int i = 0; i < 100000000; ++i) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  data[0] = x;
}|}

(* Collects at every allocation of [f], also between reading a handle or an address and the driver
   call that uses it. OCaml 5.0 to 5.2 lack Memprof: there this only runs [f]. *)
let collecting_at_allocations f =
  match Scanf.sscanf Sys.ocaml_version "%d.%d" (fun major minor -> (major, minor)) with
  | 5, (0 | 1 | 2) -> f ()
  | _ ->
      let on_alloc _ =
        Gc.full_major ();
        None
      in
      let tracker =
        { Gc.Memprof.null_tracker with alloc_minor = on_alloc; alloc_major = on_alloc }
      in
      ignore (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:0 tracker);
      Fun.protect ~finally:Gc.Memprof.stop f
