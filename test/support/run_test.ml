(* Usage: run_test PROGRAM [ARGUMENT]...

   Runs a test and exits with its status. What the test writes to stdout goes to stdout if the test
   succeeds and to stderr if it fails. Dune compares the stdout of a test with its golden, and drops
   it if the test fails, with the lines that say which check failed. It always shows stderr. *)

let () =
  let command = Array.sub Sys.argv 1 (Array.length Sys.argv - 1) in
  let from_test = Unix.open_process_args_in command.(0) command in
  let output = In_channel.input_all from_test in
  let status = Unix.close_process_in from_test in
  let pass_on channel =
    (* [from_test] is in binary mode: on Windows too, the output is passed on as it is. *)
    set_binary_mode_out channel true;
    output_string channel output
  in
  match status with
  | Unix.WEXITED 0 -> pass_on stdout
  | Unix.WEXITED code ->
      pass_on stderr;
      exit code
  | Unix.WSIGNALED signal | Unix.WSTOPPED signal ->
      pass_on stderr;
      Printf.eprintf "%s was killed by signal %d (OCaml's number)\n" command.(0) signal;
      exit 2
