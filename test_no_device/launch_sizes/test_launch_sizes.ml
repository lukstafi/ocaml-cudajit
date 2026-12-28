let names =
  [
    "grid_dim_x";
    "grid_dim_y";
    "grid_dim_z";
    "block_dim_x";
    "block_dim_y";
    "block_dim_z";
    "shared_mem_bytes";
  ]

let check name value =
  let size arg = if arg = name then value else 1 in
  Kernel_launch_sizes.check ~grid_dim_x:(size "grid_dim_x") ~grid_dim_y:(size "grid_dim_y")
    ~grid_dim_z:(size "grid_dim_z") ~block_dim_x:(size "block_dim_x")
    ~block_dim_y:(size "block_dim_y") ~block_dim_z:(size "block_dim_z")
    ~shared_mem_bytes:(size "shared_mem_bytes")

let check_refused name value =
  match check name value with
  | () -> failwith (Printf.sprintf "Accepted %s=%d" name value)
  | exception Invalid_argument message ->
      let expected =
        Printf.sprintf "Stream.launch_kernel: %s=%d is outside 0..4294967295" name value
      in
      if message <> expected then failwith (Printf.sprintf "Expected %S, got %S" expected message)

let () =
  List.iter
    (fun name ->
      check name 0;
      check_refused name (-1);
      if Sys.int_size >= 33 then (
        check name (Int64.to_int 0xffff_ffffL);
        check_refused name (Int64.to_int 0x1_0000_0000L))
      else check name max_int;
      Printf.printf "%s: PASS\n" name)
    names
