let max_size = if Sys.int_size < 33 then max_int else Int64.to_int 0xffff_ffffL

let check ~grid_dim_x ~grid_dim_y ~grid_dim_z ~block_dim_x ~block_dim_y ~block_dim_z
    ~shared_mem_bytes =
  let check_size name value =
    if value < 0 || value > max_size then
      invalid_arg (Printf.sprintf "Stream.launch_kernel: %s=%d is outside 0..4294967295" name value)
  in
  check_size "grid_dim_x" grid_dim_x;
  check_size "grid_dim_y" grid_dim_y;
  check_size "grid_dim_z" grid_dim_z;
  check_size "block_dim_x" block_dim_x;
  check_size "block_dim_y" block_dim_y;
  check_size "block_dim_z" block_dim_z;
  check_size "shared_mem_bytes" shared_mem_bytes
