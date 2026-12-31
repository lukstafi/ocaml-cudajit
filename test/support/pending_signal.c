#include <signal.h>
#include <caml/mlvalues.h>

/* OCaml only notes the signal here, and runs its handler at a later point. [Unix.kill] would run it
   before it returns. */
CAMLprim value test_pending_signal(value unit) {
  raise(SIGINT);
  return unit;
}
