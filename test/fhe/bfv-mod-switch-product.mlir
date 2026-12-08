!input = !hpufhe.ct<@bf, "K", 4, 3>
!out = !hpufhe.ct<@bf, "K", 3, 3>

module {
  "hpufhe.context"() {
    sym_name = "bf", scheme = "bfv", degree = 128 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577>,
    roots = array<i64: 24020728, 20319301, 39625002, 8553858, 8594145>,
    digit_sizes = array<i64: 1, 1, 1, 1>, keyswitch = "hybrid-rns-v1",
    t = 257 : i64
  } : () -> ()
  func.func @bfv_mod_switch_product(%x: !input {hpufhe.bind_name = "x"})
      -> (!out {hpufhe.export_name = "result"}) {
    %out = "hpufhe.mod_switch"(%x) {target_level = 3 : i64} : (!input) -> !out
    return %out : !out
  }
}
