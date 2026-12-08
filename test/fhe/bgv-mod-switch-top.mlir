!input = !hpufhe.ct<@bg, "K", 4, 2, 1>
!out = !hpufhe.ct<@bg, "K", 3, 2, 281588>

module {
  "hpufhe.context"() {
    sym_name = "bg", scheme = "bgv", degree = 128 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577>,
    roots = array<i64: 24020728, 20319301, 39625002, 8553858, 8594145>,
    digit_sizes = array<i64: 1, 1, 1, 1>, keyswitch = "hybrid-rns-v1",
    t = 786433 : i64
  } : () -> ()
  func.func @bgv_mod_switch_top(%x: !input {hpufhe.bind_name = "x"})
      -> (!out {hpufhe.export_name = "result"},
          !input {hpufhe.export_name = "original"},
          !out {hpufhe.export_name = "alias"}) {
    %out = "hpufhe.mod_switch"(%x) {target_level = 3 : i64} : (!input) -> !out
    return %out, %x, %out : !out, !input, !out
  }
}
