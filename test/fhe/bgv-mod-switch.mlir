!input = !hpufhe.ct<@bg, "K", 3, 2, 51290>
!mid = !hpufhe.ct<@bg, "K", 2, 2, 48900>
!out = !hpufhe.ct<@bg, "K", 1, 2, 12046>

module {
  "hpufhe.context"() {
    sym_name = "bg", scheme = "bgv", degree = 128 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577>,
    roots = array<i64: 24020728, 20319301, 39625002, 8553858, 8594145>,
    digit_sizes = array<i64: 1, 1, 1, 1>, keyswitch = "hybrid-rns-v1",
    t = 65537 : i64
  } : () -> ()
  func.func @bgv_mod_switch(%x: !input {hpufhe.bind_name = "x"})
      -> (!mid {hpufhe.export_name = "mid"}, !out {hpufhe.export_name = "result"}) {
    %mid = "hpufhe.mod_switch"(%x) {target_level = 2 : i64} : (!input) -> !mid
    %out = "hpufhe.mod_switch"(%mid) {target_level = 1 : i64} : (!mid) -> !out
    return %mid, %out : !mid, !out
  }
}
