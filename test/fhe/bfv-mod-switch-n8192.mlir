!input = !hpufhe.ct<@bf, "K", 3, 2>
!mid = !hpufhe.ct<@bf, "K", 2, 2>
!out = !hpufhe.ct<@bf, "K", 1, 2>

module {
  "hpufhe.context"() {
    sym_name = "bf", scheme = "bfv", degree = 8192 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049>,
    p = array<i64: 2147352577>,
    roots = array<i64: 21619, 170004, 349502, 44302>,
    digit_sizes = array<i64: 1, 1, 1>, keyswitch = "hybrid-rns-v1",
    t = 65537 : i64
  } : () -> ()
  func.func @bfv_mod_switch_n8192(%x: !input {hpufhe.bind_name = "x"})
      -> (!mid {hpufhe.export_name = "mid"}, !out {hpufhe.export_name = "result"}) {
    %mid = "hpufhe.mod_switch"(%x) {target_level = 2 : i64} : (!input) -> !mid
    %out = "hpufhe.mod_switch"(%mid) {target_level = 1 : i64} : (!mid) -> !out
    return %mid, %out : !mid, !out
  }
}
