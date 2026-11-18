!a = !hpufhe.ct<@ck, "A", 3, 3, 16.0>
!b = !hpufhe.ct<@ck, "A", 1, 3, 16.0>
!r3 = !hpufhe.ct<@ck, "A", 3, 2, 16.0>
!r1 = !hpufhe.ct<@ck, "A", 1, 2, 16.0>
!view = !hpufhe.ct<@ck, "A", 1, 2, 2.0>
!key = !hpufhe.key<@ck, "A", "relin", "hybrid-rns-v1">

module {
  "hpufhe.context"() {
    sym_name = "ck", scheme = "ckks", degree = 8192 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577, 2146418689, 2146336769>,
    roots = array<i64: 21619, 170004, 349502, 118713, 44302, 151114, 129103>,
    digit_sizes = array<i64: 2, 2>, keyswitch = "hybrid-rns-v1"
  } : () -> ()
  func.func @levels(%a: !a {hpufhe.bind_name = "a"},
                    %b: !b {hpufhe.bind_name = "b"},
                    %rk: !key {hpufhe.bind_name = "rk"})
      -> (!r3 {hpufhe.export_name = "at_three"},
          !r1 {hpufhe.export_name = "at_one"},
          !view {hpufhe.export_name = "view"}) {
    %r3 = "hpufhe.relinearize"(%a, %rk) : (!a, !key) -> !r3
    %r1 = "hpufhe.relinearize"(%b, %rk) : (!b, !key) -> !r1
    %v = "hpufhe.set_scale"(%r1) {scale = 2.0 : f64} : (!r1) -> !view
    return %r3, %r1, %v : !r3, !r1, !view
  }
}
