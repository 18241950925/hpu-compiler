!left = !hpufhe.ct<@ck, "A", 3, 2, 8.589934592e9>
!right = !hpufhe.ct<@ck, "A", 3, 2, 4.294967296e9>
!prod = !hpufhe.ct<@ck, "A", 3, 3, 3.6893488147419103e19>
!relin = !hpufhe.ct<@ck, "A", 3, 2, 3.6893488147419103e19>
!out = !hpufhe.ct<@ck, "A", 2, 2, 1.718314660111618e10>
!key = !hpufhe.key<@ck, "A", "relin", "hybrid-rns-v1">

module {
  "hpufhe.context"() {
    sym_name = "ck", scheme = "ckks", degree = 1024 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577, 2146418689, 2146336769>,
    roots = array<i64: 342175, 662778, 838931, 3331401, 1931061, 702670, 2606>,
    digit_sizes = array<i64: 2, 2>, keyswitch = "hybrid-rns-v1"
  } : () -> ()
  func.func @chain_level3(%x: !left {hpufhe.bind_name = "x"},
                          %y: !right {hpufhe.bind_name = "y"},
                          %rk: !key {hpufhe.bind_name = "rk"})
      -> (!out {hpufhe.export_name = "result"}) {
    %m = "hpufhe.multiply"(%x, %y) : (!left, !right) -> !prod
    %r = "hpufhe.relinearize"(%m, %rk) : (!prod, !key) -> !relin
    %z = "hpufhe.rescale"(%r) : (!relin) -> !out
    return %z : !out
  }
}
