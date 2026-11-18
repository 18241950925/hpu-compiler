!input = !hpufhe.ct<@ck, "A", 4, 2, 3.4359738368e10>
!prod  = !hpufhe.ct<@ck, "A", 4, 3, 1.1805916207174113e21>
!relin = !hpufhe.ct<@ck, "A", 4, 2, 1.1805916207174113e21>
!out   = !hpufhe.ct<@ck, "A", 3, 2, 5.498271260491332e11>
!key   = !hpufhe.key<@ck, "A", "relin", "hybrid-rns-v1">

module {
  "hpufhe.context"() {
    sym_name = "ck", scheme = "ckks", degree = 8192 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577, 2146418689, 2146336769>,
    roots = array<i64: 21619, 170004, 349502, 118713, 44302, 151114, 129103>,
    digit_sizes = array<i64: 2, 2>, keyswitch = "hybrid-rns-v1"
  } : () -> ()
  func.func @chain(%x: !input {hpufhe.bind_name = "x"},
                   %y: !input {hpufhe.bind_name = "y"},
                   %rk: !key {hpufhe.bind_name = "rk"})
      -> (!out {hpufhe.export_name = "result"}) {
    %m = "hpufhe.multiply"(%x, %y) : (!input, !input) -> !prod
    %r = "hpufhe.relinearize"(%m, %rk) : (!prod, !key) -> !relin
    %z = "hpufhe.rescale"(%r) : (!relin) -> !out
    return %z : !out
  }
}
