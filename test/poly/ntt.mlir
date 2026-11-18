!coeff = !hpupoly.rns<@r, [0], "coeff">
!eval  = !hpupoly.rns<@r, [0], "ntt">

module {
  "hpupoly.ring"() {sym_name = "r", degree = 8192 : i64,
    moduli = array<i64: 2146713601>, roots = array<i64: 21619>} : () -> ()
  func.func @forward(%x: !coeff {hpupoly.bind_name = "x"})
      -> (!eval {hpupoly.export_name = "spectrum"}) {
    %y = "hpupoly.ntt"(%x) : (!coeff) -> !eval
    return %y : !eval
  }
}
