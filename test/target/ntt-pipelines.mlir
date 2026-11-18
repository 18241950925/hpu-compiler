!coeff = !hpupoly.rns<@r, [0], "coeff">
!eval = !hpupoly.rns<@r, [0], "ntt">

module {
  "hpupoly.ring"() {sym_name = "r", degree = 128 : i64,
    moduli = array<i64: 65537>, roots = array<i64: 282>} : () -> ()
  func.func @kernel(%x: !coeff {hpupoly.bind_name = "x"},
                    %y: !coeff {hpupoly.bind_name = "y"},
                    %s: !eval {hpupoly.bind_name = "s"})
      -> (!coeff {hpupoly.export_name = "product"},
          !coeff {hpupoly.export_name = "roundtrip"},
          !coeff {hpupoly.export_name = "inverse"},
          !eval {hpupoly.export_name = "spectrum"},
          !eval {hpupoly.export_name = "same_spectrum"}) {
    %fx = "hpupoly.ntt"(%x) : (!coeff) -> !eval
    %fy = "hpupoly.ntt"(%y) : (!coeff) -> !eval
    %p = "hpupoly.mul_pointwise"(%fx, %fy) : (!eval, !eval) -> !eval
    %z = "hpupoly.intt"(%p) : (!eval) -> !coeff
    %roundtrip = "hpupoly.intt"(%fx) : (!eval) -> !coeff
    %inverse = "hpupoly.intt"(%s) : (!eval) -> !coeff
    return %z, %roundtrip, %inverse, %fx, %fx : !coeff, !coeff, !coeff, !eval, !eval
  }
}
