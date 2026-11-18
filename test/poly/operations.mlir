!x = !hpupoly.rns<@r, [0], "coeff">
!y = !hpupoly.rns<@r, [1], "coeff">
!xy = !hpupoly.rns<@r, [0, 1], "coeff">
!wide = !hpupoly.rns<@r, [0, 1, 2], "coeff">
!eval = !hpupoly.rns<@r, [0, 1, 2], "ntt">

module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17, 41, 73, 9>,
    roots = array<i64: 2, 3, 10, 0>} : () -> ()
  func.func @kernel(%x: !x {hpupoly.bind_name = "x"},
                    %y: !y {hpupoly.bind_name = "y"})
      -> (!x {hpupoly.export_name = "output"}, !x {hpupoly.export_name = "also_output"},
          !xy {hpupoly.export_name = "t_corrected"}) {
    %xy = "hpupoly.assemble"(%x, %y) : (!x, !y) -> !xy
    %wide = "hpupoly.extend_basis"(%xy) {mode = "unreduced_crt"} : (!xy) -> !wide
    %wide2 = "hpupoly.extend_basis"(%xy) {mode = "canonical"} : (!xy) -> !wide
    %wide3 = "hpupoly.add"(%wide, %wide2) : (!wide, !wide) -> !wide
    %eval = "hpupoly.ntt"(%wide3) : (!wide) -> !eval
    %rot = "hpupoly.automorphism"(%eval) {g = -3 : i64} : (!eval) -> !eval
    %mul = "hpupoly.mul_pointwise"(%eval, %rot) : (!eval, !eval) -> !eval
    %back = "hpupoly.intt"(%mul) : (!eval) -> !wide
    %diff = "hpupoly.sub"(%back, %wide2) : (!wide, !wide) -> !wide
    %first = "hpupoly.select_limbs"(%diff) : (!wide) -> !x
    %round = "hpupoly.divide_round"(%diff) : (!wide) -> !x
    %z = "hpupoly.add"(%first, %round) : (!x, !x) -> !x
    %t = "hpupoly.divide_mod_t"(%diff) {t = 9 : i64} : (!wide) -> !xy
    return %z, %z, %t : !x, !x, !xy
  }
}
