!x = !hpupoly.rns<@a, [0], "coeff">
!y = !hpupoly.rns<@b, [0], "ntt">
module {
  "hpupoly.ring"() {sym_name = "a", degree = 4 : i64,
    moduli = array<i64: 17>, roots = array<i64: 2>} : () -> ()
  "hpupoly.ring"() {sym_name = "b", degree = 4 : i64,
    moduli = array<i64: 17>, roots = array<i64: 8>} : () -> ()
  func.func @wrong_root(%x: !x {hpupoly.bind_name = "x"})
      -> (!y {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{requires the same ring (including its roots)}}
    %y = "hpupoly.ntt"(%x) : (!x) -> !y
    return %y : !y
  }
}

// -----

!x = !hpupoly.rns<@r, [0], "coeff">
!y = !hpupoly.rns<@r, [0], "ntt">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 9>} : () -> ()
  func.func @missing_root(%x: !x {hpupoly.bind_name = "x"})
      -> (!y {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{NTT domain requires a declared root for limb 0}}
    %y = "hpupoly.ntt"(%x) : (!x) -> !y
    return %y : !y
  }
}

// -----

!x = !hpupoly.rns<@r, [0, 1], "coeff">
!y = !hpupoly.rns<@r, [1, 0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17, 41>} : () -> ()
  func.func @reorder(%x: !x {hpupoly.bind_name = "x"})
      -> (!y {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{result must select a subsequence of the input basis}}
    %y = "hpupoly.select_limbs"(%x) : (!x) -> !y
    return %y : !y
  }
}

// -----

!x = !hpupoly.rns<@r, [0, 1], "coeff">
!y = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 9, 15>} : () -> ()
  func.func @nonunit(%x: !x {hpupoly.bind_name = "x"})
      -> (!y {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{dropped-basis product is not invertible at retained limb 0}}
    %y = "hpupoly.divide_round"(%x) : (!x) -> !y
    return %y : !y
  }
}

// -----

!x = !hpupoly.rns<@r, [0, 1], "coeff">
!y = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17, 9>} : () -> ()
  func.func @nonunit_t(%x: !x {hpupoly.bind_name = "x"})
      -> (!y {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{dropped-basis product must be invertible modulo t}}
    %y = "hpupoly.divide_mod_t"(%x) {t = 3 : i64} : (!x) -> !y
    return %y : !y
  }
}
