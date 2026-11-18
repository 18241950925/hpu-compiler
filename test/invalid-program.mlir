!rns = !hpupoly.rns<@missing, [0], "coeff">
module {
  // expected-error@+1 {{cannot resolve hpupoly.ring @missing}}
  func.func @missing_ring(%x: !rns {hpupoly.bind_name = "x"})
      -> (!rns {hpupoly.export_name = "z"}) {
    return %x : !rns
  }
}

// -----

!rns = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17>} : () -> ()
  // expected-error@+1 {{duplicate argument name "x"}}
  func.func @duplicate_arg(%x: !rns {hpupoly.bind_name = "x"},
                           %unused: !rns {hpupoly.bind_name = "x"})
      -> (!rns {hpupoly.export_name = "z"}) {
    return %x : !rns
  }
}

// -----

!rns = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17>} : () -> ()
  // expected-error@+1 {{result 0 requires a nonempty hpupoly.export_name}}
  func.func @unnamed(%x: !rns {hpupoly.bind_name = "x"}) -> !rns {
    return %x : !rns
  }
}

// -----

module {
  func.func @first() { return }
  // expected-error@+1 {{HPU program requires a single entry function}}
  func.func @second() { return }
}

// -----

!rns = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 4 : i64,
    moduli = array<i64: 17>} : () -> ()
  func.func @recursive(%x: !rns {hpupoly.bind_name = "x"})
      -> (!rns {hpupoly.export_name = "z"}) {
    // expected-error@+1 {{operation is outside the hpupoly entry stage}}
    %y = func.call @recursive(%x) : (!rns) -> !rns
    return %y : !rns
  }
}
