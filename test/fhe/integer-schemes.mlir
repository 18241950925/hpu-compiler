!x = !hpufhe.ct<@bg, "K", 2, 2, 1>
!y = !hpufhe.ct<@bg, "K", 2, 2, 2>
!m = !hpufhe.ct<@bg, "K", 2, 3, 2>
!z = !hpufhe.ct<@bg, "K", 1, 2, 23977>

module {
  "hpufhe.context"() {sym_name = "bg", scheme = "bgv", degree = 4 : i64,
    q = array<i64: 17, 41>, p = array<i64: 73>, roots = array<i64: 2, 3, 10>,
    digit_sizes = array<i64: 1, 1>, keyswitch = "hybrid-rns-v1", t = 65537 : i64
  } : () -> ()
  func.func @integer(%x: !x {hpufhe.bind_name = "x"},
                     %y: !y {hpufhe.bind_name = "y"})
      -> (!z {hpufhe.export_name = "z"}, !m {hpufhe.export_name = "product"}) {
    %sum = "hpufhe.add"(%x, %y) : (!x, !y) -> !y
    %diff = "hpufhe.sub"(%sum, %x) : (!y, !x) -> !y
    %m = "hpufhe.multiply"(%x, %diff) : (!x, !y) -> !m
    %next = "hpufhe.mod_switch"(%diff) {target_level = 1 : i64} : (!y) -> !z
    return %next, %m : !z, !m
  }
}

// -----

!in = !hpufhe.ct<@bf, "K", 2, 2>
!out = !hpufhe.ct<@bf, "K", 1, 2>
!pt = !hpufhe.pt<@bf, "encoded">
!prepared = !hpufhe.pt<@bf, "prepared", 2, "ntt">

module {
  "hpufhe.context"() {sym_name = "bf", scheme = "bfv", degree = 4 : i64,
    q = array<i64: 17, 41>, p = array<i64: 73>, roots = array<i64: 2, 3, 10>,
    digit_sizes = array<i64: 1, 1>, keyswitch = "hybrid-rns-v1", t = 3 : i64,
    bfv_aux = [{level = 2 : i64, b = array<i64: 89>, m_sk = 97 : i64,
                roots = array<i64: 12, 33>}]
  } : () -> ()
  func.func @integer(%x: !in {hpufhe.bind_name = "x"},
                     %pt: !pt {hpufhe.bind_name = "plain"},
                     %lifted: !prepared {hpufhe.bind_name = "lifted"})
      -> (!out {hpufhe.export_name = "z"}) {
    %next = "hpufhe.mod_switch"(%x) {target_level = 1 : i64} : (!in) -> !out
    return %next : !out
  }
}
