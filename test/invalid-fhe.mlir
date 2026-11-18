!in = !hpufhe.ct<@ck, "A", 2, 3, 16.0>
!out = !hpufhe.ct<@ck, "A", 2, 2, 16.0>
!key = !hpufhe.key<@ck, "B", "relin", "hybrid-rns-v1">
module {
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17, 41>, p = array<i64: 73>, roots = array<i64: 2, 3, 10>,
    digit_sizes = array<i64: 1, 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
  func.func @wrong_family(%x: !in {hpufhe.bind_name = "x"},
                          %key: !key {hpufhe.bind_name = "rk"})
      -> (!out {hpufhe.export_name = "z"}) {
    // expected-error@+2 {{requires a relin key with the same context and key family}}
    // expected-error@+1 {{failed to infer returned types}}
    %r = "hpufhe.relinearize"(%x, %key) : (!in, !key) -> !out
    return %r : !out
  }
}

// -----

!ct = !hpufhe.ct<@ck, "K", 1, 2, 8.0>
module {
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17>, p = array<i64: 41>, roots = array<i64: 2, 3>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
  func.func @level_one(%x: !ct {hpufhe.bind_name = "x"})
      -> (!ct {hpufhe.export_name = "z"}) {
    // expected-error@+2 {{requires CKKS and at least two active Q limbs}}
    // expected-error@+1 {{failed to infer returned types}}
    %r = "hpufhe.rescale"(%x) : (!ct) -> !ct
    return %r : !ct
  }
}

// -----

!ct = !hpufhe.ct<@ck, "K", 1, 2, 4.0>
!bad = !hpufhe.ct<@ck, "K", 1, 3, 4.0>
module {
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17>, p = array<i64: 41>, roots = array<i64: 2, 3>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
  func.func @wrong_scale(%x: !ct {hpufhe.bind_name = "x"})
      -> (!bad {hpufhe.export_name = "z"}) {
    // expected-error@+2 {{inferred type(s)}}
    // expected-error@+1 {{failed to infer returned types}}
    %r = "hpufhe.multiply"(%x, %x) : (!ct, !ct) -> !bad
    return %r : !bad
  }
}

// -----

!ct = !hpufhe.ct<@ck, "K", 1, 2, 8.0>
module {
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17>, p = array<i64: 41>, roots = array<i64: 2, 3>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
  func.func @wide_scale(%x: !ct {hpufhe.bind_name = "x"})
      -> (!ct {hpufhe.export_name = "z"}) {
    // expected-error@+2 {{CKKS scale exceeds the active Q bit width}}
    // expected-error@+1 {{failed to infer returned types}}
    %r = "hpufhe.set_scale"(%x) {scale = 32.0 : f64} : (!ct) -> !ct
    return %r : !ct
  }
}

// -----

module {
  // expected-error@+1 {{invalid primitive negacyclic root}}
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17>, p = array<i64: 41>, roots = array<i64: 2, 1>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
}

// -----

module {
  // expected-error@+1 {{digit_sizes must cover all of Q}}
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 17, 41>, p = array<i64: 73>, roots = array<i64: 2, 3, 10>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
}

// -----

module {
  // expected-error@+1 {{product of P must exceed each Q digit product}}
  "hpufhe.context"() {sym_name = "ck", scheme = "ckks", degree = 4 : i64,
    q = array<i64: 73>, p = array<i64: 17>, roots = array<i64: 10, 2>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1"} : () -> ()
}

// -----

!valid = !hpufhe.ct<@bg, "K", 1, 2, 1>
!bad = !hpufhe.ct<@bg, "K", 1, 2, 3>
module {
  "hpufhe.context"() {sym_name = "bg", scheme = "bgv", degree = 4 : i64,
    q = array<i64: 17>, p = array<i64: 41>, roots = array<i64: 2, 3>,
    digit_sizes = array<i64: 1>, keyswitch = "hybrid-rns-v1", t = 15 : i64
  } : () -> ()
  // expected-error@+1 {{BGV correction factor must be a canonical unit modulo t}}
  func.func @nonunit(%x: !valid {hpufhe.bind_name = "x"},
                     %unused: !bad {hpufhe.bind_name = "unused"})
      -> (!valid {hpufhe.export_name = "z"}) {
    return %x : !valid
  }
}
