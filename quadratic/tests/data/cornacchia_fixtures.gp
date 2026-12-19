\\ Cornacchia fixtures for dashu-quadratic — the pinned PARI table behind
\\ quadratic/tests/cornacchia.rs.
\\
\\ Regenerate with:  gp -q -s 200000000 cornacchia_fixtures.gp > raw.txt
\\ and split the marked section into cornacchia.txt.
\\
\\ Every emitted line is cross-validated in-script: `qfbsolve` on the principal form
\\ (PARI's engine) must agree with "kronecker(D, p) = 1 and qfbred(qfbprimeform(D, p))
\\ reduces to the principal form"; every solution (x, y) must reproduce the identity
\\ (2x + b·y)² + |D|·y² = 4p and the lift congruence t ≡ ±x₀·v (mod 2p) for the parity
\\ lift x₀ of the stored root — the same lift the Rust side constructs. Only split
\\ primes are emitted (kronecker = 1): without a root there is nothing to hand
\\ `cornacchia`.
\\
\\ The primes are BPSW-certified probable primes (PARI `ispseudoprime`; no BPSW
\\ counterexample is known — APRCL `isprime` costs ~5 min at 4096 bits and buys
\\ nothing here, the rows pin the verdicts themselves). Deterministic: `setrand`
\\ pins the stream, so regeneration is bit-identical on the same PARI version.

\\ the principal form of D: (1, b, (b² − D)/4) with b = D mod 2
prinb(D) = D % 2;

\\ vector equality (GP's `==` is componentwise on vectors)
veceq(u, v) = {
  if(#u != #v, return(0));
  for(i = 1, #u, if(u[i] != v[i], return(0)));
  1
}

\\ one line per (D, p): `D p x0 t v` or `D p x0 -` (`-` marks no representation)
line(D, p) = {
  my(b = prinb(D), pr = [1, b, (b*b - D)/4],
     f = qfbred(qfbprimeform(D, p)),
     s = qfbsolve(Qfb(pr[1], pr[2], pr[3]), p),
     x0 = lift(sqrt(Mod(D, p))));
  \\ the two engines must agree on the existence question
  if((kronecker(D, p) == 1 && veceq(Vec(f), pr)) != (s != 0),
    print("MISMATCH engines ", D, " ", p, " primeform ", f, " qfbsolve ", s));
  if(s != 0,
    my(x = s[1], y = s[2], t = abs(2*x + b*y));
    if(t*t + (-D)*y*y != 4*p, print("MISMATCH identity ", D, " ", p));
    \\ the lift congruence, on the parity lift the Rust side constructs
    my(lift = if((D + x0) % 2 == 0, x0, p - x0));
    if((t - lift*y) % (2*p) != 0 && (t + lift*y) % (2*p) != 0,
      print("MISMATCH lift ", D, " ", p));
    print(D, " ", p, " ", x0, " ", t, " ", abs(y)),
    print(D, " ", p, " ", x0, " -"))
}

\\ a BPSW-certified probable prime in [2^(bits-1), 2^bits)
randprime(bits) = {
  my(p = nextprime(bitor(random(2^bits), 2^(bits-1))));
  while(!ispseudoprime(p), p = nextprime(p + 1));
  p
}

\\ one prime per call, every discriminant with a root of d mod p
run(bits) = {
  my(p = randprime(bits),
     DS = [-3, -4, -7, -8, -11, -19, -20, -23, -43, -67, -84, -163]);
  for(j = 1, #DS, if(kronecker(DS[j], p) == 1, line(DS[j], p)))
}

setrand(20261219);
print("\\ ---- section: cornacchia (D p x0 [t v | -]) ----");
run(1024);
run(1024);
run(2048);
run(2048);
run(4096);
run(4096);
quit
