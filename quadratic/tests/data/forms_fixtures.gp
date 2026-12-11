\\ Binary quadratic forms fixtures for dashu-quadratic — the pinned PARI tables behind
\\ quadratic/tests/forms.rs (see PLAN.md §7 in git history for the design record).
\\
\\ Regenerate with:  gp -q -s 200000000 forms_fixtures.gp > raw.txt
\\ and split the marked sections into class_numbers.txt / composition_tables.txt.
\\
\\ Every emitted line is cross-validated in-script: `qfbclassno` (PARI's Shanks/NUCOMP
\\ engine) must agree with a definitional enumeration of the reduced forms (`redforms`,
\\ written to the same spec the Rust module implements), and the composition tables are
\\ `qfbcompraw` + `qfbred` on the enumeration's own forms.

redforms(D) = {
  my(n = -D, v = List());
  for(a = 1, floor(sqrt(n/3)),
    for(b = -a+1, a,
      if((b - D) % 2 == 0,
        my(t = b*b + n);
        if(t % (4*a) == 0,
          my(c = t/(4*a), g = gcd(gcd(a, abs(b)), c));
          if(g == 1 && c >= a && !(c == a && b < 0), listput(v, [a,b,c]))
        )
      )
    )
  );
  Vec(v)
}
comp(F, G) = Vec(qfbred(qfbcompraw(Qfb(F[1],F[2],F[3]), Qfb(G[1],G[2],G[3]))));

class_numbers_all() = {
  print("\\ ---- section: class_numbers (every discriminant |d| <= 1000) ----");
  for(m = 1, 1000,
    if(m % 4 == 0 || m % 4 == 3,
      my(d = -m, h = qfbclassno(d));
      if(length(redforms(d)) != h, print("MISMATCH ", d, " enumerated ", length(redforms(d)), " qfbclassno ", h));
      print(d, ":", h)
    )
  )
}
class_numbers_fundamental() = {
  print("\\ ---- section: class_numbers_fundamental (every fundamental |d| < 10^4) ----");
  for(n = 1, 9999,
    if(isfundamental(-n),
      my(d = -n, h = qfbclassno(d));
      if(length(redforms(d)) != h, print("MISMATCH ", d, " enumerated ", length(redforms(d)), " qfbclassno ", h));
      print(d, ":", h)
    )
  )
}
tbl(D) = {
  my(fs = redforms(D), n = length(fs));
  for(i = 1, n,
    for(j = 1, n,
      my(r = comp(fs[i], fs[j]));
      print(D, "|", fs[i][1], ",", fs[i][2], ",", fs[i][3], "|", fs[j][1], ",", fs[j][2], ",", fs[j][3], "=", r[1], ",", r[2], ",", r[3])
    )
  )
}
class_numbers_all();
class_numbers_fundamental();
print("\\ ---- section: composition tables (full ordered pairs) ----");
tbl(-23);
tbl(-47);
tbl(-136);
tbl(-1000);
quit
