"""Checks of the intermediate steps of the search, as described in the paper (Steps 1 to 3 of the algorithm).

The steps are reached through ``adapter.py``, which translates the internals of ``cospectral/search.py`` into the objects of
the paper; notation as there (W(P, e), WW(P, e), E(P)). Two kinds of checks:

* Witness checks (``witness``), on the light case files. For a case (X, Y, K, Q) and a column q of Q, let L(q) be
  the ideal of r in O_K with r q over O_K. Then:
  - every prime ideal P dividing L(q) is found in Step 1;
  - the exponent of P in L(q) is at most E(P), and for every e up to that exponent, ell q modulo P^e is a unit
    multiple of a vector of WW(P, e), for any ell in L(q) with the same exponent of P (Step 2);
  - for the exponent sequence of L(q) and the element ell chosen for it in Step 3, ell q modulo ell O_K is a candidate
    residue vector up to sign, passes the tracial-norm filter, and +-ell q is one of the lifts (Steps 3a, 3b);
  - the columns of Q other than signed standard basis vectors form one of the completable sets (Step 3c).
* Brute-force checks, on small fixtures, against ``brute_force.py``, which computes the same objects directly from
  their definitions:
  - ``step2``: the sets W(P, 1) (with both methods of Step 2b), the lifts from level e to e + 1, the test for
    WW(P, e), the minimal polynomials, all sets kept by the search and E(P);
  - ``step3``: the closest-vector costs and the lifts of the residue vectors of Step 3b, and the completable sets of
    Step 3c.

Usage: ``python run_unit_tests.py [light|heavy] [witness] [step2] [step3]`` (default: light, all checks); the suite
selects the case files of the witness checks. The light checks also run at the end of the light suite of
``run_cospectral_tests.py``; the heavy witness checks take about as long as the heavy suite.
"""

import sys
from collections import defaultdict

from sage.all import QQ, ZZ, NumberField, PolynomialRing, matrix
import adapter
import brute_force as bf
from adapter import Search
from case_files import load_cases

y = PolynomialRing(QQ, 'y').gen()


def field(poly):
    return NumberField(poly, 'a')


def column_key(v):
    "A sign-independent key for a vector over a number field."
    coords = tuple(tuple(QQ(c) for c in x.vector()) for x in v)
    return min(coords, tuple(tuple(-c for c in x) for x in coords))


# --- witness checks ------------------------------------------------------------------------------------------------
class _Keys:
    "Canonical keys of vectors over O_K modulo ideals, with a cache of the reduced entries."

    def __init__(self, K):
        self.order, self._quotients, self._cache = bf.Order(K), {}, {}

    def __call__(self, v, I):
        if I not in self._quotients:
            self._quotients[I] = bf.Quotient(self.order, I)
        out = []
        for x in v:
            if (x, I) not in self._cache:
                self._cache[x, I] = self._quotients[I].reduce(self.order.coords(x))
            out.append(self._cache[x, I])
        return tuple(out)


def _element_with_valuation(L, P, e):
    "An element of the ideal L with valuation exactly e at P (where e is the valuation of L at P)."
    g = L.gens()
    return next(x for x in (a * g[0] + b * g[-1] for a in range(6) for b in range(6)) if x != 0 and x.valuation(P) == e)


def witness_failures(X, K, Qs, max_prime_size):
    "The failed witness statements for the given orthogonal matrices Q with Q^T X Q over O_K."
    search = Search(X, K, max_prime_size)
    keys = _Keys(K)
    ideals = search.prime_ideals()
    step3 = search.step3()
    completable = {frozenset(map(column_key, S)) for S in step3['completable']}
    failures = []
    for Q in Qs:
        nontrivial = []
        for q in Q.columns():
            L = K.ideal([K(1)] + list(q)) ** -1
            level = dict(L.factor())
            if not level:
                continue
            nontrivial.append(q)
            bounded = True
            for P, eP in level.items():
                if P not in ideals:
                    failures.append(f"Step 1: {P} divides the level of a column but is not found")
                    bounded = False
                elif eP > search.exponent(P):
                    failures.append(f"Step 2: exponent {eP} of {P} in the level of a column exceeds E = "
                                    f"{search.exponent(P)}")
                    bounded = False
                else:
                    w = [_element_with_valuation(L, P, eP) * x for x in q]
                    for e in range(1, eP + 1):
                        unit = next(x for x in w if x not in P).inverse_mod(P ** e)
                        if keys([unit * x for x in w], P ** e) not in {keys(v, P ** e) for v in search.WW(P, e)}:
                            failures.append(f"Step 2: a column is missing from WW(P, {e}) for P = {P}")
            if not bounded:
                continue
            sequence = next(s for s in step3['sequences']
                            if all(s['exponents'][P] == level.get(P, 0) for P in s['exponents']))
            v = [sequence['ell'] * x for x in q]
            minus_v = [-x for x in v]
            I = K.ideal(sequence['ell'])
            targets = {keys(v, I), keys(minus_v, I)}
            if not any(keys(W, I) in targets for W in sequence['residues']):
                failures.append("Step 3a: ell q is not among the candidate residue vectors")
            elif not any(keys(W, I) in targets for W in sequence['filtered']):
                failures.append("Step 3b: ell q does not pass the tracial-norm filter")
            elif not any(list(V) in (v, minus_v) for V in sequence['lifts']):
                failures.append("Step 3b: ell q is not among the lifts")
        if nontrivial and frozenset(map(column_key, nontrivial)) not in completable:
            failures.append("Step 3c: the nontrivial columns of Q are not a completable set")
    return failures


def witness_checks(suite='light'):
    from run_cospectral_tests import max_prime_sizes
    failures = []
    for family, max_prime_size in max_prime_sizes.items():
        groups = defaultdict(list)
        for _, X, _, K, Q in load_cases(f'cases/{family}_{suite}.jsonl'):
            groups[tuple(X.list()), K].append((X, Q))
        for i, ((_, K), cases) in enumerate(groups.items(), 1):
            print(f"\rwitness {family}: {i}/{len(groups)}", end="", flush=True)
            X = cases[0][0]
            failures += [f"{family}, X = {X.rows()} over {K}: {f}"
                         for f in witness_failures(X, K, [Q for _, Q in cases], max_prime_size)]
        print()
    return failures


# --- brute-force checks of Step 2 ------------------------------------------------------------------------------------
# Small (X, field) pairs, with what each covers (E = E(P); p inert, split or ramified in the field).
STEP2_FIXTURES = [
    ([[-1, 0, 1], [0, -1, 1], [1, 1, 0]], y - 1),           # p = 2: W(P, 1) nonempty, WW empty; p = 3: E = 1
    ([[-1, 0, 1], [0, -1, 1], [1, 1, 0]], y ** 2 - 5),      # 2 and 3 inert (residue fields of size 4 and 9)
    ([[-1, 0, 1], [0, -1, 1], [1, 1, 0]], y ** 2 - 3),      # 2 and 3 ramified; E = 1 and 2
    ([[-1, 0, 0], [0, -1, 1], [0, 1, -1]], y ** 2 - 2),     # 2 ramified, Gamma = x
    ([[-1, 0, 1], [0, -1, 1], [1, 1, -1]], y ** 2 - 2),     # 2 ramified, E = 2
    ([[-1, 0, 0], [0, 2, 1], [0, 1, 2]], y ** 2 - 2),       # 2 ramified, E = 4, kernel of Gamma(X) of dimension 2
    ([[-1, 0, 0], [0, 1, 1], [0, 1, 1]], y ** 2 - 3),       # two vectors in W(P, 1)
    ([[-1, 0, 0], [0, -1, 1], [0, 1, 0]], y ** 2 - 5),      # 5 ramified
    ([[-2, 3, -3], [3, 6, -5], [-3, -5, 0]], y - 1),        # p = 3: E = 2, two vectors in W(P, 1)
    ([[-2, 3, -3], [3, 6, -5], [-3, -5, 0]], y ** 2 - 7),   # 3 split: two prime ideals with E = 2
    ([[-4, 1, -1], [1, 2, 0], [-1, 0, -4]], y ** 2 - 2),    # 7 split: W(P, 1) nonempty, WW empty; 2 ramified
    ([[-4, 0, -2], [0, -4, 2], [-2, 2, 0]], y ** 2 - 17),   # 2 split, kernel of Gamma(X) of dimension 3
    # n = 4; p = 2: deg Gamma = 2, kernel of Gamma(X) of dimension 3, E = 0
    ([[2, 2, 0, -4], [2, 0, -1, 4], [0, -1, -4, -4], [-4, 4, -4, 2]], y - 1),
    # n = 4; 2 ramified: deg Gamma = 2, kernel of Gamma(X) of dimension 3, E = 1
    ([[-4, 0, 2, 3], [0, 4, -2, 4], [2, -2, 4, -2], [3, 4, -2, 2]], y ** 2 - 2),
]


def step2_failures(X, K):
    X = matrix(ZZ, X)
    search = Search(X, K)
    failures = []
    for P in search.prime_ideals():
        where = f"X = {X.rows()} over {K}, P = {P}"
        B = bf.PrimeSetting(X, K, P)
        S, WW, E = B.chain()
        keyset = lambda vectors, e: {B.key(B.from_K(v), e) for v in vectors}
        vectors = search.level1(P)
        if keyset(vectors, 1) != {B.key(v, 1) for v in S[1]} or len(vectors) != len(S[1]):
            failures.append(f"{where}: W(P, 1) differs")
        if search.exponent(P) != E:
            failures.append(f"{where}: E(P) = {search.exponent(P)}, expected {E}")
        for e in range(1, max(S) + 2):
            if keyset(search.stored(P, e), e) != {B.key(v, e) for v in S.get(e, [])}:
                failures.append(f"{where}: the vectors kept at level {e} differ")
            if keyset(search.WW(P, e), e) != {B.key(v, e) for v in WW.get(e, [])}:
                failures.append(f"{where}: WW(P, {e}) differs")
        # The search lifts only the vectors of WW(P, 1); check that WW(P, 2) is complete nonetheless.
        if keyset(search.WW(P, 2), 2) != {B.key(w, 2) for w in B.W(2) if B.in_WW(w, 2)}:
            failures.append(f"{where}: WW(P, 2) differs from the one computed from all of W(P, 2)")
        for e in S:
            for w in search.stored(P, e):
                wb = B.from_K(w)
                poly = search.minimal_polynomial(P, e, w)
                if not poly.is_monic() or not B.annihilates(poly, wb, e) or poly.degree() != B.minimal_degree(wb, e):
                    failures.append(f"{where}: wrong minimal polynomial {poly} modulo P^{e}")
                if any(search.minimal_polynomial(P, e, w, d).degree() != poly.degree() for d in range(2, poly.degree() + 1)):
                    failures.append(f"{where}: the minimal polynomial modulo P^{e} depends on the degree hint")
                lifts = search.lifts(P, e, w)
                if keyset(lifts, e + 1) != {B.key(v, e + 1) for v in B.lifts(wb, e)} or len(lifts) != len(keyset(lifts, e + 1)):
                    failures.append(f"{where}: the lifts of a vector from level {e} differ")
                if search.is_in_WW(P, e, w) != B.in_WW(wb, e):
                    failures.append(f"{where}: wrong test for WW(P, {e})")
    return failures


def step2_checks():
    failures = []
    for i, (X, poly) in enumerate(STEP2_FIXTURES, 1):
        print(f"\rstep2: {i}/{len(STEP2_FIXTURES)}", end="", flush=True)
        failures += step2_failures(X, field(poly))
    print()
    return failures


# --- brute-force checks of Step 3 ------------------------------------------------------------------------------------
# Small (X, field) pairs whose Step 3 has candidate residue vectors.
STEP3_FIXTURES = [
    ([[-3, 0, 0], [0, 1, -2], [0, -2, 1]], y ** 2 - 2),     # 18 candidate columns
    ([[0, -2, -2], [-2, 1, 1], [-2, 1, 1]], y ** 2 - 2),    # seven exponent sequences, 20 candidate columns
    ([[-2, 0, 0], [0, 1, -2], [0, -2, 3]], y ** 2 - 10),    # class number 2; residue vectors failing the filter
    ([[0, -1, -1], [-1, 1, -2], [-1, -2, 1]], y ** 2 - 3),
    ([[0, -2, 0], [-2, 1, -1], [0, -1, 0]], y ** 2 - 5),
    ([[-7, -1], [-1, 7]], y ** 2 - 6),                       # residue vectors passing the filter without lifts
    ([[0, -3], [-3, 1]], y ** 3 - y ** 2 - 3 * y + 1),       # cubic field
]


def step3b_failures(K, ell, residues):
    "Checks of Step 3b for one element ell and its candidate residue vectors."
    failures = []
    where = f"over {K}, ell = {ell}"
    costs, reps = adapter.closest_vector_costs(K, ell, residues)
    for w in {x for W in residues for x in W}:
        if costs[w] != bf.closest_vector_cost(K, ell, w):
            failures.append(f"{where}: wrong closest-vector cost of {w}")
        if not ((reps[w] - w) / ell).is_integral() or ((reps[w] / ell) ** 2).trace() != costs[w]:
            failures.append(f"{where}: wrong closest representative of {w}")
    _, lifts = adapter.lift_residue_vectors(K, ell, residues)
    expected = {column_key(V) for W in residues for V in bf.unit_lifts(K, ell, W)}
    if {column_key(V) for V in lifts} != expected or len(lifts) != len(expected):
        failures.append(f"{where}: the lifts of the residue vectors differ")
    return failures


def step3c_failures(K, columns):
    "Checks of Step 3c for a list of candidate columns (unit vectors, distinct up to sign)."
    found = adapter.completable_subsets(columns)
    index = {column_key(c): i for i, c in enumerate(columns)}
    as_indices = [tuple(sorted(index[column_key(c)] for c in S)) for S in found]
    failures = []
    if set(as_indices) != bf.completable_subsets(columns) or len(as_indices) != len(set(as_indices)):
        failures.append(f"over {K}: the completable sets of {len(columns)} columns differ")
    for S in found:
        Q = adapter.complete(S, K)
        if Q.transpose() * Q != 1 or not {column_key(c) for c in S} <= {column_key(c) for c in Q.columns()}:
            failures.append(f"over {K}: a completed matrix is wrong")
    return failures


def step3_checks():
    failures = []
    for i, (X, poly) in enumerate(STEP3_FIXTURES, 1):
        print(f"\rstep3: {i}/{len(STEP3_FIXTURES)}", end="", flush=True)
        K = field(poly)
        step3 = Search(matrix(ZZ, X), K).step3()
        for s in step3['sequences']:
            failures += step3b_failures(K, s['ell'], s['residues'])
        failures += step3c_failures(K, step3['columns'])
    print()
    return failures


CHECKS = {'witness': witness_checks, 'step2': step2_checks, 'step3': step3_checks}


def run_unit_tests(names=tuple(CHECKS), suite='light'):
    """Print and return the failures of the given checks."""
    checks = dict(CHECKS, witness=lambda: witness_checks(suite))
    failures = [f for name in names for f in checks[name]()]
    print("Unit tests:", "FAILED" if failures else "ok")
    for f in failures:
        print("  " + f)
    return failures


if __name__ == "__main__":
    run_unit_tests([a for a in sys.argv[1:] if a in CHECKS] or tuple(CHECKS),
                   'heavy' if 'heavy' in sys.argv[1:] else 'light')
