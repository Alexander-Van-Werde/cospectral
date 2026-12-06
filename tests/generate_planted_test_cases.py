"""Generates test cases in dimensions 4 to 20 by planting a known orthogonal matrix Q0.

The orthogonal matrix is a product Q0 = H_{v_1} ... H_{v_k} of Householder reflections H_v = I - 2 v v^T / (v^T v)
with v over O_K. Two families are used: few reflections with large support (dense Q0) and reflections in disjointly
supported 3-vectors (Q0 block diagonal with 3x3 blocks).

The condition Q0^T X Q0 over O_K is Z-linear in X, so the admissible symmetric X form a full-rank lattice L(Q0).
An X is sampled from L(Q0) by Babai rounding of a random target with entries in [-spread, spread] against an
LLL-reduced basis, and resampled until its characteristic polynomial is square-free. A random signed permutation P
then hides the structure: the case is (P^T X P, P^T Y P, K, P^T Q0 P) with Y = Q0^T X Q0.

The search must run with a finite ``max_prime_size`` here (the discriminant of X is too large to factor), so every
prime in the level of Q0 is required to be at most ``max_prime_size``; the runner uses the same value.
Nothing from the cospectral package is used.

Usage: ``python generate_planted_test_cases.py [light|heavy]`` writes ``cases/planted_<suite>.jsonl`` and prints the
structure of each case: level ideal (prime, residue degree f, ramification e, exponent), number of non-trivial
columns, largest column support, and deg Gamma at each prime P of the level. Here Gamma is the approximate square root
of the characteristic polynomial of X modulo P used in the paper: the product of gamma^floor(d/2) over its irreducible
factors gamma^d.
"""


max_prime_size = 100   # must match run_cospectral_tests.py
spread = 10

# Fields, by defining polynomial in y; entries below are written in the generator a.
QQ_ = 'y - 1'
SQRT2, SQRT3, SQRT5 = 'y^2 - 2', 'y^2 - 3', 'y^2 - 5'
SQRT10, SQRT15, SQRT79 = 'y^2 - 10', 'y^2 - 15', 'y^2 - 79'   # class numbers 2, 2, 3
CUBIC = 'y^3 - y^2 - 3*y + 1'
QUINTIC = 'y^5 + y^4 - 4*y^3 - 3*y^2 + 3*y + 1'           # Q(zeta_11)^+, 11 totally ramified
SEXTIC = 'y^6 + y^5 - 5*y^4 - 4*y^3 + 6*y^2 + 3*y - 1'    # Q(zeta_13)^+, 13 totally ramified
PHI, PHI1 = '(1+a)/2', '(a-1)/2'    # golden ratio and its inverse in Q(sqrt 5)


def ones(m, c=1):
    return [c] * m


def blocks(*vs):
    """Reflection vectors in consecutive disjoint coordinate blocks."""
    out, offset = [], 0
    for v in vs:
        out.append([0] * offset + list(v))
        offset += len(v)
    return out


# Cases: (field, n, reflection vectors, zero-padded to length n)
dense_light = [
    (QQ_, 4, [[1, 1, 1, 2]]),                                               # level 7
    (QQ_, 12, [ones(10) + [2]]),                                            # level 7
    (QQ_, 20, [[2] + ones(18)]),                                            # level 11
    (QQ_, 6, [ones(6), ones(3) + ones(3, -1)]),                             # two orthogonal reflections, level 3
    (SQRT2, 7, [['1+a', 1, 1, 1]]),                                         # split prime above 7
    (SQRT2, 9, [['a', 'a', 1, 1]]),                                         # inert 3
    (SQRT3, 6, [['a', 1, 1, 1]]),                                           # ramified 3
    (SQRT5, 6, [[PHI, PHI1, 1, 1]]),                                        # ramified 5
    (SQRT10, 6, [[1, 1, 'a']]),                                             # class number 2: column level P_2 * 3
]
blocks_light = [
    (QQ_, 8, blocks([1, 1, 1], [1, 1, 1])),                                 # 2 blocks of level 3
    (QQ_, 11, blocks([1, 1, 1], [1, 1, 1], [3, 1, 2])),                     # levels 3 and 7
    (SQRT5, 6, blocks([PHI, PHI1, 1])),                                     # 1 block, inert 2
]
dense_heavy = [
    (QQ_, 8, [ones(8)]),                                                    # level 2^2
    (QQ_, 10, [ones(10), ones(5) + ones(5, -1)]),                           # two orthogonal reflections, level 5
    (SQRT5, 8, [[PHI, PHI1, 1, 0], [PHI1, '-' + PHI, 0, 1]]),               # inert 2, two reflections
    (QQ_, 14, [ones(14)]),                                                  # level 7
    (QQ_, 16, [ones(16)]),                                                  # level 2^3
    (QQ_, 18, [ones(9) + ones(9, -1), [1, 2] + ones(16)]),                 # level 3^3 * 7
    (QQ_, 20, [ones(20), ones(10) + ones(10, -1)]),                         # two orthogonal reflections, level 5
    (QQ_, 12, [ones(12), ones(6) + ones(6, -1), ones(3) + ones(3, -1) + ones(3) + ones(3, -1)]),     # three, level 2 * 3
    (SQRT2, 15, [['1+a', '1+a'] + ones(10)]),
    (SQRT2, 20, [['a'] * 4 + ones(12)]),
    (SQRT3, 13, [['a', 'a'] + ones(8)]),
    (SQRT5, 16, [[PHI, PHI1] + ones(10)]),
    (CUBIC, 6, [['a', 1, 1, 1]]),
    (CUBIC, 10, [['a', 'a', 1, 1, 1, 1]]),
    (QUINTIC, 6, [[1, 1, 1, 1]]),                                           # degree 5, inert 2 (F_32)
    (SQRT15, 6, [[1, 1, '1+a']]),                                           # class number 2: column level P_3 * (a - 2)
    (SQRT79, 6, [[1, 2, 'a+2']]),                                           # class number 3, level 2^2 * P_3^4 * P_5
    (SEXTIC, 6, [[1, 1, 1, 1]]),                                            # degree 6, inert 2 (F_64)
    (QUINTIC, 6, [[1, 'a', 'a+1']]),                                        # degree 5, irrational, split 43
    (SEXTIC, 6, [[1, 0, 'a^2+a-1']]),                                       # degree 6, irrational, 5 (f = 2), ramified 13
]
blocks_heavy = [
    (QQ_, 10, blocks([1, 1, 1], [1, 1, 1], [1, 1, 1])),                     # 3 blocks of level 3
    (SQRT2, 8, blocks(['1+a', 1, 1], ['1+a', 1, 1])),                       # 2 blocks, split 17
    (SQRT5, 7, blocks(*[[PHI, PHI1, 1]] * 2)),                              # 2 blocks, inert 2
    (SQRT5, 9, blocks(*[[PHI, PHI1, 1]] * 3)),                              # 3 blocks, inert 2
    (SQRT2, 8, blocks(*[['a', 1, 1]] * 2)),                                 # 2 blocks, ramified 2
    (SQRT2, 12, blocks(*[['a', 1, 1]] * 4)),                                # 4 blocks, ramified 2
    (QQ_, 12, blocks(*[[1, 1, 1]] * 4)),                                    # deg Gamma 4 at p = 3
    (QQ_, 15, blocks(*[[1, 1, 1]] * 5)),
    (QQ_, 14, blocks(*[[3, 1, 2]] * 4)),                                    # level 7
    (QQ_, 18, blocks(*[[1, 1, 1]] * 3, *[[3, 1, 2]] * 3)),
    (QQ_, 20, blocks([1, 1, 1], [3, 1, 2], [1, 1, 1], [3, 1, 2])),
    (SQRT2, 15, blocks(*[['a', 1, 1]] * 5)),
    (SQRT2, 13, blocks(*[['1+a', 1, 0]] * 2, ['a', 'a', 1])),
    (SQRT3, 10, blocks(*[['a', 1, 1]] * 3)),
    (CUBIC, 9, blocks(*[['a', 1, 1]] * 3)),
    (QQ_, 8, blocks([1, 1, 1], [2, 2, 1])),                                 # column levels 3 and 9
    (QQ_, 14, blocks([1, 1, 1, 1], ones(8))),                               # column levels 2 and 4
    (SQRT2, 13, blocks(*[[3, 1, 1]] * 4)),                                  # inert 11 (F_121), large residue field in Step 2b
]
suites = {
    'light': [(case, 0) for case in dense_light + blocks_light],
    'heavy': [(case, seed) for case in dense_light + blocks_light for seed in (1, 2)]
             + [(case, seed) for case in dense_heavy + blocks_heavy for seed in (1, 2, 3)],
}


# Imports
import sys

from sage.all import (
    QQ, ZZ, NumberField, PolynomialRing, block_matrix, identity_matrix, lcm, matrix, randint,
    set_random_seed, vector,
)
from case_files import save_cases


# Construction
def field(poly):
    return NumberField(PolynomialRing(QQ, 'y')(poly), 'a')


def reflection_product(K, n, vs):
    Q = identity_matrix(K, n)
    for v in vs:
        v = vector(K, [K(PolynomialRing(QQ, 'a')(str(c))) for c in v] + [0] * (n - len(v)))
        assert all(c.is_integral() for c in v)
        Q = Q * (identity_matrix(K, n) - 2 * v.column() * v.row() / v.dot_product(v))
    return Q


def admissible_lattice(Q, K):
    """LLL-reduced basis of {X symmetric over Z : Q^T X Q over O_K}, in upper-triangular coordinates."""
    n, OK = Q.nrows(), K.maximal_order()
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    images = []
    for i, j in pairs:   # Q^T E_ij Q for the symmetric unit matrix E_ij is a sum of outer products of rows of Q
        Z = Q.row(i).column() * Q.row(j).row()
        Z = Z + Z.transpose() if i != j else Z
        images.append([c for a, b in pairs for c in OK.coordinates(Z[a, b])])
    M = matrix(QQ, images).transpose()
    D = lcm(c.denominator() for c in M.list())
    M = (D * M).change_ring(ZZ)
    ker = block_matrix([[M, D * identity_matrix(ZZ, M.nrows())]]).right_kernel_matrix()
    return ker[:, :len(pairs)].LLL(), pairs


def plant(K, n, vs):
    Q0 = reflection_product(K, n, vs)
    B, pairs = admissible_lattice(Q0, K)
    Binv = B.inverse()
    while True:
        target = vector(QQ, [randint(-spread, spread) for _ in pairs])
        x = vector(ZZ, [c.round() for c in target * Binv]) * B
        X = matrix(ZZ, n, n)
        for (i, j), c in zip(pairs, x):
            X[i, j] = X[j, i] = c
        if X.charpoly().is_squarefree():
            break
    X, [(Y, Q)] = hide(X, [Q0], K)
    return X, Y, Q


def hide(X, Qs, K, signed=True):
    """Conjugate by a random (signed) permutation P; returns P^T X P and the pairs (Y, P^T Q P)."""
    n = X.nrows()
    P = matrix(ZZ, n, n)
    for i, j in enumerate(sorted(range(n), key=lambda _: randint(0, 10**9))):
        P[i, j] = 2 * randint(0, 1) - 1 if signed else 1
    X = P.T * X * P
    Qs = [P.T.change_ring(K) * Q * P for Q in Qs]
    return X, [(Q.T * X * Q, Q) for Q in Qs]


# Structure report
def level_ideal(Q, K):
    return K.ideal([1] + Q.list()) ** -1


def describe(X, Q, K):
    """Level factorization with deg Gamma per prime, number of non-trivial columns, largest column support."""
    parts = []
    column_levels = [level_ideal(matrix(col).T, K) for col in Q.columns()]
    for P, e in level_ideal(Q, K).factor():
        F = K.residue_field(P)
        deg_gamma = sum(g.degree() * (d // 2) for g, d in X.charpoly().change_ring(F).factor())
        p = P.smallest_integer()
        assert p <= max_prime_size
        exponents = sorted({L.valuation(P) for L in column_levels} - {0})
        parts.append(f"p={p} (f={P.residue_class_degree()}, e={P.ramification_index()})^{e}: deg Gamma {deg_gamma}"
                     + (f", column exponents {exponents}" if len(exponents) > 1 else ""))
    support = [sum(1 for c in col if c != 0) for col in Q.columns()]
    assert parts, "trivial level"
    non_principal = any(not L.is_principal() for L in column_levels)
    return (f"n={X.nrows():2d}  [K:Q]={K.degree()}  non-trivial columns {sum(s > 1 for s in support):2d}, "
            f"max support {max(support):2d}, max |X_ij| {max(abs(c) for c in X.list()):3d};  " + "; ".join(parts)
            + ("; non-principal column level" if non_principal else ""))


def generate(suite):
    cases = []
    for (poly, n, vs), seed in suites[suite]:
        K = field(poly)
        set_random_seed(seed)
        X, Y, Q = plant(K, n, vs)
        print(f"{poly:20s} {describe(X, Q, K)}", flush=True)
        cases.append((n, X, Y, K, Q))
    return cases


if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else 'light'
    save_cases(generate(suite), f'cases/planted_{suite}.jsonl')
