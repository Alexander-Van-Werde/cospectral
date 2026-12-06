"""Generates test cases whose cospectral mate has entries in O_K, not all in Z.

For each configured totally real field K and each small integer matrix X, this exhaustively enumerates all symmetric Y over O_K with the characteristic polynomial of X, and then all orthogonal Q over K with Q^T X Q = Y.
Every Q whose Y is not over Z becomes a test case (dim, X, Y, K, Q) for run_cospectral_tests.py.
Nothing from the cospectral package is used, so the cases are an independent check.

Enumeration of Y. For every real embedding sigma of K, sigma(Y) is a real symmetric matrix with the eigenvalues of X.
Hence every diagonal entry y has lambda_min <= sigma(y) <= lambda_max, every off-diagonal entry has |sigma(y)| <= (lambda_max - lambda_min)/2, and sum_ij sigma(Y_ij)^2 = Tr(X^2).
The entries with bounded conjugates are short vectors for the trace form of O_K and are listed with Fincke-Pohst (PARI's qfminim).
Entries are then chosen one at a time, pruning once the partial Frobenius norm exceeds Tr(X^2) at some embedding.
The last diagonal entry is fixed by Tr(Y) = Tr(X), and the last off-diagonal entry y by y^2 = (Tr(X^2) - remaining terms)/2.
A candidate is kept if it has the characteristic polynomial of X. Floating-point values are only used for pruning, with a safety margin, so the enumeration is exact.

Orthogonal matrices. As X has simple spectrum, the solutions of XQ = QY form an n-dimensional K-vector space.
Imposing Q^T Q = I gives a zero-dimensional system of quadrics, whose K-rational points are computed exactly with Groebner bases.

Since Q^T (X + cI) Q = Q^T X Q + cI, only X with 0 <= Tr(X) < n are considered, and one X per characteristic polynomial.
Matrices X are taken in order of increasing Tr(X^2), and an X is kept when its mates have a level ideal with a factorization pattern not seen before for that field.

Usage: ``python generate_OK_test_cases.py [light|heavy]`` writes ``cases/OK_<suite>.jsonl``.
"""


# Configuration per suite: (defining polynomial of K, dimension, bound on Tr(X^2), maximal number of matrices X)
# The fields are chosen for different arithmetic of the primes in the level of Q:
#   y^2 - 2: 2 ramified, levels up to P^3; inert 3 and 5.     y^2 - 3: 2 and 3 ramified; inert 5.
#   y^2 - 5: 5 ramified, inert 3; O_K != Z[a].                 y^2 - 6: split 5 together with ramified 2.
#   y^2 - 7, y^2 - 17: P^3 above 2; inert 3.
#   y^3 - y^2 - 3y + 1 (disc 148): 37 = P1^2 P2 partially ramified; 5 = P1 P2 with residue degrees 1 and 2.
#   y^4 - 4y^2 + 2 (Q(sqrt(2 + sqrt 2))): 2 totally ramified; residue fields F_81, F_625.
#   y^4 - 5y^2 + 5 (cyclic): 5 totally ramified, levels up to P^5.
#   y^4 - 10y^2 + 1 (Q(sqrt 2, sqrt 3)): 2 totally ramified, 3 with residue degree 2.
#   y^4 - 14y^2 + 9 (Q(sqrt 2, sqrt 5)): level divisible by both prime ideals above 3.
suites = {
    'light': [
        ('y^2 - 2', 3, 10, 2),
        ('y^2 - 5', 3, 12, 1),
        ('y^2 - 6', 2, 100, 1),
        ('y^3 - y^2 - 3*y + 1', 2, 30, 1),
        ('y^4 - 5*y^2 + 5', 2, 10, 1),
        ('y^4 - 10*y^2 + 1', 2, 10, 1),
        ('y^4 - 14*y^2 + 9', 2, 50, 1),
    ],
    'heavy': [
        ('y^2 - 2', 3, 14, 10),
        ('y^2 - 3', 3, 14, 10),
        ('y^2 - 5', 3, 14, 10),
        *[(f'y^2 - {d}', 2, 100, 5) for d in (2, 3, 5, 6, 7, 17)],
        ('y^3 - y^2 - 3*y + 1', 2, 100, 5),
        *[(poly, 2, 100, 6) for poly in ('y^4 - 4*y^2 + 2', 'y^4 - 5*y^2 + 5', 'y^4 - 10*y^2 + 1', 'y^4 - 14*y^2 + 9')],
    ],
}


# Imports
import sys

from sage.all import (
    QQ, RDF, RR, ZZ, NumberField, PolynomialRing, floor, identity_matrix, matrix, pari,
)
from case_files import save_cases
from generate_test_cases import canonical_form, generate_symmetric_int_matrices, signed_permutations

EPS = 1e-6  # Safety margin for floating-point pruning.


# Enumeration of cospectral mates over O_K
def bounded_elements(K, lo, hi):
    """All y in O_K with lo <= sigma(y) <= hi for every real embedding sigma, with the values sigma(y)^2."""
    basis = K.maximal_order().basis()
    gram = matrix(ZZ, [[(b * c).trace() for c in basis] for b in basis])  # x^T gram x = sum_sigma sigma(y)^2
    bound = floor(K.degree() * max(lo**2, hi**2)) + 1
    short = [sum(ZZ(c) * b for c, b in zip(v, basis)) for v in pari(gram).qfminim(bound)[2]]
    embeddings = K.embeddings(RR)
    elements = []
    for y in [K(0)] + short + [-s for s in short]:
        values = [float(e(y)) for e in embeddings]
        if all(lo - EPS <= v <= hi + EPS for v in values):
            elements.append((y, tuple(v * v for v in values)))
    return elements


def mates_over_OK(X, K):
    """All symmetric matrices over O_K with the characteristic polynomial of X."""
    n = X.nrows()
    eigenvalues = sorted(X.change_ring(RDF).eigenvalues())
    lo, hi = eigenvalues[0], eigenvalues[-1]
    frobenius, trace = sum(e**2 for e in X.list()), X.trace()
    candidates = {'diagonal': bounded_elements(K, lo, hi),
                  'off-diagonal': bounded_elements(K, -(hi - lo) / 2, (hi - lo) / 2)}
    charpoly = X.charpoly().change_ring(K)
    free = [(i, i) for i in range(n - 1)] + [(i, j) for i in range(n) for j in range(i + 1, n)][:-1]
    Y, mates = matrix(K, n, n), []

    def complete():
        Y[n - 1, n - 1] = trace - sum(Y[i, i] for i in range(n - 1))
        Y[n - 2, n - 1] = Y[n - 1, n - 2] = 0
        square = (frobenius - sum(e**2 for e in Y.list())) / 2
        if not square.is_square() or not square.sqrt().is_integral():
            return
        for y in {square.sqrt(), -square.sqrt()}:
            Y[n - 2, n - 1] = Y[n - 1, n - 2] = y
            if Y.charpoly() == charpoly:
                mates.append(Y.__copy__())

    def extend(k, spent):
        if k == len(free):
            return complete()
        i, j = free[k]
        weight, kind = (1, 'diagonal') if i == j else (2, 'off-diagonal')
        for y, squares in candidates[kind]:
            new = tuple(s + weight * q for s, q in zip(spent, squares))
            if max(new) <= frobenius + EPS:
                Y[i, j] = Y[j, i] = y
                extend(k + 1, new)

    extend(0, (0,) * K.degree())
    return mates


def orthogonal_intertwiners(X, Y, K):
    """All orthogonal Q over K with Q^T X Q = Y."""
    n = X.nrows()
    I = identity_matrix(K, n)
    # Row-major vectorization: vec(XQ - QY) = (X (x) I - I (x) Y^T) vec(Q).
    kernel = [matrix(K, n, n, list(v)) for v in
              (X.change_ring(K).tensor_product(I) - I.tensor_product(Y.transpose())).right_kernel().basis()]
    R = PolynomialRing(K, 't', len(kernel))
    Q = sum(t * B.change_ring(R) for t, B in zip(R.gens(), kernel))
    points = R.ideal((Q.transpose() * Q - 1).list()).variety()
    return [sum(point[t] * B for t, B in zip(R.gens(), kernel)) for point in points]


# Test-case generation
def column_class(Q):
    """Hashable key of Q up to signed permutation of its columns."""
    return tuple(sorted(min(tuple(c), tuple(-c)) for c in Q.columns()))


def level_signature(Q, K):
    """Factorization pattern of the level of Q: (p, ramification index, residue degree, exponent) per prime ideal,
    and whether some column has a non-principal level ideal (as then Step 3a of the search needs a helper ideal)."""
    level = K.ideal(Q.list()).denominator()
    return (tuple(sorted((P.smallest_integer(), P.ramification_index(), P.residue_class_degree(), k)
                         for P, k in level.factor())),
            any(not K.ideal(list(c)).denominator().is_principal() for c in Q.columns()))


def small_matrices(n, norm_bound):
    """One X per characteristic polynomial with Tr(X^2) <= norm_bound, 0 <= Tr(X) < n and simple spectrum."""
    group = list(signed_permutations(n))
    by_charpoly = {}
    for M in sorted({canonical_form(M, n, group) for M in generate_symmetric_int_matrices(n, norm_bound)}):
        X = matrix(ZZ, M)
        charpoly = X.charpoly()
        if 0 <= X.trace() < n and charpoly.discriminant() != 0:
            by_charpoly.setdefault(charpoly, X)
    return sorted(by_charpoly.values(), key=lambda X: (sum(e**2 for e in X.list()), X.list()))


def non_integer_mates(X, K):
    """The (Y, Q) with Y over O_K but not over Z, one Q per class up to signed column permutation."""
    n = X.nrows()
    group = list(signed_permutations(n))
    representatives = {canonical_form(Y, n, group): Y for Y in mates_over_OK(X, K)
                       if not all(e in ZZ for e in Y.list())}
    found = {}
    for Y in representatives.values():
        for Q in orthogonal_intertwiners(X, Y, K):
            assert Q.transpose() * Q == 1 and Q.transpose() * X * Q == Y
            found.setdefault(column_class(Q), (Y, Q))
    return list(found.values())


def generate_OK_test_cases(fields):
    """For each field, pick up to num_X matrices X with non-integer mates and return all their cases."""
    cases = []
    for poly, n, norm_bound, num_X in fields:
        K = NumberField(PolynomialRing(QQ, 'y')(poly), 'a')
        assert K.is_totally_real()
        found = [(X, mates) for X in small_matrices(n, norm_bound) if (mates := non_integer_mates(X, K))]
        # First the matrices contributing a new level signature, then the others, by increasing Tr(X^2).
        signatures, new, old = set(), [], []
        for X, mates in found:
            levels = {level_signature(Q, K) for _, Q in mates}
            (old if levels <= signatures else new).append((X, mates))
            signatures |= levels
        kept = (new + old)[:num_X]
        cases += [(n, X, Y, K, Q) for X, mates in kept for Y, Q in mates]
        print(f"{poly}, n={n}: kept {len(kept)} of {len(found)} matrices with non-integer mates; level signatures "
              f"{sorted({level_signature(Q, K) for _, mates in kept for _, Q in mates})}")
    return cases


if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else 'light'
    cases = generate_OK_test_cases(suites[suite])
    save_cases(cases, f'cases/OK_{suite}.jsonl')
    print(f"Saved {len(cases)} case(s) to cases/OK_{suite}.jsonl.")
