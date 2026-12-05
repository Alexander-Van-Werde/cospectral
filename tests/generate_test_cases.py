"""Generates test cases for ``search_orthogonal_matrices``.

For a given (small) dimension, this exhaustively enumerates symmetric integer matrices X with sum_{i<=j} X_ij^2 <= ``norm_bound`` (the bound in the paper's statement of what was tested), groups them into cospectral classes, and computes an orthogonal matrix relating each cospectral pair. Successfully generated cases are saved to disk for later testing.

Some cases may be skipped when the set-up computation is too slow (e.g. it lands in a large number field); raising ``timeout`` reduces how often this happens, but skips are harmless.

Usage: ``python generate_test_cases.py`` writes ``cases/Z_all.jsonl`` (``cases/Z_heavy.jsonl`` is a selection of it by search time; see README.md). ``cases/Z_light.jsonl`` is not generated here: it is the upstream sample, made with the earlier bound sum_{i,j} X_ij^2 <= 25; see README.md.
"""


# Configuration: (dimension, bound on sum_{i<=j} X_ij^2, number of evenly spaced pairs or None for all)
configs = [(2, 100, None), (3, 25, None), (4, 10, 40)]
timeout = 60


# Imports
import itertools
import math
import warnings
from collections import defaultdict

from sage.all import (
    AA, QQ, ZZ, Matrix, NumberField, matrix, polygen, vector, zero_matrix,
)
from case_files import save_cases
from sage.parallel.decorate import fork
from sage.rings.qqbar import number_field_elements_from_algebraics
from sage.libs.pari import pari
from cypari2.handle_error import PariError

# Silence the spurious "cypari2 leaked N bytes on the PARI stack" RuntimeWarning raised during algebraic-number arithmetic. This is diagnostic noise, not a real leak.
warnings.filterwarnings("ignore", message="cypari2 leaked.*", category=RuntimeWarning)

#  
def signed_permutations(n):
    """Yield every (permutation, sign vector) pair in the group B_n."""
    for perm in itertools.permutations(range(n)):
        for signs in itertools.product((1, -1), repeat=n):
            yield perm, signs


def canonical_form(M, n, group):
    """Return the lexicographically smallest image of ``M`` under ``group``."""
    return min(
        tuple(
            tuple(signs[i] * signs[j] * M[perm[i]][perm[j]] for j in range(n))
            for i in range(n)
        )
        for perm, signs in group
    )


# Symmetric integer matrices with bounded entries
def generate_symmetric_int_matrices(n, norm_bound):
    """Yield every symmetric n x n integer matrix with sum_{i<=j} M_ij^2 <= norm_bound."""
    positions = [(i, j) for i in range(n) for j in range(i, n)]
    M = [[0] * n for _ in range(n)]

    def rec(idx, budget):
        if idx == len(positions):
            yield tuple(tuple(row) for row in M)
            return
        i, j = positions[idx]
        vmax = math.isqrt(budget)
        for v in range(-vmax, vmax + 1):
            M[i][j] = M[j][i] = v
            yield from rec(idx + 1, budget - v * v)
        M[i][j] = M[j][i] = 0

    yield from rec(0, norm_bound)


def cospectral_classes(n, norm_bound):
    """Map each squarefree characteristic polynomial shared by two or more
    non-isometric representatives to the list of those representatives."""
    group = list(signed_permutations(n))
    representatives = {
        canonical_form(M, n, group)
        for M in generate_symmetric_int_matrices(n, norm_bound)
    }

    by_charpoly = defaultdict(list)
    for cf in representatives:
        by_charpoly[Matrix(ZZ, cf).charpoly()].append(cf)

    return {
        charpoly: mats
        for charpoly, mats in by_charpoly.items()
        if len(mats) > 1 and charpoly.is_squarefree()
    }


# Orthogonal-matrix search
def _orthonormal_eigenpairs(M):
    """Return (eigenvalue, unit eigenvector) pairs of ``M``, sorted by eigenvalue."""
    pairs = []
    for eigenvalue, eigenvectors, multiplicity in M.change_ring(AA).eigenvectors_right():
        assert multiplicity == 1, "smallest_orthogonal_matrix_field expects a simple spectrum"
        u = vector(AA, eigenvectors[0])
        pairs.append((eigenvalue, u / u.dot_product(u).sqrt()))
    return sorted(pairs, key=lambda pair: pair[0])


def smallest_orthogonal_matrix_field(X, Y):
    """Find an orthogonal Q with Q^T X Q = Y over a number field of least degree.

    X and Y must be cospectral with simple spectrum. The orthogonal matrix is
    assembled from the eigenvector outer products; we try every sign choice and
    keep the one defined over the smallest number field.
    """
    X, Y = Matrix(ZZ, X), Matrix(ZZ, Y)
    n = X.nrows()

    eig_X, eig_Y = _orthonormal_eigenpairs(X), _orthonormal_eigenpairs(Y)
    for (lam_X, _), (lam_Y, _) in zip(eig_X, eig_Y):
        assert lam_X == lam_Y, "X and Y are not cospectral"

    layers = [u.outer_product(v) for (_, u), (_, v) in zip(eig_X, eig_Y)]
    sign_choices = [(1,) + rest for rest in itertools.product((1, -1), repeat=n - 1)]

    best = None
    for signs in sign_choices:
        Q_AA = sum((s * layer for s, layer in zip(signs, layers)), zero_matrix(AA, n))
        K, entries, _ = algebraics_to_number_field(Q_AA.list(), minimal=True)
        K, Q_K = _as_number_field(K, matrix(K, n, n, entries))

        assert Q_K.transpose() * X.change_ring(K) * Q_K == Y.change_ring(K)

        if best is None or K.degree() < best[0]:
            best = (K.degree(), K, Q_K)

    return best[1], best[2]


def algebraics_to_number_field(elements, minimal=True, embedded=False, max_mem=8 * 1024**3):
    """Wrap ``number_field_elements_from_algebraics``, growing the PARI stack on overflow."""
    while True:
        try:
            return number_field_elements_from_algebraics(
                elements, minimal=minimal, embedded=embedded)
        except PariError as exc:
            if 'stack' not in str(exc):
                raise
            current = pari.stacksize()
            if current >= max_mem:
                raise MemoryError(f"PARI stack hit {max_mem}")
            pari.allocatemem(min(2 * current, max_mem), silent=True)


def _as_number_field(K, Q):
    """Return (K, Q) as a NumberField; rebuild a rational field as an explicit degree-1 one."""
    if K is not QQ and K.degree() != 1:
        return K, Q
    K2 = NumberField(polygen(QQ), 'a')
    Q2 = matrix(K2, Q.nrows(), Q.ncols(), [K2(QQ(AA(e))) for e in Q.list()])
    return K2, Q2


# Test-case generation
def _evenly_spaced(items, count):
    """Return ``count`` evenly spaced elements of ``items`` (the middle one if count == 1)."""
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def generate_cospectral_test_cases(dim, norm_bound, timeout=30, max_factor_degree=None, num_tests=None):
    """Enumerate cospectral pairs and compute each orthogonal matrix."""
    all_pairs = []
    for charpoly, mats in cospectral_classes(dim, norm_bound).items():
        if max_factor_degree is not None and \
                max(g.degree() for g, _ in charpoly.factor()) > max_factor_degree:
            continue
        for cf1, cf2 in itertools.combinations(mats, 2):
            all_pairs.append((charpoly, cf1, cf2))

    all_pairs.sort(key=lambda item: (tuple(item[0].list()), item[1], item[2]))
    if num_tests is not None and num_tests <= 0:
        all_pairs = []
    elif num_tests is not None and num_tests < len(all_pairs):
        all_pairs = _evenly_spaced(all_pairs, num_tests)

    print(f"Generating {len(all_pairs)} test case(s) (dim={dim}, norm<={norm_bound})...")

    # Each set-up runs in a forked subprocess: interrupting PARI with an alarm instead can leave it broken
    # for later computations (observed: "PariError: mt: please use export(x)").
    setup = fork(smallest_orthogonal_matrix_field, timeout=timeout)
    cases, skipped = [], []
    for _, cf1, cf2 in all_pairs:
        X, Y = Matrix(ZZ, cf1), Matrix(ZZ, cf2)
        try:
            result = setup(X, Y)
        # ProcessLookupError: Sage's fork timeout tried to kill a child that had just exited (race).
        except (MemoryError, PariError, ProcessLookupError) as exc:
            result = repr(exc)
        if isinstance(result, str):  # timed out or failed
            skipped.append((dim, cf1, cf2, result))
            continue
        K, Q = result
        cases.append((dim, X, Y, K, Q))

    print("-" * 50)
    print(f"Generation summary (dim={dim}, norm<={norm_bound}):")
    print(f"  Cases generated : {len(cases)}")
    print(f"  Skipped         : {len(skipped)}")

    if cases:
        degrees = sorted(case[3].degree() for case in cases)
        print(f"  Field degrees   : min={degrees[0]}, max={degrees[-1]}")

    if skipped:
        print("Skipped (set-up timed out or failed):")
        for _, cf1, cf2, reason in skipped:
            print(f"  dim={dim}: {cf1} ~ {cf2} ({reason})")

    return cases, skipped


if __name__ == "__main__":
    cases = []
    for dim, norm_bound, num_tests in configs:
        cases += generate_cospectral_test_cases(dim, norm_bound, timeout=timeout, num_tests=num_tests)[0]
        save_cases(cases, 'cases/Z_all.jsonl')   # after each dimension, so a crash keeps the finished part
        print(f"Saved {len(cases)} case(s) to cases/Z_all.jsonl.")