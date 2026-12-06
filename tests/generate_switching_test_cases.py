"""Generates test cases around n = 50 by planting small switchings in a random matrix.

A switching is conjugation by Q = diag(R, I) with a small rational orthogonal block R on a switching set S; see
Abiad, van de Berg, Simoens, "Counting cospectral graphs obtained via switching" (Discrete Math. 2026, Def. 1).
Writing X = [[B, V], [V^T, W]] with B the block on S, Q^T X Q is integral iff every column v of V has R^T v integral
and R^T B R is integral. Both conditions are local, so planting only resamples the rows and columns of X that meet S.

Background: a graph with loops (symmetric 0/1, diagonal included) or a symmetric integer matrix with entries in
[-10, 10]. One or more disjoint switching sets are planted; the block between two sets is resampled until it meets
the conditions of both. Each planted Q is stored as a case, and so is every product of planted Q that is again
valid (Q^T X Q integral). X is resampled until its characteristic polynomial is square-free, and a random
permutation (signed for integer backgrounds) hides the switching sets.

All levels are 2 or 3, so the runner's max_prime_size = 100 suffices. Nothing from the cospectral package is used.

Usage: ``python generate_switching_test_cases.py [light|heavy]`` writes ``cases/switching_<suite>.jsonl`` and
prints the structure of each case.
"""


# Imports
import itertools
import sys

from sage.all import QQ, ZZ, block_diagonal_matrix, identity_matrix, matrix, ones_matrix, randint, set_random_seed
from case_files import save_cases
from generate_planted_test_cases import describe, field, hide


# Switching blocks R (rational orthogonal, small level)
def gm(m):
    """Godsil-McKay: (2/m) J - I, level m/2 (m even)."""
    return 2 * ones_matrix(QQ, m) / m - identity_matrix(QQ, m)


def wqh(k):
    """Wang-Qiu-Hu: (1/k) [[kI - J, J], [J, kI - J]], level k."""
    J, I = ones_matrix(QQ, k), identity_matrix(QQ, k)
    return matrix.block([[I - J / k, J / k], [J / k, I - J / k]])


blocks = {
    'GM4': gm(4),
    'H4': matrix(QQ, [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2,  # not regular
    'GM6': gm(6),
    'WQH6': wqh(3),
}

# Cases: (background, n, switchings)
light = [
    ('loopy', 50, ['GM4']),
    ('loopy', 50, ['GM4', 'GM6']),
    ('loopy', 40, ['WQH6']),
    ('integer', 50, ['H4']),
    ('integer', 50, ['WQH6', 'GM4']),
]
heavy = [
    ('loopy', 50, ['GM4', 'H4']),            # two switchings at p = 2
    ('loopy', 60, ['GM6', 'WQH6']),          # two switchings at p = 3
    ('integer', 60, ['GM4', 'GM6', 'WQH6']),
    ('integer', 70, ['H4', 'GM6']),
    ('loopy', 70, ['GM4', 'WQH6']),
]
suites = {
    'light': [(case, 0) for case in light],
    'heavy': [(case, seed) for case in light + heavy for seed in (1, 2, 3)],
}


# Planting
def entry(background):
    return randint(0, 1) if background == 'loopy' else randint(-10, 10)


def random_matrix(background, rows, cols, ok, symmetric=False):
    """Random entries, resampled until ok(M)."""
    while True:
        M = matrix(ZZ, rows, cols, [entry(background) for _ in range(rows * cols)])
        if symmetric:
            M = M.parent()([[M[min(i, j), max(i, j)] for j in range(cols)] for i in range(rows)])
        if ok(M):
            return M


def integral(M):
    return all(c in ZZ for c in M.list())


def put(X, rows, cols, M):
    """Set X[rows, cols] = M and the transposed block."""
    for a, i in enumerate(rows):
        for b, j in enumerate(cols):
            X[i, j] = X[j, i] = M[a, b]


def plant(background, n, names):
    Rs = [blocks[name] for name in names]
    sets, start = [], 0
    for R in Rs:
        sets.append(list(range(start, start + R.nrows())))
        start += R.nrows()
    while True:
        X = random_matrix(background, n, n, lambda _: True, symmetric=True)
        for R, S in zip(Rs, sets):
            put(X, S, S, random_matrix(background, len(S), len(S), lambda B: integral(R.T * B * R), symmetric=True))
            for c in range(start, n):   # outside vertices
                put(X, S, [c], random_matrix(background, len(S), 1, lambda v: integral(R.T * v)))
        for (R1, S1), (R2, S2) in itertools.combinations(zip(Rs, sets), 2):
            put(X, S1, S2, random_matrix(background, len(S1), len(S2),
                                         lambda C: integral(R1.T * C) and integral(R2.T * C.T)))
        if X.charpoly().is_squarefree():
            break
    Qs = []
    for k in range(1, len(Rs) + 1):
        for subset in itertools.combinations(range(len(Rs)), k):
            Q = block_diagonal_matrix([Rs[i] if i in subset else identity_matrix(QQ, Rs[i].nrows())
                                       for i in range(len(Rs))] + [identity_matrix(QQ, n - start)])
            if integral(Q.T * X * Q):
                Qs.append(('*'.join(names[i] for i in subset), Q))
    return X, Qs


def generate(suite):
    K = field('y - 1')
    cases = []
    for (background, n, names), seed in suites[suite]:
        set_random_seed(seed)
        X, Qs = plant(background, n, names)
        X, pairs = hide(X, [Q for _, Q in Qs], K, signed=background == 'integer')
        for (label, _), (Y, Q) in zip(Qs, pairs):
            print(f"{background:7s} {label:16s} {describe(X, Q, K)}", flush=True)
            cases.append((n, X, Y, K, Q))
    return cases


if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else 'light'
    save_cases(generate(suite), f'cases/switching_{suite}.jsonl')
