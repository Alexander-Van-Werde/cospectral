"""Checks of the linear solvers of ``cospectral.py`` on systems just above 50 and 100 rows or columns.

SageMath 10.10 introduced a FLINT class for dense matrices over Z/N, used up to 50 rows and columns for N < 256 (100
for N < 2^24). ``block_matrix`` and ``stack`` keep this class for larger matrices, and matrices derived from them are
corrupt: ``solve_right`` over a prime field then rejects valid solutions, and slicing a solution can crash.
``cospectral.py`` works around this (``_solve_right``). Without the workaround, searches failed for n·[K:Q] > 50 and
could silently miss orthogonal matrices for n ≈ 45–50. The search tests do not notice the latter, hence these direct
checks. Each check runs in a forked process, so that a crash is reported as a failure.

Usage: ``python run_solver_tests.py``; also run at the end of the light suite of ``run_cospectral_tests.py``.
"""

import os

from sage.all import GF, QQ, ZZ, NumberField, PolynomialRing, random_matrix, random_vector, set_random_seed
from sage.parallel.decorate import fork
import cospectral

THRESHOLDS = {3: 50, 257: 100}   # a prime p and the matrix size up to which Sage uses the FLINT class for Z/p and Z/p^2
K = NumberField(PolynomialRing(QQ, 'y').gen() - 1, 'a')


def residue_field_failures(p, rows):
    """Level lifts (``_get_isocon_lifts``): an n x n system over F_p stacked with 3 more rows, n = rows - 1."""
    M = random_matrix(GF(p), rows - 1, rows - 1).stack(random_matrix(GF(p), 3, rows - 1))
    def solvable(b):
        try:
            x, _ = cospectral._solve_residue_field(M, b)
        except ValueError:
            return False
        assert M * x == b, "_solve_residue_field returned a wrong solution"
        return True
    return ([f"consistent {M.nrows()} x {M.ncols()} system rejected"] * (not solvable(M * random_vector(GF(p), rows - 1)))
            + [f"inconsistent {M.nrows()} x {M.ncols()} system accepted"] * solvable(random_vector(GF(p), M.nrows())))


def solve_exists_failures(p, rows):
    """Minimal polynomials and strong isotropy (``_OKArith._solve_augmented``): rows + 1 equations in 2 unknowns."""
    A = random_matrix(ZZ, rows + 1, 2, x=0, y=p)
    system = [[(a,), (b,)] for a, b in A.rows()]
    solvable = lambda rhs: cospectral._arith(K).solve_exists(system, rhs, K.ideal(p), p)
    return ([f"consistent {rows + 1} x 2 system rejected"] * (not solvable([(2 * a + b,) for a, b in A.rows()]))
            + [f"inconsistent {rows + 1} x 2 system accepted"] * solvable([(c,) for c in random_vector(ZZ, rows + 1, x=0, y=p)]))


def divide_many_failures(p, rows):
    """Batched division (``_OKArith.divide_many``) of rows + 1 multiples of p by p modulo p^2."""
    arith = cospectral._arith(K)
    numerators = [(p * c,) for c in random_vector(ZZ, rows + 1, x=0, y=p)]
    batched = arith.divide_many(numerators, p, K.ideal(p) ** 2, p ** 2, p)
    one_by_one = [arith.divide(x, p, K.ideal(p) ** 2, p ** 2, p) for x in numerators]
    return [] if batched == one_by_one else [f"{rows + 1} quotients differ from those of divide"]


def run_check(check, p, rows):
    """The failures of ``check(p, rows)``, run in a forked process so that a crash (segfault) is reported, not fatal."""
    def child():
        os.environ['CYSIGNALS_CRASH_QUIET'] = '1'   # a crash is expected on affected versions: no gdb backtrace
        set_random_seed(0)
        return check(p, rows)
    result = fork(child)()
    failures = result if isinstance(result, list) else ["crashed"]
    return [f"{check.__name__.removesuffix('_failures')} over Z/{p}: {f}" for f in failures]


def run_solver_tests():
    """Print and return the failures of all checks."""
    failures = [f for p, rows in THRESHOLDS.items()
                for check in (residue_field_failures, solve_exists_failures, divide_many_failures)
                for f in run_check(check, p, rows)]
    print("Linear solvers:", "FAILED (see the docstring of run_solver_tests.py)" if failures else "ok")
    for f in failures:
        print("  " + f)
    return failures


if __name__ == "__main__":
    run_solver_tests()
