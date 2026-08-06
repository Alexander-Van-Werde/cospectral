"""Runs the generated test cases for ``search_orthogonal_matrices``.

Loads the cospectral test cases produced by the generator and checks that ``cospectral.search_orthogonal_matrices`` recovers an orthogonal matrix relating each cospectral pair.

A case is marked "errored" (rather than failed) when the search itself exceeds ``timeout``; raise ``timeout`` to reduce how often this happens.
"""


# Configuration
input_file = 'cospectral_test_cases.sobj'
verbose = True
timeout = 10 * 60


# Imports
import os 
from contextlib import redirect_stdout
import cospectral
from sage.all import QQ, alarm, cancel_alarm, load

# Validation
def _column_key(column):
    """A sign-independent, hashable key for a column of number-field entries."""
    coords = tuple(tuple(QQ(c) for c in entry.vector()) for entry in column)
    negated = tuple(tuple(-c for c in coord) for coord in coords)
    return min(coords, negated)


def _signed_column_permutation_equivalent(A, B):
    """True iff B's columns are a signed permutation of A's columns."""
    if A.dimensions() != B.dimensions():
        return False
    return sorted(map(_column_key, A.columns())) == sorted(map(_column_key, B.columns()))


def check_orthogonal_matrix_recovered(X, K, Q, max_prime_size=float("inf"), verbose=True):
    """Run the main search and report whether it recovers the orthogonal matrix ``Q``."""
    if verbose:
        found = cospectral.search_orthogonal_matrices(X, K, max_prime_size)
    else:
        with open(os.devnull, 'w') as devnull, redirect_stdout(devnull):
            found = cospectral.search_orthogonal_matrices(X, K, max_prime_size)

    return {
        "recovered": any(_signed_column_permutation_equivalent(F, Q) for F in found),
        "num_found": len(found),
        "field_degree": K.degree(),
        "field": K,
    }


# Test suite
def _compact(M):
    """Compact one-line (tuple-of-tuples) representation of an integer matrix."""
    return tuple(tuple(row) for row in M)


def run_cospectral_tests(input_file, timeout=10 * 60, verbose=True):
    """Load saved cases and check that each orthogonal matrix is recovered."""
    cases = load(input_file)
    print(f"Testing {len(cases)} case(s) loaded from {input_file!r}...")

    results, failures, errored = [], [], []
    for dim, X, Y, K, Q in cases:
        try:
            alarm(timeout)
            outcome = check_orthogonal_matrix_recovered(X, K, Q, float("inf"), verbose)
            cancel_alarm()
        except (AlarmInterrupt, MemoryError) as exc:
            cancel_alarm()
            errored.append((dim, X, Y, K, repr(exc)))
            continue

        results.append((dim, X, Y, K, Q, outcome))
        if not outcome["recovered"]:
            failures.append((dim, X, Y, K))

    n_tested = len(results)
    n_pass = sum(1 for r in results if r[-1]["recovered"])

    print("-" * 50)
    print("Test suite summary:")
    print(f"  Cases tested : {n_tested}")
    print(f"  Passed       : {n_pass}")
    print(f"  Failed       : {len(failures)}")
    print(f"  Errored      : {len(errored)}")

    if n_tested:
        degrees = sorted(r[3].degree() for r in results)
        print(f"  Field degrees: min={degrees[0]}, max={degrees[-1]}")

    if failures:
        print("Failures (orthogonal matrix not recovered):")
        for dim, X, Y, K in failures:
            print(f"  dim={dim}: {_compact(X)} ~ {_compact(Y)} over {K}")
    else:
        print("No failures: every tested orthogonal matrix was recovered.")

    if errored:
        print("Errored (search too slow within timeout):")
        for dim, X, Y, K, reason in errored:
            print(f"  dim={dim}: {_compact(X)} ~ {_compact(Y)} ({reason})")

    return results, failures, errored


run_cospectral_tests(input_file=input_file, timeout=timeout, verbose=verbose)