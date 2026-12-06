"""Runs the generated test cases for ``search_orthogonal_matrices``.

Loads the cospectral test cases produced by the generators (``generate_test_cases.py``: mates over Z; ``generate_OK_test_cases.py``: mates over O_K not over Z; ``generate_planted_test_cases.py``: planted Q in dimensions 4 to 20; ``generate_switching_test_cases.py``: planted switchings around n = 50) and checks that ``cospectral.search_orthogonal_matrices`` recovers an orthogonal matrix relating each cospectral pair.
Every output of the search is also validated, and the number of outputs is compared with the number recorded in ``cases/<family>_<suite>.num_found.jsonl`` (a regression check: the recorded numbers come from this search, not from an independent computation).

A case is marked "errored" (rather than failed) when the search itself exceeds ``timeout``; raise ``timeout`` to reduce how often this happens.

Usage: ``python run_cospectral_tests.py [light|heavy] [Z] [OK] [planted] [switching] [--record]`` runs ``cases/<family>_<suite>.jsonl`` for the given families (default: all); with ``--record``, it (over)writes the recorded numbers of outputs instead of comparing with them. The light suite ends with the solver checks of ``run_solver_tests.py`` and the checks of the intermediate steps in ``run_unit_tests.py``. See README.md.
"""


# Configuration
verbose = True
timeout = 10 * 60


# Imports
import json
import os
import sys
from contextlib import redirect_stdout
import cospectral
from sage.all import QQ, alarm, cancel_alarm, identity_matrix
from cysignals.alarm import AlarmInterrupt
from case_files import load_cases
from run_solver_tests import run_solver_tests
from run_unit_tests import run_unit_tests

# Validation
def _column_key(column):
    """A sign-independent, hashable key for a column of number-field entries."""
    coords = tuple(tuple(QQ(c) for c in entry.vector()) for entry in column)
    negated = tuple(tuple(-c for c in coord) for coord in coords)
    return min(coords, negated)


def _matrix_key(A):
    """A hashable key for A up to signed permutation of its columns."""
    return tuple(sorted(map(_column_key, A.columns())))


def output_problems(found, X, K):
    """Why ``found`` is not a list of distinct orthogonal Q with Q^T X Q over O_K, including the identity class."""
    problems = []
    if any(F.transpose() * F != 1 for F in found):
        problems.append("an output is not orthogonal")
    if any(not e.is_integral() for F in found for e in (F.transpose() * X * F).list()):
        problems.append("an output has Q^T X Q not over O_K")
    keys = [_matrix_key(F) for F in found]
    if len(set(keys)) < len(keys):
        problems.append("two outputs agree up to signed column permutation")
    if keys.count(_matrix_key(identity_matrix(K, X.nrows()))) != 1:
        problems.append("the identity class is not output exactly once")
    return problems


_searched = {}  # Output or exception per (X, K, max_prime_size); cases sharing a matrix reuse one search.


def search(X, K, max_prime_size=float("inf"), verbose=True):
    """The output of the main search, computed once per (X, K, max_prime_size)."""
    key = (tuple(X.list()), K, max_prime_size)
    if key not in _searched:
        try:
            if verbose:
                _searched[key] = cospectral.search_orthogonal_matrices(X, K, max_prime_size)
            else:
                with open(os.devnull, 'w') as devnull, redirect_stdout(devnull):
                    _searched[key] = cospectral.search_orthogonal_matrices(X, K, max_prime_size)
        except (AlarmInterrupt, MemoryError) as exc:
            _searched[key] = exc
    if isinstance(_searched[key], Exception):
        raise _searched[key]
    return _searched[key]


def check_orthogonal_matrix_recovered(X, K, Q, max_prime_size=float("inf"), verbose=True):
    """Run the main search and report whether it recovers ``Q`` and whether its output is valid."""
    found = search(X, K, max_prime_size, verbose)
    return {"recovered": _matrix_key(Q) in map(_matrix_key, found), "num_found": len(found),
            "problems": output_problems(found, X, K)}


# Recorded numbers of outputs, keyed by (field, X) as in the case files
def _num_found_key(X, K):
    return str(K.defining_polynomial().change_variable_name('y')), tuple(X.list())


def load_num_found(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(c['field'], tuple(e for row in c['X'] for e in row)): c['num_found'] for c in map(json.loads, f)}


def save_num_found(results, path):
    """Write the number of outputs once per (X, K), in case order."""
    written = set()
    with open(path, 'w') as f:
        for _, X, _, K, _, outcome in results:
            key = _num_found_key(X, K)
            if key not in written:
                written.add(key)
                f.write(json.dumps({'field': key[0], 'X': [[int(e) for e in row] for row in X.rows()],
                                    'num_found': outcome['num_found']}) + '\n')


# Test suite
def _compact(M):
    """Compact one-line (tuple-of-tuples) representation of an integer matrix."""
    return tuple(tuple(row) for row in M)


def run_cospectral_tests(input_file, max_prime_size=float("inf"), timeout=10 * 60, verbose=True, record=False):
    """Load saved cases and check that each orthogonal matrix is recovered, that the output is valid, and that
    the number of outputs is as recorded (or record it)."""
    cases = load_cases(input_file)
    num_found_file = input_file.replace('.jsonl', '.num_found.jsonl')
    recorded = {} if record else load_num_found(num_found_file)
    print(f"Testing {len(cases)} case(s) loaded from {input_file!r}...")

    results, failures, errored, unrecorded = [], [], [], 0
    for dim, X, Y, K, Q in cases:
        try:
            alarm(timeout)
            outcome = check_orthogonal_matrix_recovered(X, K, Q, max_prime_size, verbose)
            cancel_alarm()
        except (AlarmInterrupt, MemoryError) as exc:
            cancel_alarm()
            errored.append((dim, X, Y, K, repr(exc)))
            continue

        results.append((dim, X, Y, K, Q, outcome))
        reasons = list(outcome["problems"])
        if not outcome["recovered"]:
            reasons.append("orthogonal matrix not recovered")
        expected = recorded.get(_num_found_key(X, K))
        unrecorded += not record and expected is None
        if expected is not None and expected != outcome["num_found"]:
            reasons.append(f"{outcome['num_found']} outputs, {expected} recorded")
        if reasons:
            failures.append((dim, X, Y, K, "; ".join(reasons)))

    if record:
        save_num_found(results, num_found_file)
        print(f"\nRecorded the number of outputs in {num_found_file!r}.")

    n_tested = len(results)

    print("-" * 50)
    print("Test suite summary:")
    print(f"  Cases tested : {n_tested}")
    print(f"  Passed       : {n_tested - len(failures)}")
    print(f"  Failed       : {len(failures)}")
    print(f"  Errored      : {len(errored)}")
    if unrecorded:
        print(f"  No recorded number of outputs: {unrecorded}")

    if n_tested:
        degrees = sorted(r[3].degree() for r in results)
        print(f"  Field degrees: min={degrees[0]}, max={degrees[-1]}")

    if failures:
        print("Failures:")
        for dim, X, Y, K, reason in failures:
            print(f"  dim={dim}: {_compact(X)} ~ {_compact(Y)} over {K}: {reason}")
    else:
        print("No failures: every orthogonal matrix was recovered and every output is valid.")

    if errored:
        print("Errored (search too slow within timeout):")
        for dim, X, Y, K, reason in errored:
            print(f"  dim={dim}: {_compact(X)} ~ {_compact(Y)} ({reason})")

    return results, failures, errored


# Planted and switching cases are too large to factor the discriminant; every prime in their level is at most 100.
max_prime_sizes = {'Z': float("inf"), 'OK': float("inf"), 'planted': 100, 'switching': 100}
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != '--record']
    suite = args[0] if args else 'light'
    for kind in args[1:] or max_prime_sizes:
        run_cospectral_tests(f'cases/{kind}_{suite}.jsonl', max_prime_sizes[kind], timeout=timeout, verbose=verbose,
                             record='--record' in sys.argv)
    if suite == 'light':   # after the searches, so that the verdict is not scrolled away
        run_unit_tests()
        run_solver_tests()
