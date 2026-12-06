"""A consistency check of ``search_orthogonal_matrices`` that needs no stored answer, run on the matrices X of the case files.

Subfield restriction. For totally real fields F in K, the ring of integers satisfies O_K ∩ F = O_F. So the outputs
over K whose entries lie in F are exactly the outputs over F, up to signed column permutation (signed permutations
are rational). Checked for every proper subfield F of K, with max_prime_size = inf: with a finite bound, a prime
above it that ramifies in K but not in F would legitimately make the two searches differ. Hence only the Z and OK
families are used.

Usage: ``python run_consistency_tests.py [light|heavy]`` checks ``cases/Z_<suite>`` and ``cases/OK_<suite>``. Missing
files are skipped. See README.md.
"""

import os
import sys

from sage.all import QQ, matrix
from case_files import load_cases
from run_cospectral_tests import _matrix_key, search



def matrices(name):
    """The distinct (X, K) of a case file, in order (none if the file does not exist yet)."""
    path = f'cases/{name}.jsonl'
    if not os.path.exists(path):
        print(f"Skipping missing {path}.")
        return []
    return list({(tuple(X.list()), K): (X, K) for _, X, _, K, _ in load_cases(path)}.values())


def subfield_mismatches(X, K):
    """Proper subfields F of K for which the search over F disagrees with the search over K restricted to F."""
    over_K = search(X, K, verbose=False)
    mismatches = []
    for F, phi, _ in K.subfields():
        if F.degree() == K.degree():
            continue
        image = matrix(QQ, [phi(b).vector() for b in F.power_basis()]).row_space()
        restricted = {_matrix_key(Q) for Q in over_K if all(e.vector() in image for e in Q.list())}
        mapped = {_matrix_key(Q.apply_map(phi)) for Q in search(X, F, verbose=False)}
        if restricted != mapped:
            mismatches.append(f"{F.defining_polynomial()}: {len(mapped)} classes over F, {len(restricted)} over K")
    return mismatches


def run(suite):
    failures = []
    for name in (f'Z_{suite}', f'OK_{suite}'):
        tested = matrices(name)
        for i, (X, K) in enumerate(tested, 1):
            print(f"\rsubfield {name}: {i}/{len(tested)}", end="", flush=True)
            failures += [(X, K, m) for m in subfield_mismatches(X, K)]
        print()
    print("-" * 50)
    print(f"Consistency failures: {len(failures)}")
    for X, K, reason in failures:
        print(f"  subfield: X = {X.rows()} over {K}: {reason}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else 'light')
