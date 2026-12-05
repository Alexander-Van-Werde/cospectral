"""Consistency checks of ``search_orthogonal_matrices`` that need no stored answer, run on the matrices X of the case files.

Subfield restriction. For totally real fields F in K, the ring of integers satisfies O_K ∩ F = O_F. So the outputs
over K whose entries lie in F are exactly the outputs over F, up to signed column permutation (signed permutations
are rational). Checked for every proper subfield F of K, with max_prime_size = inf: with a finite bound, a prime
above it that ramifies in K but not in F would legitimately make the two searches differ. Hence only the Z and OK
families are used.

Subscheme route. Step 2b finds the level-1 vectors, i.e. the common zeros v of the quadrics v^T K^T X^j K v for
j < deg Gamma, where K is an n x d basis matrix of the kernel of Gamma(X) modulo P. It does so either by enumerating
P^{d-1}(F_P) or, when that space is large (``_PROJECTIVE_ENUMERATION_THRESHOLD``), as the rational points of a
projective subscheme. With the threshold set to 0, the search always takes the subscheme route and must give the
same output classes.

Usage: ``python run_consistency_tests.py [light|heavy]``. The light suite checks subfields for ``cases/{Z,OK}_light``;
the heavy suite checks subfields for ``cases/{Z,OK}_heavy`` and the subscheme route for the light files and
``cases/{Z,OK}_heavy`` (the other heavy files have expected timeouts, which this script does not handle). Missing files
are skipped. See README.md.
"""

import os
import sys
from contextlib import redirect_stdout

import cospectral
from sage.all import QQ, matrix
from case_files import load_cases
from run_cospectral_tests import _matrix_key, max_prime_sizes, search

checks = {
    'light': [('subfield', 'Z_light'), ('subfield', 'OK_light')],
    # No timeout here, so the subscheme route is not compared on planted_heavy and switching_heavy (expected timeouts).
    'heavy': [('subfield', 'Z_heavy'), ('subfield', 'OK_heavy')]
             + [('subscheme', name) for name in ('Z_light', 'OK_light', 'planted_light', 'switching_light',
                                                 'Z_heavy', 'OK_heavy')],
}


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


def subscheme_mismatch(X, K, max_prime_size):
    """Whether forcing the subscheme route changes the output classes."""
    default = sorted(map(_matrix_key, search(X, K, max_prime_size, verbose=False)))
    threshold, cospectral._PROJECTIVE_ENUMERATION_THRESHOLD = cospectral._PROJECTIVE_ENUMERATION_THRESHOLD, 0
    try:
        with open(os.devnull, 'w') as devnull, redirect_stdout(devnull):
            forced = cospectral.search_orthogonal_matrices(X, K, max_prime_size)
    finally:
        cospectral._PROJECTIVE_ENUMERATION_THRESHOLD = threshold
    return default != sorted(map(_matrix_key, forced))


def run(suite):
    failures = []
    for check, name in checks[suite]:
        tested = matrices(name)
        for i, (X, K) in enumerate(tested, 1):
            print(f"\r{check} {name}: {i}/{len(tested)}", end="", flush=True)
            if check == 'subfield':
                failures += [(check, X, K, m) for m in subfield_mismatches(X, K)]
            elif subscheme_mismatch(X, K, max_prime_sizes[name.split('_')[0]]):
                failures.append((check, X, K, "output changes with the subscheme route"))
        print()
    print("-" * 50)
    print(f"Consistency failures: {len(failures)}")
    for check, X, K, reason in failures:
        print(f"  {check}: X = {X.rows()} over {K}: {reason}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else 'light')
