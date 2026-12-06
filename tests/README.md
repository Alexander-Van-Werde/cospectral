# Tests

To check that `COSPECTRAL` works with your SageMath installation, run from this directory:

```bash
PYTHONPATH=.. sage -python run_cospectral_tests.py
```
Alternatively, if you have a Python installation where `import sage.all` works: 
```bash
PYTHONPATH=.. python run_cospectral_tests.py
```

This checks if the algorithm returns correct outputs on 134 precomputed examples, and runs checks on its intermediate steps and on some specific internal functions. It takes about two and a half minutes and should end with

```
No failures: every orthogonal matrix was recovered and every output is valid.
Unit tests: ok
Linear solvers: ok
```

The rest of this file describes the tests in more detail. The construction of each family of cases is documented in
the docstring of its generator.

## What a test checks

`cospectral.search_orthogonal_matrices(X, K, max_prime_size)` should return, for a symmetric integer matrix X with simple spectrum and a totally real number field K, all orthogonal matrices Q over K with QᵀXQ over the ring of
integers O_K, up to signed permutation of the columns.  (If `max_prime_size` is finite, then all such Q whose level involves only primes up to that bound).

Every test case is a tuple (X, Y, K, Q) with Q orthogonal over K and QᵀXQ = Y over O_K. A case **passes** if the search on (X, K) finds Q, its whole output is valid (orthogonal matrices Q with QᵀXQ over O_K, no two equal up to signed column permutation, the identity class exactly once), and the number of outputs equals the number precomputed in `cases/<family>_<suite>.num_found.jsonl`. (Those numbers were produced by `COSPECTRAL` itself, and only serve to guard
against regressions.) A case is **errored** if the search exceeds the runner's timeout.

## Families of cases

No code from the `cospectral` package is used to generate the cases.

- **Z** (`generate_test_cases.py`): all cospectral pairs of small symmetric integer matrices (n ≤ 4), with Q over the
  smallest field that relates them.
- **OK** (`generate_OK_test_cases.py`): for a fixed field K and small X (n = 2, 3), all symmetric Y over O_K, not over
  Z, that are cospectral to X, with all their orthogonal matrices Q. Validated by `validate_OK_enumeration.py`.
- **Planted** (`generate_planted_test_cases.py`): n = 4 to 20, with a planted product of Householder reflections Q₀
  over fields of degree up to 6. Only Q₀ is checked to be found.
- **Switching** (`generate_switching_test_cases.py`): n = 40 to 70, random graphs with loops or integer matrices with
  planted small switchings Q = diag(R, I) (Godsil–McKay, Wang–Qiu–Hu, Hadamard).

The planted and switching searches use `max_prime_size = 100`, the others `inf`.

## Suites and case files

| Suite | Z | OK | planted | switching | Time |
|---|---|---|---|---|---|
| light (`cases/*_light.jsonl`) | 10 | 103 | 12 | 9 | about 2.5 min |
| heavy (`cases/*_heavy.jsonl`) | 704 | 746 | 72 | 64 | about 40 min |

Times measured with SageMath 10.10 on a 4-core machine; the search runs in parallel where it can.

- `Z_light`: 10 pairs for n = 3 with Σ_{i,j} X_ij² ≤ 25.
- `Z_all` holds everything `generate_test_cases.py` produced (1502 cases): all pairs for n = 2 with
  Σ_{i≤j} X_ij² ≤ 100 and for n = 3 with Σ_{i≤j} X_ij² ≤ 25, and some pairs for n = 4 with bound 10.
- The heavy Z, planted and switching files are the generated cases whose search finished within 60 s (Z) or 3 min
  (planted, switching). Regenerating a planted or switching file gives all generated cases, not this selection.

## Other checks

- `run_consistency_tests.py` checks a property that needs no stored answer: the outputs over K with entries in a
  subfield F are exactly the outputs over F. Its light suite takes under a minute.
- `run_unit_tests.py` checks the intermediate steps of the search, as described in the paper. For every case of the
  light suite, each column of Q must show up where the theory says: among the prime ideals of Step 1, in the sets of
  vectors of Step 2 up to the right level, and among the residue vectors, lifts and completable sets of Step 3. On
  small examples, the results of Steps 2 and 3 must agree with a brute-force computation from the definitions
  (`brute_force.py`). The steps are reached through `adapter.py`, the only test file that depends on the internals of
  `cospectral/search.py`. It runs at the end of the light suite; with `heavy`, the witness checks use the heavy case files
  (about as long as the heavy suite).
- `run_solver_tests.py` checks the linear solvers of `cospectral/_arith.py` directly, on systems
  just above the sizes at which SageMath 10.10 switches matrix implementation (see its docstring). It runs at the end
  of the light suite.

## Running

From this directory, with `python` the Python of your SageMath installation:

```bash
PYTHONPATH=.. python run_cospectral_tests.py                 # light suite
PYTHONPATH=.. python run_cospectral_tests.py heavy           # heavy suite (does not repeat the light cases)
PYTHONPATH=.. python run_cospectral_tests.py heavy planted   # only the given families (Z, OK, planted, switching)
PYTHONPATH=.. python run_cospectral_tests.py heavy planted --record   # (re)write the recorded numbers of outputs
PYTHONPATH=.. python run_unit_tests.py [heavy] [witness] [step2] [step3]   # checks of the intermediate steps only
PYTHONPATH=.. python run_solver_tests.py                     # solver checks only
PYTHONPATH=.. python run_consistency_tests.py [heavy]        # consistency checks
python generate_test_cases.py                                # regenerate cases/Z_all.jsonl (4 h)
python generate_OK_test_cases.py [light|heavy]               # regenerate cases/OK_<suite>.jsonl
python generate_planted_test_cases.py [light|heavy]          # regenerate cases/planted_<suite>.jsonl
python generate_switching_test_cases.py [light|heavy]        # regenerate cases/switching_<suite>.jsonl
python validate_OK_enumeration.py                            # a few minutes
```

## File format

JSON Lines, one case per line:

```json
{"field": "y^2 - 2", "X": [[0, 1, 0], ...], "Y": [["a", "1", "0"], ...], "Q": [["1/2*a", ...], ...]}
```

`field` is the defining polynomial of K in `y`; entries of Y and Q are polynomials in the generator `a` of
K = Q[y]/(field). `case_files.load_cases` checks QᵀQ = I and QᵀXQ = Y on loading.
