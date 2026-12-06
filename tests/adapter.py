"""The interface between the unit tests and the internals of ``cospectral/search.py``.

The unit tests check the intermediate objects of the algorithm, as described in the paper, rather than the functions
that currently compute them. This is the only test file that calls private functions of ``cospectral/search.py``: it runs
the steps of the search and returns their results in plain terms (vectors over the ring of integers O_K, polynomials,
ideals). A rewrite of ``cospectral/search.py`` that keeps the algorithm should only require changes here.

Notation, for a prime ideal P of O_K with P^2 dividing the discriminant of X, the approximate square root Gamma of
the characteristic polynomial of X modulo P, and the Krylov space K_X(w), the O_K-span of w, Xw, ..., X^(n-1) w:

* W(P, e): the vectors w over O_K, not zero modulo P, for which K_X(w) is Gamma-contractive and isotropic modulo P^e,
  taken modulo P^e and up to multiplication by units;
* WW(P, e): the vectors of W(P, e) that are congruent modulo P^e to some w' with K_X(w') isotropic modulo P^(2e);
* E(P): the largest e for which WW(P, e) is not empty (0 if WW(P, 1) is empty).

Vectors are tuples of elements of K (with entries in O_K). A vector modulo P^e is *normalized* if its first entry
that is not in P equals 1; W(P, e) and WW(P, e) are represented by normalized vectors, one per unit multiple.
"""

import os
from contextlib import contextmanager, redirect_stdout
from itertools import product

from cospectral import search as C
from sage.all import ZZ, identity_matrix, matrix


@contextmanager
def _quiet():
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull):
        yield


class Search:
    """The search for (X, K, max_prime_size), run step by step and exposing the objects of each step.

    Steps 1 and 2 (prime ideals, the sets W and WW, the exponents E) run on construction; Step 3 runs on the first
    call of ``step3``.
    """

    def __init__(self, X, K, max_prime_size=float("inf")):
        self.X, self.K = matrix(ZZ, X), K
        self._arith = C.field_arith(K)
        self._step3 = None
        with _quiet():
            pd = C._get_relevant_primes(self.X, K.discriminant().prime_divisors(), max_prime_size)
            self._pd = pd
            if not pd:
                return
            C._add_prime_ideals(pd, K)
            C._add_sqrts(pd)
            C._add_sqrt_kernel(pd, self.X)
            C._add_iso_contractiv_1(pd, self.X, K)
            nonempty = lambda key: any(pd[p][key][P] for p in pd for P in pd[p]['ideals'])
            e = 1
            while True:
                C._add_minpolys_and_filter(e, pd, self.X, K)
                if not nonempty(f'iso_contractiv_{e}_liftable'):
                    break
                C._add_iso_contractiv(e, pd, self.X, K)
                if not nonempty(f'iso_contractiv_{e + 1}'):
                    break
                e += 1
            C._add_ideal_exponents(pd)

    # --- conversions -----------------------------------------------------------------------------------------
    def _to_K(self, vec):
        return tuple(self._arith.from_coords(c) for c in vec)

    def _to_code(self, w):
        return tuple(tuple(ZZ(c) for c in self._arith.integral_coords(x)) for x in w)

    def _props(self, P):
        return self._pd[C._get_p(P, self._pd)]

    # --- Steps 1 and 2 -----------------------------------------------------------------------------------------
    def prime_ideals(self):
        "The prime ideals P with P^2 dividing the discriminant of X (above primes up to max_prime_size or ramified)."
        return [P for p in self._pd for P in self._pd[p]['ideals']]

    def stored(self, P, e):
        """The vectors of W(P, e) that the search keeps: all of W(P, 1) for e = 1, and for e >= 2 the vectors of
        W(P, e) that reduce modulo P^(e-1) to a vector of WW(P, e-1). Empty beyond the last level computed."""
        return [self._to_K(v) for v in self._props(P).get(f'iso_contractiv_{e}', {}).get(P, [])]

    def WW(self, P, e):
        "WW(P, e), empty beyond the last level computed."
        return [self._to_K(v) for v in self._props(P).get(f'iso_contractiv_{e}_liftable', {}).get(P, [])]

    def exponent(self, P):
        "E(P)."
        return self._props(P)['exponent'][P]

    # --- single functions of Step 2 (w normalized modulo P^e) ---------------------------------------------------
    def level1(self, P):
        "W(P, 1), computed afresh."
        props = self._props(P)
        vectors = C._level1_vectors_for_prime_ideal(P, props['sqrt_kernel'], props['sqrt'].degree(), self.X)
        return [self._to_K(v) for v in vectors]

    def minimal_polynomial(self, P, e, w, min_degree=1):
        """A monic polynomial Q of least degree with Q(X) w = 0 modulo P^e, given that the least degree is at least
        ``min_degree``."""
        return C._get_minimal_poly(self._to_code(w), e, P, self.X, min_degree)

    def lifts(self, P, e, w):
        "The normalized vectors of W(P, e + 1) that are congruent to w modulo P^e, for w in W(P, e)."
        vec = self._to_code(w)
        minpoly_e = C._get_minimal_poly(vec, e, P, self.X)
        minpoly_1 = C._get_minimal_poly(vec, 1, P, self.X)
        uniformizer = self._props(P)['uniformizers'][P]
        FP = P.residue_field()
        M_FP, sqrt_M_FP = self.X.change_ring(FP), self._props(P)['sqrt_matrix'].change_ring(ZZ).change_ring(FP)
        return [self._to_K(v) for v in C._get_isocon_lifts(vec, P, uniformizer, e, minpoly_e, minpoly_1, self.X, M_FP,
                                                            sqrt_M_FP)]

    def is_in_WW(self, P, e, w):
        "Whether w, a vector of W(P, e), lies in WW(P, e)."
        vec = self._to_code(w)
        minpoly_e = C._get_minimal_poly(vec, e, P, self.X)
        return C._is_isoliftable(vec, P, self._props(P)['uniformizers'][P], e, minpoly_e, self.X)

    # --- Step 3 ------------------------------------------------------------------------------------------------
    def step3(self):
        """Step 3, as a dictionary with
        * 'sequences': for each nonzero exponent sequence (e_P), a dictionary with the exponents ('exponents',
          keyed by the prime ideals with E(P) > 0), the element ell and the ideal J with ell O_K = prod P^(e_P) * J,
          the candidate residue vectors modulo ell ('residues'), those passing the tracial-norm filter
          ('filtered'), and the vectors V over O_K lifting them with V^T V = ell^2 ('lifts', up to sign);
        * 'columns': the candidate columns V / ell;
        * 'completable': the sets of candidate columns that complete to an orthogonal matrix with standard basis
          vectors;
        * 'output': the orthogonal matrices Q with Q^T X Q over O_K, up to signed permutation of the columns.
        """
        if self._step3 is None:
            with _quiet():
                self._step3 = self._run_step3()
        return self._step3

    def _run_step3(self):
        K = self.K
        identity = identity_matrix(K, self.X.nrows())
        exponents = C._get_nonzero_exponent_dict(self._pd) if self._pd else {}
        sequences, columns = [], []
        for seq in product(*[range(E + 1) for E in exponents.values()]):
            if not any(seq):
                continue
            local = dict(zip(exponents, seq))
            ell, J = C._get_optimal_element(C._get_level_bound(local, K)[0], K)
            residues = C._get_CRT_vecs(self._pd, local, J, K.ideal(ell), K)
            filtered, lifts = lift_residue_vectors(K, ell, residues)
            sequences.append({'exponents': local, 'ell': ell, 'J': J, 'residues': residues,
                              'filtered': filtered, 'lifts': lifts})
            columns += [V / ell for V in lifts]
        completable = completable_subsets(columns)
        output = C._filter_conjugacy(self.X, [complete(S, K) for S in completable], K) + [identity]
        return {'sequences': sequences, 'columns': columns, 'completable': completable, 'output': output}


# --- single functions of Step 3, independent of X ---------------------------------------------------------------
def closest_vector_costs(K, ell, residues):
    """For each entry w of the residue vectors: the minimum tau(w) of Tr(((w - x) / ell)^2) over x in ell O_K, and a
    representative w - x attaining it. Returns two dictionaries keyed by the entries."""
    return C._get_closest_vector_cost(ell, K, residues)


def delta_ball(K, ell, residues):
    "The perturbations x in ell O_K that the lifting search of Step 3b considers."
    costs, _ = C._get_closest_vector_cost(ell, K, residues)
    return C._get_max_delta_ball(residues, ell, costs, K)


def lift_residue_vectors(K, ell, residues):
    """The residue vectors W modulo ell passing the filter sum_i tau(W_i) <= [K:Q], and all V
    over O_K with V = W modulo ell for one of them and V^T V = ell^2, up to sign."""
    costs, reps = C._get_closest_vector_cost(ell, K, residues)
    filtered = [W for W in residues if sum(costs[x] for x in W) <= K.degree()]
    if not filtered:
        return filtered, []
    with _quiet():
        return filtered, C._get_lifts(filtered, ell, costs, reps, K)


def completable_subsets(columns):
    """The sets of the given (pairwise distinct up to sign) unit vectors that are pairwise orthogonal and complete to
    an orthogonal matrix by adding standard basis vectors, each set once, as lists."""
    return C._get_completable_subsets(columns) if columns else []


def complete(columns, K):
    "The orthogonal matrix formed by the given columns and the standard basis vectors that complete them."
    return C._completable_subsets_to_orth([columns], K)[0]
