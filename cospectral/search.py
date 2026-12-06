"""The search algorithm of Section 5, "Algorithmic search for cospectral mates", of the paper "Finding all cospectral
mates over a number field" (arXiv:2608.12410v1), organized by its Steps 1-3.  The user documentation and the license are in
``__init__.py``.
"""

import textwrap
import time
from collections import namedtuple
from contextlib import contextmanager
from itertools import product as itertools_product

from sage.arith.misc import factor
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix, matrix
from sage.matrix.special import column_matrix, identity_matrix
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.modules.free_quadratic_module_integer_symmetric import IntegralLattice
from sage.parallel.decorate import parallel
from sage.rings.factorint import factor_trial_division
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RR

from . import __version__
from ._arith import field_arith, solve_right

## --------------------------------------------------------------------
## Arbitrary constants
## --------------------------------------------------------------------

# Consecutive tasks after which _dispatch switches from sequential warmup of the cache to parallel: 
_WARMUP_PATIENCE = 5

# Slack factor (slightly above 1) applied in the Step-3 lifting search (_get_max_delta_ball, _filter_candidates) as an additional safety factor for rounding errors:
_TOLERANCE_FACTOR = 1.01

## --------------------------------------------------------------------
## Presentation helpers
## --------------------------------------------------------------------

def _cospectral_banner(description="", version=__version__, box_width=50):
    art = [
        "┌─╴┌─┐┌─┐┌─┐┌─╴┌─╴╶┬╴┌─┐┌─┐╷  ",
        "│  │ │└─┐├─┘├╴ │   │ ├┬┘├─┤│  ",
        "└─╴└─┘└─┘╵  └─╴└─╴ ╵ ╵└╴╵ ╵└─╴",
    ]
    print("┌" + "─" * box_width + "┐")
    for line in art:
        print("│" + line.center(box_width) + "│")
    version_text = f"VERSION {version} "
    print("│" + " " * (box_width - len(version_text) - 1) + version_text + " │")
    print("├" + "─" * box_width + "┤")
    for text_line in (textwrap.wrap(description, width=box_width - 2) if description else [""]):
        print("│ " + text_line.ljust(box_width - 2) + " │")
    print("└" + "─" * box_width + "┘")

@contextmanager
def _time_block(message):
    print(f"{message}.", end="", flush=True)
    start = time.perf_counter()
    yield
    print(f" ({time.perf_counter() - start:.4f} seconds)")

## --------------------------------------------------------------------
## Coercion helpers
## --------------------------------------------------------------------

def _cast_poly(poly, ring):
    "Reduce every coefficient of poly into `ring` and return the polynomial."
    return PolynomialRing(ring, name=poly.variable_name())([ring(c) for c in poly.list()])

## --------------------------------------------------------------------
## Step 1 --- prime and prime-ideal divisors of the discriminant
## --------------------------------------------------------------------

def _get_relevant_primes(M, ramified_primes, max_prime_size):
    """
    Return a dictionary keyed by the prime divisors p of the discriminant that either ramify in K or whose square divides the discriminant. Each value records the characteristic polynomial mod p (charpoly) and whether p^2 divides the discriminant (is_squared).
    """
    ramified_primes = set(ramified_primes)
    charpoly = M.charpoly()
    Delta = charpoly.discriminant()
    if Delta == 0:
        raise ValueError("The characteristic polynomial has repeated roots. The algorithm requires distinct eigenvalues and may not terminate.")
    if max_prime_size == float("inf"):
        valuations = dict(factor(Delta))
    else:
        valuations = {p: e for p, e in factor_trial_division(Delta, int(max_prime_size)) if p <= max_prime_size}
    # A ramified prime may exceed the trial-division bound, so test divisibility directly.
    for p in ramified_primes:
        if p not in valuations and Delta % p == 0:
            valuations[p] = Delta.valuation(p)
    relevant = {}
    for p in sorted(valuations):
        is_squared = valuations[p] >= 2
        if is_squared or p in ramified_primes:
            relevant[p] = {
                "charpoly": charpoly.change_ring(GF(p)),   # = (M mod p).charpoly(), already known
                "is_squared": is_squared,
            }
    return relevant

def _add_prime_ideals(prime_dict, number_field):
    """
    Add, under "ideals", the relevant prime ideals P with P^2 dividing the discriminant, and uniformizers (pi in P, not in P^2)
    under "uniformizers".  Every use of pi is modulo a power of P (eq. (5.6) of arXiv:2608.12410v1), so pi may lie in other prime ideals.
    """
    for p in prime_dict:
        props = prime_dict[p]
        factors_p = number_field.ideal(p).factor()
        relevant = [P for P, e in factors_p if props["is_squared"] or e >= 2]
        props["ideals"] = relevant
        props["uniformizers"] = {P: number_field.uniformizer(P) for P in relevant}

def _get_p(ideal, prime_dict):
    "Return the rational prime p whose recorded ideal list contains the given prime ideal."
    return next(p for p in prime_dict if ideal in prime_dict[p]["ideals"])

## --------------------------------------------------------------------
## Sequential warmup and parallel dispatch
## --------------------------------------------------------------------
##
## Sage's @parallel forks a worker per task, and each worker inherits only a snapshot of the shared arithmetic cache. 
##  Work done inside a worker never enriches the parent's cache.  So _dispatch runs tasks sequentially to warm the cache and switches to @parallel only once the cache has stopped growing. 

def _dispatch(tasks, compute, store, number_field):
    """
    Run `compute(*task)` for every task and hand each result to `store`, always in task order.

    Tasks are visited sequentially to warm the cache of the arithmetic engine of `number_field`.
    Once processing has added nothing to the cache for `_WARMUP_PATIENCE` consecutive tasks, the remainder are dispatched with  @parallel.  
    Parallel completion order is nondeterministic, so results are collected by task index and only then replayed to `store` in the original order. 
    This is to keeps the overall search reproducible.
    """
    arith = field_arith(number_field)
    total = len(tasks)
    done = stable = 0
    split = total
    previous_size = arith.cache_size()
    print()
    for position in range(total):
        store(compute(*tasks[position]))
        done += 1
        print(f"\rProcessed {done}/{total}", end="", flush=True)
        size = arith.cache_size()
        stable = stable + 1 if size == previous_size else 0
        previous_size = size
        if stable >= _WARMUP_PATIENCE:
            split = position + 1
            break
    remaining = tasks[split:]
    if remaining:
        @parallel
        def compute_indexed(index, task):
            return index, compute(*task)
        results = [None] * len(remaining)
        for _, (index, result) in compute_indexed(list(enumerate(remaining))):
            results[index] = result
            done += 1
            print(f"\rProcessed {done}/{total}", end="", flush=True)
        for result in results:               # replay in original task order for reproducibility
            store(result)

## --------------------------------------------------------------------
## Step 2a --- square roots and level-1 vectors
## --------------------------------------------------------------------
def _add_sqrts(prime_dict):
    "For every prime, store the approximate square root Gamma of the characteristic polynomial under 'sqrt'."
    for prime in prime_dict:
        charpoly = prime_dict[prime]["charpoly"]
        Fp_x = PolynomialRing(GF(prime), 'x')
        # A square-free factorization is much cheaper than a full irreducible factorization.
        prime_dict[prime]["sqrt"] = Fp_x.one() * prod(
            q ** (k // 2) for q, k in charpoly.squarefree_decomposition())

def _add_sqrt_kernel(prime_dict, M):
    """For every prime, store Gamma(X) over GF(p) under 'sqrt_matrix' and ker(Gamma(X)) as a matrix with the basis
    as columns under 'sqrt_kernel'."""
    for p in prime_dict:
        sqrt_mat = prime_dict[p]["sqrt"](M.change_ring(GF(p)))
        prime_dict[p]["sqrt_matrix"] = sqrt_mat
        prime_dict[p]["sqrt_kernel"] = sqrt_mat.right_kernel().basis_matrix().transpose()

def _normalize_vector(vec):
    "Scale a vector so that its first unit entry is 1."
    for entry in vec:
        if entry.is_unit():
            return vec / entry
    return vec

def _projective_normalized_vectors(F, d):
    "Enumerate P^{d-1}(F) by representatives whose first nonzero coordinate is 1."
    for first in range(d):
        for tail in itertools_product(F, repeat=d - first - 1):
            yield vector(F, [0] * first + [1] + list(tail))

def _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, M):
    """
    Compute the vectors in ker(Gamma(X)) mod P with isotropic Krylov space, normalized and returned as integral-coordinate tuples.
    """
    arith = field_arith(P.number_field())
    FP = P.residue_field()
    kernel_FP = sqrt_kernel.change_ring(ZZ).change_ring(FP)
    M_FP = M.change_ring(FP)
    dker = kernel_FP.ncols()
    if dker == 0:
        return []
    # The quadrics v^T K^T X^j K v = 0 of eq. (5.3) of arXiv:2608.12410v1, for j < deg(Gamma) since K v lies in ker(Gamma(X)), solved by
    # enumerating P^{d-1}(F_P).  (Sage's rational_points() on the projective subscheme enumerates all of it too.)
    forms = []
    Mpow = identity_matrix(FP, M_FP.nrows())
    for _ in range(deg_sqrt):
        forms.append(kernel_FP.transpose() * Mpow * kernel_FP)
        Mpow = M_FP * Mpow
    raw = [kernel_FP * v for v in _projective_normalized_vectors(FP, dker)
           if all(v.dot_product(A * v) == 0 for A in forms)]
    return [
        tuple(arith.FP_to_coords(x, P) for x in _normalize_vector(w))
        for w in raw
    ]

def _compute_single_iso_contractiv_1(prime, P, sqrt_kernel, deg_sqrt, M):
    "Level-1 isotropic/contractive vectors for a single prime ideal."
    return prime, P, _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, M)

def _add_iso_contractiv_1(prime_dict, M, number_field):
    "For every prime ideal, compute the level-1 isotropic/contractive vectors under 'iso_contractiv_1'."
    tasks = []
    for prime, props in prime_dict.items():
        props["iso_contractiv_1"] = {}
        deg_sqrt = props["sqrt"].degree()
        for P in props["ideals"]:
            tasks.append((prime, P, props["sqrt_kernel"], deg_sqrt, M))

    def store(result):
        prime, P, vectors = result
        prime_dict[prime]["iso_contractiv_1"][P] = vectors

    _dispatch(tasks, _compute_single_iso_contractiv_1, store, number_field)

## --------------------------------------------------------------------
## Step 2b --- minimal polynomials and lifting
## --------------------------------------------------------------------

def _get_minimal_poly(vec, level, prime_ideal, M, min_degree=1):
    """
    Monic polynomial of minimal degree annihilating `vec` modulo P^level.

    The minimal degree is non-decreasing in the level, so `min_degree` (the degree at the
    previous level) lets us pre-build the Krylov sequence and skip doomed low-degree solves.
    """
    number_field = prime_ideal.number_field()
    arith = field_arith(number_field)
    p = prime_ideal.smallest_integer()
    N = int(p ** level)
    M_N = M.change_ring(Zmod(N))
    n = M.nrows()
    ideal = prime_ideal ** level
    Kx = PolynomialRing(number_field, "x")

    W = arith.coords_matrix(vec, N)
    index_unity = next((i for i, x in enumerate(vec) if tuple(x) == arith.one_coords()), None)
    # Pre-build [W, XW, ..., X^(min_degree-1) W] without any solve.
    krylov = [W]
    for _ in range(1, min_degree):
        krylov.append(M_N * krylov[-1])
    current = krylov[-1]

    for degree in range(max(min_degree, 1), n + 1):
        current = M_N * current
        # Degree-1 fast path: if vec[index_unity] = 1 and X vec = c vec, then c = (X vec)[index_unity].
        if degree == 1 and index_unity is not None:
            c_coords = current.row(index_unity)
            if all(arith.in_ideal(row, ideal) for row in (arith.scale(c_coords, W, N) - current).rows()):
                c_K = arith.from_coords(c_coords)
                return Kx([-c_K, number_field(1)])
        # Generic solve: express X^d v as a combination of lower powers (Krylov rows are the coeffs).
        system = [[krylov[j].row(i) for j in range(len(krylov))] for i in range(n)]
        try:
            coeff_coords = arith.solve(system, current, ideal, N)
            coeff_K = [arith.from_coords(c) for c in coeff_coords]
            return Kx([-c for c in coeff_K] + [number_field(1)])
        except ValueError:
            krylov.append(current)
    raise RuntimeError(f"Failed to find a minimal polynomial modulo {prime_ideal}^{level}.")

def _prev_level_min_degree(vec, P, level, properties):
    """
    Lower bound on the minimal-polynomial degree of `vec` modulo P^level. 
    
    Based on parent's degree (recorded during lifting under'min_degree_{level}') is a valid bound; falls back to 1 if unavailable.
    """
    if level <= 1:
        return 1
    hints = properties.get(f"min_degree_{level}", {}).get(P, {})
    if not hints:
        return 1
    arith = field_arith(P.number_field())
    return hints.get(arith.residue_key(vec, P ** level), 1)

def _get_stored_minpoly(vec, P, level, properties):
    """
    Retrieve the stored minimal polynomial for `vec` (a coordinate vector) modulo P^level.
    A lift is congruent to its parent and keeps the normalized entry equal to 1, so modulo P
    every stored vector is exactly its level-1 ancestor, whose key is in the level-1 dictionary.
    """
    arith = field_arith(P.number_field())
    return properties[f"minpoly_{level}"][P][arith.residue_key(vec, P ** level)]

def _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, M, M_FP, sqrt_M_FP):
    """
    Lift `vec` (a coordinate vector) from level e to e+1, raising the level of isotropy and
    contractivity by one, keeping one entry exactly equal to 1. Returns all lifts, possibly none.
    M_FP and sqrt_M_FP are X and Gamma(X) over F_P.
    """
    arith = field_arith(P.number_field())
    FP = P.residue_field()
    e = current_level
    p = int(P.smallest_integer())
    N = p ** (e + 1)
    ideal = P ** (e + 1)

    W = arith.coords_matrix(vec, N)
    n = W.nrows()
    index_unity = next(i for i, x in enumerate(vec) if tuple(x) == arith.one_coords())

    M_N = M.change_ring(Zmod(N))
    deg_level = minpoly_level.degree()
    deg_sum = deg_level + minpoly_1.degree()

    krylov = [W]
    while len(krylov) < max(deg_level + 1, deg_sum):
        krylov.append(M_N * krylov[-1])

    pi_e = uniformizer ** e
    pi_e_coords = arith.coords(pi_e, N)

    def divide_to_FP_batch(numerators):
        "Batch-divide the numerators by pi^e (mod `ideal`), reduce mod p, and map to F_P."
        quotients = arith.divide_many(numerators, pi_e, ideal, N, p)
        return arith.rows_to_FP(matrix(quotients), P)

    # Keep the distinguished unit entry fixed.
    eq_unity = matrix(FP, 1, n, [FP(1) if i == index_unity else FP(0) for i in range(n)])

    # Contractivity: Gamma(X) Q_e(X) delta = -Gamma(X) r.
    eq_contractive = _cast_poly(minpoly_level, FP)(M_FP) * sqrt_M_FP
    r_FP = divide_to_FP_batch(arith.eval_poly_krylov(minpoly_level, krylov, N).rows())
    rhs_contractive = -sqrt_M_FP * r_FP

    # Isotropy: 2 w^T X^j delta = -c_j.  (For p = 2 these rows vanish, leaving the conditions c_j = 0.)
    iso_residue = arith.moments(krylov[0], krylov[:deg_sum], N).columns()
    eq_isotropic = 2 * matrix([arith.rows_to_FP(krylov[j], P) for j in range(deg_sum)])
    rhs_isotropy = -divide_to_FP_batch(iso_residue)
    eqn = eq_contractive.stack(eq_isotropic).stack(eq_unity)
    rhs = vector(FP, rhs_contractive.list() + rhs_isotropy.list() + [FP(0)])
    try:
        particular = solve_right(eqn, rhs)
    except ValueError:
        return []
    kernel = eqn.right_kernel().basis()

    solutions = [sum((c * k for c, k in zip(coeffs, kernel)), particular)
                 for coeffs in itertools_product(FP, repeat=len(kernel))]

    # Assemble omega = w + pi^e delta.  Delta vanishes at index_unity; that entry is reset to the exact coordinates
    # of 1, which reduction modulo N may have changed (they need not be (1, 0, ..., 0)).
    lifts = []
    for sol in solutions:
        delta = matrix(Zmod(N), [arith.FP_to_coords(x, P) for x in sol])
        omega = [tuple(ZZ(x) for x in row) for row in (W + arith.scale(pi_e_coords, delta, N)).rows()]
        omega[index_unity] = arith.one_coords()
        lifts.append(tuple(omega))
    return lifts

def _compute_single_isocon_lift(prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, M, M_FP,
                                sqrt_M_FP):
    "Level-(e+1) lifts of a single vector, tagged with the parent's minimal-polynomial degree."
    lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, M, M_FP, sqrt_M_FP)
    return prime, P, lifts, minpoly_level.degree()

def _add_iso_contractiv(current_level, prime_dict, M, number_field):
    """
    Lift the vectors to raise the isotropy/contractivity level by one, stored under
    iso_contractiv_{level+1}. Each child also records a lower bound on its minimal-polynomial
    degree (the parent's degree) under min_degree_{level+1}, consumed by `_get_minimal_poly`.
    """
    next_level = current_level + 1
    arith = field_arith(number_field)
    tasks = []
    for prime, props in prime_dict.items():
        props[f"iso_contractiv_{next_level}"] = {P: [] for P in props["ideals"]}
        props[f"min_degree_{next_level}"] = {P: {} for P in props["ideals"]}
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            FP = P.residue_field()
            M_FP, sqrt_M_FP = M.change_ring(FP), props["sqrt_matrix"].change_ring(ZZ).change_ring(FP)
            for vec in props[f"iso_contractiv_{current_level}_liftable"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, props)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, M, M_FP,
                              sqrt_M_FP))

    def store(result):
        prime, P, lifts, parent_degree = result
        if not lifts:
            return
        props = prime_dict[prime]
        props[f"iso_contractiv_{next_level}"][P].extend(lifts)
        hint = props[f"min_degree_{next_level}"][P]
        for child in lifts:
            hint[arith.residue_key(child, P ** next_level)] = parent_degree

    _dispatch(tasks, _compute_single_isocon_lift, store, number_field)

## --------------------------------------------------------------------
## Step 2c --- strong isotropy filter, fused with the minimal-polynomial pass
## --------------------------------------------------------------------

def _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M):
    """
    Whether `vec` (a coordinate vector) admits a lift whose Krylov space is isotropic up to level P^(2e), without computing the lifts explicitly.
    """
    arith = field_arith(P.number_field())
    p = P.smallest_integer()
    e = current_level
    N_e, N_2e = int(p ** e), int(p ** (2 * e))
    ideal_e, ideal_2e = P ** e, P ** (2 * e)
    degree = minpoly_level.degree()
    M_N = M.change_ring(Zmod(N_2e))
    krylov = [arith.coords_matrix(vec, N_2e)]
    while len(krylov) < 2 * degree:
        krylov.append(M_N * krylov[-1])
    pi_e = uniformizer ** e
    eqn = [list((2 * krylov[j]).change_ring(ZZ).change_ring(Zmod(N_e)).rows())
           for j in range(2 * degree)]
    iso_residue = arith.moments(krylov[0], krylov[:2 * degree], N_2e).columns()
    quotients = arith.divide_many(iso_residue, pi_e, ideal_2e, N_2e, N_e)
    rhs = [-q for q in quotients]
    return arith.solve_exists(eqn, rhs, ideal_e, N_e)

def _compute_single_minpoly_filter(prime, P, vec, level, M, min_degree, uniformizer):
    "Minimal polynomial and strong-isotropy verdict for a single (coordinate) vector."
    minpoly = _get_minimal_poly(vec, level, P, M, min_degree)
    is_liftable = _is_isoliftable(vec, P, uniformizer, level, minpoly, M)
    return prime, P, vec, field_arith(P.number_field()).residue_key(vec, P ** level), minpoly, is_liftable

def _add_minpolys_and_filter(level, prime_dict, M, number_field):
    """
    Single fused pass over the level-`level` vectors: store a minimal-degree monic annihilator
    under 'minpoly_{level}' and keep those admitting a lift isotropic up to level P^(2*level)
    under 'iso_contractiv_{level}_liftable'. 
    """
    tasks = []
    for prime, props in prime_dict.items():
        props[f"minpoly_{level}"] = {P: {} for P in props["ideals"]}
        props[f"iso_contractiv_{level}_liftable"] = {P: [] for P in props["ideals"]}
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            for vec in props[f"iso_contractiv_{level}"][P]:
                min_degree = _prev_level_min_degree(vec, P, level, props)
                tasks.append((prime, P, vec, level, M, min_degree, uniformizer))
    def store(result):
        prime, P, vec, key, minpoly, is_liftable = result
        prime_dict[prime][f"minpoly_{level}"][P][key] = minpoly
        if is_liftable:
            prime_dict[prime][f"iso_contractiv_{level}_liftable"][P].append(vec)
    _dispatch(tasks, _compute_single_minpoly_filter, store, number_field)

## --------------------------------------------------------------------
## Level-bound bookkeeping
## --------------------------------------------------------------------
def _add_ideal_exponents(prime_dict):
    "Store, under 'exponent', the greatest exponent E_P with which each prime ideal P can occur in the level ideal."
    for p in prime_dict:
        props = prime_dict[p]
        exponents = {}
        for ideal in props['ideals']:
            e = 0
            while True:
                key = f'iso_contractiv_{e + 1}_liftable'
                if key in props and ideal in props[key] and len(props[key][ideal]) > 0:
                    e += 1
                    continue
                exponents[ideal] = e
                break
        props["exponent"] = exponents

def _get_nonzero_exponent_dict(prime_dict):
    "Return the prime ideals with nonzero exponent in the level bound, mapped to their exponents."
    return {
        ideal: prime_dict[p]["exponent"][ideal]
        for p in prime_dict for ideal in prime_dict[p]['ideals']
        if prime_dict[p]["exponent"][ideal] > 0
    }

def _get_level_bound(ideal_to_exponent, number_field):
    "Return the level-bound ideal together with a string describing its factorization pattern."
    level_bound = number_field.unit_ideal()
    parts = []
    for index, (ideal, exponent) in enumerate(ideal_to_exponent.items(), start=1):
        if exponent > 0:
            level_bound *= ideal ** exponent
            parts.append(f"P_{index}^{exponent}" if exponent > 1 else f"P_{index}")
    return level_bound, " * ".join(parts)

## --------------------------------------------------------------------
## Step 3 --- candidate columns and orthogonal matrices
## --------------------------------------------------------------------
def _get_optimal_element(ideal, number_field):
    """
    An element of `ideal` of minimal absolute norm whose valuation at each prime factor matches
    that of `ideal` exactly. 
    """
    # We iterate over ideals J coprime to `ideal`, sorted by norm, until ideal*J is principal. The class group is precomputed to simplify principality checks.
    number_field.class_group(proof=True)
    J_norm = 1
    while True:
        for J in number_field.ideals_of_bdd_norm(J_norm).get(J_norm, []):
            if J.is_coprime(ideal):
                LJ = ideal * J
                if LJ.is_principal():
                    return LJ.gens_reduced()[0], J
        J_norm += 1

def _unit_residue_coords(E, P, arith, N):
    """
    Coordinate vectors (mod N) of the unit residues of O_K/E, i.e. those coprime to P (equivalently nonzero in F_P, since E is a prime power). 
    """
    # Residues are enumerated over the box fundamental domain of the ideal's row HNF.
    box = [row[i] for i, row in enumerate(arith.lattice_reducer(E).H)]
    return [arith.reduce(combo, N) for combo in itertools_product(*map(range, box))
            if not arith.in_ideal(combo, P)]

def _get_CRT_vecs(prime_dict, ideal_to_exponent, helper_ideal, target_ideal, number_field):
    """
    CRT-lift the scalar multiples of the contractive isotropic vectors into residue classes modulo ell*O_K (= target_ideal).
    """
    arith = field_arith(number_field)
    d = arith.degree
    N = int(target_ideal.smallest_integer())
    R = Zmod(N)

    relevant_primes = [P for P in ideal_to_exponent if ideal_to_exponent[P] > 0]
    exponentiated = [P ** ideal_to_exponent[P] for P in relevant_primes]
    # CRT scalar multiples: 1 modulo P^e and 0 modulo the other prime powers and the helper ideal J.
    local_ones_coords = [
        arith.coords(prod(exponentiated[:j] + exponentiated[j + 1:] + [helper_ideal]).element_1_mod(E), N)
        for j, E in enumerate(exponentiated)]
    reducer = arith.lattice_reducer(target_ideal)
    contributions = []
    for P, E, local_one in zip(relevant_primes, exponentiated, local_ones_coords):
        vecs = prime_dict[_get_p(P, prime_dict)][f'iso_contractiv_{ideal_to_exponent[P]}_liftable'][P]
        n = len(vecs[0])
        # The entries of all vectors as the rows of one matrix, multiplied by the CRT scalar.
        entries = arith.scale(local_one, matrix(R, [x for v in vecs for x in v]), N)
        # The vectors were stored up to unit multiples: multiply by every unit of O_K/E.  A dict keyed on the
        # reduced vectors is an insertion-ordered set (deterministic dedup).
        contrib = {}
        for u in _unit_residue_coords(E, P, arith, N):
            rows = [reducer.reduce(int(x) for x in row) for row in arith.scale(u, entries, N).rows()]
            for k in range(0, len(rows), n):
                contrib[tuple(rows[k:k + n])] = None
        contributions.append(list(contrib))
    # Fold contributions across primes, reducing and deduplicating (insertion-ordered) as we go.
    current = contributions[0]
    for nxt in contributions[1:]:
        current = list(dict.fromkeys(
            tuple(reducer.reduce([a[k][t] + b[k][t] for t in range(d)]) for k in range(n))
            for a in current for b in nxt))
    # Collapse each pair {v, -v} (columns are needed only up to sign).
    seen, sign_unique = set(), []
    for v in current:
        if v in seen:
            continue
        neg = tuple(reducer.reduce([-c for c in v[k]]) for k in range(n))
        seen.add(v); seen.add(neg)
        sign_unique.append(v)
    to_K = {x: arith.from_coords(x) for x in {x for v in sign_unique for x in v}}
    return [vector(number_field, [to_K[x] for x in v]) for v in sign_unique]

def _get_closest_vector_cost(ell, number_field, residue_vecs):
    """
    Distance of each residue-class representative to ell*O_K under the ell-twisted trace norm,
    solved as a closest-vector problem via LLL. 
    """
    arith = field_arith(number_field)

    # Trace-form Gram matrix and its LLL reduction (precomputed once).
    gram = arith.trace_gram()
    U_mat = matrix(ZZ, pari(gram).qflllgram())
    U_inv = U_mat.inverse()
    G_LLL = pari(U_mat.transpose() * gram * U_mat)

    # "Divide by ell" in integral-basis coordinates: coords(w/ell) = Dell * coords(w).
    Dell = matrix(QQ, [arith.integral_coords(ell * b) for b in arith.basis]).transpose().inverse()

    residue_to_cost, residue_minimized_rep = {}, {}
    for w in set(e for v in residue_vecs for e in v):
        w_B = Dell * arith.integral_coords(w)            # integral-basis coords of w/ell
        sol_LLL = matrix(ZZ, G_LLL.qfcvp(pari(U_inv * w_B))[2]).columns()[0]
        y = arith.from_coords(U_mat * sol_LLL)            # a closest element of O_K to w/ell
        residue_to_cost[w] = ((w / ell - y) ** 2).trace()
        residue_minimized_rep[w] = w - ell * y
    return residue_to_cost, residue_minimized_rep

def _get_max_delta_ball(vecs, ell, residue_to_cost, number_field):
    "Candidate perturbations in the lattice ell*O_K, from the lookahead radius bound."
    arith = field_arith(number_field)
    r = number_field.degree()

    max_tau = [max(QQ(residue_to_cost[co]) for co in vec) for vec in vecs]
    sum_tau = [sum(QQ(residue_to_cost[co]) for co in vec) for vec in vecs]
    max_radius = _TOLERANCE_FACTOR * max(
        (RR(max_tau[i]).sqrt() + RR(r - sum_tau[i] + max_tau[i]).sqrt())
        for i in range(len(vecs)))

    B = arith.basis
    coordinate_lists = IntegralLattice(arith.trace_gram()).short_vectors((max_radius ** 2).floor() + 1)
    deltas = []
    for lst in coordinate_lists:
        deltas += [sum(ell * co[i] * B[i] for i in range(r)) for co in lst]
    return deltas

# For the lifting search we pre-tabulate the two expensive per-candidate quantities:
#   emb_sq : the squared real embeddings sigma_m(x)^2 (spent-budget constraint),
#   trace  : the tracial cost ((x/ell)^2).trace()    (lookahead constraint).
_Candidate = namedtuple("_Candidate", ["val", "emb_sq", "trace"])

def _filter_candidates(cand_lists, r, ell_emb_sq, minimal_costs):
    """
    Prune candidate values entry-by-entry using the spent-budget constraints (per embedding)
    and the lookahead constraint (tracial norm), iterating until nothing further is pruned.
    """
    cand_lists = [list(ls) for ls in cand_lists]  # candidates are immutable, so shallow copies suffice
    n = len(cand_lists)
    num_emb = len(ell_emb_sq)
    num_candidates = sum(len(ls) for ls in cand_lists)
    new_frozen = True
    while new_frozen:
        new_frozen = False
        frozen = [i for i in range(n) if len(cand_lists[i]) == 1]
        non_frozen = [i for i in range(n) if len(cand_lists[i]) != 1]
        # Spent-budget constraint at each real embedding.
        for m in range(num_emb):
            spent = sum(cand_lists[i][0].emb_sq[m] for i in frozen)
            budget = _TOLERANCE_FACTOR * (ell_emb_sq[m] - spent)
            for i in non_frozen:
                cand_lists[i] = [c for c in cand_lists[i] if c.emb_sq[m] <= budget]
        # Lookahead constraint on the tracial norm.
        spent_tr = sum(cand_lists[i][0].trace for i in frozen)
        minimal_spend = sum(minimal_costs[i] for i in non_frozen)
        for i in non_frozen:
            budget = _TOLERANCE_FACTOR * (r - spent_tr - minimal_spend + minimal_costs[i])
            cand_lists[i] = [c for c in cand_lists[i] if c.trace <= budget]
        if any(len(ls) == 0 for ls in cand_lists):
            return []
        total = sum(len(ls) for ls in cand_lists)
        if total < num_candidates:
            new_frozen = True
            num_candidates = total
    return cand_lists


def _get_lifts_recursive(cand_lists, ell2_K, r, ell_emb_sq, minimal_costs):
    "Recursively pick entries subject to the pruning constraints, keeping those with V^T V = ell^2."
    cand_lists = _filter_candidates(cand_lists, r, ell_emb_sq, minimal_costs)
    if cand_lists == []:
        return []
    if all(len(ls) == 1 for ls in cand_lists):
        vals = [ls[0].val for ls in cand_lists]
        return [vals] if sum(v * v for v in vals) == ell2_K else []
    i_c = next(i for i in range(len(cand_lists)) if len(cand_lists[i]) > 1)
    sols = []
    for c in cand_lists[i_c]:
        branch = cand_lists[:i_c] + [[c]] + cand_lists[i_c + 1:]   # _filter_candidates copies the lists
        sols += _get_lifts_recursive(branch, ell2_K, r, ell_emb_sq, minimal_costs)
    return sols


def _get_lifts(vecs, ell, residue_to_cost, residue_minimized_rep, number_field):
    """
    All lifts to integer vectors V with V^T V = ell^2, up to sign. 
    """
    deltas = _get_max_delta_ball(vecs, ell, residue_to_cost, number_field)
    embeddings = number_field.embeddings(RR)
    r = number_field.degree()
    ell2_K = ell ** 2
    ell_emb_sq = tuple(emb(ell2_K) for emb in embeddings)
    candidate_cache = {}
    def candidates_for(residue):
        cached = candidate_cache.get(residue)
        if cached is None:
            rep = residue_minimized_rep[residue]
            cached = []
            for delta in deltas:
                val = rep + delta
                val_sq = val * val
                cached.append(_Candidate(
                    val,
                    tuple(emb(val_sq) for emb in embeddings),
                    ((val / ell) ** 2).trace(),
                ))
            candidate_cache[residue] = cached
        return cached

    lifts = []
    print()
    for done, vec in enumerate(vecs, start=1):
        # Coordinates 0 mod ell are integer entries of V/ell; since V has nonzero coordinates,
        # these must lift to 0. Only the nonzero coordinates are searched.
        nonzero_indices = [i for i in range(len(vec)) if vec[i] != 0]
        subvec = [vec[i] for i in nonzero_indices]
        cand_lists = [candidates_for(residue) for residue in subvec]
        minimal_costs = [residue_to_cost[residue] for residue in subvec]
        for sol in _get_lifts_recursive(cand_lists, ell2_K, r, ell_emb_sq, minimal_costs):
            V = [0] * len(vec)
            for i, x in zip(nonzero_indices, sol):
                V[i] = x
            lifts.append(vector(number_field, V))
        print(f"\rProcessed {done}/{len(vecs)}", end="", flush=True)
    # Retain unique vectors up to sign.
    seen, reduced_lifts = set(), []
    for V in lifts:
        if tuple(V) not in seen and tuple(-V) not in seen:
            reduced_lifts.append(V)
            seen.add(tuple(V))
    return reduced_lifts

def _get_completable_recursive(previously_chosen, remaining_candidates):
    "Recursively extend an orthogonal set; it completes to a basis iff its active-coordinate count equals its size."
    num_active = len({i for c in previously_chosen for i, x in enumerate(c) if x != 0})
    if num_active > len(previously_chosen) + len(remaining_candidates):
        return []
    completable = [previously_chosen] if previously_chosen and num_active == len(previously_chosen) else []
    for i, column in enumerate(remaining_candidates):
        compatible = [c for c in remaining_candidates[i + 1:] if column.dot_product(c) == 0]
        completable += _get_completable_recursive(previously_chosen + [column], compatible)
    return completable

def _get_completable_subsets(candidate_columns):
    "All subsets of candidate columns completable to an orthogonal matrix by adding standard basis vectors."
    # Sort once at this boundary so the recursion order is fixed.
    candidate_columns = sorted(candidate_columns, key=lambda col: sum(1 for e in col if e != 0), reverse=True)
    return _get_completable_recursive([], candidate_columns)

def _completable_subsets_to_orth(completable_column_sets, number_field):
    "Add standard basis vectors to each column set to form an orthogonal matrix."
    matrices = []
    for col_set in completable_column_sets:
        dim = len(col_set[0])
        inactive = [i for i in range(dim) if all(c[i] == 0 for c in col_set)]
        sub_identity = identity_matrix(number_field, dim).matrix_from_columns(inactive)
        matrices.append(column_matrix(number_field, col_set).augment(sub_identity))
    return matrices

def _filter_conjugacy(M, orthogonal_matrices, number_field):
    "Return the orthogonal matrices Q for which Q^T M Q has entries in the ring of integers."
    return [Q for Q in orthogonal_matrices
            if all(entry.is_integral() for entry in (Q.transpose() * M * Q).list())]

## --------------------------------------------------------------------
## Main driver
## --------------------------------------------------------------------

def search_orthogonal_matrices(M, number_field, max_prime_size=10000):
    """
    Search for orthogonal matrices over the number field whose conjugation action preserves
    integrality of M.

    :param M: A symmetric matrix over Z, assumed to have no repeated eigenvalues.
    :param number_field: A totally real algebraic number field K.
    :param max_prime_size: Bound keeping the search for squared prime divisors of the
        discriminant tractable. A finite value is necessary for large problems. For small problems, one can use float("inf") for exact computation.
    :returns: A list of orthogonal matrices Q with Q^T M Q over O_K. If max_prime_size is large
        enough, this is complete up to signed column permutations.

    Repeated calls with the same field reuse a shared, field-only arithmetic cache.
    """
    _cospectral_banner("Searching orthogonal matrices over number field")
    return _search_orthogonal_matrices(M, number_field, max_prime_size)

def _search_orthogonal_matrices(M, number_field, max_prime_size=10000):
    if not number_field.is_totally_real():
        raise ValueError(f"The number field {number_field} is not totally real.")
    M = Matrix(ZZ, M)
    identity = identity_matrix(number_field, M.ncols())
    print("Progress report".center(70, "-"))
    print()
    print("Input summary:")
    print(f"* Matrix dimension: {M.ncols()}")
    print(f"* Matrix entries range from {min(M.list())} to {max(M.list())}")
    nf_disc = number_field.discriminant()
    print(f"* Field discriminant: {nf_disc}")
    print(f"* Field degree: {number_field.degree()}")
    print(f"* Prime size threshold: {max_prime_size}")
    print()
    # ---- Step 1: squared ideal divisors of the discriminant ----
    print("Step 1: Get squared ideal divisors of discriminant".center(70, "·"))
    print()
    with _time_block("Computing all primes that ramify in the number field"):
        ramified_primes = nf_disc.prime_divisors()
    with _time_block("Computing discriminant prime factorization over Z"):
        prime_dict = _get_relevant_primes(M, ramified_primes, max_prime_size)
    if len(prime_dict) == 0:
        if max_prime_size != float("inf"):
            print("The discriminant is not divisible by any ramified primes or primes squared, for primes below the given threshold.")
        else:
            print("The discriminant is not divisible by any ramified primes or primes squared. There do not exist any non-trivial orthogonal matrices over the given number field with Q^TXQ again integral.")
        return [identity]
    print(f"-> Found {len(prime_dict)} relevant primes, namely p={', '.join(map(str, prime_dict))}")
    with _time_block("Computing prime ideal factorization"):
        _add_prime_ideals(prime_dict, number_field)
    print(f"-> Found a total of {sum(len(v['ideals']) for v in prime_dict.values())} relevant prime ideals. Specifically, {', '.join(str(len(v['ideals'])) for v in prime_dict.values())} relevant ideals above p={', '.join(map(str, prime_dict))}.")
    print()
    print("Square-free sufficient condition is not applicable. Starting search for potential orthogonal matrices.")
    print()
    # ---- Step 2: level bounds ----
    print("Step 2: Level bounds".center(70, "·"))
    print()
    with _time_block("Computing approximate square root of characteristic polynomial"):
        _add_sqrts(prime_dict)
    sqrt_degrees = [prime_dict[p]["sqrt"].degree() for p in prime_dict]
    print(f"-> Found sqrt polynomials with degrees ranging from {min(sqrt_degrees)} to {max(sqrt_degrees)}")
    with _time_block("Computing kernel of square root"):
        _add_sqrt_kernel(prime_dict, M)
    with _time_block("Computing vectors with isotropic and contractive Krylov space of level 1"):
        _add_iso_contractiv_1(prime_dict, M, number_field)
    def _count(key):
        return sum(len(prime_dict[p][key][P]) for p in prime_dict for P in prime_dict[p]['ideals'])
    num_vectors = _count('iso_contractiv_1')
    print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together. (Here and below, vectors are counted up to multiplication by units.)")
    if num_vectors == 0:
        return [identity]
    current_level = 1
    while num_vectors > 0:
        with _time_block(f"Computing minimal polynomials and filtering isotropy at level {current_level}"):
            _add_minpolys_and_filter(current_level, prime_dict, M, number_field)
        minpoly_degrees = [poly.degree() for p in prime_dict
                           for poly_dict in prime_dict[p][f"minpoly_{current_level}"].values()
                           for poly in poly_dict.values()]
        print(f"-> Found polynomials with degrees ranging from {min(minpoly_degrees)} to {max(minpoly_degrees)}")
        num_vectors = _count(f'iso_contractiv_{current_level}_liftable')
        print(f"-> Reduced to {num_vectors} liftable vectors.")
        if num_vectors > 0:
            with _time_block(f"Computing vectors with isotropic and contractive Krylov space of level {current_level + 1}"):
                _add_iso_contractiv(current_level, prime_dict, M, number_field)
            num_vectors = _count(f'iso_contractiv_{current_level + 1}')
            print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together.")
            if num_vectors > 0:
                current_level += 1
        elif current_level == 1:
            return [identity]
    _add_ideal_exponents(prime_dict)
    print()
    ideal_to_exponent = _get_nonzero_exponent_dict(prime_dict)
    level_bound, level_str = _get_level_bound(ideal_to_exponent, number_field)
    print(f"Bound on the level has factorization pattern {level_str} and norm {int(level_bound.absolute_norm())}.")
    print()
    # ---- Step 3: construct orthogonal vectors and matrices ----
    print("Step 3: Construct orthogonal vectors and matrix".center(70, "·"))
    print()
    print("Iterating over exponent sequences for the column vectors.")
    column_candidates = []
    exponent_ranges = [[(P, k) for k in range(e + 1)] for P, e in ideal_to_exponent.items()]
    for paired_seq in itertools_product(*exponent_ranges):
        local = dict(paired_seq)
        if all(k == 0 for k in local.values()):
            continue
        vec_level, level_str = _get_level_bound(local, number_field)
        print()
        print(f"Considering ideal with factorization pattern {level_str} and norm {int(vec_level.absolute_norm())}.")
        with _time_block("Computing suitable element of ideal"):
            ell, helper_ideal = _get_optimal_element(vec_level, number_field)
            ell_ideal = number_field.ideal(ell)
        print(f"-> Found element with norm {int(abs(ell.norm()))}.")
        with _time_block("Construct residue vectors"):
            residue_vecs = _get_CRT_vecs(prime_dict, local, helper_ideal, ell_ideal, number_field)
        with _time_block("Filtering vectors based on tracial norm costs"):
            residue_to_cost, residue_minimized_rep = _get_closest_vector_cost(ell, number_field, residue_vecs)
            filtered_vecs = [vec for vec in residue_vecs
                             if sum(residue_to_cost[co] for co in vec) <= number_field.degree()]
        print(f"-> Reduced from {len(residue_vecs)} to {len(filtered_vecs)} vectors.")
        if filtered_vecs:
            with _time_block("Lifting residue vectors to ring of integers"):
                lifted_vecs = _get_lifts(filtered_vecs, ell, residue_to_cost, residue_minimized_rep, number_field)
            print(f"-> Found {len(lifted_vecs)} lifts.")
            column_candidates += [v / ell for v in lifted_vecs]
    print()
    print(f"Found {len(column_candidates)} non-trivial candidate column vectors.")
    if len(column_candidates) == 0:
        return [identity]
    with _time_block("Composing orthogonal matrices"):
        completable = _get_completable_subsets(column_candidates)
        if len(completable) == 0:
            print("-> No orthogonal matrices could be constructed.")
            return [identity]
        orthogonal_matrices = _filter_conjugacy(
            M, _completable_subsets_to_orth(completable, number_field), number_field)
    print(f"-> Found {len(orthogonal_matrices)} non-trivial orthogonal matrices whose conjugation action lands in the ring of integers.")
    return orthogonal_matrices + [identity]