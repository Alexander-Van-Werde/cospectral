"""Algorithms for the cospectrality of integer matrices. Version 0.0.4.

Main method
-----------
The function ```search_orthogonal_matrices'' can search all orthogonal matrices with entries in a given totally real number field such that the conjugation action on a given integer matrix lands in the ring of integers of the number field.

Reference
---------
The algorithm was developed in the paper ``Finding all cospectral mates over a number field'' by Alexander Van Werde. 

It you refer to this module, then it is recommended to mention the version number to enable reproducibility of your results. 
 

SageMath dependency
------------
The code is built on top of SageMath (https://www.sagemath.org/), which is free open source software licensed under the GPL license.  
SageMath has to be installed separately to use the package.  

The code has been tested with SageMath 10.8, 10.9 and 10.10.
Tests to check if the module is working correctly can be found at https://github.com/Alexander-Van-Werde/cospectral. 

Example
------ 
>>> import cospectral
>>> from sage.all import * 
>>> A =  Matrix(ZZ, [[0, 0, 0, 0],
                     [0, 0, 1, 1],
                     [0, 1, 1, 0], 
                     [0, 1, 0, 1]]) 
>>> y = PolynomialRing(QQ, 'y').gen()
>>> QQ_asnf = NumberField(y, names='a')
>>> rational_conjugacies = cospectral.search_orthogonal_matrices(A, QQ_asnf, max_prime_size=float("inf")) 
>>> rational_cospectral_mates = [Orth.transpose() * A * Orth for Orth in rational_conjugacies]
>>> print(f"Integer matrices rationally cospectral to the given matrix: {rational_cospectral_mates}")
Integer matrices rationally cospectral to the given matrix: 
[0 1 1 0]
[1 1 0 0]
[1 0 1 0]
[0 0 0 0] 

[0 0 0 0]
[0 0 1 1]
[0 1 1 0]
[0 1 0 1]
>>> # Note that these matrices correspond to isomorphic graphs. It turns out that the graph is cospectral to itself over the rational numbers through a non-trivial orthogonal matrix, but no non-isomorphic cospectral mate was found. Let's try a bigger field. 
>>> Qsqrt2 = NumberField(y**2-2, names='a')
>>> Qsqrt2_conjugacies = cospectral.search_orthogonal_matrices(A, Qsqrt2, max_prime_size=float("inf")) 
>>> Qsqrt2_cospectral_mates = [Orth.transpose() * A * Orth for Orth in Qsqrt2_conjugacies]
>>> print(f"Number of Z[sqrt(2)] matrices cospectral over Q(sqrt(2)): {len(Qsqrt2_cospectral_mates)}")
Number of Z[sqrt(2)] matrices cospectral over Q(sqrt(2)): 6
>>> # We find some additional mates, but these may not all have entries in the rational integers ZZ.  
>>> Qsqrt2_cospectral_mates_integer_entries = [M for M in Qsqrt2_cospectral_mates if all(e.is_rational() and e.is_integral() for e in M.list())]
>>> print(f"Number of ZZ matrices cospectral over Q(sqrt(2)): {len(Qsqrt2_cospectral_mates_integer_entries)}")
Number of ZZ matrices cospectral over Q(sqrt(2)): 4
>>> for mate in Qsqrt2_cospectral_mates_integer_entries:
...     print(mate, "\n")
[0 0 1 0]
[0 0 1 0]
[1 1 1 0]
[0 0 0 1] 

[0 1 1 0]
[1 1 0 0]
[1 0 1 0]
[0 0 0 0] 

[ 1  0  1 -1]
[ 0  1  0  0]
[ 1  0  0  0]
[-1  0  0  0] 

[0 0 0 0]
[0 0 1 1]
[0 1 1 0]
[0 1 0 1] 
>>> # The first matrix in this printout yields a non-isomorphic cospectral mate!   

Contact
-----
Bug reports or other questions are welcome. Contact information can be found at https://alexandervanwerde.be/  

License
------
This code is subject to the terms of the Mozilla Public License, v. 2.0. 
If a copy of the MPL was not distributed with this file, you can obtain one at https://mozilla.org/MPL/2.0/
""" 

import copy as pycopy
import textwrap
import time
from collections import namedtuple
from contextlib import contextmanager
from itertools import product as itertools_product

from sage.arith.misc import factor
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix, matrix
from sage.matrix.special import (block_diagonal_matrix, block_matrix,
                                 column_matrix, identity_matrix)
from sage.misc.cachefunc import cached_method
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
from sage.schemes.projective.projective_space import ProjectiveSpace

__all__ = ["search_orthogonal_matrices"]
__version__ = "0.0.4"

## --------------------------------------------------------------------
## Arbitrary constants
## --------------------------------------------------------------------

# Consecutive tasks after which _dispatch switches from sequential warmup of the cache to parallel: 
_WARMUP_PATIENCE = 5

# Used in _level1_vectors_for_prime_ideal to decide when to build a subscheme rather than enumerating representatives:
_PROJECTIVE_ENUMERATION_THRESHOLD = 100000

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

class _NotDivisible(Exception):
    "Raised when a modular division has no solution modulo the given ideal."

def _to_OK(x, number_field):
    "Coerce x into the maximal order O_K, lifting from a residue ring if necessary."
    OK = number_field.maximal_order()
    return OK(x.lift()) if hasattr(x, 'lift') else OK(number_field(x))

def _cast_poly(poly, ring):
    "Reduce every coefficient of poly into `ring` and return the polynomial."
    return PolynomialRing(ring, name=poly.variable_name())([ring(c) for c in poly.list()])

# SageMath 10.10 corrupts matrices over Z/N derived from large FLINT matrices (as built by block_matrix and stack).
# Its solve_right then rejects valid solutions over a prime field. The following function is a patch for this;
# tests/run_solver_tests.py checks that the solvers behave correctly.
def _solve_right(A, b):
    "A solution x of A x = b for a vector b; raises ValueError if there is none."
    x = A.solve_right(b, check=False)   # check=False skips Sage's faulty test of A x == b
    if not (A * x - b).is_zero():
        raise ValueError("matrix equation has no solution")
    return x

def _fraction_to_OK_mod_ideal(value, ideal, number_field):
    """
    Given value in K whose denominator is invertible modulo `ideal`, return an O_K representative of its residue class. (Intended to be used as a slow fallback.)
    """
    OK = number_field.maximal_order()
    value_K = number_field(value)
    try:
        return OK(value_K)
    except (TypeError, ValueError):
        pass
    den_ideal = number_field.ideal(value_K).denominator()
    if den_ideal + ideal != number_field.ideal(1):
        raise _NotDivisible(f"{value_K} not integral at {ideal}")
    return OK(den_ideal.element_1_mod(ideal) * value_K)

def _finite_field_prime_coords(x, Fp):
    "Coordinates of a residue-field element x over its prime subfield GF(p)."
    for attr in ("vector", "_vector_"):
        try:
            return vector(Fp, list(getattr(x, attr)()))
        except (AttributeError, TypeError):
            pass
    return vector(Fp, [Fp(x)])

## --------------------------------------------------------------------
## Step 1 --- prime and prime-ideal divisors of the discriminant
## --------------------------------------------------------------------

def _get_relevant_primes(M, ramified_primes, max_prime_size):
    """
    Return a dictionary keyed by the prime divisors p of the discriminant that either ramify in K or whose square divides the discriminant. Each value records the characteristic polynomial mod p (charpoly), whether p^2 divides the discriminant (is_squared), and whether p ramifies (is_ramified).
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
                "is_squared": bool(is_squared),
                "is_ramified": p in ramified_primes,
            }
    return relevant

# Uniformizers are used in the second phase of the algorithm. 
# It is convenient to make a uniformizer for P a unit at the other prime ideals over the same prime.
# This is what "safe" refers to.
def _get_safe_uniformizer(P, prime_ideals):
    "Return a uniformizer for P that is a unit at the other prime ideals over the same rational prime."
    pi_local = next(g for g in P.gens() if g not in P ** 2)
    others = [Q for Q in prime_ideals if Q != P]
    if not others:
        return pi_local
    J = prod(others)
    one_mod = J.element_1_mod(P ** 2)
    # Reducing this modulo P^2 or J verifies the desired "safe" properties.
    return pi_local * one_mod + (1 - one_mod)

def _add_prime_ideals(prime_dict, number_field):
    """
    Add, under "ideals", the relevant prime ideals P with P^2 dividing the discriminant, and the corresponding safe uniformizers under "uniformizers".
    """
    for p in prime_dict:
        props = prime_dict[p]
        factors_p = number_field.ideal(p).factor()
        ideals_above_p = [P for P, _ in factors_p]
        if props["is_squared"]:
            relevant = ideals_above_p
        else:
            relevant = [P for P, e in factors_p if e >= 2]
        props["ideals"] = list(relevant)
        props["uniformizers"] = {P: _get_safe_uniformizer(P, ideals_above_p) for P in relevant}

def _get_p(ideal, prime_dict):
    "Return the rational prime p whose recorded ideal list contains the given prime ideal."
    return next(p for p in prime_dict if ideal in prime_dict[p]["ideals"])

def _compute_ideal_column_hnf(ideal):
    "Matrix over ZZ whose columns form the Hermite normal form basis of `ideal` (in integral-basis coordinates)."
    OK = ideal.number_field().maximal_order()
    rows = [[ZZ(c) for c in OK.coordinates(b)] for b in ideal.integral_basis()]
    return Matrix(ZZ, rows).hermite_form().transpose()

## --------------------------------------------------------------------
## Fast lattice reduction
## --------------------------------------------------------------------

class _LatticeReducer:
    """
    Fast reduction of integer coordinate vectors modulo a full-rank lattice via its row HNF.
    """
    def __init__(self, basis_rows):
        H = matrix(ZZ, [list(r) for r in basis_rows]).hermite_form()
        self.d = H.ncols()
        self.H = [[int(H[i, j]) for j in range(self.d)] for i in range(H.nrows())]

    def reduce(self, v):
        "Canonical representative of v in the fundamental domain of the lattice."
        v = list(v)
        for i, Hi in enumerate(self.H):
            q = v[i] // Hi[i]
            v[i:] = [x - q * h for x, h in zip(v[i:], Hi[i:])]
        return tuple(v)

## --------------------------------------------------------------------
## Fast arithmetic in O_K / N O_K   (used to speed up Step 2)
## --------------------------------------------------------------------

# SageMath's generic quotient rings are slow for the operations in Step 2.  
# A significant speedup was enabled by instead representing elements of O_K/N by their integral-basis coordinate vectors over Zmod(N) and implementing the ring and linear-algebra operations directly.
#
# The engine is divided in three parts sharing one instance and its caches: 
# * _OKArithCore: coordinate/ring arithmetic, 
# * _OKArithSolver: ideal-lattice solving, and  
# * _OKArithResidue:  residue-field maps plus canonical keys.
# These combined in _OKArith.  They are not meant to be instantiated on their own.  

class _OKArithCore:
    "Coordinate and ring arithmetic in O_K / N O_K.  Not standalone; use _OKArith."
    def __init__(self, number_field):
        self.K = number_field
        self.OK = number_field.maximal_order()
        self.basis = self.OK.basis()
        self.degree = self.OK.rank()
        # Field-only hand-managed caches (pure functions of K; persist for the session).
        self._left_mult = {}
        self._ideal_hnf_cache = {}
        self._aux_block_cache = {}
        self._lattice_reducer_cache = {}
        self._fp_images_cache = {}
        self._fp_section_cache = {}
        self._quotient_module_cache = {}

    @staticmethod
    def _zmod(N):
        "Coefficient ring Zmod(N) for integral-basis coordinates (this is NOT O_K / N O_K itself)."
        return Zmod(int(N))

    @staticmethod
    def _lift(x):
        if hasattr(x, "lift"):
            return ZZ(x.lift())
        try:
            return ZZ(x)
        except (TypeError, ValueError) as e:
            raise TypeError(
                f"_OKArith expected an integral-basis coordinate, got {x!r} ({type(x).__name__}); "
                f"convert it first with arith.coords(x, N).") from e

    # --- coordinate <-> element conversions ---------------------------------
    def coords_matrix(self, stored_vec, N):
        "A stored vector of coordinate tuples as one n x d Zmod(N) matrix (row i = component i)."
        return matrix(self._zmod(N), [list(c) for c in stored_vec])

    def reduce(self, coords, N):
        "Reduce a coordinate vector modulo N."
        return vector(self._zmod(N), [self._lift(c) for c in coords])

    def integral_coords(self, x):
        "Exact integral-basis coordinates (over ZZ) of x, coerced into O_K."
        return vector(ZZ, [ZZ(c) for c in self.OK.coordinates(_to_OK(x, self.K))])

    def coords(self, x, N):
        "Integral-basis coordinates of x (coerced into O_K), reduced modulo N."
        return self.integral_coords(x).change_ring(self._zmod(N))

    @cached_method
    def one_coords(self):
        "Integral-basis coordinates (over ZZ) of the unit 1 in O_K (a ZZ-basis, so this is exact)."
        return tuple(ZZ(c) for c in self.integral_coords(self.OK(1)))

    def from_coords(self, coords):
        "Reconstruct the O_K element from an integral-basis coordinate vector."
        return sum((self._lift(c) * b for c, b in zip(coords, self.basis)), self.OK(0))

    # --- ring multiplication ------------------------------------------------
    @cached_method
    def _structure_matrix_ZZ(self):
        """Cached d^2 x d integer structure matrix of the integral basis.

        Column i holds the row-major flattening of the matrix whose column j is
        coords(b_i * b_j); contracting against coords(a) then yields vec(L(a)).
        """
        d = self.degree
        B = self.basis
        S = matrix(ZZ, d * d, d)
        for i in range(d):
            C_i = column_matrix(
                ZZ,
                [vector(ZZ, [ZZ(c) for c in self.OK.coordinates(B[i] * B[j])])
                 for j in range(d)])
            S.set_column(i, C_i.list())
        S.set_immutable()
        return S

    @cached_method
    def _structure_matrix(self, N):
        "Cached structure matrix reduced modulo N (field-only, persists like its ZZ tensor)."
        S = self._structure_matrix_ZZ().change_ring(self._zmod(N))
        S.set_immutable()
        return S

    def left_mult(self, a_coords, N):
        """Cached matrix over Zmod(N) for left multiplication by the element with coords a_coords.

        The regular representation is recovered as a single matrix-vector product against the
        structure matrix rather than a basis-pair loop.
        """
        N = int(N)
        # Canonical integer key (keeping _lift as the coordinate-vs-element guard); the Sage-vector
        # build is deferred to the miss branch.
        key = (N, tuple(self._lift(c) % N for c in a_coords))
        L = self._left_mult.get(key)
        if L is None:
            d = self.degree
            a = vector(self._zmod(N), key[1])
            flat = self._structure_matrix(N) * a          
            L = matrix(self._zmod(N), d, d, list(flat))
            L.set_immutable()
            self._left_mult[key] = L
        return L

    def mul(self, a_coords, b_coords, N):
        "Product of two elements given in coordinates, modulo N."
        return self.left_mult(a_coords, N) * self.reduce(b_coords, N)

    # --- Krylov polynomial evaluation and batched moments -------------------
    def eval_poly_krylov(self, poly, krylov, N):
        """Evaluate poly(X) on a vector using a precomputed Krylov sequence [W, XW, ...] modulo N.

        Each Krylov entry is an n x d Zmod(N) matrix; each coefficient contributes one matmul
        (its cached left-multiplication applied to the whole slice at once) and the slices
        accumulate into the returned n x d matrix.
        """
        N = int(N)
        R = self._zmod(N)
        coeffs = poly.list()
        assert len(krylov) >= len(coeffs), "eval_poly_krylov: Krylov sequence shorter than poly"
        n = krylov[0].nrows()
        result = matrix(R, n, self.degree)
        for j in range(len(coeffs)):
            L = self.left_mult(self.coords(coeffs[j], N), N)
            result += krylov[j] * L.transpose()          # row i += L * krylov[j][i]
        return result

    @cached_method
    def _moment_matrix_ZZ(self):
        """Cached d x d^2 integer moment tensor T with T[l, a*d + b] = coords(basis[a]*basis[b])[l].

        Contracting T against the row-major flattening of the outer products of two coordinate
        lists yields the coordinates of their O_K bilinear moments.  (Same basis structure
        constants as _structure_matrix_ZZ, only laid out as a d x d^2 tensor.)
        """
        d = self.degree
        B = self.basis
        T = matrix(ZZ, d, d * d)
        for a in range(d):
            for b in range(d):
                col = [ZZ(c) for c in self.OK.coordinates(B[a] * B[b])]
                for l in range(d):
                    T[l, a * d + b] = col[l]
        T.set_immutable()
        return T

    @cached_method
    def _moment_matrix(self, N):
        "Cached moment tensor reduced modulo N (field-only, persists like its ZZ tensor)."
        T = self._moment_matrix_ZZ().change_ring(self._zmod(N))
        T.set_immutable()
        return T

    def moments(self, W, Vs, N):
        """Batched O_K contraction over a Krylov slice.

        W and each Vj in Vs are n x d coordinate matrices.  Returns the d x J matrix whose column j is coords(sum_i W_i * (Vj)_i).  Callers guarantee J >= 1.
        """
        R = self._zmod(N)
        Wt = W.transpose()
        VB = column_matrix(R, [(Wt * Vj).list() for Vj in Vs])   # d^2 x J, row-major index a*d+b
        return self._moment_matrix(N) * VB


class _OKArithSolver:
    "Ideal-lattice membership, residue-ring linear solvers, and modular division.  Not standalone."
    # --- ideal lattices -----------------------------------------------------
    def ideal_hnf(self, ideal, N):
        "Cached HNF basis matrix of `ideal` over Zmod(N)."
        N = int(N)
        key = (ideal, N)
        H = self._ideal_hnf_cache.get(key)
        if H is None:
            H = _compute_ideal_column_hnf(ideal).change_ring(self._zmod(N))
            H.set_immutable()
            self._ideal_hnf_cache[key] = H
        return H

    def ideal_vanishes_mod_N(self, ideal, N):
        """Whether `ideal` reduces to the zero submodule modulo N (its HNF over Zmod(N) is zero).
        """
        return self.ideal_hnf(ideal, int(N)).is_zero()

    def aux_block(self, ideal, m, N):
        "Cached block-diagonal matrix with m copies of the ideal HNF."
        N = int(N)
        key = (ideal, int(m), N)
        block = self._aux_block_cache.get(key)
        if block is None:
            block = block_diagonal_matrix([self.ideal_hnf(ideal, N)] * int(m))
            block.set_immutable()
            self._aux_block_cache[key] = block
        return block

    def lattice_reducer(self, ideal):
        "Cached row-HNF reducer for the ZZ-lattice of `ideal` in integral-basis coordinates."
        reducer = self._lattice_reducer_cache.get(ideal)
        if reducer is None:
            reducer = _LatticeReducer([[ZZ(c) for c in self.OK.coordinates(b)]
                                       for b in ideal.integral_basis()])
            self._lattice_reducer_cache[ideal] = reducer
        return reducer

    @cached_method
    def trace_gram(self):
        "Cached Gram matrix of the trace form on the integral basis."
        d = self.degree
        B = self.basis
        return matrix(ZZ, [[(B[i] * B[j]).trace() for j in range(d)] for i in range(d)])

    # --- residue-ring linear solvers ----------------------------------------
    def in_ideal(self, coords, ideal, N):
        "Test whether the coordinate vector lies in `ideal` modulo N*O_K."
        if self.ideal_vanishes_mod_N(ideal, N):     # ideal = N*O_K: membership is vanishing mod N
            return self.reduce(coords, N).is_zero()
        try:
            self.ideal_hnf(ideal, N).solve_right(self.reduce(coords, N))
            return True
        except ValueError:   # solve_right signals an unsolvable system with ValueError
            return False

    def _solve_augmented(self, M_coords, rhs_coords, ideal, N):
        """Assemble and solve M x = rhs over O_K/ideal via Zmod(N) coordinate arithmetic.

        Returns (M_aug, solution, k); a trivial system gives (None, None, 0).  Propagates the ValueError
        raised by _solve_right when there is no solution.
        """
        N = int(N)
        R = self._zmod(N)
        m = len(M_coords)
        k = len(M_coords[0]) if m else 0
        if m == 0 or k == 0:
            return None, None, 0
        M_blocks = [[self.left_mult(M_coords[i][j], N) for j in range(k)] for i in range(m)]
        M_aug = block_matrix(R, M_blocks)
        if not self.ideal_vanishes_mod_N(ideal, N):
            M_aug = M_aug.augment(self.aux_block(ideal, m, N))
        rhs = vector(R, [x for row in rhs_coords for x in self.reduce(row, N)])
        return M_aug, _solve_right(M_aug, rhs), k

    def _solution_blocks(self, sol, k, N):
        "Split a raw solution vector into its k genuine coordinate blocks (dropping auxiliaries)."
        R = self._zmod(N)
        d = self.degree
        return [vector(R, sol[j * d:(j + 1) * d]) for j in range(k)]

    def solve_exists(self, M_coords, rhs_coords, ideal, N):
        "Whether M x = rhs is solvable over O_K/ideal."
        try:
            self._solve_augmented(M_coords, rhs_coords, ideal, N)
            return True
        except ValueError:
            return False

    def solve(self, M_coords, rhs_coords, ideal, N):
        "A particular solution of M x = rhs over O_K/ideal, in coordinates (raises ValueError if none)."
        M_aug, sol, k = self._solve_augmented(M_coords, rhs_coords, ideal, N)
        return [] if M_aug is None else self._solution_blocks(sol, k, N)

    # --- modular division by a fixed element --------------------------------
    def divide(self, numerator_coords, denominator, ideal, N, target_N, target_ideal=None):
        """
        Return y (coordinates modulo target_N) with denominator*y = numerator modulo `ideal`.
        Tries the fast Zmod(N) solve first; if that fails and target_ideal is given, falls back
        to exact division in K followed by reduction. The fallback should be rare.
        """
        N = int(N)
        rhs = self.reduce(numerator_coords, N)
        div_matrix = self.left_mult(self.coords(denominator, N), N)
        if not self.ideal_vanishes_mod_N(ideal, N):
            div_matrix = div_matrix.augment(self.ideal_hnf(ideal, N))
        try:
            sol = div_matrix.solve_right(rhs)
            y = vector(self._zmod(N), sol[:self.degree])
            return self.reduce(y, target_N)
        except ValueError:   
            if target_ideal is None:
                raise ValueError("Division by the chosen element failed modulo the ideal.")
            numer = self.from_coords(numerator_coords)
            q = (self.K)(numer) / (self.K)(denominator)
            q_OK = _fraction_to_OK_mod_ideal(q, target_ideal, self.K)
            return self.coords(q_OK, target_N)

    def divide_many(self, numerators, denominator, ideal, N, target_N, target_ideal=None):
        """Batch modular division of several numerators by one shared denominator.

        Builds the divide matrix once and solves for all numerators (stacked as the RHS columns)
        in a single solve_right; returns the quotient coordinate vectors reduced modulo target_N
        in input order.  
        """
        N = int(N)
        div_matrix = self.left_mult(self.coords(denominator, N), N)
        if not self.ideal_vanishes_mod_N(ideal, N):
            div_matrix = div_matrix.augment(self.ideal_hnf(ideal, N))
        RHS = column_matrix(self._zmod(N), [self.reduce(num, N) for num in numerators])
        try:
            # lift(): in SageMath 10.10, slicing this solution can crash when RHS has many columns (see _solve_right)
            quotient = div_matrix.solve_right(RHS).lift()[:self.degree]   # first d rows = the quotient
        except ValueError:   # the fast batched solve missed a solution -> per-column fallback
            return [self.divide(num, denominator, ideal, N, target_N, target_ideal)
                    for num in numerators]
        return [self.reduce(col, target_N) for col in quotient.columns()]

class _OKArithResidue:
    "Residue-field maps O_K -> F_P and canonical residue-class keys.  Not standalone."
    # --- residue-field maps -------------------------------------------------
    def fp_images(self, P):
        "Cached images of the O_K basis in the residue field F_P."
        images = self._fp_images_cache.get(P)
        if images is None:
            FP = P.residue_field()
            images = [FP(self.K(b)) for b in self.basis]
            self._fp_images_cache[P] = images
        return images

    def coords_to_FP(self, coords, P):
        "Reduce a coordinate vector to the residue field F_P."
        FP = P.residue_field()
        p = P.smallest_integer()
        return sum((FP(self._lift(c) % p) * bbar
                    for c, bbar in zip(coords, self.fp_images(P))), FP(0))

    def rows_to_FP(self, coord_matrix, P):
        """Reduce each row (a coordinate vector) of coord_matrix to F_P.

        Returns the length-(#rows) F_P vector of residue-field images.  The lift-then-reduce
        change_ring is the only cross-modulus idiom guaranteed correct into F_P.
        """
        FP = P.residue_field()
        return coord_matrix.change_ring(ZZ).change_ring(FP) * vector(FP, self.fp_images(P))

    def _fp_section(self, P):
        "Cached GF(p)-linear section data used to lift residue-field elements back to O_K."
        data = self._fp_section_cache.get(P)
        if data is None:
            p = P.smallest_integer()
            Fp = GF(p)
            FP = P.residue_field()
            image_coords = [_finite_field_prime_coords(img, Fp) for img in self.fp_images(P)]
            f = len(image_coords[0])
            A = Matrix(Fp, f, self.degree, lambda r, c: image_coords[c][r])
            data = (A, Fp, FP)
            self._fp_section_cache[P] = data
        return data

    def FP_to_OK(self, x, P):
        "Lift x in O_K/P to an explicit O_K representative, preserving exact 0 and 1."
        A, Fp, FP = self._fp_section(P)
        x_FP = FP(x)
        if x_FP == FP(0):
            return self.OK(0)
        if x_FP == FP(1):
            return self.OK(1)
        try:
            coeffs = A.solve_right(_finite_field_prime_coords(x_FP, Fp))
        except ValueError as e:
            raise RuntimeError(f"Could not lift residue-field element {x!r} to O_K.") from e
        return sum((ZZ(c.lift()) * b for c, b in zip(coeffs, self.basis)), self.OK(0))

    def FP_to_coords(self, x, P):
        "Lift x in O_K/P to O_K and return its coordinates modulo p."
        return self.coords(self.FP_to_OK(x, P), P.smallest_integer())

    # --- canonical residue keys (for the minpoly dictionaries) --------------
    def quotient_module(self, ideal):
        "Cached additive quotient ZZ^d / I used to form canonical residue-class keys."
        Q = self._quotient_module_cache.get(ideal)
        if Q is None:
            lattice = matrix(ZZ, [[ZZ(c) for c in self.OK.coordinates(b)]
                                  for b in ideal.integral_basis()])
            V = ZZ ** self.degree
            Q = V / V.span(lattice.rows())
            self._quotient_module_cache[ideal] = Q
        return Q

    def canonical_coords(self, x, ideal):
        "Canonical integral-basis coordinates of a coordinate vector x modulo `ideal`."
        return tuple(ZZ(c) for c in self.quotient_module(ideal)(vector(ZZ, x)).lift())

    def residue_key(self, vec, ideal):
        "Hashable canonical key for the residue class of a (coordinate) vector modulo `ideal`."
        return tuple(self.canonical_coords(x, ideal) for x in vec)

class _OKArith(_OKArithCore, _OKArithSolver, _OKArithResidue):
    """Cached, field-only coordinate arithmetic in O_K / N O_K, plus residue-ring linear solvers.

    Elements are represented by their integral-basis coordinate vectors over the coefficient
    ring Zmod(N). 
    This avoids SageMath's slow generic quotient rings while still  delegating every heavy step to a single C-level matrix product.  
    Ring arithmetic is purely coordinate-wise over Zmod(N); ideal constraints are imposed separately, as extra linear
    equations (see ideal_vanishes_mod_N).  
    
    Every cache depends only on the field, so one engine is shared across all searches over that field; matrix-scoped data lives on _RunMatrix instead.
    """
    def cache_size(self):
        """Warmth proxy for the shared cache: the number of cached left-multiplication matrices.

        Every other cache saturates within a few samples; left_mult is the only table that keeps
        growing as new field elements appear, so its size is the right warmup signal for _dispatch.
        """
        return len(self._left_mult)

# Shared field-only engines, keyed by the field parent object itself.  
_ARITH_CACHE = {}

def _arith(number_field):
    "Return the shared field-only arithmetic engine for `number_field` (built on first use)."
    engine = _ARITH_CACHE.get(number_field)
    if engine is None:
        engine = _OKArith(number_field)
        _ARITH_CACHE[number_field] = engine
    return engine

class _RunMatrix:
    """Per-search matrix context: the integer run matrix M and its cached reductions.

    All matrix-scoped state lives here rather than on the shared field engine. 
    This serves to avoid successive or concurrent searches over the same field corrupting one another through the cache.

    Created once per search in the parent (before any @parallel fork, so every worker inherits it) and discarded when the search returns.  Holds a reference to the field-only engine (`arith`) that supplies the underlying coordinate/ring arithmetic the reductions build on.
    """
    def __init__(self, arith, M):
        self.arith = arith
        M = matrix(ZZ, M)
        M.set_immutable()
        self.run_matrix = M
        self.n = M.nrows()
        self._mod = {}          # keyed on N
        self._mod_P = {}        # keyed on prime ideal P
        self._gamma_p = {}      # keyed on rational prime p (registered pre-fork in the parent)
        self._gamma_P = {}      # keyed on prime ideal P

    def run_matrix_mod(self, N):
        "Reduction of the run matrix modulo N, cached on N."
        N = int(N)
        MR = self._mod.get(N)
        if MR is None:
            MR = self.run_matrix.change_ring(Zmod(N))
            MR.set_immutable()
            self._mod[N] = MR
        return MR

    def matvec(self, W, N):
        "Apply the run matrix to a coordinate matrix W (rows = component coords) modulo N."
        return self.run_matrix_mod(N) * W

    def run_matrix_mod_P(self, P):
        "Reduction of the run matrix into the residue field F_P (direct ZZ->F_P coercion), cached per P."
        MR = self._mod_P.get(P)
        if MR is None:
            MR = self.run_matrix.change_ring(P.residue_field())
            MR.set_immutable()
            self._mod_P[P] = MR
        return MR

    def set_gamma_mod_p(self, p, mat):
        "Register Gamma(M mod p) over GF(p) for a rational prime p (called in the parent, pre-fork)."
        mat.set_immutable()
        self._gamma_p[p] = mat

    def gamma_mod_P(self, P):
        "Gamma(M mod P) over F_P, lifted from the stored GF(p) matrix through ZZ, cached per P."
        G = self._gamma_P.get(P)
        if G is None:
            p = P.smallest_integer()
            G = self._gamma_p[p].change_ring(ZZ).change_ring(P.residue_field())
            G.set_immutable()
            self._gamma_P[P] = G
        return G

## --------------------------------------------------------------------
## Residue-field linear solver (used for the level-lift systems)
## --------------------------------------------------------------------

def _solve_residue_field(M, vec):
    """
    Solve M x = vec over the residue field (operands already live over F_P).  Returns a pair
    (particular solution, kernel basis); raises ValueError when the system is unsolvable.
    """
    return _solve_right(M, vec), list(M.right_kernel().basis())

## --------------------------------------------------------------------
## Sequential warmup and parallel dispatch
## --------------------------------------------------------------------
##
## Sage's @parallel forks a worker per task, and each worker inherits only a snapshot of the shared arithmetic cache. 
##  Work done inside a worker never enriches the parent's cache.  So _dispatch runs tasks sequentially to warm the cache and switches to @parallel only once the cache has stopped growing. 

def _dispatch(tasks, compute, store, arith):
    """
    Run `compute(*task)` for every task and hand each result to `store`, always in task order.

    Tasks are visited sequentially to warm `arith`'s cache. 
    Once processing has added nothing to the cache for `_WARMUP_PATIENCE` consecutive tasks, the remainder are dispatched with  @parallel.  
    Parallel completion order is nondeterministic, so results are collected by task index and only then replayed to `store` in the original order. 
    This is to keeps the overall search reproducible.
    """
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

def _add_sqrt_kernel(prime_dict, ctx):
    """For every prime, store ker(Gamma(X)) as a matrix with the basis as columns under
    'sqrt_kernel', and register Gamma(M mod p) over GF(p) on the run-matrix context."""
    for p in prime_dict:
        sqrt = prime_dict[p]["sqrt"]
        sqrt_mat = sqrt(ctx.run_matrix.change_ring(GF(p)))
        prime_dict[p]["sqrt_kernel"] = sqrt_mat.right_kernel().basis_matrix().transpose()
        ctx.set_gamma_mod_p(p, sqrt_mat)

def _normalize_vector(vec):
    "Scale a vector so that its first unit entry is 1."
    for entry in vec:
        if entry.is_unit():
            return vec / entry
    return vec

def _projective_normalized_vectors(F, d):
    "Enumerate P^{d-1}(F) by representatives whose first nonzero coordinate is 1."
    if d <= 0:
        return
    elems = list(F)
    for first in range(d):
        for tail in itertools_product(elems, repeat=d - first - 1):
            coords = [F(0)] * d
            coords[first] = F(1)
            for j, t in enumerate(tail):
                coords[first + 1 + j] = t
            yield vector(F, coords)

def _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, ctx):
    """
    Compute the vectors in ker(Gamma(X)) mod P with isotropic Krylov space, normalized and returned as integral-coordinate tuples.
    """
    arith = ctx.arith
    FP = P.residue_field()
    kernel_FP = sqrt_kernel.change_ring(ZZ).change_ring(FP)
    M_FP = ctx.run_matrix_mod_P(P)
    dker = kernel_FP.ncols()
    if dker == 0:
        return []
    # We may restrict powers to j < deg(Gamma) since K v lies in ker(Gamma(X)).  
    # For small kernels, direct projective enumeration beats building a subscheme; we fall back to the
    # subscheme only for large kernels.
    if int(FP.cardinality()) ** max(dker - 1, 0) > _PROJECTIVE_ENUMERATION_THRESHOLD:
        proj = ProjectiveSpace(FP, dker - 1, 'v')
        v = vector(proj.coordinate_ring().gens())
        equations = [v.dot_product((kernel_FP.transpose() * M_FP ** j * kernel_FP) * v)
                     for j in range(deg_sqrt)]
        raw = [kernel_FP * vector(FP, list(pt))
               for pt in proj.subscheme(equations).rational_points()]
    else:
        forms = []
        Mpow = identity_matrix(FP, M_FP.nrows())
        for _ in range(deg_sqrt):
            forms.append(kernel_FP.transpose() * Mpow * kernel_FP)
            Mpow = M_FP * Mpow
        raw = [kernel_FP * v for v in _projective_normalized_vectors(FP, dker)
               if all(v.dot_product(A * v) == 0 for A in forms)]
    return [
        tuple(tuple(ZZ(c) for c in arith.integral_coords(arith.FP_to_OK(x, P)))
              for x in _normalize_vector(w))
        for w in raw
    ]

def _compute_single_iso_contractiv_1(prime, P, sqrt_kernel, deg_sqrt, ctx):
    "Level-1 isotropic/contractive vectors for a single prime ideal."
    return prime, P, _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, ctx)

def _add_iso_contractiv_1(prime_dict, ctx):
    "For every prime ideal, compute the level-1 isotropic/contractive vectors under 'iso_contractiv_1'."
    tasks = []
    for prime, props in prime_dict.items():
        props["iso_contractiv_1"] = {}
        deg_sqrt = props["sqrt"].degree()
        for P in props["ideals"]:
            tasks.append((prime, P, props["sqrt_kernel"], deg_sqrt, ctx))

    def store(result):
        prime, P, vectors = result
        prime_dict[prime]["iso_contractiv_1"][P] = vectors

    _dispatch(tasks, _compute_single_iso_contractiv_1, store, ctx.arith)

## --------------------------------------------------------------------
## Step 2b --- minimal polynomials and lifting
## --------------------------------------------------------------------

def _get_minimal_poly(vec, level, prime_ideal, ctx, min_degree=1):
    """
    Monic polynomial of minimal degree annihilating `vec` modulo P^level.

    The minimal degree is non-decreasing in the level, so `min_degree` (the degree at the
    previous level) lets us pre-build the Krylov sequence and skip doomed low-degree solves.
    """
    arith = ctx.arith
    number_field = arith.K
    p = prime_ideal.smallest_integer()
    N = int(p ** level)
    ideal = prime_ideal ** level
    Kx = PolynomialRing(number_field, "x")

    W = arith.coords_matrix(vec, N)
    index_unity = next((i for i, x in enumerate(vec) if tuple(x) == arith.one_coords()), None)
    # Pre-build [W, XW, ..., X^(min_degree-1) W] without any solve.
    krylov = [W]
    for _ in range(1, min_degree):
        krylov.append(ctx.matvec(krylov[-1], N))
    current = krylov[-1]

    for degree in range(max(min_degree, 1), ctx.n + 1):
        current = ctx.matvec(current, N)
        # Degree-1 fast path: if vec[index_unity] = 1 and X vec = c vec, then c = (X vec)[index_unity].
        if degree == 1 and index_unity is not None:
            c_coords = current.row(index_unity)
            if all(arith.in_ideal(arith.mul(c_coords, W.row(i), N) - current.row(i), ideal, N)
                   for i in range(ctx.n)):
                c_K = number_field(arith.from_coords(c_coords))
                return Kx([-c_K, number_field(1)])
        # Generic solve: express X^d v as a combination of lower powers (Krylov rows are the coeffs).
        system = [[krylov[j].row(i) for j in range(len(krylov))] for i in range(ctx.n)]
        try:
            coeff_coords = arith.solve(system, current, ideal, N)
            coeff_K = [number_field(arith.from_coords(c)) for c in coeff_coords]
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
    arith = _arith(P.number_field())
    return hints.get(arith.residue_key(vec, P ** level), 1)

def _normalize_FP_entries(entries):
    "Scale a tuple of F_P entries so that the first nonzero entry is 1."
    for x in entries:
        if x != 0:
            return tuple(y / x for y in entries)
    return tuple(entries)

def _vector_to_FP(vec, P):
    "Reduce a stored coordinate vector to F_P entries."
    arith = _arith(P.number_field())
    return list(arith.rows_to_FP(matrix(ZZ, [list(c) for c in vec]), P))

def _key_to_FP(key, P):
    "Reduce a stored residue key to F_P entries."
    arith = _arith(P.number_field())
    return [arith.coords_to_FP(coords, P) for coords in key]

def _get_stored_minpoly(vec, P, level, properties):
    """
    Retrieve the stored minimal polynomial for `vec` (a coordinate vector) modulo P^level.
    Level-1 vectors are tracked only up to scalar multiplication, so at level 1 we fall back to
    a projective match.
    """
    arith = _arith(P.number_field())
    minpoly_dict = properties[f"minpoly_{level}"][P]
    key = arith.residue_key(vec, P ** level)
    if key in minpoly_dict:
        return minpoly_dict[key]
    if level == 1:
        target = _normalize_FP_entries(_vector_to_FP(vec, P))
        for stored_key, poly in minpoly_dict.items():
            if _normalize_FP_entries(_key_to_FP(stored_key, P)) == target:
                minpoly_dict[key] = poly
                return poly
    raise KeyError(key)

def _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, ctx):
    """
    Lift `vec` (a coordinate vector) from level e to e+1, raising the level of isotropy and
    contractivity by one, keeping one entry exactly equal to 1. Returns all lifts, possibly none.
    """
    arith = ctx.arith
    FP = P.residue_field()
    e = current_level
    p = int(P.smallest_integer())
    N = p ** (e + 1)
    ideal = P ** (e + 1)

    W = arith.coords_matrix(vec, N)
    n = W.nrows()
    index_unity = next((i for i, x in enumerate(vec) if tuple(x) == arith.one_coords()), None)
    if index_unity is None:
        raise ValueError("Expected a normalized vector with one entry exactly equal to 1.")
    # The stored '=1' component already reduces to coords(OK(1)) in W; do not force it here.

    M_FP = ctx.run_matrix_mod_P(P)
    deg_level = minpoly_level.degree()
    deg_sum = deg_level + minpoly_1.degree()

    krylov = [W]
    while len(krylov) < max(deg_level + 1, deg_sum):
        krylov.append(ctx.matvec(krylov[-1], N))

    pi_e = uniformizer ** e
    pi_e_coords = arith.coords(pi_e, N)

    def divide_to_FP_batch(numerators):
        "Batch-divide the numerators by pi^e (mod `ideal`), reduce mod p, and map to F_P."
        quotients = arith.divide_many(numerators, pi_e, ideal, N, p, target_ideal=P)
        return arith.rows_to_FP(matrix(quotients), P)

    # Keep the distinguished unit entry fixed.
    eq_unity = matrix(FP, 1, n, [FP(1) if i == index_unity else FP(0) for i in range(n)])

    # Contractivity: Gamma(X) Q_e(X) delta = -Gamma(X) r.
    sqrt_M_FP = ctx.gamma_mod_P(P)
    eq_contractive = _cast_poly(minpoly_level, FP)(M_FP) * sqrt_M_FP
    r_FP = divide_to_FP_batch(arith.eval_poly_krylov(minpoly_level, krylov, N).rows())
    rhs_contractive = -sqrt_M_FP * r_FP

    iso_residue = arith.moments(krylov[0], krylov[:deg_sum], N).columns()
    if p == 2:
        # For p = 2 the 2 w^T X^j delta rows vanish in F_P; reject immediately if isotropy fails.
        if not divide_to_FP_batch(iso_residue).is_zero():
            return []
        eqn = eq_contractive.stack(eq_unity)
        rhs = vector(FP, rhs_contractive.list() + [FP(0)])
    else:
        eq_isotropic = 2 * matrix([arith.rows_to_FP(krylov[j], P) for j in range(deg_sum)])
        rhs_isotropy = -divide_to_FP_batch(iso_residue)
        eqn = eq_contractive.stack(eq_isotropic).stack(eq_unity)
        rhs = vector(FP, rhs_contractive.list() + rhs_isotropy.list() + [FP(0)])
    try:
        particular, kernel = _solve_residue_field(eqn, rhs)
    except ValueError:
        return []

    if kernel:
        solutions = []
        for coeffs in itertools_product(FP, repeat=len(kernel)):
            sol = vector(FP, particular)
            for c, k in zip(coeffs, kernel):
                sol += c * k
            solutions.append(sol)
    else:
        solutions = [particular]

    # Assemble omega = w + pi^e delta.
    one = arith.one_coords()
    lifts = []
    for sol in solutions:
        omega = []
        for i in range(n):
            delta = arith.reduce(arith.FP_to_coords(sol[i], P), N)
            omega.append(tuple(ZZ(x) for x in W.row(i) + arith.mul(pi_e_coords, delta, N)))
        omega[index_unity] = one
        lifts.append(tuple(omega))
    return lifts

def _compute_single_isocon_lift(prime, P, vec, uniformizer, current_level,
                                minpoly_level, minpoly_1, ctx):
    "Level-(e+1) lifts of a single vector, tagged with the parent's minimal-polynomial degree."
    lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, ctx)
    return prime, P, lifts, minpoly_level.degree()

def _add_iso_contractiv(current_level, prime_dict, ctx):
    """
    Lift the vectors to raise the isotropy/contractivity level by one, stored under
    iso_contractiv_{level+1}. Each child also records a lower bound on its minimal-polynomial
    degree (the parent's degree) under min_degree_{level+1}, consumed by `_get_minimal_poly`.
    """
    next_level = current_level + 1
    arith = ctx.arith
    tasks = []
    for prime, props in prime_dict.items():
        props[f"iso_contractiv_{next_level}"] = {P: [] for P in props["ideals"]}
        props[f"min_degree_{next_level}"] = {P: {} for P in props["ideals"]}
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            for vec in props[f"iso_contractiv_{current_level}_liftable"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, props)
                tasks.append((prime, P, vec, uniformizer, current_level,
                              minpoly_level, minpoly_1, ctx))

    def store(result):
        prime, P, lifts, parent_degree = result
        if not lifts:
            return
        props = prime_dict[prime]
        props[f"iso_contractiv_{next_level}"][P].extend(lifts)
        hint = props[f"min_degree_{next_level}"][P]
        for child in lifts:
            hint[arith.residue_key(child, P ** next_level)] = parent_degree

    _dispatch(tasks, _compute_single_isocon_lift, store, arith)

## --------------------------------------------------------------------
## Step 2c --- strong isotropy filter, fused with the minimal-polynomial pass
## --------------------------------------------------------------------

def _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, ctx):
    """
    Whether `vec` (a coordinate vector) admits a lift whose Krylov space is isotropic up to level P^(2e), without computing the lifts explicitly.
    """
    arith = ctx.arith
    p = P.smallest_integer()
    e = current_level
    N_e, N_2e = int(p ** e), int(p ** (2 * e))
    ideal_e, ideal_2e = P ** e, P ** (2 * e)
    degree = minpoly_level.degree()
    if degree <= 0:
        return False
    W = arith.coords_matrix(vec, N_2e)
    krylov = [W]
    while len(krylov) < 2 * degree:
        krylov.append(ctx.matvec(krylov[-1], N_2e))
    pi_e = uniformizer ** e
    eqn = [list((2 * krylov[j]).change_ring(ZZ).change_ring(Zmod(N_e)).rows())
           for j in range(2 * degree)]
    iso_residue = arith.moments(krylov[0], krylov[:2 * degree], N_2e).columns()
    try:
        quotients = arith.divide_many(iso_residue, pi_e, ideal_2e, N_2e, N_e, target_ideal=ideal_e)
    except _NotDivisible:
        return False
    rhs = [-q for q in quotients]
    return arith.solve_exists(eqn, rhs, ideal_e, N_e)

def _compute_single_minpoly_filter(prime, P, vec, level, ctx, min_degree, uniformizer):
    "Minimal polynomial and strong-isotropy verdict for a single (coordinate) vector."
    minpoly = _get_minimal_poly(vec, level, P, ctx, min_degree)
    is_liftable = _is_isoliftable(vec, P, uniformizer, level, minpoly, ctx)
    return prime, P, vec, ctx.arith.residue_key(vec, P ** level), minpoly, is_liftable

def _add_minpolys_and_filter(level, prime_dict, ctx):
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
                tasks.append((prime, P, vec, level, ctx, min_degree, uniformizer))
    def store(result):
        prime, P, vec, key, minpoly, is_liftable = result
        prime_dict[prime][f"minpoly_{level}"][P][key] = minpoly
        if is_liftable:
            prime_dict[prime][f"iso_contractiv_{level}_liftable"][P].append(vec)
    _dispatch(tasks, _compute_single_minpoly_filter, store, ctx.arith)

## --------------------------------------------------------------------
## Level-bound bookkeeping
## --------------------------------------------------------------------
def _add_ideal_exponents(prime_dict, number_field):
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
    reducer = arith.lattice_reducer(E)
    box = [reducer.H[i][i] for i in range(reducer.d)]
    zero = P.residue_field()(0)
    units = []
    for combo in itertools_product(*[range(b) for b in box]):
        cvec = arith.reduce(combo, N)
        if arith.coords_to_FP(cvec, P) != zero:
            units.append(cvec)
    return units

def _get_CRT_vecs(prime_dict, ideal_to_exponent, helper_ideal, target_ideal, number_field):
    """
    CRT-lift the scalar multiples of the contractive isotropic vectors into residue classes modulo ell*O_K (= target_ideal).
    """
    arith = _arith(number_field)
    d = arith.degree
    N = int(target_ideal.smallest_integer())
    R = Zmod(N)

    relevant_primes = [P for P in ideal_to_exponent if ideal_to_exponent[P] > 0]
    exponentiated = [P ** ideal_to_exponent[P] for P in relevant_primes]
    if not exponentiated:
        return []
    # CRT scalar multiples (as O_K elements), in integral-basis coordinates modulo N.
    def _nf_ideal(I):
        return number_field.ideal([number_field(g) for g in I.gens()])
    exp_frac = [_nf_ideal(E) for E in exponentiated]
    helper_frac = None if helper_ideal.is_trivial() else _nf_ideal(helper_ideal)
    local_ones_coords = []
    for j in range(len(exp_frac)):
        complement = [exp_frac[k] for k in range(len(exp_frac)) if k != j]
        if helper_frac is not None:
            complement.append(helper_frac)
        lo = prod(complement, number_field.ideal(1)).element_1_mod(exp_frac[j])
        local_ones_coords.append(arith.coords(lo, N))
    reducer = arith.lattice_reducer(target_ideal)
    contributions = []
    for i, P in enumerate(relevant_primes):
        e = ideal_to_exponent[P]
        raw = prime_dict[_get_p(P, prime_dict)][f'iso_contractiv_{e}_liftable'][P]
        # Apply the CRT scalar multiples to every entry.  `raw` now holds coordinate vectors.
        prepped = [[arith.mul(local_ones_coords[i], arith.reduce(x, N), N) for x in v]
                   for v in raw]
        flat = [entry for pvec in prepped for entry in pvec]
        if not flat:
            return []
        counts = [len(pvec) for pvec in prepped]
        # Multiply all prepped entries by each unit at once via the cached left-multiplication.
        # A dict keyed on the reduced tuples is an insertion-ordered set (deterministic dedup).
        Prep = column_matrix(R, flat)
        contrib = {}
        for uc in _unit_residue_coords(exponentiated[i], P, arith, N):
            cols = (arith.left_mult(uc, N) * Prep).columns()
            idx = 0
            for cnt in counts:
                contrib[tuple(reducer.reduce([int(x) for x in cols[idx + j]])
                              for j in range(cnt))] = None
                idx += cnt
        contributions.append(list(contrib))
    if any(len(c) == 0 for c in contributions):
        return []
    # Fold contributions across primes, reducing and deduplicating (insertion-ordered) as we go.
    current = contributions[0]
    n = len(current[0])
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
    current = sign_unique
    # Convert distinct coordinate tuples back to K, cached.
    entry_cache = {}
    def _entry_to_K(coord_tuple):
        val = entry_cache.get(coord_tuple)
        if val is None:
            val = number_field(arith.from_coords(vector(ZZ, coord_tuple)))
            entry_cache[coord_tuple] = val
        return val
    return [vector(number_field, [_entry_to_K(entry) for entry in v]) for v in current]

def _get_closest_vector_cost(ell, number_field, residue_vecs):
    """
    Distance of each residue-class representative to ell*O_K under the ell-twisted trace norm,
    solved as a closest-vector problem via LLL. 
    """
    arith = _arith(number_field)
    B_K = [number_field(b) for b in arith.basis]
    r = number_field.degree()

    # Trace-form Gram matrix and its LLL reduction (precomputed once).
    gram = arith.trace_gram()
    gram_Q = gram.change_ring(QQ)
    U_mat = matrix(ZZ, pari(gram).qflllgram())
    U_inv = U_mat.inverse()
    G_LLL = pari(U_mat.transpose() * gram * U_mat)

    # "Divide by ell" in integral-basis coordinates: coords(w/ell) = Dell * coords(w).
    Mell = matrix(QQ, [arith.integral_coords(ell * b) for b in B_K]).transpose()
    Dell = Mell.inverse()

    residue_to_cost, residue_minimized_rep = {}, {}
    for w in set(e for v in residue_vecs for e in v):
        if w == 0:
            residue_minimized_rep[w], residue_to_cost[w] = w, 0
            continue
        c = arith.integral_coords(w)
        w_B = Dell * c                                    # integral-basis coords of w/ell
        sol_LLL = matrix(ZZ, G_LLL.qfcvp(pari(U_inv * w_B))[2]).columns()[0]
        combo = (U_mat * sol_LLL).change_ring(QQ)         # B-coords of the nearest lattice point
        t = w_B - combo
        residue_to_cost[w] = t * gram_Q * t               # = Tr((w/ell - sol_K)^2)
        rep_coords = c - Mell * combo                     # integer coords of w - ell*sol_K
        residue_minimized_rep[w] = sum(ZZ(rep_coords[i]) * B_K[i] for i in range(r))
    return residue_to_cost, residue_minimized_rep

def _get_max_delta_ball(vecs, ell, residue_to_cost, number_field):
    "Candidate perturbations in the lattice ell*O_K, from the lookahead radius bound."
    arith = _arith(number_field)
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
        branch = [list(ls) for ls in cand_lists]
        branch[i_c] = [c]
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
            lifts.append(vector(
                number_field,
                [(sol[nonzero_indices.index(i)] if i in nonzero_indices else 0)
                 for i in range(len(vec))]
            ))
        print(f"\rProcessed {done}/{len(vecs)}", end="", flush=True)
    # Retain unique vectors up to sign.
    seen, reduced_lifts = set(), []
    for vec in lifts:
        v = pycopy.copy(vec); v.set_immutable()
        w = -vec; w.set_immutable()
        if v not in seen and w not in seen:
            reduced_lifts.append(vec)
            seen.add(v)
    return reduced_lifts

def _get_completable_recursive(previously_chosen, remaining_candidates):
    "Recursively extend an orthogonal set; it completes to a basis iff its active-coordinate count equals its size."
    dim = len(previously_chosen[0])
    num_active = sum(1 for i in range(dim) if any(c[i] != 0 for c in previously_chosen))
    if num_active > len(previously_chosen) + len(remaining_candidates):
        return []
    completable = [previously_chosen] if num_active == len(previously_chosen) else []
    for i in range(len(remaining_candidates)):
        column = remaining_candidates[i]
        compatible = [remaining_candidates[j] for j in range(i + 1, len(remaining_candidates))
                      if column.dot_product(remaining_candidates[j]) == 0]
        completable += _get_completable_recursive(previously_chosen + [column], compatible)
    return completable

def _get_completable_subsets(candidate_columns):
    "All subsets of candidate columns completable to an orthogonal matrix by adding standard basis vectors."
    # Sort once at this boundary so the recursion order is fixed.
    candidate_columns = sorted(candidate_columns,
                               key=lambda col: sum(1 for e in col if e != 0), reverse=True)
    completable = []
    for i in range(len(candidate_columns)):
        column = candidate_columns[i]
        compatible = [candidate_columns[j] for j in range(i + 1, len(candidate_columns))
                      if column.dot_product(candidate_columns[j]) == 0]
        completable += _get_completable_recursive([column], compatible)
    return completable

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
    ctx = _RunMatrix(_arith(number_field), M)   # matrix-scoped state; kept off the shared field engine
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
        _add_sqrt_kernel(prime_dict, ctx)
    with _time_block("Computing vectors with isotropic and contractive Krylov space of level 1"):
        _add_iso_contractiv_1(prime_dict, ctx)
    def _count(key):
        return sum(len(prime_dict[p][key][P]) for p in prime_dict for P in prime_dict[p]['ideals'])
    num_vectors = _count('iso_contractiv_1')
    print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together. (Here and below, vectors are counted up to multiplication by units.)")
    if num_vectors == 0:
        return [identity]
    current_level = 1
    while num_vectors > 0:
        with _time_block(f"Computing minimal polynomials and filtering isotropy at level {current_level}"):
            _add_minpolys_and_filter(current_level, prime_dict, ctx)
        minpoly_degrees = [poly.degree() for p in prime_dict
                           for poly_dict in prime_dict[p][f"minpoly_{current_level}"].values()
                           for poly in poly_dict.values()]
        print(f"-> Found polynomials with degrees ranging from {min(minpoly_degrees)} to {max(minpoly_degrees)}")
        num_vectors = _count(f'iso_contractiv_{current_level}_liftable')
        print(f"-> Reduced to {num_vectors} liftable vectors.")
        if num_vectors > 0:
            with _time_block(f"Computing vectors with isotropic and contractive Krylov space of level {current_level + 1}"):
                _add_iso_contractiv(current_level, prime_dict, ctx)
            num_vectors = _count(f'iso_contractiv_{current_level + 1}')
            print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together.")
            if num_vectors > 0:
                current_level += 1
        elif current_level == 1:
            return [identity]
    _add_ideal_exponents(prime_dict, number_field)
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
        # Deduplicate: identical residue vectors would produce identical lifts.
        seen, unique_vecs = set(), []
        for vec in filtered_vecs:
            key = tuple(vec)
            if key not in seen:
                seen.add(key)
                unique_vecs.append(vec)
        filtered_vecs = unique_vecs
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