"""Algorithms for the cospectrality of integer matrices. Version 0.0.2.

The function ```search_orthogonal_matrices'' requires an integer matrix and a number field as input, and returns all orthogonal matrices with entries in the number field such that the conjugation action lands in the ring of integers. 

If you use this module, then it is highly recommended to also mention the version number to enable reproducibility of your results. The algorithm was developed in the paper ``Finding all cospectral mates over a number field'' by Alexander Van Werde. Bug reports or other questions are welcome; see alexandervanwerde.be for contact information. 
""" 

import numpy as np
import math
import textwrap
import time
import copy as pycopy
from collections import namedtuple
from contextlib import contextmanager
from itertools import product as itertools_product

from sage.rings.factorint import factor_trial_division
from sage.modules.free_quadratic_module_integer_symmetric import IntegralLattice
from sage.parallel.decorate import parallel
from sage.all import *


## --------------------------------------------------------------------
## Presentation helpers
## --------------------------------------------------------------------

def _cospectral_banner(description="", version="0.0.2", box_width=50):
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


def sample_uniform_symmetric_matrix(dimension, min=-100, max=100):
    "Samples a random symmetric integer matrix with entries uniform in [-min,max], independent up to symmetry."
    A = np.random.randint(low=min, high=max + 1, size=(dimension, dimension))
    upper = np.triu(A, 1)
    return Matrix(ZZ, upper + np.diag(np.diag(A)) + upper.T)


## --------------------------------------------------------------------
## Coercion helpers
## --------------------------------------------------------------------


class NotDivisible(Exception):
    "Raised when a modular division has no solution modulo the given ideal."


def _modulus_ideal(target_ring, number_field):
    "Return the defining ideal I (as a fractional ideal of number_field) for the target ring O_K/I."
    try:
        return number_field.ideal(target_ring.defining_ideal())
    except Exception:
        return number_field.ideal(getattr(target_ring, "ideal")())


def _reduce_into(value, target_ring, number_field):
    """
    Reduce a scalar into the quotient ring O_K/I, working around coercion constraints.
    A nontrivial denominator is allowed as long as it is coprime to the modulus I.
    """
    OK = number_field.maximal_order()

    if getattr(value, 'parent', lambda: None)() == target_ring:
        return value
    try:
        return target_ring(value)
    except Exception:
        pass

    # Lift through the number field.
    value_K = None
    for attempt in (
        lambda: number_field(value.lift()) if hasattr(value, 'lift') else None,
        lambda: number_field(value.as_rational()) if hasattr(value, 'as_rational') else None,
        lambda: number_field(value),
    ):
        try:
            v = attempt()
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if v is not None:
            value_K = v
            break
    if value_K is None:
        raise RuntimeError(f"Cannot reduce {value!r} into {target_ring}")

    # Cast from the number field, clearing an invertible denominator if present.
    try:
        modulus = _modulus_ideal(target_ring, number_field)
        den_ideal = number_field.ideal(value_K).denominator()
        if den_ideal + modulus != number_field.ideal(1):
            raise ValueError(f"{value_K} is not integral at the modulus {modulus}.")
        return target_ring(OK(den_ideal.element_1_mod(modulus) * value_K))
    except Exception:
        raise RuntimeError(f"Conversion failed for '{value_K}'.")


def _to_OK(x, number_field):
    "Coerce x into the maximal order O_K, lifting from a residue ring if necessary."
    OK = number_field.maximal_order()
    return OK(x.lift()) if hasattr(x, 'lift') else OK(number_field(x))


def _cast_poly(poly, ring, number_field):
    "Reduce every coefficient of poly into `ring` and return the corresponding polynomial."
    coeffs = [_reduce_into(c, ring, number_field) for c in poly.list()]
    return PolynomialRing(ring, name=poly.variable_name())(coeffs)


def _OK_to_K_safe(x, number_field):
    "Robustly coerce an O_K element into K, working around occasional coercion failures."
    OK = number_field.maximal_order()
    try:
        if x == 0:
            return number_field(0)
    except Exception:
        pass
    try:
        return number_field(x)
    except Exception:
        pass
    coords = OK.coordinates(OK(x))
    return sum((number_field(ZZ(c)) * number_field(b) for c, b in zip(coords, OK.basis()) if c != 0),
               number_field(0))


def _fraction_to_OK_mod_ideal(value, ideal, number_field):
    """
    Given value in K whose denominator is invertible modulo `ideal`, return an O_K
    representative of its residue class. (Intended to be used as a fallback for modular division.)
    """
    OK = number_field.maximal_order()
    value_K = number_field(value)
    try:
        return OK(value_K)
    except (TypeError, ValueError):
        pass
    den_ideal = number_field.ideal(value_K).denominator()
    if den_ideal + ideal != number_field.ideal(1):
        raise NotDivisible(f"{value_K} not integral at {ideal}")
    return OK(den_ideal.element_1_mod(ideal) * value_K)


def _finite_field_prime_coords(x, Fp):
    "Coordinates of a residue-field element x over its prime subfield GF(p)."
    for attr in ("vector", "_vector_"):
        try:
            return vector(Fp, list(getattr(x, attr)()))
        except Exception:
            pass
    return vector(Fp, [Fp(x)])


## --------------------------------------------------------------------
## Step 1 --- prime and prime-ideal divisors of the discriminant
## --------------------------------------------------------------------

def _charpoly_modulo(M, modulus):
    "Characteristic polynomial over the residue ring Z/mZ."
    n = M.nrows()
    return MatrixSpace(IntegerModRing(modulus), n, n).matrix(M).charpoly()


def _get_relevant_primes(M, ramified_primes, max_prime_size=100000):
    """
    Return a dictionary keyed by the prime divisors p of the discriminant that either ramify in K or whose square divides the discriminant. Each value records the characteristic polynomial mod p (charpoly), whether p^2 divides the discriminant (is_squared), and whether p ramifies (is_ramified).
    """
    ramified_primes = set(ramified_primes)

    if max_prime_size == float("inf"):
        # Exact fallback: factor the true discriminant.
        charpoly = M.charpoly()
        Delta = charpoly.discriminant()
        if Delta == 0:
            raise Exception("Matrix has repeated eigenvalues. The algorithm may not terminate.")
        candidate_primes = sorted(ramified_primes.union(p for p, _ in factor(Delta)))
    else:
        candidate_primes = sorted(ramified_primes.union(prime_range(max_prime_size)))

    relevant = {}
    saw_squarefree = False 

    for p in candidate_primes:
        cp_p = M.change_ring(GF(p)).charpoly()
        if cp_p.is_squarefree():
            saw_squarefree = True
            continue
        # Decide whether p^2 divides discriminant using only a mod-p^2 charpoly.
        is_squared = _charpoly_modulo(M, p ** 2).discriminant() == 0
        is_ramified = p in ramified_primes
        if is_squared or is_ramified:
            relevant[p] = {
                "charpoly": cp_p,
                "is_squared": bool(is_squared),
                "is_ramified": is_ramified,
            }

    # Guard against repeated eigenvalues (Delta == 0).
    if not saw_squarefree and max_prime_size != float("inf"):
        q1 = next_prime(max_prime_size)
        q2 = next_prime(q1)
        if not M.change_ring(GF(q1)).charpoly().is_squarefree() \
                and not M.change_ring(GF(q2)).charpoly().is_squarefree():
            raise Exception("A test suggest that the matrix likely has repeated eigenvalues. The algorithm may not terminate.")
    return relevant

# Uniformizers are used in the second phase of the algorithm. It is convenient to make a
# uniformizer for P a unit at the other prime ideals over the same prime; this is what "safe" refers to.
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
    Add, under "ideals", the relevant prime ideals P with P^2 dividing the discriminant, and
    the corresponding safe uniformizers under "uniformizers".
    """
    for p in prime_dict:
        props = prime_dict[p]
        factors_p = number_field.ideal(p).factor()
        ideals_above_p = [P for P, _ in factors_p]
        if props["is_squared"]:
            relevant = ideals_above_p
        else:
            relevant = [P for P, e in factors_p if e >= 2]
        props["ideals"] = set(relevant)
        props["uniformizers"] = {P: _get_safe_uniformizer(P, ideals_above_p) for P in relevant}


def _get_p(ideal, prime_dict):
    "Return the rational prime p whose recorded ideal set contains the given prime ideal."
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
        for i in range(min(len(self.H), self.d)):
            piv = self.H[i][i]
            if piv:
                q = v[i] // piv
                if q:
                    Hi = self.H[i]
                    for j in range(i, self.d):
                        v[j] -= q * Hi[j]
        return tuple(v)


## --------------------------------------------------------------------
## Fast arithmetic in O_K / N O_K   (used to speed up Step 2)
## --------------------------------------------------------------------
##
## SageMath's generic quotient rings are slow for the many small systems in Step 2. We instead represent elements of O_K/N by their integral-basis coordinate vectors over Zmod(N) and implement the ring and linear-algebra operations directly. Lookup tables are cached on the engine; one engine is created per number field (see `_arith`).

class OKArith:
    "Cached coordinate arithmetic in O_K / N O_K, plus residue-ring linear solvers."

    def __init__(self, number_field):
        self.K = number_field
        self.OK = number_field.maximal_order()
        self.basis = self.OK.basis()
        self.degree = self.OK.rank()

        self._mult_tables = {}     # N -> basis multiplication table
        self._left_mult = {}       # (N, coords) -> left-multiplication matrix
        self._ideal_hnf = {}       # (ideal, N) -> HNF of the ideal over Zmod(N)
        self._aux_blocks = {}      # (ideal, m, N) -> block-diagonal ideal HNF
        self._div_matrices = {}    # (ideal, N, denom) -> augmented division matrix
        self._quot_modules = {}    # ideal -> ZZ^d / I (for canonical residue keys)
        self._fp_images = {}       # P -> images of the O_K basis in F_P
        self._fp_sections = {}     # P -> GF(p)-linear section O_K/P -> O_K
        self._reducers = {}        # ideal -> _LatticeReducer for its ZZ-lattice
        self._trace_gram = None    # Gram matrix of the trace form on the integral basis

    # --- coordinate <-> element conversions ---------------------------------

    @staticmethod
    def _lift(x):
        if hasattr(x, "lift"):
            return ZZ(x.lift())
        try:
            return ZZ(x)
        except (TypeError, ValueError):
            raise TypeError(
                f"OKArith got a non-integral coordinate {x!r} (type {type(x).__name__}). "
                f"This likely means a ring ELEMENT was passed where an integral-basis "
                f"COORDINATE VECTOR was expected -- convert it first with arith.coords(x, N).")

    def reduce(self, coords, N):
        "Reduce a coordinate vector modulo N."
        R = Zmod(int(N))
        return vector(R, [self._lift(c) for c in coords])

    def coords(self, x, N):
        "Integral-basis coordinates of x (coerced into O_K), reduced modulo N."
        R = Zmod(int(N))
        return vector(R, [ZZ(c) for c in self.OK.coordinates(_to_OK(x, self.K))])

    def integral_coords(self, x):
        "Exact integral-basis coordinates (over ZZ) of x, coerced into O_K."
        return vector(ZZ, [ZZ(c) for c in self.OK.coordinates(_to_OK(x, self.K))])

    def vector_coords(self, vec, N):
        "Coordinate representation of a vector of scalars, reduced modulo N."
        return [self.coords(x, N) for x in vec]

    def to_OK(self, coords):
        "Reconstruct the O_K element from an integral-basis coordinate vector."
        return sum((self._lift(coords[i]) * self.basis[i] for i in range(self.degree)), self.OK(0))

    # --- ring multiplication ------------------------------------------------

    def mult_table(self, N):
        "Cached products of basis elements, in coordinates modulo N."
        N = int(N)
        if N not in self._mult_tables:
            R = Zmod(N)
            B = self.basis
            self._mult_tables[N] = [
                [vector(R, [ZZ(c) for c in self.OK.coordinates(B[i] * B[j])])
                 for j in range(self.degree)]
                for i in range(self.degree)
            ]
        return self._mult_tables[N]

    def left_mult(self, a_coords, N):
        "Cached matrix over Zmod(N) for left multiplication by the element with coords a_coords."
        N = int(N)
        a = self.reduce(a_coords, N)
        key = (N, tuple(int(x) for x in a))
        if key not in self._left_mult:
            R = Zmod(N)
            d = self.degree
            table = self.mult_table(N)
            cols = []
            for j in range(d):
                col = vector(R, [0] * d)
                for i in range(d):
                    if a[i] != 0:
                        col += a[i] * table[i][j]
                cols.append(col)
            self._left_mult[key] = Matrix(R, d, d, lambda r, c: cols[c][r])
        return self._left_mult[key]

    def mul(self, a_coords, b_coords, N):
        "Product of two elements given in coordinates, modulo N."
        return self.left_mult(a_coords, N) * self.reduce(b_coords, N)

    def scalar_mul(self, c, a_coords, N):
        "Multiply a coordinate vector by the rational integer c, modulo N."
        R = Zmod(int(N))
        return vector(R, [R(c) * x for x in self.reduce(a_coords, N)])

    def matvec(self, M, vec_coords, N):
        "Apply an integer matrix M to a coordinate-vector list, modulo N."
        N = int(N)
        R = Zmod(N)
        d = len(vec_coords[0])
        ncols = M.ncols()
        assert len(vec_coords) == ncols, "matvec: vector length must equal M.ncols()"
        out = []
        for i in range(M.nrows()):
            s = vector(R, [0] * d)
            for j in range(ncols):
                a = ZZ(M[i, j]) % N
                if a != 0:
                    s += R(a) * self.reduce(vec_coords[j], N)
            out.append(s)
        return out

    def dot(self, u_coords, v_coords, N):
        "Dot product of two coordinate-vector lists, returned as element coordinates modulo N."
        N = int(N)
        total = vector(Zmod(N), [0] * len(u_coords[0]))
        for i in range(len(u_coords)):
            total += self.mul(u_coords[i], v_coords[i], N)
        return total

    def eval_poly_krylov(self, poly, krylov, N):
        "Evaluate poly(X) on a vector using a precomputed Krylov sequence [v, Xv, ...] modulo N."
        N = int(N)
        R = Zmod(N)
        d = len(krylov[0][0])
        n = len(krylov[0])
        result = [vector(R, [0] * d) for _ in range(n)]
        for j, c in enumerate(poly.list()):
            if j >= len(krylov):
                break
            c_coords = self.coords(c, N)
            for i in range(n):
                result[i] += self.mul(c_coords, krylov[j][i], N)
        return result

    # --- ideal lattices and linear solves -----------------------------------

    def ideal_hnf(self, ideal, N):
        "Cached HNF basis matrix of `ideal` over Zmod(N) (columns span the ideal lattice)."
        N = int(N)
        key = (str(ideal), N)
        if key not in self._ideal_hnf:
            self._ideal_hnf[key] = _compute_ideal_column_hnf(ideal).change_ring(Zmod(N))
        return self._ideal_hnf[key]

    def aux_block(self, ideal, m, N):
        "Cached block-diagonal matrix with m copies of the ideal HNF."
        N = int(N)
        key = (str(ideal), int(m), N)
        if key not in self._aux_blocks:
            self._aux_blocks[key] = block_diagonal_matrix([self.ideal_hnf(ideal, N)] * m)
        return self._aux_blocks[key]

    def lattice_reducer(self, ideal):
        "Cached row-HNF reducer for the ZZ-lattice of `ideal` in integral-basis coordinates."
        key = str(ideal)
        reducer = self._reducers.get(key)
        if reducer is None:
            reducer = _LatticeReducer([self.OK.coordinates(self.K(b)) for b in ideal.basis()])
            self._reducers[key] = reducer
        return reducer

    def trace_gram(self):
        "Cached Gram matrix of the trace form on the integral basis."
        if self._trace_gram is None:
            d = self.degree
            B = self.basis
            self._trace_gram = matrix(ZZ, [[(B[i] * B[j]).trace() for j in range(d)]
                                           for i in range(d)])
        return self._trace_gram

    def in_ideal(self, coords, ideal, N):
        "Test whether the coordinate vector lies in `ideal` modulo N*O_K."
        try:
            self.ideal_hnf(ideal, N).solve_right(self.reduce(coords, N))
            return True
        except Exception:
            return False

    def solve(self, M_coords, rhs_coords, ideal, N, only_existence=False, return_kernel=False):
        """
        Solve M x = rhs over O_K/ideal using Zmod(N) coordinate arithmetic. Auxiliary
        ideal-lattice variables turn this into a linear system over Zmod(N). Returns a Boolean
        if only_existence, else a pair (particular solution, kernel basis) in coordinates.
        """
        N = int(N)
        R = Zmod(N)
        d = self.degree
        m = len(M_coords)
        k = len(M_coords[0]) if m else 0
        if m == 0 or k == 0:
            return True if only_existence else ([], [])

        M_blocks = [[self.left_mult(M_coords[i][j], N) for j in range(k)] for i in range(m)]
        M_aug = block_matrix(R, M_blocks).augment(self.aux_block(ideal, m, N))

        rhs_flat = []
        for row in rhs_coords:
            rhs_flat.extend(list(self.reduce(row, N)))
        rhs = vector(R, rhs_flat)

        try:
            sol = M_aug.solve_right(rhs)
        except Exception:
            if only_existence:
                return False
            raise ValueError("The system has no solution over the residue ring.")
        if only_existence:
            return True

        # Keep only the genuine coordinates (the rest were auxiliary).
        sol_coords = [vector(R, sol[j * d:(j + 1) * d]) for j in range(k)]
        if not return_kernel:
            return sol_coords, []
        kernel = [[vector(R, row[j * d:(j + 1) * d]) for j in range(k)]
                  for row in M_aug.right_kernel_matrix().rows()]
        return sol_coords, kernel

    # --- modular division by a fixed element --------------------------------

    def _div_matrix(self, denominator, ideal, N):
        "Cached augmented matrix for solving denominator*y = numerator modulo `ideal`."
        N = int(N)
        denom = self.coords(denominator, N)
        key = (str(ideal), N, tuple(int(x) for x in denom))
        if key not in self._div_matrices:
            self._div_matrices[key] = self.left_mult(denom, N).augment(self.ideal_hnf(ideal, N))
        return self._div_matrices[key]

    def divide(self, numerator_coords, denominator, ideal, N, target_N, target_ideal=None):
        """
        Return y (coordinates modulo target_N) with denominator*y = numerator modulo `ideal`.
        Tries the fast cached Zmod(N) solve first; if that fails and target_ideal is given,
        falls back to exact division in K followed by reduction. The fallback should be rare.
        """
        N = int(N)
        target_N = int(target_N)
        rhs = self.reduce(numerator_coords, N)
        try:
            sol = self._div_matrix(denominator, ideal, N).solve_right(rhs)
            y = vector(Zmod(N), sol[:self.degree])
            return self.reduce(y, target_N)
        except Exception:
            if target_ideal is None:
                raise ValueError("Division by the chosen element failed modulo the ideal.")
            numer = self.to_OK(numerator_coords)
            q = _OK_to_K_safe(numer, self.K) / _OK_to_K_safe(denominator, self.K)
            q_OK = _fraction_to_OK_mod_ideal(q, target_ideal, self.K)
            return self.coords(q_OK, target_N)

    def divide_to_FP(self, numerator_coords, denominator, ideal, N, P):
        "Divide by `denominator` modulo `ideal`, reduce modulo P, and return the F_P scalar."
        coords = self.divide(numerator_coords, denominator, ideal, N,
                             P.smallest_integer(), target_ideal=P)
        return self.coords_to_FP(coords, P)

    # --- residue-field maps -------------------------------------------------

    def fp_images(self, P):
        "Cached images of the O_K basis in the residue field F_P."
        key = str(P)
        if key not in self._fp_images:
            FP = P.residue_field()
            self._fp_images[key] = [_reduce_into(b, FP, self.K) for b in self.basis]
        return self._fp_images[key]

    def coords_to_FP(self, coords, P):
        "Reduce a coordinate vector to the residue field F_P."
        FP = P.residue_field()
        p = P.smallest_integer()
        return sum((FP(self._lift(c) % p) * bbar for c, bbar in zip(coords, self.fp_images(P))), FP(0))

    def _fp_section(self, P):
        "Cached GF(p)-linear section data used to lift residue-field elements back to O_K."
        key = str(P)
        if key not in self._fp_sections:
            p = P.smallest_integer()
            Fp = GF(p)
            FP = P.residue_field()
            image_coords = [_finite_field_prime_coords(_reduce_into(b, FP, self.K), Fp)
                            for b in self.basis]
            f = len(image_coords[0])
            A = Matrix(Fp, f, self.degree, lambda r, c: image_coords[c][r])
            self._fp_sections[key] = (A, Fp, FP)
        return self._fp_sections[key]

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
        except Exception as e:
            raise RuntimeError(f"Could not lift residue-field element {x!r} to O_K.") from e
        return sum((ZZ(coeffs[i].lift()) * self.basis[i] for i in range(self.degree)), self.OK(0))

    def FP_to_coords(self, x, P):
        "Lift x in O_K/P to O_K and return its coordinates modulo p."
        return self.coords(self.FP_to_OK(x, P), P.smallest_integer())

    # --- canonical residue keys (for the minpoly dictionaries) --------------

    def quotient_module(self, ideal):
        "Cached additive quotient ZZ^d / I used to form canonical residue-class keys."
        key = str(ideal)
        if key not in self._quot_modules:
            lattice = matrix(ZZ, [[ZZ(c) for c in self.OK.coordinates(b)]
                                  for b in ideal.integral_basis()])
            V = ZZ ** self.degree
            self._quot_modules[key] = V / V.span(lattice.rows())
        return self._quot_modules[key]

    def canonical_coords(self, x, ideal):
        "Canonical integral-basis coordinates of x modulo `ideal`."
        Q = self.quotient_module(ideal)
        coords = vector(ZZ, [ZZ(c) for c in self.OK.coordinates(_to_OK(x, self.K))])
        return tuple(ZZ(c) for c in Q(coords).lift())

    def residue_key(self, vec, ideal):
        "Hashable canonical key for the residue class of a vector modulo `ideal`."
        return tuple(self.canonical_coords(x, ideal) for x in vec)


_ARITH_CACHE = {}


def _arith(number_field):
    "Return the (cached) arithmetic engine for a number field."
    key = str(number_field.defining_polynomial())
    engine = _ARITH_CACHE.get(key)
    if engine is None:
        engine = OKArith(number_field)
        _ARITH_CACHE[key] = engine
    return engine


## --------------------------------------------------------------------
## Residue-field linear solver (used for the level-lift systems)
## --------------------------------------------------------------------

def _solve_residue_field(M, vec, prime_ideal, number_field, only_existence=False):
    """
    Solve Mx = vec over the residue field of the given prime ideal. Returns a Boolean if
    only_existence, else a pair (particular solution, kernel basis).
    """
    FP = prime_ideal.residue_field()
    M_F = M.apply_map(lambda x: _reduce_into(x, FP, number_field))
    vec_F = vec.apply_map(lambda x: _reduce_into(x, FP, number_field))
    try:
        sol_F = M_F.solve_right(vec_F)
    except Exception:
        if only_existence:
            return False
        raise ValueError("The system of equations has no solution over the residue field.")
    if only_existence:
        return True
    return sol_F, list(M_F.right_kernel().basis())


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


def _add_sqrt_kernel(M, prime_dict, number_field):
    "For every prime, store ker(Gamma(X)) as a matrix with the basis as columns under 'sqrt_kernel'."
    for p in prime_dict:
        sqrt = prime_dict[p]["sqrt"]
        sqrt_mat = sqrt(M.apply_map(lambda x: _reduce_into(x, GF(p), number_field)))
        prime_dict[p]["sqrt_kernel"] = sqrt_mat.right_kernel().basis_matrix().transpose()


def normalize_vector(vec):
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


def _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, M, number_field):
    """
    Compute W_P(1): the vectors in ker(Gamma(X)) mod P with isotropic Krylov space, normalized
    and returned as O_K representatives in K. 
    """
    arith = _arith(number_field)
    FP = P.residue_field()
    kernel_FP = sqrt_kernel.apply_map(lambda x: _reduce_into(x, FP, number_field))
    M_FP = M.apply_map(lambda x: _reduce_into(x, FP, number_field))

    dker = kernel_FP.ncols()
    if dker == 0:
        return []

    # We may restrict powers to j < deg(Gamma) since K v lies in ker(Gamma(X)).
    # For small kernels, direct projective enumeration beats building a subscheme; we fall back to the subscheme only for large kernels.
    if int(FP.cardinality()) ** max(dker - 1, 0) > 200000:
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
        vector(number_field,
               [_OK_to_K_safe(arith.FP_to_OK(x, P), number_field) for x in normalize_vector(w)])
        for w in raw
    ]


def _add_iso_contractiv_1(M, prime_dict, number_field):
    "For every prime ideal, compute the level-1 isotropic/contractive vectors under 'iso_contractiv_1'."
    for p in prime_dict:
        props = prime_dict[p]
        deg_sqrt = props["sqrt"].degree()
        props["iso_contractiv_1"] = {
            P: _level1_vectors_for_prime_ideal(P, props["sqrt_kernel"], deg_sqrt, M, number_field)
            for P in props["ideals"]
        }


## --------------------------------------------------------------------
## Step 2b --- minimal polynomials and lifting
## --------------------------------------------------------------------

def _get_minimal_poly(vec, level, M, prime_ideal, number_field, min_degree=1):
    """
    Monic polynomial of minimal degree annihilating `vec` modulo P^level. The minimal degree
    is non-decreasing in the level, so `min_degree` (the degree at the previous level) lets us
    pre-build the Krylov sequence and skip doomed low-degree solves.
    """
    arith = _arith(number_field)
    p = prime_ideal.smallest_integer()
    N = int(p ** level)
    ideal = prime_ideal ** level
    Kx = PolynomialRing(number_field, "x")

    vec_coords = arith.vector_coords(vec, N)
    index_unity = next((i for i, x in enumerate(vec) if x == 1), None)

    # Pre-build [v, Xv, ..., X^(min_degree-1) v] without any solve.
    partial_krylov = [vec_coords]
    current = vec_coords
    for _ in range(1, min_degree):
        current = arith.matvec(M, current, N)
        partial_krylov.append(current)

    for degree in range(max(min_degree, 1), M.nrows() + 1):
        current = arith.matvec(M, current, N)

        # Degree-1 fast path: if vec[index_unity] = 1 and X vec = c vec, then c = (X vec)[index_unity].
        if degree == 1 and index_unity is not None:
            c_coords = current[index_unity]
            if all(arith.in_ideal(arith.mul(c_coords, vec_coords[i], N) - arith.reduce(current[i], N),
                                  ideal, N)
                   for i in range(M.nrows())):
                c_K = _OK_to_K_safe(arith.to_OK(c_coords), number_field)
                return Kx([-c_K, number_field(1)])

        # Generic solve: express X^d v as a combination of lower powers.
        system = [[partial_krylov[j][i] for j in range(len(partial_krylov))]
                  for i in range(M.nrows())]
        try:
            coeff_coords, _ = arith.solve(system, current, ideal, N)
            coeff_K = [_OK_to_K_safe(arith.to_OK(c), number_field) for c in coeff_coords]
            return Kx([-c for c in coeff_K] + [number_field(1)])
        except ValueError:
            partial_krylov.append(current)

    raise RuntimeError("Failed to find a minimal polynomial.")


def _prev_level_min_degree(vec, P, level, properties):
    """
    Lower bound on the minimal-polynomial degree of `vec` modulo P^level. The degree is
    non-decreasing in the level, so the parent's degree (recorded during lifting under
    'min_degree_{level}') is a valid bound; falls back to 1 if unavailable.
    """
    if level <= 1:
        return 1
    hints = properties.get(f"min_degree_{level}", {}).get(P, {})
    if not hints:
        return 1
    arith = _arith(P.ring())
    return hints.get(arith.residue_key(vec, P ** level), 1)


def _add_minpolys(level, M, prime_dict, number_field):
    "Store, under 'minpoly_{level}', a minimal-degree monic annihilator for each vector in iso_contractiv_{level}."
    arith = _arith(number_field)
    total = sum(len(prime_dict[p][f"iso_contractiv_{level}"][P])
                for p in prime_dict for P in prime_dict[p]["ideals"])
    done = 0
    print()
    for p in prime_dict:
        props = prime_dict[p]
        props[f"minpoly_{level}"] = {}
        for P in props["ideals"]:
            props[f"minpoly_{level}"][P] = {}
            for vec in props[f"iso_contractiv_{level}"][P]:
                min_degree = _prev_level_min_degree(vec, P, level, props)
                minpoly = _get_minimal_poly(vec, level, M, P, number_field, min_degree)
                props[f"minpoly_{level}"][P][arith.residue_key(vec, P ** level)] = minpoly
                done += 1
                print(f"\rProcessed {done}/{total}", end="", flush=True)


def _normalize_FP_entries(entries):
    "Scale a tuple of F_P entries so that the first nonzero entry is 1."
    for x in entries:
        if x != 0:
            return tuple(y / x for y in entries)
    return tuple(entries)


def _vector_to_FP(vec, P):
    "Reduce a vector of scalars to the residue field F_P."
    arith = _arith(P.ring())
    p = P.smallest_integer()
    return [arith.coords_to_FP(arith.coords(x, p), P) for x in vec]


def _key_to_FP(key, P):
    "Reduce a stored residue key to F_P entries."
    arith = _arith(P.ring())
    return [arith.coords_to_FP(coords, P) for coords in key]


def _get_stored_minpoly(vec, P, level, properties):
    """
    Retrieve the stored minimal polynomial for `vec` modulo P^level. Level-1 vectors are
    tracked only up to scalar multiplication, so at level 1 we fall back to a projective match.
    """
    arith = _arith(P.ring())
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


def _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrtpoly, M):
    """
    Lift `vec` from level e to e+1, raising the level of isotropy and contractivity by one, 
    keeping one entry exactly equal to 1. Returns all lifts, possibly none.
    """
    number_field = P.ring()
    arith = _arith(number_field)
    FP = P.residue_field()
    e = current_level
    p = int(P.smallest_integer())
    N = p ** (e + 1)
    ideal = P ** (e + 1)

    vec_coords = arith.vector_coords(vec, N)
    n = len(vec_coords)
    index_unity = next((i for i, x in enumerate(vec) if x == 1), None)
    if index_unity is None:
        raise ValueError("Expected a normalized vector with one entry exactly equal to 1.")
    vec_coords[index_unity] = arith.coords(arith.OK(1), N)

    M_FP = M.apply_map(lambda x: _reduce_into(x, FP, number_field))
    deg_level = minpoly_level.degree()
    deg_sum = deg_level + minpoly_1.degree()

    krylov = [vec_coords]
    while len(krylov) < max(deg_level + 1, deg_sum):
        krylov.append(arith.matvec(M, krylov[-1], N))

    pi_e = uniformizer ** e
    pi_e_coords = arith.coords(pi_e, N)

    # Keep the distinguished unit entry fixed.
    eq_unity = matrix(FP, 1, n, [FP(1) if i == index_unity else FP(0) for i in range(n)])

    # Contractivity: Gamma(X) Q_e(X) delta = -Gamma(X) r.
    sqrt_M_FP = _cast_poly(sqrtpoly, FP, number_field)(M_FP)
    eq_contractive = _cast_poly(minpoly_level, FP, number_field)(M_FP) * sqrt_M_FP
    r_FP = vector(FP, [arith.divide_to_FP(rc, pi_e, ideal, N, P)
                       for rc in arith.eval_poly_krylov(minpoly_level, krylov, N)])
    rhs_contractive = -sqrt_M_FP * r_FP

    if p == 2:
        # For p = 2 the 2 w^T X^j delta rows vanish in F_P; reject immediately if isotropy fails.
        iso_residue = [arith.dot(vec_coords, krylov[j], N) for j in range(deg_sum)]
        if any(arith.divide_to_FP(rc, pi_e, ideal, N, P) != FP(0) for rc in iso_residue):
            return []
        eqn = eq_contractive.stack(eq_unity)
        rhs = vector(FP, rhs_contractive.list() + [FP(0)])
    else:
        eq_isotropic = matrix(FP, [
            [arith.coords_to_FP(arith.scalar_mul(2, krylov[j][i], N), P) for i in range(n)]
            for j in range(deg_sum)])
        iso_residue = [arith.dot(vec_coords, krylov[j], N) for j in range(deg_sum)]
        rhs_isotropy = vector(FP, [-arith.divide_to_FP(rc, pi_e, ideal, N, P) for rc in iso_residue])
        eqn = eq_contractive.stack(eq_isotropic).stack(eq_unity)
        rhs = vector(FP, rhs_contractive.list() + rhs_isotropy.list() + [FP(0)])

    try:
        particular, kernel = _solve_residue_field(eqn, rhs, P, number_field)
    except Exception:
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

    # Assemble lifts omega = w + pi^e delta and verify isotropy over O_K/P^(e+1).
    check_range = max(deg_sum, 2 * deg_level)
    lifts = []
    for sol in solutions:
        omega_coords = []
        for i in range(n):
            delta = arith.reduce(arith.FP_to_coords(sol[i], P), N)
            omega_coords.append(arith.reduce(vec_coords[i], N) + arith.mul(pi_e_coords, delta, N))
        omega_coords[index_unity] = arith.coords(arith.OK(1), N)

        Xk, ok = omega_coords, True
        for j in range(check_range):
            if not arith.in_ideal(arith.dot(omega_coords, Xk, N), ideal, N):
                ok = False
                break
            if j + 1 < check_range:
                Xk = arith.matvec(M, Xk, N)

        if ok:
            entries = [_OK_to_K_safe(arith.to_OK(c), number_field) for c in omega_coords]
            entries[index_unity] = number_field(1)
            lifts.append(vector(number_field, entries))
    return lifts


def _add_iso_contractiv(M, current_level, prime_dict):
    """
    Lift the vectors to raise the isotropy/contractivity level by one, stored under
    iso_contractiv_{level+1}. Each child also records a lower bound on its minimal-polynomial
    degree (the parent's degree) under min_degree_{level+1}, consumed by `_get_minimal_poly`.
    """
    total = sum(len(prime_dict[p][f"iso_contractiv_{current_level}_liftable"][P])
                for p in prime_dict for P in prime_dict[p]["ideals"])
    done = 0
    print()
    next_level = current_level + 1
    for p in prime_dict:
        props = prime_dict[p]
        props[f"iso_contractiv_{next_level}"] = {}
        props[f"min_degree_{next_level}"] = {}
        for P in props["ideals"]:
            arith = _arith(P.ring())
            uniformizer = props["uniformizers"][P]
            sqrt = props["sqrt"]
            lifted = []
            degree_hint = {}
            for vec in props[f"iso_contractiv_{current_level}_liftable"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, props)
                child_lifts = _get_isocon_lifts(vec, P, uniformizer, current_level,
                                                minpoly_level, minpoly_1, sqrt, M)
                for child in child_lifts:
                    degree_hint[arith.residue_key(child, P ** next_level)] = minpoly_level.degree()
                lifted += child_lifts
                done += 1
                print(f"\rProcessed {done}/{total}", end="", flush=True)
            props[f"iso_contractiv_{next_level}"][P] = lifted
            props[f"min_degree_{next_level}"][P] = degree_hint


## --------------------------------------------------------------------
## Step 2c --- strong isotropy filter (isotropy up to level P^(2e))
## --------------------------------------------------------------------

def _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M):
    """
    Whether `vec` admits a lift whose Krylov space is isotropic up to level P^(2e), without computing the lifts explicitly.
    """
    number_field = P.ring()
    arith = _arith(number_field)
    p = P.smallest_integer()
    e = current_level
    N_e, N_2e = int(p ** e), int(p ** (2 * e))
    ideal_e, ideal_2e = P ** e, P ** (2 * e)

    degree = minpoly_level.degree()
    if degree <= 0:
        return False

    vec_coords = arith.vector_coords(vec, N_2e)
    krylov = [vec_coords]
    while len(krylov) < 2 * degree:
        krylov.append(arith.matvec(M, krylov[-1], N_2e))

    pi_e = uniformizer ** e
    eqn = [[arith.reduce(arith.scalar_mul(2, krylov[j][i], N_2e), N_e)
            for i in range(len(vec_coords))]
           for j in range(2 * degree)]
    iso_residue = [arith.dot(vec_coords, krylov[j], N_2e) for j in range(2 * degree)]

    # numerator/pi^e is determined modulo P^e, so we reduce into O_K/P^e; target_ideal=ideal_e
    # also enables the exact-K fallback when the fast modular solve misses an existing solution.
    try:
        rhs = [arith.scalar_mul(-1, arith.divide(rc, pi_e, ideal_2e, N_2e, N_e,
                                                 target_ideal=ideal_e), N_e)
               for rc in iso_residue]
    except NotDivisible:
        return False
    return arith.solve(eqn, rhs, ideal_e, N_e, only_existence=True)


def _filter_isoliftable(current_level, M, prime_dict, number_field):
    "Keep the vectors admitting a lift isotropic up to double the current level, under iso_contractiv_{level}_liftable."
    total = sum(len(prime_dict[p][f"iso_contractiv_{current_level}"][P])
                for p in prime_dict for P in prime_dict[p]["ideals"])
    done = 0
    print()
    for p in prime_dict:
        props = prime_dict[p]
        props[f"iso_contractiv_{current_level}_liftable"] = {}
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            liftable = []
            for vec in props[f"iso_contractiv_{current_level}"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                if _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M):
                    liftable.append(vec)
                done += 1
                print(f"\rProcessed {done}/{total}", end="", flush=True)
            props[f"iso_contractiv_{current_level}_liftable"][P] = liftable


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
    Coordinate vectors (mod N) of the unit residues of O_K/E, i.e. those coprime to P
    (equivalently nonzero in F_P, since E is a prime power). 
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
    CRT-lift the scalar multiples of the contractive/(strongly) isotropic vectors into residue
    classes modulo ell*O_K (= target_ideal).
    """
    #  All arithmetic is routed through the shared OKArith engine modulo N = smallest integer in
    # target_ideal (N*O_K subset target_ideal, so reducing mod N then mod the ideal lattice is
    # exact). Results are reduced with the shared row-HNF reducer, folded across primes with
    # deduplication, collapsed up to sign, and the coordinate -> K conversion is cached.
    arith = _arith(number_field)
    OK = arith.OK
    d = arith.degree
    N = int(target_ideal.smallest_integer())
    R = Zmod(N)

    relevant_primes = [P for P in ideal_to_exponent if ideal_to_exponent[P] > 0]
    exponentiated = [P ** ideal_to_exponent[P] for P in relevant_primes]
    if not exponentiated:
        return []

    # CRT idempotents (as O_K elements), in integral-basis coordinates modulo N.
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

        # Apply the CRT idempotent to every entry.
        prepped = [[arith.mul(local_ones_coords[i], arith.coords(x, N), N) for x in v]
                   for v in raw]
        flat = [entry for pvec in prepped for entry in pvec]
        if not flat:
            return []
        counts = [len(pvec) for pvec in prepped]

        # Multiply all prepped entries by each unit at once via the cached left-multiplication.
        Prep = column_matrix(R, flat)
        contrib = set()
        for uc in _unit_residue_coords(exponentiated[i], P, arith, N):
            cols = (arith.left_mult(uc, N) * Prep).columns()
            idx = 0
            for cnt in counts:
                contrib.add(tuple(reducer.reduce([int(x) for x in cols[idx + j]])
                                  for j in range(cnt)))
                idx += cnt
        contributions.append(list(contrib))

    if any(len(c) == 0 for c in contributions):
        return []

    # Fold contributions across primes, reducing and deduplicating as we go.
    current = contributions[0]
    n = len(current[0])
    for nxt in contributions[1:]:
        combined = set()
        for a in current:
            for b in nxt:
                combined.add(tuple(
                    reducer.reduce([a[k][t] + b[k][t] for t in range(d)]) for k in range(n)))
        current = list(combined)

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
            val = _OK_to_K_safe(arith.to_OK(vector(ZZ, coord_tuple)), number_field)
            entry_cache[coord_tuple] = val
        return val

    return [vector(number_field, [_entry_to_K(entry) for entry in v]) for v in current]


def _get_closest_vector_cost(ell, number_field, residue_vecs):
    """
    Distance of each residue-class representative to ell*O_K under the ell-twisted trace norm,
    solved as a closest-vector problem via LLL. 
    """
    # The LLL data and the "divide by ell" matrix are precomputed once; each residue is then one matrix-vector product plus one CVP call.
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

import warnings
def _get_max_delta_ball(vecs, ell, residue_to_cost, number_field, tolerance_factor=1.01):
    "Candidate perturbations in the lattice ell*O_K, from the lookahead radius bound."
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="cypari2 leaked") 
    arith = _arith(number_field)
    r = number_field.degree()

    # The radius is a heuristic tolerance bound, so evaluate it in RR. Exact sqrt() here would
    # compare sums of square roots via QQbar (a compositum of number fields), which is slow and
    # triggers the cypari2 PARI-stack leak warning.
    max_tau = [max(QQ(residue_to_cost[co]) for co in vec) for vec in vecs]
    sum_tau = [sum(QQ(residue_to_cost[co]) for co in vec) for vec in vecs]
    max_radius = float(tolerance_factor) * max(
        (RR(max_tau[i]).sqrt() + RR(r - sum_tau[i] + max_tau[i]).sqrt())
        for i in range(len(vecs)))

    B = arith.basis
    coordinate_lists = IntegralLattice(arith.trace_gram()).short_vectors(floor(max_radius ** 2) + 1)
    deltas = []
    for lst in coordinate_lists:
        deltas += [sum(ell * co[i] * B[i] for i in range(r)) for co in lst]
    return deltas

# For the lifting search we pre-tabulate the two expensive per-candidate quantities:
#   emb_sq : the squared real embeddings sigma_m(x)^2 (spent-budget constraint),
#   trace  : the tracial cost ((x/ell)^2).trace()    (lookahead constraint).
_Candidate = namedtuple("_Candidate", ["val", "emb_sq", "trace"])


def _filter_candidates(cand_lists, r, ell_emb_sq, minimal_costs, tolerance_factor=1.01):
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
            budget = tolerance_factor * (ell_emb_sq[m] - spent)
            for i in non_frozen:
                cand_lists[i] = [c for c in cand_lists[i] if c.emb_sq[m] <= budget]

        # Lookahead constraint on the tracial norm.
        spent_tr = sum(cand_lists[i][0].trace for i in frozen)
        minimal_spend = sum(minimal_costs[i] for i in non_frozen)
        for i in non_frozen:
            budget = tolerance_factor * (r - spent_tr - minimal_spend + minimal_costs[i])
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
## Parallelization
## --------------------------------------------------------------------
##
## Processing many vectors is a major time factor, which motivates parallelizing. For small
## task counts the @parallel dispatch overhead exceeds the work, and serial execution reuses
## the per-process arithmetic caches; we therefore fall back to serial below a threshold.

_STEP2_PARALLEL_THRESHOLD = 500


@parallel
def _compute_single_minpoly(prime, P, vec, level, M, number_field, min_degree):
    arith = _arith(number_field)
    vec_OK = vector(number_field, [_OK_to_K_safe(_to_OK(x, number_field), number_field) for x in vec])
    minpoly = _get_minimal_poly(vec_OK, level, M, P, number_field, min_degree)
    return prime, P, arith.residue_key(vec_OK, P ** level), minpoly


def _add_minpolys_parallel(level, M, prime_dict, number_field):
    "Parallel variant of `_add_minpolys`; the previous level's degree is passed as a lower bound."
    tasks = []
    for prime, props in prime_dict.items():
        for P in props["ideals"]:
            for vec in props[f"iso_contractiv_{level}"][P]:
                min_degree = _prev_level_min_degree(vec, P, level, props)
                tasks.append((prime, P, vec, level, M, number_field, min_degree))

    if len(tasks) < _STEP2_PARALLEL_THRESHOLD:
        return _add_minpolys(level, M, prime_dict, number_field)

    for props in prime_dict.values():
        props[f"minpoly_{level}"] = {P: {} for P in props["ideals"]}

    done = 0
    print()
    for _, (prime, P, key, minpoly) in _compute_single_minpoly(tasks):
        prime_dict[prime][f"minpoly_{level}"][P][key] = minpoly
        done += 1
        print(f"\rProcessed {done}/{len(tasks)}", end="", flush=True)


@parallel
def _compute_single_iso_contractiv_1(prime, P, sqrt_kernel, deg_sqrt, M, number_field):
    return prime, P, _level1_vectors_for_prime_ideal(P, sqrt_kernel, deg_sqrt, M, number_field)


def _add_iso_contractiv_1_parallel(M, prime_dict, number_field):
    "Parallel variant of `_add_iso_contractiv_1`."
    tasks = []
    for prime, props in prime_dict.items():
        props["iso_contractiv_1"] = {}
        deg_sqrt = props["sqrt"].degree()
        for P in props["ideals"]:
            tasks.append((prime, P, props["sqrt_kernel"], deg_sqrt, M, number_field))

    if len(tasks) < _STEP2_PARALLEL_THRESHOLD:
        return _add_iso_contractiv_1(M, prime_dict, number_field)

    done = 0
    print()
    for _, (prime, P, vectors) in _compute_single_iso_contractiv_1(tasks):
        prime_dict[prime]["iso_contractiv_1"][P] = vectors
        done += 1
        print(f"\rProcessed {done}/{len(tasks)}", end="", flush=True)


@parallel
def _compute_single_isocon_lift(prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M):
    lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M)
    return prime, P, lifts, minpoly_level.degree()


def _add_iso_contractiv_parallel(M, current_level, prime_dict):
    "Parallel variant of `_add_iso_contractiv` (also records the next-level degree hints)."
    next_level = current_level + 1
    tasks = []
    for prime, props in prime_dict.items():
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            sqrt = props["sqrt"]
            for vec in props[f"iso_contractiv_{current_level}_liftable"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, props)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M))

    if len(tasks) < _STEP2_PARALLEL_THRESHOLD:
        return _add_iso_contractiv(M, current_level, prime_dict)

    for props in prime_dict.values():
        props[f"iso_contractiv_{next_level}"] = {P: [] for P in props["ideals"]}
        props[f"min_degree_{next_level}"] = {P: {} for P in props["ideals"]}

    done = 0
    print()
    for _, (prime, P, lifts, parent_degree) in _compute_single_isocon_lift(tasks):
        props = prime_dict[prime]
        if lifts:
            arith = _arith(P.ring())
            props[f"iso_contractiv_{next_level}"][P].extend(lifts)
            hint = props[f"min_degree_{next_level}"][P]
            for child in lifts:
                hint[arith.residue_key(child, P ** next_level)] = parent_degree
        done += 1
        print(f"\rProcessed {done}/{len(tasks)}", end="", flush=True)


@parallel
def _compute_single_filter(prime, P, vec, uniformizer, current_level, minpoly_level, M):
    return prime, P, vec, _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M)


def _filter_isoliftable_parallel(current_level, M, prime_dict, number_field):
    "Parallel variant of `_filter_isoliftable`."
    tasks = []
    for prime, props in prime_dict.items():
        for P in props["ideals"]:
            uniformizer = props["uniformizers"][P]
            for vec in props[f"iso_contractiv_{current_level}"][P]:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, props)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, M))

    if len(tasks) < _STEP2_PARALLEL_THRESHOLD:
        return _filter_isoliftable(current_level, M, prime_dict, number_field)

    for props in prime_dict.values():
        props[f"iso_contractiv_{current_level}_liftable"] = {P: [] for P in props["ideals"]}

    done = 0
    print()
    for _, (prime, P, vec, is_liftable) in _compute_single_filter(tasks):
        if is_liftable:
            prime_dict[prime][f"iso_contractiv_{current_level}_liftable"][P].append(vec)
        done += 1
        print(f"\rProcessed {done}/{len(tasks)}", end="", flush=True)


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
    """
    _cospectral_banner("Searching orthogonal matrices over number field")
    return _search_orthogonal_matrices(M, number_field, max_prime_size)


def _search_orthogonal_matrices(M, number_field, max_prime_size=10000):
    if not number_field.is_totally_real():
        raise Exception("The number field is not totally real.")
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
            print("The discriminant is not divisible by any ramified primes or primes squared, "
                  "for primes below the given threshold.")
        else:
            print("The discriminant is not divisible by any ramified primes or primes squared. "
                  "There do not exist any non-trivial orthogonal matrices over the given number "
                  "field with Q^TXQ again integral.")
        return [identity]

    print(f"-> Found {len(prime_dict)} relevant primes, namely p={', '.join(map(str, prime_dict))}")
    with _time_block("Computing prime ideal factorization"):
        _add_prime_ideals(prime_dict, number_field)
    print(f"-> Found a total of {sum(len(v['ideals']) for v in prime_dict.values())} relevant prime ideals. "
          f"Specifically, {', '.join(str(len(v['ideals'])) for v in prime_dict.values())} relevant ideals above "
          f"p={', '.join(map(str, prime_dict))}.")
    print()
    print("Square-free sufficient condition is not applicable. Starting search for potential orthogonal matrices.")
    print()

    # ---- Step 2: level bounds ----
    print("Step 2: Level bounds".center(70, "·"))
    print()
    with _time_block("Computing approximate square root of characteristic polynomial"):
        _add_sqrts(prime_dict)
    sqrt_degrees = [prime_dict[p]["sqrt"].degree() for p in prime_dict]
    print(f"-> Found sqrt polynomials with degrees ranging from {np.min(sqrt_degrees)} to {np.max(sqrt_degrees)}")
    with _time_block("Computing kernel of square root"):
        _add_sqrt_kernel(M, prime_dict, number_field)
    with _time_block("Computing vectors with isotropic and contractive Krylov space of level 1"):
        _add_iso_contractiv_1_parallel(M, prime_dict, number_field)

    def _count(key):
        return sum(len(prime_dict[p][key][P]) for p in prime_dict for P in prime_dict[p]['ideals'])

    num_vectors = _count('iso_contractiv_1')
    print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together. "
          f"(Here and below, vectors are counted up to multiplication by units.)")
    if num_vectors == 0:
        return [identity]

    current_level = 1
    while num_vectors > 0:
        with _time_block(f"Computing minimal polynomials at level {current_level}"):
            _add_minpolys_parallel(current_level, M, prime_dict, number_field)
        minpoly_degrees = [poly.degree() for p in prime_dict
                           for poly_dict in prime_dict[p][f"minpoly_{current_level}"].values()
                           for poly in poly_dict.values()]
        print(f"-> Found polynomials with degrees ranging from {np.min(minpoly_degrees)} to {np.max(minpoly_degrees)}")

        with _time_block("Filtering for vectors that admit lift with stronger isotropy"):
            _filter_isoliftable_parallel(current_level, M, prime_dict, number_field)
        num_vectors = _count(f'iso_contractiv_{current_level}_liftable')
        print(f"-> Reduced to {num_vectors} liftable vectors.")

        if num_vectors > 0:
            with _time_block(f"Computing vectors with isotropic and contractive Krylov space "
                             f"of level {current_level + 1}"):
                _add_iso_contractiv_parallel(M, current_level, prime_dict)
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

    print(f"-> Found {len(orthogonal_matrices)} non-trivial orthogonal matrices whose "
          f"conjugation action lands in the ring of integers.")
    return orthogonal_matrices + [identity]