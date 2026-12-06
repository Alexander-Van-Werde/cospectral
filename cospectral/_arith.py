"""Fast arithmetic in O_K / N O_K for the search of ``search.py``.

SageMath's generic quotient rings are slow for the operations in Step 2 of the search.  A significant speedup was
enabled by instead representing elements of O_K/N by their integral-basis coordinate vectors over Zmod(N) and
implementing the ring and linear-algebra operations directly.  ``field_arith(K)`` returns the shared engine for K.

This module is internal to the ``cospectral`` package; see ``__init__.py`` for the license.
"""

from sage.matrix.constructor import matrix
from sage.matrix.special import block_diagonal_matrix, block_matrix, column_matrix, identity_matrix
from sage.misc.cachefunc import cached_function, cached_method
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer_ring import ZZ


# SageMath 10.10 corrupts matrices over Z/N derived from large FLINT matrices (as built by block_matrix and stack).
# Its solve_right then rejects valid solutions over a prime field. The following function is a patch for this;
# tests/run_solver_tests.py checks that the solvers behave correctly.
def solve_right(A, b):
    "A solution x of A x = b for a vector b; raises ValueError if there is none."
    x = A.solve_right(b, check=False)   # check=False skips Sage's faulty test of A x == b
    if not (A * x - b).is_zero():
        raise ValueError("matrix equation has no solution")
    return x


class LatticeReducer:
    "Fast reduction of integer coordinate vectors modulo a full-rank lattice via its row HNF."
    def __init__(self, basis_rows):
        H = matrix(ZZ, basis_rows).hermite_form()
        self.H = [[int(h) for h in row] for row in H.rows()]

    def reduce(self, v):
        "Canonical representative of v in the fundamental domain of the lattice."
        v = list(v)
        for i, Hi in enumerate(self.H):
            q = v[i] // Hi[i]
            v[i:] = [x - q * h for x, h in zip(v[i:], Hi[i:])]
        return tuple(v)


class OKArith:
    """Cached coordinate arithmetic in O_K / N O_K, plus residue-ring linear solvers.

    An element of O_K/N is represented by its integral-basis coordinate vector over Zmod(N) (this ring is NOT
    O_K/N itself), and a vector over O_K/N by the n x d matrix whose rows are the coordinates of its entries.  Ring
    arithmetic is coordinate-wise over Zmod(N); congruences modulo an ideal containing N are imposed separately, as
    extra linear equations with the ideal's HNF basis.

    Every cache depends only on the field, so one engine is shared by all searches over that field.
    """
    def __init__(self, number_field):
        self.K = number_field
        self.OK = number_field.maximal_order()
        self.basis = self.OK.basis()
        self._K_basis = [number_field(b) for b in self.basis]   # arithmetic in K is much faster than in O_K
        self.degree = self.OK.rank()

    # --- coordinates -------------------------------------------------------------------------------------------
    def integral_coords(self, x):
        "Integral-basis coordinates (over ZZ) of an element x of O_K."
        return vector(ZZ, self.OK.coordinates(x))

    def coords(self, x, N):
        "Integral-basis coordinates of an element x of O_K, reduced modulo N."
        return self.integral_coords(x).change_ring(Zmod(N))

    def reduce(self, coords, N):
        "Reduce a coordinate vector modulo N."
        return vector(Zmod(N), [ZZ(c) for c in coords])

    def coords_matrix(self, stored_vec, N):
        "A stored vector of coordinate tuples as one n x d Zmod(N) matrix (row i = component i)."
        return matrix(Zmod(N), [list(c) for c in stored_vec])

    def from_coords(self, coords):
        "The element of O_K (as an element of K) with the given integral-basis coordinates."
        return sum((ZZ(c) * b for c, b in zip(coords, self._K_basis)), self.K(0))

    @cached_method
    def one_coords(self):
        "Integral-basis coordinates of 1, as a tuple of integers."
        return tuple(self.integral_coords(self.OK(1)))

    # --- ring multiplication -----------------------------------------------------------------------------------
    @cached_method
    def _structure_constants(self, N):
        "The d x d^2 matrix over Zmod(N) with column a*d + b equal to coords(basis[a] * basis[b])."
        T = column_matrix(Zmod(N), [self.integral_coords(a * b) for a in self.basis for b in self.basis])
        T.set_immutable()
        return T

    def left_mult(self, a_coords, N):
        "Matrix over Zmod(N) of multiplication by the element with coordinates a_coords (cached)."
        return self._left_mult(tuple(ZZ(c) % N for c in a_coords), N)

    @cached_method
    def _left_mult(self, a, N):
        # Column j is coords(a * basis[j]) = sum_i a_i coords(basis[i] * basis[j]), i.e. T * (a tensor I_d).
        R = Zmod(N)
        L = self._structure_constants(N) * column_matrix(R, [a]).tensor_product(identity_matrix(R, self.degree))
        L.set_immutable()
        return L

    def scale(self, a_coords, W, N):
        "Multiply every entry (row) of the coordinate matrix W by the element with coordinates a_coords."
        return W * self.left_mult(a_coords, N).transpose()

    def cache_size(self):
        """Warmth proxy for the shared cache, used by _dispatch: the number of cached multiplication matrices, the
        only cache that keeps growing as new field elements appear."""
        return len(self._left_mult.cache)

    # --- Krylov polynomial evaluation and batched moments ------------------------------------------------------
    def eval_poly_krylov(self, poly, krylov, N):
        "poly(X) w modulo N, as an n x d coordinate matrix, from the Krylov sequence krylov = [w, Xw, ...]."
        result = matrix(Zmod(N), krylov[0].nrows(), self.degree)
        for c, K_j in zip(poly.list(), krylov):
            result += self.scale(self.coords(c, N), K_j, N)
        return result

    def moments(self, W, Vs, N):
        "The d x J matrix whose column j is coords(sum_i W_i * (V_j)_i), for coordinate matrices W and V_j in Vs."
        Wt = W.transpose()
        VB = column_matrix(Zmod(N), [(Wt * Vj).list() for Vj in Vs])   # d^2 x J, row-major index a*d+b
        return self._structure_constants(N) * VB

    # --- ideals ------------------------------------------------------------------------------------------------
    @cached_method
    def lattice_reducer(self, ideal):
        "Row-HNF reducer for the ZZ-lattice of `ideal` in integral-basis coordinates."
        return LatticeReducer([self.integral_coords(b) for b in ideal.integral_basis()])

    @cached_method
    def ideal_hnf(self, ideal, N):
        "Matrix over Zmod(N) whose columns are the HNF basis of `ideal`."
        H = matrix(Zmod(N), self.lattice_reducer(ideal).H).transpose()
        H.set_immutable()
        return H

    def ideal_vanishes_mod_N(self, ideal, N):
        "Whether `ideal` reduces to the zero submodule modulo N (then congruences modulo it are those modulo N)."
        return self.ideal_hnf(ideal, N).is_zero()

    @cached_method
    def aux_block(self, ideal, m, N):
        "Block-diagonal matrix with m copies of the ideal HNF."
        block = block_diagonal_matrix([self.ideal_hnf(ideal, N)] * m)
        block.set_immutable()
        return block

    def in_ideal(self, coords, ideal):
        "Whether the element with the given coordinates (modulo some N in `ideal`) lies in `ideal`."
        return not any(self.lattice_reducer(ideal).reduce(ZZ(c) for c in coords))

    def residue_key(self, vec, ideal):
        "Hashable canonical key for the residue class of a (coordinate) vector modulo `ideal`."
        reducer = self.lattice_reducer(ideal)
        return tuple(reducer.reduce(int(c) for c in x) for x in vec)

    @cached_method
    def trace_gram(self):
        "Gram matrix of the trace form on the integral basis."
        B = self.basis
        return matrix(ZZ, [[(a * b).trace() for b in B] for a in B])

    # --- residue-ring linear solvers ---------------------------------------------------------------------------
    def solve(self, M_coords, rhs_coords, ideal, N):
        """A solution of M x = rhs over O_K/ideal via Zmod(N) coordinate arithmetic, as a list of coordinate
        vectors (one per unknown); raises ValueError (from solve_right) if there is none."""
        R = Zmod(N)
        d = self.degree
        M_aug = block_matrix(R, [[self.left_mult(c, N) for c in row] for row in M_coords])
        if not self.ideal_vanishes_mod_N(ideal, N):
            M_aug = M_aug.augment(self.aux_block(ideal, len(M_coords), N))
        rhs = vector(R, [x for row in rhs_coords for x in self.reduce(row, N)])
        sol = solve_right(M_aug, rhs)
        return [vector(R, sol[j * d:(j + 1) * d]) for j in range(len(M_coords[0]))]   # drop the auxiliaries

    def solve_exists(self, M_coords, rhs_coords, ideal, N):
        "Whether M x = rhs is solvable over O_K/ideal."
        try:
            self.solve(M_coords, rhs_coords, ideal, N)
            return True
        except ValueError:
            return False

    def divide_many(self, numerators, denominator, ideal, N, target_N):
        """Quotients y with denominator*y = numerator modulo `ideal`, for several numerators at once.

        Returns the quotient coordinate vectors reduced modulo target_N, in input order.  Raises ValueError if a
        numerator is not divisible; the callers divide by pi^e numerators that lie in P^e, so this does not happen.
        """
        div_matrix = self.left_mult(self.coords(denominator, N), N)
        if not self.ideal_vanishes_mod_N(ideal, N):
            div_matrix = div_matrix.augment(self.ideal_hnf(ideal, N))
        RHS = column_matrix(Zmod(N), [self.reduce(num, N) for num in numerators])
        # Sage's own check is safe here as div_matrix is small; the check of solve_right above fails with many RHS
        # columns.  lift(): in SageMath 10.10, slicing this solution can crash when RHS has many columns.
        quotient = div_matrix.solve_right(RHS).lift()[:self.degree]   # first d rows = the quotient
        return [self.reduce(col, target_N) for col in quotient.columns()]

    # --- residue field F_P = O_K/P -----------------------------------------------------------------------------
    @cached_method
    def fp_images(self, P):
        "Images of the integral basis in the residue field F_P."
        FP = P.residue_field()
        return vector(FP, [FP(b) for b in self.basis])

    def rows_to_FP(self, coord_matrix, P):
        "The F_P vector of residues of the rows (coordinate vectors) of coord_matrix."
        return coord_matrix.change_ring(ZZ).change_ring(P.residue_field()) * self.fp_images(P)

    def FP_to_coords(self, x, P):
        "Integral-basis coordinates of a representative in O_K of x in F_P, the representative of 1 being 1."
        return self.one_coords() if x == 1 else tuple(self.integral_coords(P.residue_field().lift(x)))


@cached_function
def field_arith(number_field):
    "The shared arithmetic engine for `number_field` (built on first use)."
    return OKArith(number_field)
