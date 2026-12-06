"""Brute-force computations of the objects of the search, directly from their definitions, for tiny inputs.

Nothing here uses the ``cospectral`` package: these functions are the reference that ``run_unit_tests.py`` compares the search
with. Notation as in ``adapter.py``. The definitions used, for a prime ideal P of O_K and e >= 1:

* K_X(w) is Gamma-contractive modulo P^e if Gamma(X) q = 0 modulo P^(k+1) for every k < e and every q in K_X(w) with
  q = 0 modulo P^k;
* K_X(w) is isotropic modulo P^k if q^T q' = 0 modulo P^k for all q, q' in K_X(w), i.e. w^T X^j w = 0 modulo P^k for
  all j <= 2n - 2 (X is symmetric and K_X(w) is spanned by w, ..., X^(n-1) w);
* Gamma is the product of g^floor(m/2) over the irreducible factors g of multiplicity m of the characteristic
  polynomial of X modulo P, factored over the residue field of P.

For speed, Steps 2b-2c work with elements of O_K as integer coordinate vectors in an integral basis (Sage's own
ideal membership test is too slow for enumeration); ``Order`` and ``Quotient`` implement that arithmetic.
"""

from functools import reduce
from itertools import combinations, product
from operator import or_

from sage.all import QQ, RealField, ZZ, ceil, floor, matrix, prod, vector


class Order:
    "The ring of integers O_K as Z^d, with elements given by their coordinates in an integral basis."

    def __init__(self, K):
        self.K = K
        OK = K.maximal_order()
        self.basis = [K(b) for b in OK.basis()]
        self.d = len(self.basis)
        self._coordinates = OK.coordinates
        self.table = [[self.coords(b * c) for c in self.basis] for b in self.basis]

    def coords(self, x):
        "The coordinates of x, an element of O_K."
        c = self._coordinates(self.K(x))
        assert all(t in ZZ for t in c), f"{x} is not integral"
        return tuple(int(t) for t in c)

    def mul(self, a, b):
        out = [0] * self.d
        for i, s in enumerate(a):
            if s:
                for j, t in enumerate(b):
                    if t:
                        m = s * t
                        for l, u in enumerate(self.table[i][j]):
                            out[l] += m * u
        return tuple(out)

    def power(self, a, k):
        out = self.coords(1)
        for _ in range(k):
            out = self.mul(out, a)
        return out


def _add(a, b):
    return tuple(s + t for s, t in zip(a, b))


class Quotient:
    "O_K modulo a nonzero ideal I: canonical representatives, by reduction modulo the Hermite normal form of I."

    def __init__(self, order, I):
        H = matrix(ZZ, [order.coords(b) for b in I.integral_basis()]).echelon_form()
        self.H = [[int(t) for t in row] for row in H.rows()]

    def reduce(self, c):
        c = list(c)
        for i, row in enumerate(self.H):
            q = c[i] // row[i]
            if q:
                c = [s - q * t for s, t in zip(c, row)]
        return tuple(c)

    def is_zero(self, c):
        return not any(self.reduce(c))


class PrimeSetting:
    """The sets W(P, e) and WW(P, e) for X over O_K, by enumeration. Vectors are tuples of coordinate vectors.

    Classes modulo P^(k+1) that reduce to a given class modulo P^k are enumerated as a + pi^k b, with b running
    through representatives of O_K / P and pi an element of valuation 1 at P.
    """

    def __init__(self, X, K, P):
        self.X = [[int(t) for t in row] for row in X.rows()]
        self.n = len(self.X)
        self.K, self.P = K, P
        self.O = O = Order(K)
        self._quotients = {}
        self.zero = (0,) * O.d
        self.one = O.coords(1)
        self.pi = O.coords(K.uniformizer(P))
        self.residues = [O.coords(r) for r in P.residues()]
        FP = P.residue_field()
        phi = matrix(ZZ, X).charpoly().change_ring(FP)
        self.gamma = prod((g ** (m // 2) for g, m in phi.factor()), phi.parent().one())
        self._gamma = [O.coords(FP.lift(c)) for c in self.gamma.list()]

    # --- arithmetic ------------------------------------------------------------------------------------------
    def quotient(self, k):
        if k not in self._quotients:
            self._quotients[k] = Quotient(self.O, self.P ** k)
        return self._quotients[k]

    def is_zero_mod(self, v, k):
        "Whether every entry of the vector v lies in P^k."
        return k == 0 or all(self.quotient(k).is_zero(x) for x in v)

    def key(self, v, k):
        "A canonical key for the class of v modulo P^k."
        return tuple(self.quotient(k).reduce(x) for x in v)

    def from_K(self, w):
        return tuple(self.O.coords(x) for x in w)

    def apply_X(self, v):
        return tuple(tuple(sum(a * x[l] for a, x in zip(row, v)) for l in range(self.O.d)) for row in self.X)

    def scale(self, a, v):
        return tuple(self.O.mul(a, x) for x in v)

    def add(self, v, w):
        return tuple(_add(x, y) for x, y in zip(v, w))

    def combination(self, coefficients, vectors, start=None):
        out = start or (self.zero,) * self.n
        for c, v in zip(coefficients, vectors):
            if any(c):
                out = self.add(out, self.scale(c, v))
        return out

    def dot(self, v, w):
        out = self.zero
        for x, y in zip(v, w):
            out = _add(out, self.O.mul(x, y))
        return out

    def krylov(self, w, m):
        "[w, Xw, ..., X^(m-1) w]."
        out = [w]
        while len(out) < m:
            out.append(self.apply_X(out[-1]))
        return out

    def gamma_of_X(self, v):
        return self.combination(self._gamma, self.krylov(v, len(self._gamma)))

    def first_unit_index(self, w):
        return next(i for i, x in enumerate(w) if not self.quotient(1).is_zero(x))

    # --- the definitions ---------------------------------------------------------------------------------------
    def isotropic(self, w, k):
        "Whether K_X(w) is isotropic modulo P^k."
        return all(self.quotient(k).is_zero(self.dot(w, v)) for v in self.krylov(w, 2 * self.n - 1))

    def contractive(self, w, e):
        """Whether K_X(w) is Gamma-contractive modulo P^e. The coefficient vectors c with sum_i c_i X^i w = 0 modulo
        P^k are found level by level, so that only these are enumerated."""
        gens = self.krylov(w, self.n)
        images = [self.gamma_of_X(g) for g in gens]
        level = [(self.zero,) * self.n]   # coefficient classes modulo P^k with sum_i c_i X^i w = 0 modulo P^k
        for k in range(e):
            step = [self.O.mul(self.O.power(self.pi, k), r) for r in self.residues]
            following = []
            for a in level:
                for b in product(step, repeat=self.n):
                    c = self.add(a, b)
                    if not self.is_zero_mod(self.combination(c, images), k + 1):
                        return False
                    if k + 1 < e and self.is_zero_mod(self.combination(c, gens), k + 1):
                        following.append(c)
            level = following
        return True

    def in_W(self, w, e):
        "Whether w lies in W(P, e)."
        return not self.is_zero_mod(w, 1) and self.isotropic(w, e) and self.contractive(w, e)

    def W1(self):
        "W(P, 1), as normalized vectors (first entry not in P equal to 1)."
        out = []
        for i in range(self.n):
            for tail in product(self.residues, repeat=self.n - i - 1):
                w = (self.zero,) * i + (self.one,) + tail
                if self.in_W(w, 1):
                    out.append(w)
        return out

    def lifts(self, w, e):
        "The vectors of W(P, e + 1) congruent to w modulo P^e and to its normalized entry modulo P^(e+1)."
        i = self.first_unit_index(w)
        pi_e = self.O.power(self.pi, e)
        return [omega for d in product(self.residues, repeat=self.n) if self.quotient(1).is_zero(d[i])
                for omega in [self.add(w, self.scale(pi_e, d))] if self.in_W(omega, e + 1)]

    def in_WW(self, w, e):
        """Whether some w' = w modulo P^e has K_X(w') isotropic modulo P^(2e). The candidates w' = w + pi^e y are
        built digit by digit in y; isotropy modulo P^(e+j) depends only on y modulo P^j and is necessary."""
        pi_e = self.O.power(self.pi, e)
        level = [(self.zero,) * self.n]
        for j in range(e):
            step = [self.O.mul(self.O.power(self.pi, j), r) for r in self.residues]
            level = [y for a in level for b in product(step, repeat=self.n) for y in [self.add(a, b)]
                     if self.isotropic(self.add(w, self.scale(pi_e, y)), e + j + 1)]
            if not level:
                return False
        return True

    def W(self, e):
        "W(P, e), as normalized vectors; every vector of W(P, k + 1) reduces modulo P^k to one of W(P, k)."
        vectors = self.W1()
        for k in range(1, e):
            vectors = [omega for w in vectors for omega in self.lifts(w, k)]
        return vectors

    def chain(self, max_level=20):
        """The sets kept by the search: S[1] = W(P, 1), WW[e] = the vectors of S[e] in WW(P, e), and S[e+1] = the
        lifts of the vectors of WW[e]; with E = the largest e with WW[e] not empty (0 if none)."""
        S, WW, e = {1: self.W1()}, {}, 1
        while True:
            WW[e] = [w for w in S[e] if self.in_WW(w, e)]
            if not WW[e]:
                break
            S[e + 1] = [omega for w in WW[e] for omega in self.lifts(w, e)]
            if not S[e + 1]:
                break
            e += 1
            assert e <= max_level, "no level bound found"
        return S, WW, max([k for k in WW if WW[k]], default=0)

    def minimal_degree(self, w, e):
        "The least degree of a monic polynomial Q with Q(X) w = 0 modulo P^e."
        powers = self.krylov(w, self.n + 1)
        for d in range(1, self.n + 1):
            level = [(self.zero,) * d]   # coefficient classes modulo P^k making X^d w + sum_i c_i X^i w vanish there
            for k in range(e):
                step = [self.O.mul(self.O.power(self.pi, k), r) for r in self.residues]
                level = [c for a in level for b in product(step, repeat=d) for c in [self.add(a, b)]
                         if self.is_zero_mod(self.combination(c, powers, powers[d]), k + 1)]
            if level:
                return d
        raise AssertionError("the characteristic polynomial should annihilate w")

    def annihilates(self, poly, w, e):
        "Whether poly(X) w = 0 modulo P^e, for a polynomial with coefficients in O_K."
        coeffs = [self.O.coords(c) for c in poly.list()]
        return self.is_zero_mod(self.combination(coeffs, self.krylov(w, len(coeffs))), e)


# --- Step 3b: vectors with V^T V = ell^2 -------------------------------------------------------------------------
_R = RealField(100)


def elements_in_box(K, center, radius):
    """All y in O_K with |sigma(y) - c_sigma| <= radius for every real embedding sigma (and possibly a few more),
    where center = (c_sigma); found by enumerating a box of coordinates in an integral basis. The box grows quickly
    with the degree: meant for fields of degree at most 3."""
    embeddings = K.embeddings(_R)
    basis = [K(b) for b in K.maximal_order().basis()]
    B = matrix(_R, [[s(b) for b in basis] for s in embeddings])
    Binv = B.inverse()
    mid = Binv * vector(_R, center)
    half = [sum(abs(Binv[j, m]) for m in range(len(embeddings))) * radius * _R(1.001) + _R(1e-9)
            for j in range(len(basis))]
    ranges = [range(ceil(mid[j] - half[j]), floor(mid[j] + half[j]) + 1) for j in range(len(basis))]
    return [sum((t * b for t, b in zip(x, basis)), K(0)) for x in product(*ranges)]


def _totally_nonnegative(x):
    return x == 0 or x.is_totally_positive()


def unit_lifts(K, ell, W):
    """All V over O_K with V = W modulo ell O_K and V^T V = ell^2. Every entry v satisfies sigma(v)^2 <= sigma(ell)^2
    for each real embedding sigma, so the candidates for the entries form a finite set."""
    ell, ell2 = K(ell), K(ell) ** 2
    candidates = [v for v in elements_in_box(K, [0] * K.degree(), max(abs(s(ell)) for s in K.embeddings(_R)))
                  if _totally_nonnegative(ell2 - v * v)]
    per_entry = [[v for v in candidates if ((v - K(w)) / ell).is_integral()] for w in W]
    out = []

    def extend(prefix, rest):
        if len(prefix) == len(W):
            if rest == 0:
                out.append(vector(K, prefix))
            return
        for v in per_entry[len(prefix)]:
            if _totally_nonnegative(rest - v * v):
                extend(prefix + [v], rest - v * v)

    extend([], ell2)
    return out


def closest_vector_cost(K, ell, w):
    "min over y in O_K of Tr((w / ell - y)^2)."
    t = K(w) / K(ell)
    basis = [K(b) for b in K.maximal_order().basis()]
    y0 = sum((QQ(c).round() * b for c, b in zip(K.maximal_order().coordinates(t), basis)), K(0))
    bound = ((t - y0) ** 2).trace()
    center = [s(t) for s in K.embeddings(_R)]
    return min(((t - y) ** 2).trace() for y in elements_in_box(K, center, _R(bound).sqrt()))


# --- Step 3c ------------------------------------------------------------------------------------------------------
def completable_subsets(columns):
    """All nonempty sets of the given unit vectors that are pairwise orthogonal and whose number of active
    coordinates (coordinates where some vector is nonzero) equals their size, as sorted tuples of indices. Such a set
    has at most n elements (n the length of the vectors)."""
    m, n = len(columns), len(columns[0]) if columns else 0
    orthogonal = {(i, j) for i, j in combinations(range(m), 2) if columns[i].dot_product(columns[j]) == 0}
    active = [sum(1 << k for k, x in enumerate(c) if x != 0) for c in columns]   # bit masks
    return {S for r in range(1, min(m, n) + 1) for S in combinations(range(m), r)
            if all(pair in orthogonal for pair in combinations(S, 2))
            and bin(reduce(or_, (active[i] for i in S))).count('1') == r}
