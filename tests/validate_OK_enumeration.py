"""Cross-checks the exhaustive enumeration in generate_OK_test_cases.py against independent computations.

1. Over K = Q, mates_over_OK must agree with brute-force enumeration of integer matrices (n = 2, 3).
2. For n = 2, it must agree with a naive search over all entries with bounded conjugates, i.e. without pruning
   or solving for the last entries.
3. For the README example over Q(sqrt 2), it must give 6 classes of Q, 4 of them with Y over Z, as reported
   by the package itself (an agreement check rather than an independent one).
"""

from sage.all import QQ, RDF, ZZ, NumberField, matrix, polygen
from generate_test_cases import generate_symmetric_int_matrices
from generate_OK_test_cases import (bounded_elements, column_class, mates_over_OK, orthogonal_intertwiners,
                                    small_matrices)

y = polygen(QQ, 'y')

rationals = NumberField(y, 'a')
for n, norm_bound in [(2, 30), (3, 14)]:
    for X in small_matrices(n, norm_bound):
        brute = {M for M in generate_symmetric_int_matrices(n, sum(e**2 for e in X.list()))
                 if matrix(ZZ, M).charpoly() == X.charpoly()}
        assert brute == {tuple(tuple(ZZ(e) for e in row) for row in Y.rows()) for Y in mates_over_OK(X, rationals)}, X
print("1. Agrees with brute force over Q.")

for poly in [y**2 - 5, y**3 - y**2 - 3*y + 1, y**4 - 10*y**2 + 1]:
    K = NumberField(poly, 'a')
    for X in small_matrices(2, 10):
        lo, hi = min(X.change_ring(RDF).eigenvalues()), max(X.change_ring(RDF).eigenvalues())
        diagonal = [e for e, _ in bounded_elements(K, lo, hi)]
        off_diagonal = [e for e, _ in bounded_elements(K, -(hi - lo) / 2, (hi - lo) / 2)]
        naive = {(a, b, c) for a in diagonal for c in diagonal for b in off_diagonal
                 if matrix(K, [[a, b], [b, c]]).charpoly() == X.charpoly().change_ring(K)}
        assert naive == {(Y[0, 0], Y[0, 1], Y[1, 1]) for Y in mates_over_OK(X, K)}, (poly, X)
print("2. Agrees with naive search for n = 2.")

K = NumberField(y**2 - 2, 'a')
A = matrix(ZZ, [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [0, 1, 0, 1]])
classes = {column_class(Q): all(e in ZZ for e in Y.list())
           for Y in mates_over_OK(A, K) for Q in orthogonal_intertwiners(A, Y, K)}
assert (len(classes), sum(classes.values())) == (6, 4)
print("3. README example: 6 classes, 4 with Y over Z.")
