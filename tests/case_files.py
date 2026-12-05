"""Reading and writing test cases (dim, X, Y, K, Q) as JSON Lines text files; see README.md for the format."""

import json

from sage.all import QQ, ZZ, NumberField, PolynomialRing, matrix


def save_cases(cases, path):
    """Write one JSON object per case, with number-field entries as polynomials in the generator a."""
    with open(path, 'w') as f:
        for _, X, Y, K, Q in cases:
            assert K.variable_name() == 'a'
            entries = lambda M: [[str(e) for e in row] for row in M.rows()]
            f.write(json.dumps({
                'field': str(K.defining_polynomial().change_variable_name('y')),
                'X': [[int(e) for e in row] for row in X.rows()],
                'Y': entries(Y),
                'Q': entries(Q),
            }) + '\n')


def load_cases(path):
    """Read the cases written by save_cases, checking that Q is orthogonal with Q^T X Q = Y."""
    cases = []
    polys = PolynomialRing(QQ, 'a')
    with open(path) as f:
        for line in f:
            case = json.loads(line)
            K = NumberField(PolynomialRing(QQ, 'y')(case['field']), 'a')
            X = matrix(ZZ, case['X'])
            Y, Q = (matrix(K, [[K(polys(e)) for e in row] for row in case[key]]) for key in ('Y', 'Q'))
            assert Q.transpose() * Q == 1 and Q.transpose() * X * Q == Y, f"inconsistent case in {path}: {line}"
            cases.append((X.nrows(), X, Y, K, Q))
    return cases
