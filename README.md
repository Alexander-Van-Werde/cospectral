# COSPECTRAL

**Algorithms for the cospectrality of integer matrices.**

The main function, `search_orthogonal_matrices` can search all orthogonal matrices with entries in a given totally real number field such that the conjugation action on a given integer matrix lands in the ring of integers of the number field.

## Reference  

The algorithm was developed in the paper *"Finding all cospectral mates over a number field"* by Alexander Van Werde.

If you refer to this module, then it is recommended to mention the version number to enable reproducibility of your results.

```bibtex
@article{vanwerde_cospectral,
  author = {Van Werde, Alexander},
  title  = {Finding all cospectral mates over a number field},
  note   = {\texttt{COSPECTRAL}, version x.y.z}
}
```

## SageMath dependency

`cospectral` is built on top of [SageMath](https://www.sagemath.org/), free open-source
software licensed under the GPL. SageMath must be installed separately.

The module is the folder `cospectral/`: put it on the Python path (or start Python in the folder that contains it) and `import cospectral`. The algorithm is in `cospectral/search.py`.

Tests to check if the module is working correctly can be found at [https://github.com/Alexander-Van-Werde/cospectral](https://github.com/Alexander-Van-Werde/cospectral).

The module has thus far only been tested on SageMath 10.8, 10.9 and 10.10, and with passagemath 10.8.

## Example

```python
import cospectral
from sage.all import *

A = Matrix(ZZ, [[0, 0, 0, 0],
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1]])
y = PolynomialRing(QQ, 'y').gen()

# Search over the rationals
QQ_asnf = NumberField(y, names='a')
rational_conjugacies = cospectral.search_orthogonal_matrices(
    A, QQ_asnf, max_prime_size=float("inf"))
rational_cospectral_mates = [O.transpose() * A * O for O in rational_conjugacies]
```

The matrices found over `QQ` correspond to isomorphic graphs. The graph is cospectral to itself through a non-trivial orthogonal matrix, but no non-isomorphic mate is found. Let's try a bigger field.

```python
Qsqrt2 = NumberField(y**2 - 2, names='a')
Qsqrt2_conjugacies = cospectral.search_orthogonal_matrices(
    A, Qsqrt2, max_prime_size=float("inf"))
Qsqrt2_cospectral_mates = [O.transpose() * A * O for O in Qsqrt2_conjugacies]

# Keep only mates with rational-integer entries
integer_mates = [M for M in Qsqrt2_cospectral_mates
                 if all(e.is_rational() and e.is_integral() for e in M.list())]
```

Among the outputs, we find a non-isomorphic cospectral mate!

```
[0 0 1 0]
[0 0 1 0]
[1 1 1 0]
[0 0 0 1]
```

## Contact

Bug reports or other questions are welcome. Contact information can be found at [https://alexandervanwerde.be/](https://alexandervanwerde.be/)

## License

This code is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was not distributed with this file, you can obtain one at <https://mozilla.org/MPL/2.0/>.
