"""Algorithms for the cospectrality of integer matrices. Version 0.0.5.

Main method
-----------
The function ```search_orthogonal_matrices'' can search all orthogonal matrices with entries in a given totally real number field such that the conjugation action on a given integer matrix lands in the ring of integers of the number field.

Reference
---------
The algorithm was developed in the paper ``Finding all cospectral mates over a number field'' by Alexander Van Werde (arXiv:2608.12410). 

If you refer to this module, then it is recommended to mention the version number to enable reproducibility of your results. 
 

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

__version__ = "0.0.5"
__all__ = ["search_orthogonal_matrices"]

# After __version__, which search.py imports for its banner.
from .search import search_orthogonal_matrices
