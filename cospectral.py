import numpy as np
import math
import sys
from typing import List, Tuple,Literal,Callable,Dict
from sage.rings.factorint import factor_trial_division
from sage.rings import factorint
from sage.arith.misc import crt
from sage.modules.free_quadratic_module_integer_symmetric import IntegralLattice
from sage.all import *
import builtins
import time
from contextlib import contextmanager
from sage.parallel.decorate import parallel
from itertools import product
import copy as copy


## --- Helper functions --- ##

import textwrap
def _cospectral_banner(description="", version="0.0.1", box_width=50):
    art = [
        "┌─╴┌─┐┌─┐┌─┐┌─╴┌─╴╶┬╴┌─┐┌─┐╷  ",
        "│  │ │└─┐├─┘├╴ │   │ ├┬┘├─┤│  ",
        "└─╴└─┘└─┘╵  └─╴└─╴ ╵ ╵└╴╵ ╵└─╴"
    ]
    print("┌" + "─" * box_width + "┐")
    for line in art:
        print("│" + line.center(box_width) + "│")
    version_text = f"VERSION {version} "
    spaces = " " * (box_width - len(version_text) - 1)
    print("│" + spaces + version_text + " │")
    print("├" + "─" * box_width + "┤")
    wrapped_text = textwrap.wrap(description, width=box_width - 2) if description else [""]
    for text_line in wrapped_text:
        print("│ " + text_line.ljust(box_width - 2) + " │")
    print("└" + "─" * box_width + "┘")



@contextmanager
def _time_block(message):
    print(f"{message}.", end="", flush=True)
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    print(f" ({end - start:.4f} seconds)")


def sample_uniform_symmetric_matrix(dimension:int, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with integer entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  Upper_Triangle = np.triu(IID_Matrix,1)
  Diag = np.diag(np.diag(IID_Matrix))
  return Matrix(ZZ, Upper_Triangle + Diag + np.transpose(Upper_Triangle))

def sample_uniform_symmetric_linf(dimension:int, min:int = -100, max:int =100): 
 num = 1 
 while True: 
    M = sample_uniform_symmetric_matrix(dimension, min, max)
    poly = M.charpoly()
    factors = poly.factor()
    linear = [fac for fac, mult in factors if fac.degree() == 1]
    if len(linear)>=1:
        print(f"num = {num}")
        return M
    num+=1 


def sample_uniform_symmetric_matrix_without_diagonal(dimension:int, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with zeros on the diagonal and remaining entries entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  Upper_Triangle = np.triu(IID_Matrix,1)
  return Matrix(ZZ, Upper_Triangle + np.transpose(Upper_Triangle))

def sample_sparse_symmetric_matrix(dimension:int, kill_prob = 0, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with integer entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry, and sets the entries to zero with the given probability."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  kill_matrix = np.random.choice([0, 1], size = (dimension,dimension), p = [kill_prob, 1-kill_prob])
  matrix = IID_Matrix*kill_matrix
  Upper_Triangle = np.triu(matrix,1)
  Diag = np.diag(np.diag(matrix))
  return Matrix(ZZ, Upper_Triangle + Diag + np.transpose(Upper_Triangle))

def get_minimal_loopy_cospectral(i=1):
  """Returns the adjacency matrix of one of the two cospectral graphs with loops on 4 nodes."""
  if i==1:
   adjacency = [[0, 0, 0, 0],
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1]]
  else:
   adjacency = [[0, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
                [1, 1, 0, 1]]
  return Matrix(ZZ, adjacency)


## --- Coercion helpers --- ##

def _reduce_into(value, target_ring, number_field):
  """
  Reduces the given scalar into the quotient ring modulo the given ideal, taking care of fiddly coercion constraints.
  """
  OK = number_field.maximal_order()
  # Fast path for trivial casts
  if getattr(value, 'parent', lambda: None)() == target_ring:
    return value
  # Attempt direct cast
  try:
    return target_ring(value)
  except:
    pass
  # Attempt to lift through the number field
  value_K = None
  for attempt in (
          lambda: number_field(value.lift())       if hasattr(value, 'lift')        else None,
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
  # Cast from number field
  try:
    # It can (and will in relevant applications) occur that there is a nontrivial denominator which is however invertible in some target residue ring.
    modulus = _modulus_ideal(target_ring, number_field)
    den_ideal = number_field.ideal(value_K).denominator()
    if den_ideal + modulus != number_field.ideal(1):
      raise ValueError(
          f"{value_K} is not integral at the modulus {modulus}; "
          f"denominator ideal {den_ideal} meets the modulus."
      )
    unity_in_residue = den_ideal.element_1_mod(modulus)
    cleared = unity_in_residue * value_K
    return target_ring(OK(cleared))
  except Exception as e:
      raise RuntimeError(f"Conversion failed for '{value_K}'.")

def _modulus_ideal(target_ring, number_field):
    """
    Return the defining ideal I (as a fractional ideal of number_field) for the target ring is OK/I.
    """
    OK = number_field.maximal_order()
    try:
      return number_field.ideal(target_ring.defining_ideal())
    except:
      return number_field.ideal(getattr(target_ring, "ideal")())


def _to_OK(x, number_field):
  OK = number_field.maximal_order()
  if hasattr(x, 'lift'):
      return OK(x.lift())
  return OK(number_field(x))

def _cast_poly(poly,ring, number_field):
  coeffs = [_reduce_into(c, ring, number_field) for c in poly.list()]
  poly_ring = PolynomialRing(ring, name=poly.variable_name())
  return poly_ring(coeffs)



## --- Functions for the main computations --- ##

def _charpoly_modulo(M, modulus:int):
  "Returns the characteristic polynomial over the residue ring of Z/mZ with m the given modulus."
  n = M.nrows()
  MatSpace = MatrixSpace(IntegerModRing(modulus), n, n)
  M = MatSpace.matrix(M)
  return M.charpoly()

def _get_relevant_primes(M, ramified_primes, max_prime_size = Literal[100, float("inf")]):
  """Returns a dictionary whose keys are prime divisors p of the discriminant ramify or whose square divides the discriminant. Provided as value is a dictionary containing the following data:
  * (charpoly) the characteristic polynomial (mod p),
  * (is_squared) a Boolean indicating if p^2 divides the discriminant,
  * (is_ramified) a Boolean indicating if p is in ramified_primes
  """
  if max_prime_size == float("inf"):
    charpoly =M.charpoly()
    Delta = charpoly.discriminant()
    if Delta ==0:
      raise Exception("Matrix has repeated eigenvalues. The algorithm may not terminate.")
    prime_factorization = factor(Delta)
  else:
    sq_range = prime_range(max_prime_size)
    p_list = list(dict.fromkeys(ramified_primes + prime_range(max_prime_size)))
    modulus = math.prod(p_list)**2
    charpoly = _charpoly_modulo(M, modulus)
    Delta = charpoly.discriminant()
    if Delta !=0:
      prime_factorization = factor_trial_division(int(Delta),max_prime_size)
    else:
      prime_factorization = [(p,2) for p in p_list]

      # Sanity check
      arbitarary_test_value_1 = 3**10
      arbitarary_test_value_2 = 5**10
      # We avoid 2 since this is often a special prime.
      if _charpoly_modulo(M, arbitarary_test_value_1).discriminant()== 0:
        if _charpoly_modulo(M, arbitarary_test_value_2).discriminant()== 0:
          raise Exception("A test indicates that the matrix is likely to have repeated eigenvalues. The algorithm may not terminate. ")

  relevant_primes = [p for  p, exp in prime_factorization if ((exp >= 2) or (p in ramified_primes))]
  return {p:{"charpoly":charpoly.change_ring(GF(p)), "is_squared": int(Delta)% p**2==0, "is_ramified": p in ramified_primes} for p in relevant_primes}


# Uniformizers for a prime ideal P will be useful in the second phase of the algorithm.
# Additionally, it will be useful to ensure that the uniformizer is a unit over the other prime ideals that lie above the same prime number.
# This is what "safe" refers to below.
def _get_safe_uniformizer(P, prime_ideals):
  """Returns a uniformizer for P, with the additional property that it is a unit at other ideals over the same prime"""
  OK = P.ring().maximal_order()
  pi_local = next(g for g in P.gens() if g not in P**2)
  other_prime_ideals = [Q for Q in prime_ideals if Q!=P]
  if len(other_prime_ideals)==0:
      return pi_local
  J = prod(other_prime_ideals)
  Jel_1modP2 = J.element_1_mod(P**2)
  # Reducing the following mod P^2 or J verifies that the desired "safe" properties are valid.
  return pi_local*Jel_1modP2 + (1 - Jel_1modP2)


def _add_prime_ideals(prime_dict, number_field):
  "Adds a set of prime ideals to the dictionary under the key ideals. These are the prime ideals P in the ring of integers with P^2 dividing the discriminant of the characteristic polynomial. We also add a dictionary of uniformizers under the key uniformizers."
  for p in prime_dict.keys():
    p_ideal = number_field.ideal(p)
    properties = prime_dict[p]
    factors_p = p_ideal.factor()
    ideals_above_p = [P for P,e in factors_p]
    if properties["is_squared"]:
      properties["ideals"] = set(ideals_above_p)
      properties["uniformizers"] = {P:_get_safe_uniformizer(P,ideals_above_p) for P in ideals_above_p}
    else:
      relevant_ideals = [P for P,e in factors_p if e >= 2]
      properties["ideals"] = set(relevant_ideals)
      properties["uniformizers"] = {P:_get_safe_uniformizer(P,ideals_above_p) for P in relevant_ideals}

def _get_p(ideal,primes_and_properties):
    return next(p for p in primes_and_properties.keys() if ideal in primes_and_properties[p]["ideals"])

def _add_sqrts(prime_dict):
  "For every prime, compute the approximate square root of the characteristic polynomial. This data is stored under the key sqrt."
  for prime in prime_dict.keys():
    properties = prime_dict[prime]
    Fp = GF(prime)
    Fp_x = PolynomialRing(Fp, 'x')

    charpoly = properties["charpoly"]
    # Computing square root via irreducible factorization is inefficient. Square-free factorization is better.
    sq_free_factorization = charpoly.squarefree_decomposition()
    approx_sqrt = Fp_x.one() * prod(q ** (k // 2) for q, k in sq_free_factorization)
    properties["sqrt"] = approx_sqrt

def _add_sqrt_kernel(M, prime_dict,number_field):
  "For every prime, compute the kernel of the square root polynomial of the characteristic polynomial. This data is stored as a matrix with the basis as columns under the key sqrt_kernel."
  for p in prime_dict.keys():
    properties = prime_dict[p]
    sqrt = properties["sqrt"]
    sqrt_mat =sqrt(M.apply_map(lambda x: _reduce_into(x,GF(p),number_field)))
    kernel_matrix = sqrt_mat.right_kernel().basis_matrix()
    properties["sqrt_kernel"] = kernel_matrix.transpose()

def normalize_vector(vec):
    """Scales a vector so that its first unit entry is 1."""
    for entry in vec:
        if entry.is_unit():
            return vec / entry
    return vec

def _add_iso_contractiv_1(M, prime_dict, number_field):
  "For every prime ideal, computes vectors in the associated residue field with the property that the Krylov subspace is isotropic and contractive for the square root polynomial. This data is stored as a dictionary under the key iso_contractiv_1."
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     sqrt_kernel = properties["sqrt_kernel"]
     deg_sqrt = properties["sqrt"].degree()
     properties["iso_contractiv_1"] = dict()

     # One could make the following more efficient function when prime=2 by using a system of linear equations instead.
     for P in properties["ideals"]:
      FP = P.residue_field()
      kernel_FP = sqrt_kernel.apply_map(lambda x: _reduce_into(x,FP,number_field))
      M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

      proj_space= ProjectiveSpace(FP, kernel_FP.ncols() - 1, 'v')
      v = vector(proj_space.coordinate_ring().gens())
      equations = [v.dot_product((kernel_FP.transpose() * M_FP**j * kernel_FP) * v) for j in range(deg_sqrt)]
      variety = proj_space.subscheme(equations)
      solutions = variety.rational_points()

      iso_contractiv_1 = [kernel_FP*vector(FP,list(pt)) for pt in solutions]
      properties["iso_contractiv_1"][P] = [normalize_vector(w) for w in iso_contractiv_1]

# The standard solver for systems of linear equations in SageMath does not work over arbitrary residue rings.
# We hence implement this by reducing to the special case of Z/NZ.
# (In that case,  one can solve relying on the Howel normal form, but we do not need to do this manually since such solvers are implemented already.)

def _solve_right_ZmodN(M, vec, N, only_existence=False):
    """Solves the linear system Mx = vec modulo N.

    Returns a Boolean indicating if a solution exists if only_existence is True. Otherwise, returns a tuple consisting of a particular solution and a basis for the kernel, lifted to ZZ.
    """
    Z_mod_N  = Zmod(N)
    M_N = M.change_ring(Z_mod_N)
    vec_N = vec.change_ring(Z_mod_N)
    try:
      sol_N = M_N.solve_right(vec_N)
      sol_ZZ = vector(ZZ, [xi.lift() for xi in sol_N])
    except:
      if only_existence:
        return False
      raise ValueError(f"The system has no integer solution modulo {N}.")
    if only_existence:
      return True
    return sol_ZZ, M_N.right_kernel_matrix().change_ring(ZZ)


def _solve_residue_field(M, vec, prime_ideal, number_field, only_existence=False):
    """Solves the equation Mx = vec over the residue field associated to the given prime ideal.

    The function returns a Boolean indicating if such solutions exist if only_existence is True. Otherwise, returns an affine description of the solution space, as a pair consisting of a particular solution and a basis for the kernel.
    """
    FP = prime_ideal.residue_field()
    M_F = M.apply_map(lambda x: _reduce_into(x,FP,number_field))
    vec_F = vec.apply_map(lambda x: _reduce_into(x,FP,number_field))
    try:
      sol_F = M_F.solve_right(vec_F)
    except:
      if only_existence:
        return False
      raise ValueError("The system of equations has no solution over the residue field.")
    if only_existence:
      return True
    return sol_F, list(M_F.right_kernel().basis())

def _compute_ideal_column_hnf(ideal):
    """
    Returns a matrix over ZZ where the columns form the HNF
    basis of the ideal.
    """
    OK = ideal.number_field().maximal_order()
    ideal_basis = ideal.integral_basis()
    return Matrix(ZZ, [[ZZ(c) for  c in OK.coordinates(b)] for b in ideal_basis]).hermite_form().transpose()


def _solve_residue_ring(M, vec, ideal, number_field, only_existence=False, projection_integer = None):
    """
    Solves the equation Mx = vec over the residue ring associated to the given ideal.

    If only_existence is set to True, then we return a Boolean indicating if such solutions exist. Otherwise, we return an affine description of the solution space, by giving a pair consisting of a particular solution and a basis for the kernel. (Throwing a ValueError if none exists.)

    Optional argument projection_integer: an integer contained in the ideal.
    """
    if ideal.is_prime():
      return _solve_residue_field(M, vec, ideal, number_field, only_existence)
    OK = number_field.maximal_order()
    M   = M.apply_map(lambda x: _to_OK(x, number_field))
    vec = vec.apply_map(lambda x: _to_OK(x, number_field))
    d = OK.rank()
    B = OK.basis()
    k = M.ncols()
    m = M.nrows()
    # We solve the system of equations modulo the ideal by using that O_K is a lattice and adding an auxiliary matrix.
    # Thus, it becomes a problem over ZZ.
    M_ZZ = block_matrix(ZZ, [
        [Matrix(ZZ, [[ZZ(c) for c in OK.coordinates(e * b)] for b in B]).transpose() for e in row]
        for row in M
    ])
    ideal_hnf = _compute_ideal_column_hnf(ideal)
    aux_ZZ = block_diagonal_matrix([ideal_hnf] * m)
    M_aug_ZZ = M_ZZ.augment(aux_ZZ)
    vec_ZZ = vector(ZZ, sum(([ZZ(c) for  c in OK.coordinates(x)] for x in vec), []))

    # Given an integer N\in I \cap ZZ solving over the integers or over Z/N(I)Z is equivalent for our purposes.
    if projection_integer == None:
      projection_integer  = ideal.absolute_norm()
    try:
      sol = _solve_right_ZmodN(M_aug_ZZ, vec_ZZ, projection_integer, only_existence=only_existence)
    except:
      raise ValueError("The system of equations has no solution over the residue ring.")
    if only_existence:
        return sol
    sol_ZZ, kernel_basis = sol

    # We only care about the first few coordinates (the others were auxiliary).
    sol_ZZ = sol_ZZ[:k*d]
    kernel_reduced = kernel_basis.matrix_from_columns(range(k*d)).hermite_form(include_zero_rows=False)

    # Cast back to residue ring
    R = OK.quotient(ideal, names=[f'qbar{i}' for i in range(OK.ngens())])
    B_R = [R(b) for b in B]
    def to_R(coords):
        return sum(c * bq for c, bq in zip(coords, B_R))
    def to_R_vec(v):
        return vector(R, [to_R(v[j*d : (j+1)*d]) for j in range(k)])
    sol_R = to_R_vec(sol_ZZ)
    kernel_R = [to_R_vec(v) for v in kernel_reduced]
    return sol_R, kernel_R

# Todo: The following could probably be made more efficient.
# * We have upper and lower bounds on the degree of the polynomial in practice.
# * One could potentially eliminate the loop over the degree and simply determine the kernel of the Krylov subspace.
def _get_minimal_poly(vec, level, M, prime_ideal, number_field):
  """Returns a monic polynomials of minimal degree that annihilates the given vector over the quotient ring modulo the prime ideal to the power of the level."""
  OK = number_field.maximal_order()
  prime_number = prime_ideal.smallest_integer()
  R = OK.quotient(prime_ideal**level, names=[f'qbar{i}' for i in range(OK.ngens())])
  M_R = M.apply_map(lambda x: R(x))
  vec_R = vec.apply_map(lambda x: R(x))
  # Iterate over degree and express M^d v as a combination of lower powers.
  partial_krylov = [vec_R]
  current_vec = vec_R
  for degree in range(1,M_R.nrows()+1):
    current_vec = M_R*current_vec
    try:
      system = Matrix(R, partial_krylov).transpose()
      particular_coeff, basis  = _solve_residue_ring(system,current_vec,prime_ideal**level,number_field,projection_integer=prime_number**level)

      Rx = PolynomialRing(R,"x")
      return Rx([-R(c) for c in particular_coeff] + [1])
    except Exception as e:
      if "no solution" not in str(e).lower():
          raise e
      partial_krylov.append(current_vec)

# See _add_minpolys_parallel for a parallelized variant
def _add_minpolys(level, M, prime_dict, number_field):
  """Computes monic polynomials of minimal degree that annihilates the vectors in iso_contractive_level, and stores this information in a dictionary under the key minpoly_level"""
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"minpoly_{level}"] = dict()
     for P in properties["ideals"]:
      iso_con_P = properties[f"iso_contractiv_{level}"][P]
      properties[f"minpoly_{level}"][P] = dict()
      for vec in iso_con_P:
        minpoly =_get_minimal_poly(vec, level, M, P, number_field)
        key_vec = vector(R, vec.base_ring(), immutable=True)
        properties[f"minpoly_{level}"][P][key_vec] = minpoly

def _get_stored_minpoly(vec,P,level,properties):
  minpoly_dict = properties[f"minpoly_{level}"][P]
  key_ring = next(iter(minpoly_dict)).base_ring()
  number_field = P.ring()
  OK = number_field.maximal_order()
  def to_key_ring(x):
    if parent(x) is key_ring:
        return x
    if hasattr(x, "lift"):
        x = x.lift()
    try:
        return key_ring(OK(x))
    except:
        pass
    try:
        return key_ring(OK(QQ(x)))
    except:
        pass
    raise TypeError(
        f"Cannot convert {x!r} "
        f"(type={type(x)}, parent={parent(x)}) "
        f"to {key_ring}"
    )
  key_vec = vector(key_ring, [to_key_ring(x) for x in vec])
  key_vec.set_immutable()
  return minpoly_dict[key_vec]


def _ring_division(numerator, denominator, residue_ring, number_field):
  """Returns an element q of the residue ring with the property that q*denominator = numerator."""
  def to_nf(x):
        if hasattr(x, 'lift'):
            try:
                return number_field(x.lift())
            except:
                return number_field(x)
        return number_field(x)
  num_K = to_nf(numerator)
  denom_K = to_nf(denominator)
  exact_quotient = num_K / denom_K
  return _reduce_into(exact_quotient, residue_ring, number_field)



def _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrtpoly, M):
    """Tries to lift the given vector to increase the level of isotropy and contractivity by one. Outputs all lifts, which may be an empty list. We maintain an entry exactly equal to one."""
    number_field = P.ring()
    OK =number_field.maximal_order()
    R = OK.quotient(P**(current_level + 1), names=[f'qbar{i}' for i in range(OK.ngens())])
    FP = P.residue_field()
    minpoly_level = _cast_poly(minpoly_level,R,number_field)

    vec_R = vector(R, [R(x) for x in vec])
    index_unity = next((i for i, x in enumerate(vec) if x == 1), None)
    vec_R[index_unity] = 1

    M_R = M.apply_map(lambda x: R(x))
    M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

    # We compose a system of linear equations for the lift.
    # Computations over the larger residue ring are only necessary with a relatively small number of matrix vector products:
    partial_krylov = [vec_R]
    Mpow_vec = vec_R
    for j in range(minpoly_level.degree() + minpoly_1.degree()-1):
        Mpow_vec = M_R * Mpow_vec
        partial_krylov.append(Mpow_vec)

    # For the system of equations, we do need to compute dense matrices, but only over the residue field.
    minpoly_M_FP = _cast_poly(minpoly_level,FP,number_field)(M_FP)
    sqrtpoly_M_FP = _cast_poly(sqrtpoly,FP,number_field)(M_FP)

    pi_e = uniformizer**current_level
    eq_contractive = minpoly_M_FP*sqrtpoly_M_FP
    minpoly_residue= sum(R(c)* partial_krylov[i] for i, c in enumerate(minpoly_level.list()))
    minpoly_residue_FP = vector(FP, [_ring_division(r, pi_e, FP,
    number_field) for r in minpoly_residue])
    rhs_contractive = -sqrtpoly_M_FP*minpoly_residue_FP

    eq_isotropic =  matrix(R, [2*partial_krylov[j]  for j in range(minpoly_level.degree() + minpoly_1.degree())]).apply_map(lambda x: _reduce_into(x,FP,number_field))
    isotropy_residues = [vec_R.dot_product(partial_krylov[j]) for j in range(minpoly_level.degree() + minpoly_1.degree())]
    rhs_isotropy = vector(FP, [-_ring_division(r, pi_e, FP,number_field) for r in isotropy_residues])

    eq_preserve_unity = matrix(FP, [FP(0) if i!= index_unity else FP(1) for i in range(len(vec))])
    rhs_preserve_unity =  [FP(0)]
    eqn = eq_contractive.stack(eq_isotropic).stack(eq_preserve_unity)
    rhs = vector(FP, rhs_contractive.list() + rhs_isotropy.list() + rhs_preserve_unity)

    # Solve for lifts
    try:
      particular_solution, kernel_basis = _solve_residue_field(eqn,rhs,P,number_field,only_existence = False)
      if len(kernel_basis) == 0:
        all_solutions = [particular_solution]
      else:
        def coeffs_to_sol(coeffs):
          return  sum((c * k for c, k in zip(coeffs, kernel_basis)), particular_solution)
        all_solutions = [coeffs_to_sol(coeffs) for coeffs in product(FP, repeat=len(kernel_basis))]
    except:
      return []
    # Compute lifts
    deltas = [sol.apply_map(lambda x: R(x))* R(pi_e) for sol in all_solutions]
    isocon_lifts = [vec_R + delta for delta in deltas]
    return isocon_lifts

def _add_iso_contractiv(M,current_level,prime_dict):
  """Lifts the vectors to increase the level of isotropy and contractivity by one and stores this information under the key iso_contractiv_level."""
  total_tasks = sum([sum([len(prime_dict[prime][f"iso_contractiv_{current_level}_liftable"][P]) for P in prime_dict[prime]["ideals"]]) for prime in prime_dict.keys()])
  completed_tasks = 0
  print()
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"iso_contractiv_{current_level+1}"] = dict()
     for P in properties["ideals"]:
      isocon_level = []
      to_be_lifted = properties[f"iso_contractiv_{current_level}_liftable"][P]
      uniformizer = properties["uniformizers"][P]
      sqrt = properties["sqrt"]
      for vec in to_be_lifted:
        minpoly_level = _get_stored_minpoly(vec,P,current_level,properties)
        minpoly_1 = _get_stored_minpoly(vec,P,1,properties)
        lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M)
        if len(lifts)>0:
            isocon_level += lifts
        completed_tasks+= 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)
      properties[f"iso_contractiv_{current_level+1}"][P] = isocon_level


def _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level,  M):
    """Checks if the vector can be lifted to double the level of isotropy. Outputs a Boolean."""
    number_field = P.ring()
    OK =number_field.maximal_order()
    Re = OK.quotient(P**(current_level), names=[f'qbar{i}' for i in range(OK.ngens())])
    R2e = OK.quotient(P**(2*current_level), names=[f'qbar{i}' for i in range(OK.ngens())])
    degree = minpoly_level.degree()
    # Safe coercion and copy
    vec_R2e =vector(R2e, [R2e(x) for x in vec])
    M_R2e = M.apply_map(lambda x: R2e(x))

    # Linear equations for the lift.
    partial_krylov = [vec_R2e]
    Mpow_vec = vec_R2e
    for j in range(2*degree):
        Mpow_vec = M_R2e * Mpow_vec
        partial_krylov.append(Mpow_vec)
    pi_e = uniformizer**current_level
    eqn =  matrix(R2e, [2*partial_krylov[j]  for j in range(2*degree)]).apply_map(lambda x: Re(x))

    isotropy_residues = [vec_R2e.dot_product(partial_krylov[j]) for j in range(2*degree)]
    rhs = vector(Re, [-_ring_division(r, pi_e, Re,number_field) for r in isotropy_residues])
    return _solve_residue_ring(eqn,rhs,P**current_level,number_field,only_existence = True)


def _filter_isoliftable(current_level, M, prime_dict, number_field):
  """For every prime ideal, filters for those vectors that can be lifted to  double the the current level of isotropy. This is stored under the key iso_contractiv_liftable_level. """
  total_tasks = sum([sum([len(prime_dict[prime][f"iso_contractiv_{current_level}"][P]) for P in prime_dict[prime]["ideals"]]) for prime in prime_dict.keys()])
  completed_tasks = 0
  print()
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"iso_contractiv_{current_level}_liftable"] = dict()
     for P in properties["ideals"]:
      iso_con_P = properties[f"iso_contractiv_{current_level}"][P]
      uniformizer = properties["uniformizers"][P]
      liftable_vecs = []
      for vec in iso_con_P:
        minpoly_level = _get_stored_minpoly(vec,P,current_level,properties)
        if _is_isoliftable(vec, P, uniformizer, current_level,minpoly_level, M):
            liftable_vecs.append(vec)
        completed_tasks+= 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)
      properties[f"iso_contractiv_{current_level}_liftable"][P] = liftable_vecs

def _add_ideal_exponents(prime_dict,number_field):
  """Determines the greatest exponent of the prime ideals the could occur as in the level ideal. This information is added as a dictionary under the key exponent."""
  for p in prime_dict:
   properties = prime_dict[p]
   exponents = dict()
   for ideal in properties['ideals']:
    exponent = 0
    while True:
      if f'iso_contractiv_{exponent+1}_liftable' in properties.keys():
        if ideal in properties[f'iso_contractiv_{exponent+1}_liftable'].keys():
          if len(properties[f'iso_contractiv_{exponent+1}_liftable'][ideal])>0:
            exponent +=1
            continue
      exponents[ideal] = exponent
      break
   properties["exponent"] = exponents

def _get_nonzero_exponent_dict(prime_dict):
  """Returns a dictionary with keys given by only those prime ideals that have nonzero exponent in the level bound."""
  nonzero_dict = dict()
  for p in prime_dict:
    properties = prime_dict[p]
    for ideal in properties['ideals']:
      exponent = properties["exponent"][ideal]
      if exponent >0:
        nonzero_dict[ideal] = exponent
  return nonzero_dict

def _get_level_bound(ideal_to_exponent,number_field):
  """Returns the ideal arising in level bounds and a string of the factorization pattern."""
  level_bound_ideal = number_field.unit_ideal()
  factorization_str = ""
  ideal_index = 1
  added_to_str = False
  for ideal in ideal_to_exponent:
    exponent = ideal_to_exponent[ideal]
    if exponent >0:
      level_bound_ideal = level_bound_ideal*(ideal**exponent)
      if added_to_str:
        factorization_str += " * "
      if exponent >1:
        factorization_str += f"P_{ideal_index}^{exponent}"
        added_to_str = True
      else:
        factorization_str += f"P_{ideal_index}"
        added_to_str = True
    ideal_index +=1
  return level_bound_ideal, factorization_str


def _get_optimal_element(ideal, number_field):
    """
    Finds an element in the ideal of minimal absolute norm, subject to the constraint that the valuation at each prime factor matches that of the ideal exactly.
    """
    # We iterate over ideals J coprime to our ideal, sorted by norm, until we find one with L*ideal principal.
    # We pre-compute the class group to simplify checking ideals being principal.
    number_field.class_group(proof=True)
    J_norm = 1
    while True:
     for J in number_field.ideals_of_bdd_norm(J_norm).get(J_norm, []):
      if J.is_coprime(ideal):
       LJ = ideal * J
       if LJ.is_principal():
        return LJ.gens_reduced()[0], J
     J_norm += 1

def _get_CRT_vecs(prime_dict, ideal_to_exponent, helper_ideal, target_ideal, target_ring, number_field):
    """Returns a list of representative vectors that follows by using the Chinese remainder theorem to lift the scalar multiples of contractive and (strongly) isotropic vectors."""
    OK = number_field.maximal_order()
    relevant_primes = [P for P in ideal_to_exponent.keys() if ideal_to_exponent[P]>0]
    exponentiated_primes = [P**ideal_to_exponent[P] for P in relevant_primes]

    # Previous steps in the algorithms only tracked vectors up to scalar multiplication. We now again compute the multiples.
    ideal_unit_lists =[[target_ring(u) for u in ideal.residues() if ideal.is_coprime(u) ] for ideal in exponentiated_primes]
    vec_lists_multiples = []
    for i in range(len(relevant_primes)):
        P = relevant_primes[i]
        vec_list = prime_dict[_get_p(P, prime_dict)][f'iso_contractiv_{ideal_to_exponent[P]}_liftable'][P]
        vec_list = [vector(target_ring, [target_ring(x) for x in v]) for v in vec_list]
        units = ideal_unit_lists[i]
        vec_list_unit_mutiples = [[v*u for u in units] for v in vec_list]
        vec_lists_multiples.append(sum(vec_list_unit_mutiples,[]))

    # Manually do CRT by multiplying by indicator vector in product structure of quotient ring
    def _nf_ideal(I):
        return number_field.ideal([number_field(g) for g in I.gens()])
    exp_frac = [_nf_ideal(Pexp) for Pexp in exponentiated_primes]
    helper_frac = None if helper_ideal.is_trivial() else _nf_ideal(helper_ideal)
    local_ones = []
    for j in range(len(exp_frac)):
        complementary_ideals = [exp_frac[k] for k in range(len(exp_frac)) if k != j]
        if helper_frac is not None:
            complementary_ideals.append(helper_frac)
        complement = prod(complementary_ideals, number_field.ideal(1))
        local_one = complement.element_1_mod(exp_frac[j])
        local_ones.append(target_ring(local_one))

    vec_lists_prep = [[local_ones[i] * v for v in vec_lists_multiples[i]] for i in range(len(exponentiated_primes))]

    # The final "trivial" step of summing vectors over residue rings can take a suprising amount of time if done naively. What follows optimizes this step to instead work over ZZ
    def _vec_to_ZZ(v):
        return [vector(ZZ, OK.coordinates(entry.lift())) for entry in v]
    vec_lists_ZZ = [[_vec_to_ZZ(v) for v in sublist] for sublist in vec_lists_prep]
    summed_lists = [[sum((rows[k] for rows in combo[1:]), combo[0][k])
                     for k in range(len(combo[0]))]
                    for combo in product(*vec_lists_ZZ)]

    # Projection to quotient rings can also be suprisingly expensive. We instead consider a canonical OK representation
    ideal_lattice = matrix(ZZ, [OK.coordinates(number_field(b)) for b in target_ideal.basis()])
    V = ZZ**(number_field.degree())
    Q = V / V.span(ideal_lattice)

    summed_lists_canonical = [matrix(ZZ, [Q(e).lift() for e in v]) for v in summed_lists]

    OK_basis = vector(number_field, [number_field(b) for b in OK.basis()])
    summed_OKvecs = [vector(number_field, v * OK_basis) for v in summed_lists_canonical]
    return summed_OKvecs


def _get_closest_vector_cost(ell, number_field, residue_vecs):
    """Determines the distance of representatives for residue classes modulo ell to the ideal lattice with respect to the norm associated to the ell-twisted trace."""
    residue_to_cost = dict()
    residue_minimized_rep = dict()
    r = number_field.degree()
    B = number_field.maximal_order().basis()
    _, _, to_Q_coordinates = number_field.vector_space()

    B_mat = matrix(QQ, [to_Q_coordinates(number_field(b)) for b in B])

    # Precomputation outside loop
    gram_matrix = matrix(ZZ, [[(B[i]*B[j]).trace() for j in range(r)] for i in range(r)])
    pari_G = pari(gram_matrix)

    U_pari = pari_G.qflllgram()
    U_mat = matrix(ZZ, U_pari)
    U_inv = U_mat.inverse()

    G_LLL_mat = U_mat.transpose() * gram_matrix * U_mat
    G_LLL_pari = pari(G_LLL_mat)

    residues = set(e for v in residue_vecs for e in v)
    for w in residues:
        if w == 0:
            residue_minimized_rep[w] = w
            residue_to_cost[w] = 0
            continue
        w_ell_vec = to_Q_coordinates(w/ell)
        w_B_coordinates = B_mat.solve_left(w_ell_vec)
        w_LLL_coordinates = U_inv * w_B_coordinates
        pari_output = G_LLL_pari.qfcvp(pari(w_LLL_coordinates))
        sol_LLL_ZZ = matrix(ZZ, pari_output[2]).columns()[0]

        sol_ZZ = U_mat * sol_LLL_ZZ
        sol_K = sum(sol_ZZ[i] * B[i] for i in range(r))
        residue_minimized_rep[w] = w - ell*sol_K
        residue_to_cost[w] = ((w/ell - sol_K)**2).trace()
    return residue_to_cost, residue_minimized_rep

def  _get_max_delta_ball(vecs, ell, residue_to_cost, number_field, tolerance_factor = 1.01):
  """Returns a set of values in the lattice ell OK that are potentially plausible perturbations for the entries"""
  max_tau = [max(residue_to_cost[co] for co in vec) for vec in vecs]
  sum_tau = [sum(residue_to_cost[co] for co in vec) for vec in vecs]
  r = number_field.degree()
  max_radius = tolerance_factor*max(sqrt(max_tau[i]) + sqrt(r - sum_tau[i] + max_tau[i]) for i in range(len(vecs)))

  B = number_field.maximal_order().basis()
  gram_matrix = matrix(ZZ, [[(B[i]*B[j]).trace() for j in range(r)] for i in range(r)])
  coordinate_lists = IntegralLattice(gram_matrix).short_vectors(floor(max_radius**2) +1)
  deltas =[]
  for lst in coordinate_lists:
    deltas += [sum(ell*co[i] * B[i] for i in range(r)) for co in lst]
  return deltas

def _filter_candidates(entry_candidates_lists, ell, minimal_costs,embeddings, number_field,tolerance_factor = 1.01):
  entry_candidates_lists = copy.deepcopy(entry_candidates_lists)
  n  = len(entry_candidates_lists)
  r = number_field.degree()
  num_candidates = sum(len(ls) for ls in entry_candidates_lists)
  new_frozen = True
  while new_frozen:
    new_frozen = False
    frozen_indices = [i for i in range(n) if len(entry_candidates_lists[i])==1]
    non_frozen_indices = [i for i in range(n) if i not in frozen_indices]
    for emb in embeddings:
      spent = sum(emb(entry_candidates_lists[i][0]**2) for i in frozen_indices)
      for i in non_frozen_indices:
          entry_candidates_lists[i] = [v for v in entry_candidates_lists[i] if emb(v**2) <= tolerance_factor*(emb(ell**2) - spent)]
    spent = sum(((entry_candidates_lists[i][0]/ell)**2).trace() for i in frozen_indices)
    minimal_spend = sum(minimal_costs[i] for i in non_frozen_indices)
    for i in non_frozen_indices:
      entry_candidates_lists[i] = [v for v in entry_candidates_lists[i] if ((v/ell)**2).trace() <= tolerance_factor*( r - spent - minimal_spend + minimal_costs[i])]
    if any(len(ls) ==0 for ls in entry_candidates_lists):
      return []
    if sum(len(ls) for ls in entry_candidates_lists)<num_candidates:
      new_frozen = True
      num_candidates = sum(len(ls) for ls in entry_candidates_lists)
  return entry_candidates_lists

def _get_lifts_recursive(entry_candidates_lists, ell, minimal_costs,embeddings, number_field):
  entry_candidates_lists = _filter_candidates(entry_candidates_lists, ell, minimal_costs,embeddings, number_field)
  if entry_candidates_lists == []:
    return []
  if all(len(ls)==1 for ls in entry_candidates_lists):
    vec = [ls[0] for ls in entry_candidates_lists]
    if sum(v**2 for v in vec) == ell**2:
      return [vec]
    else:
      return []
  i_c = next(i for i in range(len(entry_candidates_lists)) if len(entry_candidates_lists[i])>1)
  sols = []
  for v in entry_candidates_lists[i_c]:
    new_candidates_list = copy.deepcopy(entry_candidates_lists)
    new_candidates_list[i_c] = [v]
    sols += _get_lifts_recursive(new_candidates_list, ell, minimal_costs,embeddings, number_field)
  return sols

def _get_lifts(vecs, ell, residue_to_cost, residue_minimized_rep,number_field):
    """Constructs all lifts to vectors over the ring of integers with V^T V = ell^2."""
    entry_initial_deltas = _get_max_delta_ball(vecs,ell,residue_to_cost, number_field)
    embeddings = number_field.embeddings(RR)
    lifts = []
    print()
    completed_tasks =0
    for vec in vecs:
      nonzero_indices = [i for i in range(len(vec)) if vec[i]!=0]
      subvec = [vec[i] for i in nonzero_indices]
      entry_candidates = [[residue_minimized_rep[v] + d for d in entry_initial_deltas] for v in subvec]
      minimal_costs = [residue_to_cost[co] for co in subvec]

      subvec_lifts = _get_lifts_recursive(entry_candidates, ell, minimal_costs,embeddings, number_field)
      lifts += [vector(number_field, [(s[nonzero_indices.index(i)] if i in nonzero_indices else 0) for i in range(len(vec))]) for s in subvec_lifts]
      completed_tasks+=1
      print(f"\rProcessed {completed_tasks}/{len(vecs)}", end="", flush=True)
    # Only retain unique vector up to sign
    seen = set()
    reduced_lifts = []
    for vec in lifts:
      v =  copy.copy(vec); v.set_immutable()
      w = -vec;  w.set_immutable()
      if v not in seen and w not in seen:
        reduced_lifts.append(vec)
        seen.add(v)
    return reduced_lifts

def _get_completable_recursive(previously_chosen, remaining_candidates):
  dim = len(previously_chosen[0])
  num_active_coordinates = sum(1 for i in range(dim) if any(c[i]!=0 for c in previously_chosen))
  if num_active_coordinates > len(previously_chosen) + len(remaining_candidates):
    return []
  completable_sets = []
  if num_active_coordinates == len(previously_chosen):
    completable_sets+= [previously_chosen]
  for i in range(len(remaining_candidates)):
    column = remaining_candidates[i]
    subsequent_relevant_indices = [j for j in range(i+1,len(remaining_candidates)) if column.dot_product(remaining_candidates[j])==0]
    completable_sets+= _get_completable_recursive(previously_chosen + [column], [remaining_candidates[j] for j in subsequent_relevant_indices])
  return completable_sets

def _get_completable_subsets(candidate_columns):
  """Extracts all subsets of candidate columns that can be completed to an orthogonal matrix by adding standard basis vectors."""
  num_nonzero = lambda col: sum(1 for e in col if e != 0)
  candidate_columns = sorted(candidate_columns, key=num_nonzero, reverse = True)
  completable_sets = []
  for i in range(len(candidate_columns)):
    column = candidate_columns[i]
    subsequent_relevant_indices = [j for j in range(i+1,len(candidate_columns)) if column.dot_product(candidate_columns[j])==0]
    completable_sets+= _get_completable_recursive([column], [candidate_columns[j] for j in subsequent_relevant_indices])
  return completable_sets

def _completable_subsets_to_orth(completable_column_sets,number_field):
  """Adds standard basis vectors to the given sets of columns to turn them into orthogonal matrices."""
  completed_matrices = []
  for col_set in completable_column_sets:
    dim = len(col_set[0])
    non_active_coordinates = [i for i in range(dim) if all(c[i]==0 for c in col_set)]
    sub_identity = identity_matrix(number_field, dim).matrix_from_columns(non_active_coordinates)
    completed_matrices.append(column_matrix(number_field, col_set).augment(sub_identity))
  return completed_matrices

def _filter_conjugacy(M,orthogonal_matrices, number_field):
  """Determines the subset of orthogonal matrices Q for which Q^TMQ has entries in the ring of integers of the number field."""
  subset = []
  for Q in orthogonal_matrices:
    conjugate =  Q.transpose() * M * Q
    if all(entry.is_integral() for entry in conjugate.list()):
      subset.append(Q)
  return subset

# ---- Parallelization --- #
# Experimentation shows that an important factor in time consumption occurs when many different vectors have to be processed.
# This motivates parallizing.

@parallel
def _compute_single_minpoly(prime, P, vec, level, M, number_field):
    vec =vector(vec.base_ring(), vec)
    vec.set_immutable()
    minpoly = _get_minimal_poly(vec, level, M, P, number_field)
    return prime, P, vec, minpoly

def _add_minpolys_parallel(level, M, prime_dict, number_field):
    """
    Computes monic polynomials of minimal degree in parallel.
    Reassembles the dictionary in the main process to avoid memory sharing conflicts.
    """
    tasks = []
    for prime, properties in prime_dict.items():
        properties[f"minpoly_{level}"] = dict()
        for P in properties["ideals"]:
          properties[f"minpoly_{level}"][P] = dict()
          iso_con_P = properties[f"iso_contractiv_{level}"][P]
          for vec in iso_con_P:
              tasks.append((prime, P, vec, level, M, number_field))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_minpoly(tasks):
        prime, P, vec, minpoly = output
        prime_dict[prime][f"minpoly_{level}"][P][vec] = minpoly
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_iso_contractiv_1(prime, P, sqrt_kernel, deg_sqrt, M, number_field):
    FP = P.residue_field()

    kernel_FP = sqrt_kernel.apply_map(lambda x: _reduce_into(x,FP,number_field))
    M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

    proj_space = ProjectiveSpace(FP, kernel_FP.ncols() - 1, 'v')
    v = vector(proj_space.coordinate_ring().gens())

    equations = [v.dot_product((kernel_FP.transpose() * M_FP**j * kernel_FP) * v) for j in range(deg_sqrt)]
    variety = proj_space.subscheme(equations)
    solutions = variety.rational_points()

    iso_contractiv_1 = [kernel_FP * vector(FP, list(pt)) for pt in solutions]
    normalized_vectors = [normalize_vector(w) for w in iso_contractiv_1]
    return prime, P, normalized_vectors


def _add_iso_contractiv_1_parallel(M, prime_dict, number_field):
    """
    For every prime ideal, computes vectors in the associated residue field with the property that the Krylov subspace is isotropic and contractive for the square root polynomial. This data is stored as a dictionary under the key iso_contractiv_1.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties["iso_contractiv_1"] = dict()
        sqrt_kernel = properties["sqrt_kernel"]
        deg_sqrt = properties["sqrt"].degree()

        for P in properties["ideals"]:
            tasks.append((prime, P, sqrt_kernel, deg_sqrt, M, number_field))

    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_iso_contractiv_1(tasks):
        prime, P, normalized_vectors = output
        prime_dict[prime]["iso_contractiv_1"][P] = normalized_vectors
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_isocon_lift(prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M):
    lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M)
    return prime, P, lifts

def _add_iso_contractiv_parallel(M, current_level, prime_dict):
    """
    Lifts the vectors to increase the level of isotropy and contractivity by one and stores this information under the key iso_contractiv_level.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties[f"iso_contractiv_{current_level+1}"] = dict()
        for P in properties["ideals"]:
            properties[f"iso_contractiv_{current_level+1}"][P] = []
            to_be_lifted = properties[f"iso_contractiv_{current_level}_liftable"][P]
            uniformizer = properties["uniformizers"][P]
            sqrt = properties["sqrt"]
            for vec in to_be_lifted:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, properties)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, properties)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_isocon_lift(tasks):
        prime, P, lifts = output
        if len(lifts) > 0:
           prime_dict[prime][f"iso_contractiv_{current_level+1}"][P].extend(lifts)
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_filter(prime, P, vec, uniformizer, current_level, minpoly_level, M):
    is_liftable = _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M)
    return prime, P, vec, is_liftable

def _filter_isoliftable_parallel(current_level, M, prime_dict, number_field):
    """
    For every prime ideal, filters for those vectors that can be lifted to double the current level of isotropy. This is stored under the key iso_contractiv_liftable_level.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties[f"iso_contractiv_{current_level}_liftable"] = dict()
        for P in properties["ideals"]:
            properties[f"iso_contractiv_{current_level}_liftable"][P] = []
            iso_con_P = properties[f"iso_contractiv_{current_level}"][P]
            uniformizer = properties["uniformizers"][P]
            for vec in iso_con_P:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, properties)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, M))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_filter(tasks):
        prime, P, vec, is_liftable = output
        if is_liftable:
            prime_dict[prime][f"iso_contractiv_{current_level}_liftable"][P].append(vec)
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

# --- Main functions --- #
def search_orthogonal_matrices(M, number_field , max_prime_size = Literal[100, float("inf")]):
  """Searches for orthogonal matrices whose conjugation action preserves integrality of the given matrix M.

  :param M: A symmetric matrix with entries in the standard integers Z. This matrix should not have repeated eigenvalues.
  :param number_field: A totally real algebraic number field (say K).
  :param max_prime: Argument that can be used to make looking for squared prime divisors of the discriminant tractable. While infinity is allowed, a finite value is necessary for large problems to ensure reasonable computing time.
  :returns: A list containing orthogonal matrices (say Q) for which Q^TMQ has entries in the ring of integers of K. (If the parameter max_prime is sufficiently large, then it is guaranteed this is a complete list up to signed permutations of the columns of Q.)
  """
  _cospectral_banner("Searching orthogonal matrices over number field")
  return _search_orthogonal_matrices(M, number_field , max_prime_size)

def _search_orthogonal_matrices(M, number_field , max_prime_size = Literal[100, float("inf")]):
  if not number_field.is_totally_real():
    raise Exception("The number field is not totally real.")
  M = Matrix(ZZ, M)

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
  print("Step 1: Get squared ideal divisors of discriminant".center(70, "·"))
  print()
  with _time_block("Computing all primes that ramify in the number field"):
    ramified_primes = nf_disc.prime_divisors()
  with _time_block("Computing discriminant prime factorization over Z"):
    primes_and_properties = _get_relevant_primes(M, ramified_primes, max_prime_size)
  if len(primes_and_properties)==0:
    if max_prime_size!= float("inf"):
      print("The discriminant is not divisible by any ramified primes or primes squared, for primes below the given threshold." )
      return  [identity_matrix(number_field, M.ncols())]
    else:
      print("The discriminant is not divisible by any ramified primes or primes squared. There do not exist any non-trivial orthogonal matrices over the given number field with Q^TXQ again integral." )
      return  [identity_matrix(number_field, M.ncols())]
  print(f"-> Found {len(primes_and_properties.keys())} relevant primes, namely p={', '.join(map(str, primes_and_properties.keys()))}")
  with _time_block("Computing prime ideal factorization"):
    _add_prime_ideals(primes_and_properties, number_field)
  print(f"-> Found a total of {sum(len(v['ideals']) for v in primes_and_properties.values())} relevant prime ideals. Specifically,  {', '.join(str(len(v['ideals'])) for v in primes_and_properties.values())} relevant ideals above p={', '.join(map(str, primes_and_properties.keys()))}.")
  print()
  print("Square-free sufficient condition is not applicable. Starting search for potential orthogonal matrices.")
  print()
  print("Step 2: Level bounds".center(70, "·"))
  print()
  with _time_block("Computing approximate square root of characteristic polynomial"):
    _add_sqrts(primes_and_properties)
  sqrt_degrees = [primes_and_properties[p]["sqrt"].degree() for p in primes_and_properties.keys()]
  print(f"-> Found sqrt polynomials with degrees ranging from {np.min(sqrt_degrees)} to {np.max(sqrt_degrees)}")
  with _time_block("Computing kernel of square root"):
    _add_sqrt_kernel(M, primes_and_properties, number_field)
  with _time_block("Computing vectors with isotropic and contractive Krylov space of level 1"):
    _add_iso_contractiv_1_parallel(M, primes_and_properties,number_field)
  num_vectors = sum(len(primes_and_properties[p]['iso_contractiv_1'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
  print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together. (Here and below, vectors are counted up to  multiplication by units.)")

  if num_vectors == 0:
    return  [identity_matrix(number_field, M.ncols())]
  current_level = 1
  while num_vectors > 0:
    with _time_block(f"Computing minimal polynomials at level {current_level}"):
      _add_minpolys_parallel(current_level, M, primes_and_properties, number_field)
    minpoly_degrees=  [poly.degree() for p in primes_and_properties.keys() for poly_dict in primes_and_properties[p][f"minpoly_{current_level}"].values() for poly in poly_dict.values()]
    print(f"-> Found polynomials with degrees ranging from {np.min(minpoly_degrees)} to {np.max(minpoly_degrees)}")

    with _time_block("Filtering for vectors that admit lift with stronger isotropy"):
      _filter_isoliftable_parallel(current_level,M,primes_and_properties,number_field)
    num_vectors = sum(len(primes_and_properties[p][f'iso_contractiv_{current_level}_liftable'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
    print(f"-> Reduced to {num_vectors} liftable vectors.")
    if num_vectors >0:
      with _time_block(f"Computing vectors with isotropic and contractive Krylov space of level {current_level+1}"):
        _add_iso_contractiv_parallel(M,current_level,primes_and_properties)
      num_vectors = sum(len(primes_and_properties[p][f'iso_contractiv_{current_level+1}'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
      print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together.")
      if num_vectors >0:
        current_level += 1
    elif current_level ==1:
      return [identity_matrix(number_field, M.ncols())]
  _add_ideal_exponents(primes_and_properties,number_field)

  print()
  ideal_to_exponent = _get_nonzero_exponent_dict(primes_and_properties)
  level_bound, level_str = _get_level_bound(ideal_to_exponent,number_field)

  print(f"Bound on the level has factorization pattern {level_str} and norm {int(level_bound.absolute_norm())}.")
  print()

  print("Step 3: Construct orthogonal vectors and matrix".center(70, "·"))
  print()
  print("Iterating over exponent sequences for the column vectors.")
  column_candidates = []
  exponent_ranges = [[(P, k) for k in range(e +1)] for P, e in ideal_to_exponent.items()]
  for paired_seq in product(*exponent_ranges):
      local_ideal_to_exponent = dict(paired_seq)
      if all(k ==0 for k in local_ideal_to_exponent.values()):
          continue
      vec_level, level_str = _get_level_bound(local_ideal_to_exponent,number_field)
      print()
      print(f"Considering ideal with factorization pattern {level_str} and norm {int(vec_level.absolute_norm())}.")
      with _time_block("Computing suitable element of ideal"):
        ell, helper_ideal = _get_optimal_element(vec_level,number_field)
        ell_ideal = number_field.ideal(ell)
        OK = number_field.maximal_order()
        ell_quotient = OK.quotient(ell_ideal, names=[f'qbar{i}' for i in range(OK.ngens())])
      print(f"-> Found element with norm {int(abs(ell.norm()))}." )
      with _time_block("Construct residue vectors"):
        residue_vecs = _get_CRT_vecs(primes_and_properties, local_ideal_to_exponent, helper_ideal, ell_ideal, ell_quotient,number_field)
      with _time_block(f"Filtering vectors based on tracial norm costs"):
        residue_to_cost, residue_minimized_rep = _get_closest_vector_cost(ell, number_field, residue_vecs)
        filtered_vecs = [vec for vec in residue_vecs if (sum(residue_to_cost[co] for co in vec) <= number_field.degree())]
      print(f"-> Reduced from {len(residue_vecs)} to {len(filtered_vecs)} vectors." )
      if len(filtered_vecs)>0:
        with _time_block(f"Lifting residue vectors to ring of integers"):
          lifted_vecs = _get_lifts(filtered_vecs, ell, residue_to_cost, residue_minimized_rep,number_field)
        print(f"-> Found {len(lifted_vecs)} lifts.")
        if len(lifted_vecs)>0:
          column_candidates += [v/ell for v in lifted_vecs]
  print()
  print(f"Found {len(column_candidates)} non-trivial candidate column vectors.")
  if len(column_candidates) == 0:
    return  [identity_matrix(number_field, M.ncols())]

  with _time_block("Composing orthogonal matrices"):
    completable_column_sets = _get_completable_subsets(column_candidates)
    if len(completable_column_sets) ==0:
      print(f"-> No orthogonal matrices could be constructed." )
      return  [identity_matrix(number_field, M.ncols())]
    orthogonal_matrices = _completable_subsets_to_orth(completable_column_sets,number_field)
    orthogonal_matrices = _filter_conjugacy(M,orthogonal_matrices, number_field)
  print(f"-> Found {len(orthogonal_matrices)} non-trivial orthogonal matrices whose conjugation action lands in the ring of integers." )
  return orthogonal_matrices + [identity_matrix(number_field, M.ncols())] import numpy as np
import math
import sys
from typing import List, Tuple,Literal,Callable,Dict
from sage.rings.factorint import factor_trial_division
from sage.rings import factorint
from sage.arith.misc import crt
from sage.modules.free_quadratic_module_integer_symmetric import IntegralLattice
from sage.all import *
import builtins
import time
from contextlib import contextmanager
from sage.parallel.decorate import parallel
from itertools import product
import copy as copy


## --- Helper functions --- ##

import textwrap
def _cospectral_banner(description="", version="0.0.1", box_width=50):
    art = [
        "┌─╴┌─┐┌─┐┌─┐┌─╴┌─╴╶┬╴┌─┐┌─┐╷  ",
        "│  │ │└─┐├─┘├╴ │   │ ├┬┘├─┤│  ",
        "└─╴└─┘└─┘╵  └─╴└─╴ ╵ ╵└╴╵ ╵└─╴"
    ]
    print("┌" + "─" * box_width + "┐")
    for line in art:
        print("│" + line.center(box_width) + "│")
    version_text = f"VERSION {version} "
    spaces = " " * (box_width - len(version_text) - 1)
    print("│" + spaces + version_text + " │")
    print("├" + "─" * box_width + "┤")
    wrapped_text = textwrap.wrap(description, width=box_width - 2) if description else [""]
    for text_line in wrapped_text:
        print("│ " + text_line.ljust(box_width - 2) + " │")
    print("└" + "─" * box_width + "┘")



@contextmanager
def _time_block(message):
    print(f"{message}.", end="", flush=True)
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    print(f" ({end - start:.4f} seconds)")


def sample_uniform_symmetric_matrix(dimension:int, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with integer entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  Upper_Triangle = np.triu(IID_Matrix,1)
  Diag = np.diag(np.diag(IID_Matrix))
  return Matrix(ZZ, Upper_Triangle + Diag + np.transpose(Upper_Triangle))

def sample_uniform_symmetric_linf(dimension:int, min:int = -100, max:int =100): 
 num = 1 
 while True: 
    M = sample_uniform_symmetric_matrix(dimension, min, max)
    poly = M.charpoly()
    factors = poly.factor()
    linear = [fac for fac, mult in factors if fac.degree() == 1]
    if len(linear)>=1:
        print(f"num = {num}")
        return M
    num+=1 


def sample_uniform_symmetric_matrix_without_diagonal(dimension:int, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with zeros on the diagonal and remaining entries entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  Upper_Triangle = np.triu(IID_Matrix,1)
  return Matrix(ZZ, Upper_Triangle + np.transpose(Upper_Triangle))

def sample_sparse_symmetric_matrix(dimension:int, kill_prob = 0, min:int = -100, max:int =100):
  "Samples a random symmetric matrix with integer entries uniform from the integers in the interval [-min,max] (both inclusive) and independent up to symmetry, and sets the entries to zero with the given probability."
  IID_Matrix = np.random.randint(low = min, high = max + 1, size = (dimension,dimension))
  kill_matrix = np.random.choice([0, 1], size = (dimension,dimension), p = [kill_prob, 1-kill_prob])
  matrix = IID_Matrix*kill_matrix
  Upper_Triangle = np.triu(matrix,1)
  Diag = np.diag(np.diag(matrix))
  return Matrix(ZZ, Upper_Triangle + Diag + np.transpose(Upper_Triangle))

def get_minimal_loopy_cospectral(i=1):
  """Returns the adjacency matrix of one of the two cospectral graphs with loops on 4 nodes."""
  if i==1:
   adjacency = [[0, 0, 0, 0],
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1]]
  else:
   adjacency = [[0, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
                [1, 1, 0, 1]]
  return Matrix(ZZ, adjacency)


## --- Coercion helpers --- ##

def _reduce_into(value, target_ring, number_field):
  """
  Reduces the given scalar into the quotient ring modulo the given ideal, taking care of fiddly coercion constraints.
  """
  OK = number_field.maximal_order()
  # Fast path for trivial casts
  if getattr(value, 'parent', lambda: None)() == target_ring:
    return value
  # Attempt direct cast
  try:
    return target_ring(value)
  except:
    pass
  # Attempt to lift through the number field
  value_K = None
  for attempt in (
          lambda: number_field(value.lift())       if hasattr(value, 'lift')        else None,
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
  # Cast from number field
  try:
    # It can (and will in relevant applications) occur that there is a nontrivial denominator which is however invertible in some target residue ring.
    modulus = _modulus_ideal(target_ring, number_field)
    den_ideal = number_field.ideal(value_K).denominator()
    if den_ideal + modulus != number_field.ideal(1):
      raise ValueError(
          f"{value_K} is not integral at the modulus {modulus}; "
          f"denominator ideal {den_ideal} meets the modulus."
      )
    unity_in_residue = den_ideal.element_1_mod(modulus)
    cleared = unity_in_residue * value_K
    return target_ring(OK(cleared))
  except Exception as e:
      raise RuntimeError(f"Conversion failed for '{value_K}'.")

def _modulus_ideal(target_ring, number_field):
    """
    Return the defining ideal I (as a fractional ideal of number_field) for the target ring is OK/I.
    """
    OK = number_field.maximal_order()
    try:
      return number_field.ideal(target_ring.defining_ideal())
    except:
      return number_field.ideal(getattr(target_ring, "ideal")())


def _to_OK(x, number_field):
  OK = number_field.maximal_order()
  if hasattr(x, 'lift'):
      return OK(x.lift())
  return OK(number_field(x))

def _cast_poly(poly,ring, number_field):
  coeffs = [_reduce_into(c, ring, number_field) for c in poly.list()]
  poly_ring = PolynomialRing(ring, name=poly.variable_name())
  return poly_ring(coeffs)



## --- Functions for the main computations --- ##

def _charpoly_modulo(M, modulus:int):
  "Returns the characteristic polynomial over the residue ring of Z/mZ with m the given modulus."
  n = M.nrows()
  MatSpace = MatrixSpace(IntegerModRing(modulus), n, n)
  M = MatSpace.matrix(M)
  return M.charpoly()

def _get_relevant_primes(M, ramified_primes, max_prime_size = Literal[100, float("inf")]):
  """Returns a dictionary whose keys are prime divisors p of the discriminant ramify or whose square divides the discriminant. Provided as value is a dictionary containing the following data:
  * (charpoly) the characteristic polynomial (mod p),
  * (is_squared) a Boolean indicating if p^2 divides the discriminant,
  * (is_ramified) a Boolean indicating if p is in ramified_primes
  """
  if max_prime_size == float("inf"):
    charpoly =M.charpoly()
    Delta = charpoly.discriminant()
    if Delta ==0:
      raise Exception("Matrix has repeated eigenvalues. The algorithm may not terminate.")
    prime_factorization = factor(Delta)
  else:
    sq_range = prime_range(max_prime_size)
    p_list = list(dict.fromkeys(ramified_primes + prime_range(max_prime_size)))
    modulus = math.prod(p_list)**2
    charpoly = _charpoly_modulo(M, modulus)
    Delta = charpoly.discriminant()
    if Delta !=0:
      prime_factorization = factor_trial_division(int(Delta),max_prime_size)
    else:
      prime_factorization = [(p,2) for p in p_list]

      # Sanity check
      arbitarary_test_value_1 = 3**10
      arbitarary_test_value_2 = 5**10
      # We avoid 2 since this is often a special prime.
      if _charpoly_modulo(M, arbitarary_test_value_1).discriminant()== 0:
        if _charpoly_modulo(M, arbitarary_test_value_2).discriminant()== 0:
          raise Exception("A test indicates that the matrix is likely to have repeated eigenvalues. The algorithm may not terminate. ")

  relevant_primes = [p for  p, exp in prime_factorization if ((exp >= 2) or (p in ramified_primes))]
  return {p:{"charpoly":charpoly.change_ring(GF(p)), "is_squared": int(Delta)% p**2==0, "is_ramified": p in ramified_primes} for p in relevant_primes}


# Uniformizers for a prime ideal P will be useful in the second phase of the algorithm.
# Additionally, it will be useful to ensure that the uniformizer is a unit over the other prime ideals that lie above the same prime number.
# This is what "safe" refers to below.
def _get_safe_uniformizer(P, prime_ideals):
  """Returns a uniformizer for P, with the additional property that it is a unit at other ideals over the same prime"""
  OK = P.ring().maximal_order()
  pi_local = next(g for g in P.gens() if g not in P**2)
  other_prime_ideals = [Q for Q in prime_ideals if Q!=P]
  if len(other_prime_ideals)==0:
      return pi_local
  J = prod(other_prime_ideals)
  Jel_1modP2 = J.element_1_mod(P**2)
  # Reducing the following mod P^2 or J verifies that the desired "safe" properties are valid.
  return pi_local*Jel_1modP2 + (1 - Jel_1modP2)


def _add_prime_ideals(prime_dict, number_field):
  "Adds a set of prime ideals to the dictionary under the key ideals. These are the prime ideals P in the ring of integers with P^2 dividing the discriminant of the characteristic polynomial. We also add a dictionary of uniformizers under the key uniformizers."
  for p in prime_dict.keys():
    p_ideal = number_field.ideal(p)
    properties = prime_dict[p]
    factors_p = p_ideal.factor()
    ideals_above_p = [P for P,e in factors_p]
    if properties["is_squared"]:
      properties["ideals"] = set(ideals_above_p)
      properties["uniformizers"] = {P:_get_safe_uniformizer(P,ideals_above_p) for P in ideals_above_p}
    else:
      relevant_ideals = [P for P,e in factors_p if e >= 2]
      properties["ideals"] = set(relevant_ideals)
      properties["uniformizers"] = {P:_get_safe_uniformizer(P,ideals_above_p) for P in relevant_ideals}

def _get_p(ideal,primes_and_properties):
    return next(p for p in primes_and_properties.keys() if ideal in primes_and_properties[p]["ideals"])

def _add_sqrts(prime_dict):
  "For every prime, compute the approximate square root of the characteristic polynomial. This data is stored under the key sqrt."
  for prime in prime_dict.keys():
    properties = prime_dict[prime]
    Fp = GF(prime)
    Fp_x = PolynomialRing(Fp, 'x')

    charpoly = properties["charpoly"]
    # Computing square root via irreducible factorization is inefficient. Square-free factorization is better.
    sq_free_factorization = charpoly.squarefree_decomposition()
    approx_sqrt = Fp_x.one() * prod(q ** (k // 2) for q, k in sq_free_factorization)
    properties["sqrt"] = approx_sqrt

def _add_sqrt_kernel(M, prime_dict,number_field):
  "For every prime, compute the kernel of the square root polynomial of the characteristic polynomial. This data is stored as a matrix with the basis as columns under the key sqrt_kernel."
  for p in prime_dict.keys():
    properties = prime_dict[p]
    sqrt = properties["sqrt"]
    sqrt_mat =sqrt(M.apply_map(lambda x: _reduce_into(x,GF(p),number_field)))
    kernel_matrix = sqrt_mat.right_kernel().basis_matrix()
    properties["sqrt_kernel"] = kernel_matrix.transpose()

def normalize_vector(vec):
    """Scales a vector so that its first unit entry is 1."""
    for entry in vec:
        if entry.is_unit():
            return vec / entry
    return vec

def _add_iso_contractiv_1(M, prime_dict, number_field):
  "For every prime ideal, computes vectors in the associated residue field with the property that the Krylov subspace is isotropic and contractive for the square root polynomial. This data is stored as a dictionary under the key iso_contractiv_1."
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     sqrt_kernel = properties["sqrt_kernel"]
     deg_sqrt = properties["sqrt"].degree()
     properties["iso_contractiv_1"] = dict()

     # One could make the following more efficient function when prime=2 by using a system of linear equations instead.
     for P in properties["ideals"]:
      FP = P.residue_field()
      kernel_FP = sqrt_kernel.apply_map(lambda x: _reduce_into(x,FP,number_field))
      M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

      proj_space= ProjectiveSpace(FP, kernel_FP.ncols() - 1, 'v')
      v = vector(proj_space.coordinate_ring().gens())
      equations = [v.dot_product((kernel_FP.transpose() * M_FP**j * kernel_FP) * v) for j in range(deg_sqrt)]
      variety = proj_space.subscheme(equations)
      solutions = variety.rational_points()

      iso_contractiv_1 = [kernel_FP*vector(FP,list(pt)) for pt in solutions]
      properties["iso_contractiv_1"][P] = [normalize_vector(w) for w in iso_contractiv_1]

# The standard solver for systems of linear equations in SageMath does not work over arbitrary residue rings.
# We hence implement this by reducing to the special case of Z/NZ.
# (In that case,  one can solve relying on the Howel normal form, but we do not need to do this manually since such solvers are implemented already.)

def _solve_right_ZmodN(M, vec, N, only_existence=False):
    """Solves the linear system Mx = vec modulo N.

    Returns a Boolean indicating if a solution exists if only_existence is True. Otherwise, returns a tuple consisting of a particular solution and a basis for the kernel, lifted to ZZ.
    """
    Z_mod_N  = Zmod(N)
    M_N = M.change_ring(Z_mod_N)
    vec_N = vec.change_ring(Z_mod_N)
    try:
      sol_N = M_N.solve_right(vec_N)
      sol_ZZ = vector(ZZ, [xi.lift() for xi in sol_N])
    except:
      if only_existence:
        return False
      raise ValueError(f"The system has no integer solution modulo {N}.")
    if only_existence:
      return True
    return sol_ZZ, M_N.right_kernel_matrix().change_ring(ZZ)


def _solve_residue_field(M, vec, prime_ideal, number_field, only_existence=False):
    """Solves the equation Mx = vec over the residue field associated to the given prime ideal.

    The function returns a Boolean indicating if such solutions exist if only_existence is True. Otherwise, returns an affine description of the solution space, as a pair consisting of a particular solution and a basis for the kernel.
    """
    FP = prime_ideal.residue_field()
    M_F = M.apply_map(lambda x: _reduce_into(x,FP,number_field))
    vec_F = vec.apply_map(lambda x: _reduce_into(x,FP,number_field))
    try:
      sol_F = M_F.solve_right(vec_F)
    except:
      if only_existence:
        return False
      raise ValueError("The system of equations has no solution over the residue field.")
    if only_existence:
      return True
    return sol_F, list(M_F.right_kernel().basis())

def _compute_ideal_column_hnf(ideal):
    """
    Returns a matrix over ZZ where the columns form the HNF
    basis of the ideal.
    """
    OK = ideal.number_field().maximal_order()
    ideal_basis = ideal.integral_basis()
    return Matrix(ZZ, [[ZZ(c) for  c in OK.coordinates(b)] for b in ideal_basis]).hermite_form().transpose()


def _solve_residue_ring(M, vec, ideal, number_field, only_existence=False, projection_integer = None):
    """
    Solves the equation Mx = vec over the residue ring associated to the given ideal.

    If only_existence is set to True, then we return a Boolean indicating if such solutions exist. Otherwise, we return an affine description of the solution space, by giving a pair consisting of a particular solution and a basis for the kernel. (Throwing a ValueError if none exists.)

    Optional argument projection_integer: an integer contained in the ideal.
    """
    if ideal.is_prime():
      return _solve_residue_field(M, vec, ideal, number_field, only_existence)
    OK = number_field.maximal_order()
    M   = M.apply_map(lambda x: _to_OK(x, number_field))
    vec = vec.apply_map(lambda x: _to_OK(x, number_field))
    d = OK.rank()
    B = OK.basis()
    k = M.ncols()
    m = M.nrows()
    # We solve the system of equations modulo the ideal by using that O_K is a lattice and adding an auxiliary matrix.
    # Thus, it becomes a problem over ZZ.
    M_ZZ = block_matrix(ZZ, [
        [Matrix(ZZ, [[ZZ(c) for c in OK.coordinates(e * b)] for b in B]).transpose() for e in row]
        for row in M
    ])
    ideal_hnf = _compute_ideal_column_hnf(ideal)
    aux_ZZ = block_diagonal_matrix([ideal_hnf] * m)
    M_aug_ZZ = M_ZZ.augment(aux_ZZ)
    vec_ZZ = vector(ZZ, sum(([ZZ(c) for  c in OK.coordinates(x)] for x in vec), []))

    # Given an integer N\in I \cap ZZ solving over the integers or over Z/N(I)Z is equivalent for our purposes.
    if projection_integer == None:
      projection_integer  = ideal.absolute_norm()
    try:
      sol = _solve_right_ZmodN(M_aug_ZZ, vec_ZZ, projection_integer, only_existence=only_existence)
    except:
      raise ValueError("The system of equations has no solution over the residue ring.")
    if only_existence:
        return sol
    sol_ZZ, kernel_basis = sol

    # We only care about the first few coordinates (the others were auxiliary).
    sol_ZZ = sol_ZZ[:k*d]
    kernel_reduced = kernel_basis.matrix_from_columns(range(k*d)).hermite_form(include_zero_rows=False)

    # Cast back to residue ring
    R = OK.quotient(ideal, names=[f'qbar{i}' for i in range(OK.ngens())])
    B_R = [R(b) for b in B]
    def to_R(coords):
        return sum(c * bq for c, bq in zip(coords, B_R))
    def to_R_vec(v):
        return vector(R, [to_R(v[j*d : (j+1)*d]) for j in range(k)])
    sol_R = to_R_vec(sol_ZZ)
    kernel_R = [to_R_vec(v) for v in kernel_reduced]
    return sol_R, kernel_R

# Todo: The following could probably be made more efficient.
# * We have upper and lower bounds on the degree of the polynomial in practice.
# * One could potentially eliminate the loop over the degree and simply determine the kernel of the Krylov subspace.
def _get_minimal_poly(vec, level, M, prime_ideal, number_field):
  """Returns a monic polynomials of minimal degree that annihilates the given vector over the quotient ring modulo the prime ideal to the power of the level."""
  OK = number_field.maximal_order()
  prime_number = prime_ideal.smallest_integer()
  R = OK.quotient(prime_ideal**level, names=[f'qbar{i}' for i in range(OK.ngens())])
  M_R = M.apply_map(lambda x: R(x))
  vec_R = vec.apply_map(lambda x: R(x))
  # Iterate over degree and express M^d v as a combination of lower powers.
  partial_krylov = [vec_R]
  current_vec = vec_R
  for degree in range(1,M_R.nrows()+1):
    current_vec = M_R*current_vec
    try:
      system = Matrix(R, partial_krylov).transpose()
      particular_coeff, basis  = _solve_residue_ring(system,current_vec,prime_ideal**level,number_field,projection_integer=prime_number**level)

      Rx = PolynomialRing(R,"x")
      return Rx([-R(c) for c in particular_coeff] + [1])
    except Exception as e:
      if "no solution" not in str(e).lower():
          raise e
      partial_krylov.append(current_vec)

# See _add_minpolys_parallel for a parallelized variant
def _add_minpolys(level, M, prime_dict, number_field):
  """Computes monic polynomials of minimal degree that annihilates the vectors in iso_contractive_level, and stores this information in a dictionary under the key minpoly_level"""
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"minpoly_{level}"] = dict()
     for P in properties["ideals"]:
      iso_con_P = properties[f"iso_contractiv_{level}"][P]
      properties[f"minpoly_{level}"][P] = dict()
      for vec in iso_con_P:
        minpoly =_get_minimal_poly(vec, level, M, P, number_field)
        key_vec = vector(R, vec.base_ring(), immutable=True)
        properties[f"minpoly_{level}"][P][key_vec] = minpoly

def _get_stored_minpoly(vec,P,level,properties):
  minpoly_dict = properties[f"minpoly_{level}"][P]
  key_ring = next(iter(minpoly_dict)).base_ring()
  number_field = P.ring()
  OK = number_field.maximal_order()
  def to_key_ring(x):
    if parent(x) is key_ring:
        return x
    if hasattr(x, "lift"):
        x = x.lift()
    try:
        return key_ring(OK(x))
    except:
        pass
    try:
        return key_ring(OK(QQ(x)))
    except:
        pass
    raise TypeError(
        f"Cannot convert {x!r} "
        f"(type={type(x)}, parent={parent(x)}) "
        f"to {key_ring}"
    )
  key_vec = vector(key_ring, [to_key_ring(x) for x in vec])
  key_vec.set_immutable()
  return minpoly_dict[key_vec]


def _ring_division(numerator, denominator, residue_ring, number_field):
  """Returns an element q of the residue ring with the property that q*denominator = numerator."""
  def to_nf(x):
        if hasattr(x, 'lift'):
            try:
                return number_field(x.lift())
            except:
                return number_field(x)
        return number_field(x)
  num_K = to_nf(numerator)
  denom_K = to_nf(denominator)
  exact_quotient = num_K / denom_K
  return _reduce_into(exact_quotient, residue_ring, number_field)



def _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrtpoly, M):
    """Tries to lift the given vector to increase the level of isotropy and contractivity by one. Outputs all lifts, which may be an empty list. We maintain an entry exactly equal to one."""
    number_field = P.ring()
    OK =number_field.maximal_order()
    R = OK.quotient(P**(current_level + 1), names=[f'qbar{i}' for i in range(OK.ngens())])
    FP = P.residue_field()
    minpoly_level = _cast_poly(minpoly_level,R,number_field)

    vec_R = vector(R, [R(x) for x in vec])
    index_unity = next((i for i, x in enumerate(vec) if x == 1), None)
    vec_R[index_unity] = 1

    M_R = M.apply_map(lambda x: R(x))
    M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

    # We compose a system of linear equations for the lift.
    # Computations over the larger residue ring are only necessary with a relatively small number of matrix vector products:
    partial_krylov = [vec_R]
    Mpow_vec = vec_R
    for j in range(minpoly_level.degree() + minpoly_1.degree()-1):
        Mpow_vec = M_R * Mpow_vec
        partial_krylov.append(Mpow_vec)

    # For the system of equations, we do need to compute dense matrices, but only over the residue field.
    minpoly_M_FP = _cast_poly(minpoly_level,FP,number_field)(M_FP)
    sqrtpoly_M_FP = _cast_poly(sqrtpoly,FP,number_field)(M_FP)

    pi_e = uniformizer**current_level
    eq_contractive = minpoly_M_FP*sqrtpoly_M_FP
    minpoly_residue= sum(R(c)* partial_krylov[i] for i, c in enumerate(minpoly_level.list()))
    minpoly_residue_FP = vector(FP, [_ring_division(r, pi_e, FP,
    number_field) for r in minpoly_residue])
    rhs_contractive = -sqrtpoly_M_FP*minpoly_residue_FP

    eq_isotropic =  matrix(R, [2*partial_krylov[j]  for j in range(minpoly_level.degree() + minpoly_1.degree())]).apply_map(lambda x: _reduce_into(x,FP,number_field))
    isotropy_residues = [vec_R.dot_product(partial_krylov[j]) for j in range(minpoly_level.degree() + minpoly_1.degree())]
    rhs_isotropy = vector(FP, [-_ring_division(r, pi_e, FP,number_field) for r in isotropy_residues])

    eq_preserve_unity = matrix(FP, [FP(0) if i!= index_unity else FP(1) for i in range(len(vec))])
    rhs_preserve_unity =  [FP(0)]
    eqn = eq_contractive.stack(eq_isotropic).stack(eq_preserve_unity)
    rhs = vector(FP, rhs_contractive.list() + rhs_isotropy.list() + rhs_preserve_unity)

    # Solve for lifts
    try:
      particular_solution, kernel_basis = _solve_residue_field(eqn,rhs,P,number_field,only_existence = False)
      if len(kernel_basis) == 0:
        all_solutions = [particular_solution]
      else:
        def coeffs_to_sol(coeffs):
          return  sum((c * k for c, k in zip(coeffs, kernel_basis)), particular_solution)
        all_solutions = [coeffs_to_sol(coeffs) for coeffs in product(FP, repeat=len(kernel_basis))]
    except:
      return []
    # Compute lifts
    deltas = [sol.apply_map(lambda x: R(x))* R(pi_e) for sol in all_solutions]
    isocon_lifts = [vec_R + delta for delta in deltas]
    return isocon_lifts

def _add_iso_contractiv(M,current_level,prime_dict):
  """Lifts the vectors to increase the level of isotropy and contractivity by one and stores this information under the key iso_contractiv_level."""
  total_tasks = sum([sum([len(prime_dict[prime][f"iso_contractiv_{current_level}_liftable"][P]) for P in prime_dict[prime]["ideals"]]) for prime in prime_dict.keys()])
  completed_tasks = 0
  print()
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"iso_contractiv_{current_level+1}"] = dict()
     for P in properties["ideals"]:
      isocon_level = []
      to_be_lifted = properties[f"iso_contractiv_{current_level}_liftable"][P]
      uniformizer = properties["uniformizers"][P]
      sqrt = properties["sqrt"]
      for vec in to_be_lifted:
        minpoly_level = _get_stored_minpoly(vec,P,current_level,properties)
        minpoly_1 = _get_stored_minpoly(vec,P,1,properties)
        lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M)
        if len(lifts)>0:
            isocon_level += lifts
        completed_tasks+= 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)
      properties[f"iso_contractiv_{current_level+1}"][P] = isocon_level


def _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level,  M):
    """Checks if the vector can be lifted to double the level of isotropy. Outputs a Boolean."""
    number_field = P.ring()
    OK =number_field.maximal_order()
    Re = OK.quotient(P**(current_level), names=[f'qbar{i}' for i in range(OK.ngens())])
    R2e = OK.quotient(P**(2*current_level), names=[f'qbar{i}' for i in range(OK.ngens())])
    degree = minpoly_level.degree()
    # Safe coercion and copy
    vec_R2e =vector(R2e, [R2e(x) for x in vec])
    M_R2e = M.apply_map(lambda x: R2e(x))

    # Linear equations for the lift.
    partial_krylov = [vec_R2e]
    Mpow_vec = vec_R2e
    for j in range(2*degree):
        Mpow_vec = M_R2e * Mpow_vec
        partial_krylov.append(Mpow_vec)
    pi_e = uniformizer**current_level
    eqn =  matrix(R2e, [2*partial_krylov[j]  for j in range(2*degree)]).apply_map(lambda x: Re(x))

    isotropy_residues = [vec_R2e.dot_product(partial_krylov[j]) for j in range(2*degree)]
    rhs = vector(Re, [-_ring_division(r, pi_e, Re,number_field) for r in isotropy_residues])
    return _solve_residue_ring(eqn,rhs,P**current_level,number_field,only_existence = True)


def _filter_isoliftable(current_level, M, prime_dict, number_field):
  """For every prime ideal, filters for those vectors that can be lifted to  double the the current level of isotropy. This is stored under the key iso_contractiv_liftable_level. """
  total_tasks = sum([sum([len(prime_dict[prime][f"iso_contractiv_{current_level}"][P]) for P in prime_dict[prime]["ideals"]]) for prime in prime_dict.keys()])
  completed_tasks = 0
  print()
  for prime in prime_dict.keys():
     properties = prime_dict[prime]
     properties[f"iso_contractiv_{current_level}_liftable"] = dict()
     for P in properties["ideals"]:
      iso_con_P = properties[f"iso_contractiv_{current_level}"][P]
      uniformizer = properties["uniformizers"][P]
      liftable_vecs = []
      for vec in iso_con_P:
        minpoly_level = _get_stored_minpoly(vec,P,current_level,properties)
        if _is_isoliftable(vec, P, uniformizer, current_level,minpoly_level, M):
            liftable_vecs.append(vec)
        completed_tasks+= 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)
      properties[f"iso_contractiv_{current_level}_liftable"][P] = liftable_vecs

def _add_ideal_exponents(prime_dict,number_field):
  """Determines the greatest exponent of the prime ideals the could occur as in the level ideal. This information is added as a dictionary under the key exponent."""
  for p in prime_dict:
   properties = prime_dict[p]
   exponents = dict()
   for ideal in properties['ideals']:
    exponent = 0
    while True:
      if f'iso_contractiv_{exponent+1}_liftable' in properties.keys():
        if ideal in properties[f'iso_contractiv_{exponent+1}_liftable'].keys():
          if len(properties[f'iso_contractiv_{exponent+1}_liftable'][ideal])>0:
            exponent +=1
            continue
      exponents[ideal] = exponent
      break
   properties["exponent"] = exponents

def _get_nonzero_exponent_dict(prime_dict):
  """Returns a dictionary with keys given by only those prime ideals that have nonzero exponent in the level bound."""
  nonzero_dict = dict()
  for p in prime_dict:
    properties = prime_dict[p]
    for ideal in properties['ideals']:
      exponent = properties["exponent"][ideal]
      if exponent >0:
        nonzero_dict[ideal] = exponent
  return nonzero_dict

def _get_level_bound(ideal_to_exponent,number_field):
  """Returns the ideal arising in level bounds and a string of the factorization pattern."""
  level_bound_ideal = number_field.unit_ideal()
  factorization_str = ""
  ideal_index = 1
  added_to_str = False
  for ideal in ideal_to_exponent:
    exponent = ideal_to_exponent[ideal]
    if exponent >0:
      level_bound_ideal = level_bound_ideal*(ideal**exponent)
      if added_to_str:
        factorization_str += " * "
      if exponent >1:
        factorization_str += f"P_{ideal_index}^{exponent}"
        added_to_str = True
      else:
        factorization_str += f"P_{ideal_index}"
        added_to_str = True
    ideal_index +=1
  return level_bound_ideal, factorization_str


def _get_optimal_element(ideal, number_field):
    """
    Finds an element in the ideal of minimal absolute norm, subject to the constraint that the valuation at each prime factor matches that of the ideal exactly.
    """
    # We iterate over ideals J coprime to our ideal, sorted by norm, until we find one with L*ideal principal.
    # We pre-compute the class group to simplify checking ideals being principal.
    number_field.class_group(proof=True)
    J_norm = 1
    while True:
     for J in number_field.ideals_of_bdd_norm(J_norm).get(J_norm, []):
      if J.is_coprime(ideal):
       LJ = ideal * J
       if LJ.is_principal():
        return LJ.gens_reduced()[0], J
     J_norm += 1

def _get_CRT_vecs(prime_dict, ideal_to_exponent, helper_ideal, target_ideal, target_ring, number_field):
    """Returns a list of representative vectors that follows by using the Chinese remainder theorem to lift the scalar multiples of contractive and (strongly) isotropic vectors."""
    OK = number_field.maximal_order()
    relevant_primes = [P for P in ideal_to_exponent.keys() if ideal_to_exponent[P]>0]
    exponentiated_primes = [P**ideal_to_exponent[P] for P in relevant_primes]

    # Previous steps in the algorithms only tracked vectors up to scalar multiplication. We now again compute the multiples.
    ideal_unit_lists =[[target_ring(u) for u in ideal.residues() if ideal.is_coprime(u) ] for ideal in exponentiated_primes]
    vec_lists_multiples = []
    for i in range(len(relevant_primes)):
        P = relevant_primes[i]
        vec_list = prime_dict[_get_p(P, prime_dict)][f'iso_contractiv_{ideal_to_exponent[P]}_liftable'][P]
        vec_list = [vector(target_ring, [target_ring(x) for x in v]) for v in vec_list]
        units = ideal_unit_lists[i]
        vec_list_unit_mutiples = [[v*u for u in units] for v in vec_list]
        vec_lists_multiples.append(sum(vec_list_unit_mutiples,[]))

    # Manually do CRT by multiplying by indicator vector in product structure of quotient ring
    def _nf_ideal(I):
        return number_field.ideal([number_field(g) for g in I.gens()])
    exp_frac = [_nf_ideal(Pexp) for Pexp in exponentiated_primes]
    helper_frac = None if helper_ideal.is_trivial() else _nf_ideal(helper_ideal)
    local_ones = []
    for j in range(len(exp_frac)):
        complementary_ideals = [exp_frac[k] for k in range(len(exp_frac)) if k != j]
        if helper_frac is not None:
            complementary_ideals.append(helper_frac)
        complement = prod(complementary_ideals, number_field.ideal(1))
        local_one = complement.element_1_mod(exp_frac[j])
        local_ones.append(target_ring(local_one))

    vec_lists_prep = [[local_ones[i] * v for v in vec_lists_multiples[i]] for i in range(len(exponentiated_primes))]

    # The final "trivial" step of summing vectors over residue rings can take a suprising amount of time if done naively. What follows optimizes this step to instead work over ZZ
    def _vec_to_ZZ(v):
        return [vector(ZZ, OK.coordinates(entry.lift())) for entry in v]
    vec_lists_ZZ = [[_vec_to_ZZ(v) for v in sublist] for sublist in vec_lists_prep]
    summed_lists = [[sum((rows[k] for rows in combo[1:]), combo[0][k])
                     for k in range(len(combo[0]))]
                    for combo in product(*vec_lists_ZZ)]

    # Projection to quotient rings can also be suprisingly expensive. We instead consider a canonical OK representation
    ideal_lattice = matrix(ZZ, [OK.coordinates(number_field(b)) for b in target_ideal.basis()])
    V = ZZ**(number_field.degree())
    Q = V / V.span(ideal_lattice)

    summed_lists_canonical = [matrix(ZZ, [Q(e).lift() for e in v]) for v in summed_lists]

    OK_basis = vector(number_field, [number_field(b) for b in OK.basis()])
    summed_OKvecs = [vector(number_field, v * OK_basis) for v in summed_lists_canonical]
    return summed_OKvecs


def _get_closest_vector_cost(ell, number_field, residue_vecs):
    """Determines the distance of representatives for residue classes modulo ell to the ideal lattice with respect to the norm associated to the ell-twisted trace."""
    residue_to_cost = dict()
    residue_minimized_rep = dict()
    r = number_field.degree()
    B = number_field.maximal_order().basis()
    _, _, to_Q_coordinates = number_field.vector_space()

    B_mat = matrix(QQ, [to_Q_coordinates(number_field(b)) for b in B])

    # Precomputation outside loop
    gram_matrix = matrix(ZZ, [[(B[i]*B[j]).trace() for j in range(r)] for i in range(r)])
    pari_G = pari(gram_matrix)

    U_pari = pari_G.qflllgram()
    U_mat = matrix(ZZ, U_pari)
    U_inv = U_mat.inverse()

    G_LLL_mat = U_mat.transpose() * gram_matrix * U_mat
    G_LLL_pari = pari(G_LLL_mat)

    residues = set(e for v in residue_vecs for e in v)
    for w in residues:
        if w == 0:
            residue_minimized_rep[w] = w
            residue_to_cost[w] = 0
            continue
        w_ell_vec = to_Q_coordinates(w/ell)
        w_B_coordinates = B_mat.solve_left(w_ell_vec)
        w_LLL_coordinates = U_inv * w_B_coordinates
        pari_output = G_LLL_pari.qfcvp(pari(w_LLL_coordinates))
        sol_LLL_ZZ = matrix(ZZ, pari_output[2]).columns()[0]

        sol_ZZ = U_mat * sol_LLL_ZZ
        sol_K = sum(sol_ZZ[i] * B[i] for i in range(r))
        residue_minimized_rep[w] = w - ell*sol_K
        residue_to_cost[w] = ((w/ell - sol_K)**2).trace()
    return residue_to_cost, residue_minimized_rep

def  _get_max_delta_ball(vecs, ell, residue_to_cost, number_field, tolerance_factor = 1.01):
  """Returns a set of values in the lattice ell OK that are potentially plausible perturbations for the entries"""
  max_tau = [max(residue_to_cost[co] for co in vec) for vec in vecs]
  sum_tau = [sum(residue_to_cost[co] for co in vec) for vec in vecs]
  r = number_field.degree()
  max_radius = tolerance_factor*max(sqrt(max_tau[i]) + sqrt(r - sum_tau[i] + max_tau[i]) for i in range(len(vecs)))

  B = number_field.maximal_order().basis()
  gram_matrix = matrix(ZZ, [[(B[i]*B[j]).trace() for j in range(r)] for i in range(r)])
  coordinate_lists = IntegralLattice(gram_matrix).short_vectors(floor(max_radius**2) +1)
  deltas =[]
  for lst in coordinate_lists:
    deltas += [sum(ell*co[i] * B[i] for i in range(r)) for co in lst]
  return deltas

def _filter_candidates(entry_candidates_lists, ell, minimal_costs,embeddings, number_field,tolerance_factor = 1.01):
  entry_candidates_lists = copy.deepcopy(entry_candidates_lists)
  n  = len(entry_candidates_lists)
  r = number_field.degree()
  num_candidates = sum(len(ls) for ls in entry_candidates_lists)
  new_frozen = True
  while new_frozen:
    new_frozen = False
    frozen_indices = [i for i in range(n) if len(entry_candidates_lists[i])==1]
    non_frozen_indices = [i for i in range(n) if i not in frozen_indices]
    for emb in embeddings:
      spent = sum(emb(entry_candidates_lists[i][0]**2) for i in frozen_indices)
      for i in non_frozen_indices:
          entry_candidates_lists[i] = [v for v in entry_candidates_lists[i] if emb(v**2) <= tolerance_factor*(emb(ell**2) - spent)]
    spent = sum(((entry_candidates_lists[i][0]/ell)**2).trace() for i in frozen_indices)
    minimal_spend = sum(minimal_costs[i] for i in non_frozen_indices)
    for i in non_frozen_indices:
      entry_candidates_lists[i] = [v for v in entry_candidates_lists[i] if ((v/ell)**2).trace() <= tolerance_factor*( r - spent - minimal_spend + minimal_costs[i])]
    if any(len(ls) ==0 for ls in entry_candidates_lists):
      return []
    if sum(len(ls) for ls in entry_candidates_lists)<num_candidates:
      new_frozen = True
      num_candidates = sum(len(ls) for ls in entry_candidates_lists)
  return entry_candidates_lists

def _get_lifts_recursive(entry_candidates_lists, ell, minimal_costs,embeddings, number_field):
  entry_candidates_lists = _filter_candidates(entry_candidates_lists, ell, minimal_costs,embeddings, number_field)
  if entry_candidates_lists == []:
    return []
  if all(len(ls)==1 for ls in entry_candidates_lists):
    vec = [ls[0] for ls in entry_candidates_lists]
    if sum(v**2 for v in vec) == ell**2:
      return [vec]
    else:
      return []
  i_c = next(i for i in range(len(entry_candidates_lists)) if len(entry_candidates_lists[i])>1)
  sols = []
  for v in entry_candidates_lists[i_c]:
    new_candidates_list = copy.deepcopy(entry_candidates_lists)
    new_candidates_list[i_c] = [v]
    sols += _get_lifts_recursive(new_candidates_list, ell, minimal_costs,embeddings, number_field)
  return sols

def _get_lifts(vecs, ell, residue_to_cost, residue_minimized_rep,number_field):
    """Constructs all lifts to vectors over the ring of integers with V^T V = ell^2."""
    entry_initial_deltas = _get_max_delta_ball(vecs,ell,residue_to_cost, number_field)
    embeddings = number_field.embeddings(RR)
    lifts = []
    print()
    completed_tasks =0
    for vec in vecs:
      nonzero_indices = [i for i in range(len(vec)) if vec[i]!=0]
      subvec = [vec[i] for i in nonzero_indices]
      entry_candidates = [[residue_minimized_rep[v] + d for d in entry_initial_deltas] for v in subvec]
      minimal_costs = [residue_to_cost[co] for co in subvec]

      subvec_lifts = _get_lifts_recursive(entry_candidates, ell, minimal_costs,embeddings, number_field)
      lifts += [vector(number_field, [(s[nonzero_indices.index(i)] if i in nonzero_indices else 0) for i in range(len(vec))]) for s in subvec_lifts]
      completed_tasks+=1
      print(f"\rProcessed {completed_tasks}/{len(vecs)}", end="", flush=True)
    # Only retain unique vector up to sign
    seen = set()
    reduced_lifts = []
    for vec in lifts:
      v =  copy.copy(vec); v.set_immutable()
      w = -vec;  w.set_immutable()
      if v not in seen and w not in seen:
        reduced_lifts.append(vec)
        seen.add(v)
    return reduced_lifts

def _get_completable_recursive(previously_chosen, remaining_candidates):
  dim = len(previously_chosen[0])
  num_active_coordinates = sum(1 for i in range(dim) if any(c[i]!=0 for c in previously_chosen))
  if num_active_coordinates > len(previously_chosen) + len(remaining_candidates):
    return []
  completable_sets = []
  if num_active_coordinates == len(previously_chosen):
    completable_sets+= [previously_chosen]
  for i in range(len(remaining_candidates)):
    column = remaining_candidates[i]
    subsequent_relevant_indices = [j for j in range(i+1,len(remaining_candidates)) if column.dot_product(remaining_candidates[j])==0]
    completable_sets+= _get_completable_recursive(previously_chosen + [column], [remaining_candidates[j] for j in subsequent_relevant_indices])
  return completable_sets

def _get_completable_subsets(candidate_columns):
  """Extracts all subsets of candidate columns that can be completed to an orthogonal matrix by adding standard basis vectors."""
  num_nonzero = lambda col: sum(1 for e in col if e != 0)
  candidate_columns = sorted(candidate_columns, key=num_nonzero, reverse = True)
  completable_sets = []
  for i in range(len(candidate_columns)):
    column = candidate_columns[i]
    subsequent_relevant_indices = [j for j in range(i+1,len(candidate_columns)) if column.dot_product(candidate_columns[j])==0]
    completable_sets+= _get_completable_recursive([column], [candidate_columns[j] for j in subsequent_relevant_indices])
  return completable_sets

def _completable_subsets_to_orth(completable_column_sets,number_field):
  """Adds standard basis vectors to the given sets of columns to turn them into orthogonal matrices."""
  completed_matrices = []
  for col_set in completable_column_sets:
    dim = len(col_set[0])
    non_active_coordinates = [i for i in range(dim) if all(c[i]==0 for c in col_set)]
    sub_identity = identity_matrix(number_field, dim).matrix_from_columns(non_active_coordinates)
    completed_matrices.append(column_matrix(number_field, col_set).augment(sub_identity))
  return completed_matrices

def _filter_conjugacy(M,orthogonal_matrices, number_field):
  """Determines the subset of orthogonal matrices Q for which Q^TMQ has entries in the ring of integers of the number field."""
  subset = []
  for Q in orthogonal_matrices:
    conjugate =  Q.transpose() * M * Q
    if all(entry.is_integral() for entry in conjugate.list()):
      subset.append(Q)
  return subset

# ---- Parallelization --- #
# Experimentation shows that an important factor in time consumption occurs when many different vectors have to be processed.
# This motivates parallizing.

@parallel
def _compute_single_minpoly(prime, P, vec, level, M, number_field):
    vec =vector(vec.base_ring(), vec)
    vec.set_immutable()
    minpoly = _get_minimal_poly(vec, level, M, P, number_field)
    return prime, P, vec, minpoly

def _add_minpolys_parallel(level, M, prime_dict, number_field):
    """
    Computes monic polynomials of minimal degree in parallel.
    Reassembles the dictionary in the main process to avoid memory sharing conflicts.
    """
    tasks = []
    for prime, properties in prime_dict.items():
        properties[f"minpoly_{level}"] = dict()
        for P in properties["ideals"]:
          properties[f"minpoly_{level}"][P] = dict()
          iso_con_P = properties[f"iso_contractiv_{level}"][P]
          for vec in iso_con_P:
              tasks.append((prime, P, vec, level, M, number_field))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_minpoly(tasks):
        prime, P, vec, minpoly = output
        prime_dict[prime][f"minpoly_{level}"][P][vec] = minpoly
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_iso_contractiv_1(prime, P, sqrt_kernel, deg_sqrt, M, number_field):
    FP = P.residue_field()

    kernel_FP = sqrt_kernel.apply_map(lambda x: _reduce_into(x,FP,number_field))
    M_FP = M.apply_map(lambda x: _reduce_into(x,FP,number_field))

    proj_space = ProjectiveSpace(FP, kernel_FP.ncols() - 1, 'v')
    v = vector(proj_space.coordinate_ring().gens())

    equations = [v.dot_product((kernel_FP.transpose() * M_FP**j * kernel_FP) * v) for j in range(deg_sqrt)]
    variety = proj_space.subscheme(equations)
    solutions = variety.rational_points()

    iso_contractiv_1 = [kernel_FP * vector(FP, list(pt)) for pt in solutions]
    normalized_vectors = [normalize_vector(w) for w in iso_contractiv_1]
    return prime, P, normalized_vectors


def _add_iso_contractiv_1_parallel(M, prime_dict, number_field):
    """
    For every prime ideal, computes vectors in the associated residue field with the property that the Krylov subspace is isotropic and contractive for the square root polynomial. This data is stored as a dictionary under the key iso_contractiv_1.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties["iso_contractiv_1"] = dict()
        sqrt_kernel = properties["sqrt_kernel"]
        deg_sqrt = properties["sqrt"].degree()

        for P in properties["ideals"]:
            tasks.append((prime, P, sqrt_kernel, deg_sqrt, M, number_field))

    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_iso_contractiv_1(tasks):
        prime, P, normalized_vectors = output
        prime_dict[prime]["iso_contractiv_1"][P] = normalized_vectors
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_isocon_lift(prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M):
    lifts = _get_isocon_lifts(vec, P, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M)
    return prime, P, lifts

def _add_iso_contractiv_parallel(M, current_level, prime_dict):
    """
    Lifts the vectors to increase the level of isotropy and contractivity by one and stores this information under the key iso_contractiv_level.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties[f"iso_contractiv_{current_level+1}"] = dict()
        for P in properties["ideals"]:
            properties[f"iso_contractiv_{current_level+1}"][P] = []
            to_be_lifted = properties[f"iso_contractiv_{current_level}_liftable"][P]
            uniformizer = properties["uniformizers"][P]
            sqrt = properties["sqrt"]
            for vec in to_be_lifted:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, properties)
                minpoly_1 = _get_stored_minpoly(vec, P, 1, properties)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, minpoly_1, sqrt, M))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_isocon_lift(tasks):
        prime, P, lifts = output
        if len(lifts) > 0:
           prime_dict[prime][f"iso_contractiv_{current_level+1}"][P].extend(lifts)
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

@parallel
def _compute_single_filter(prime, P, vec, uniformizer, current_level, minpoly_level, M):
    is_liftable = _is_isoliftable(vec, P, uniformizer, current_level, minpoly_level, M)
    return prime, P, vec, is_liftable

def _filter_isoliftable_parallel(current_level, M, prime_dict, number_field):
    """
    For every prime ideal, filters for those vectors that can be lifted to double the current level of isotropy. This is stored under the key iso_contractiv_liftable_level.
    """
    tasks = []
    for prime in prime_dict.keys():
        properties = prime_dict[prime]
        properties[f"iso_contractiv_{current_level}_liftable"] = dict()
        for P in properties["ideals"]:
            properties[f"iso_contractiv_{current_level}_liftable"][P] = []
            iso_con_P = properties[f"iso_contractiv_{current_level}"][P]
            uniformizer = properties["uniformizers"][P]
            for vec in iso_con_P:
                minpoly_level = _get_stored_minpoly(vec, P, current_level, properties)
                tasks.append((prime, P, vec, uniformizer, current_level, minpoly_level, M))
    total_tasks = len(tasks)
    completed_tasks = 0
    print()
    for input_data, output in _compute_single_filter(tasks):
        prime, P, vec, is_liftable = output
        if is_liftable:
            prime_dict[prime][f"iso_contractiv_{current_level}_liftable"][P].append(vec)
        completed_tasks += 1
        print(f"\rProcessed {completed_tasks}/{total_tasks}", end="", flush=True)

# --- Main functions --- #
def search_orthogonal_matrices(M, number_field , max_prime_size = Literal[100, float("inf")]):
  """Searches for orthogonal matrices whose conjugation action preserves integrality of the given matrix M.

  :param M: A symmetric matrix with entries in the standard integers Z. This matrix should not have repeated eigenvalues.
  :param number_field: A totally real algebraic number field (say K).
  :param max_prime: Argument that can be used to make looking for squared prime divisors of the discriminant tractable. While infinity is allowed, a finite value is necessary for large problems to ensure reasonable computing time.
  :returns: A list containing orthogonal matrices (say Q) for which Q^TMQ has entries in the ring of integers of K. (If the parameter max_prime is sufficiently large, then it is guaranteed this is a complete list up to signed permutations of the columns of Q.)
  """
  _cospectral_banner("Searching orthogonal matrices over number field")
  return _search_orthogonal_matrices(M, number_field , max_prime_size)

def _search_orthogonal_matrices(M, number_field , max_prime_size = Literal[100, float("inf")]):
  if not number_field.is_totally_real():
    raise Exception("The number field is not totally real.")
  M = Matrix(ZZ, M)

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
  print("Step 1: Get squared ideal divisors of discriminant".center(70, "·"))
  print()
  with _time_block("Computing all primes that ramify in the number field"):
    ramified_primes = nf_disc.prime_divisors()
  with _time_block("Computing discriminant prime factorization over Z"):
    primes_and_properties = _get_relevant_primes(M, ramified_primes, max_prime_size)
  if len(primes_and_properties)==0:
    if max_prime_size!= float("inf"):
      print("The discriminant is not divisible by any ramified primes or primes squared, for primes below the given threshold." )
      return  [identity_matrix(number_field, M.ncols())]
    else:
      print("The discriminant is not divisible by any ramified primes or primes squared. There do not exist any non-trivial orthogonal matrices over the given number field with Q^TXQ again integral." )
      return  [identity_matrix(number_field, M.ncols())]
  print(f"-> Found {len(primes_and_properties.keys())} relevant primes, namely p={', '.join(map(str, primes_and_properties.keys()))}")
  with _time_block("Computing prime ideal factorization"):
    _add_prime_ideals(primes_and_properties, number_field)
  print(f"-> Found a total of {sum(len(v['ideals']) for v in primes_and_properties.values())} relevant prime ideals. Specifically,  {', '.join(str(len(v['ideals'])) for v in primes_and_properties.values())} relevant ideals above p={', '.join(map(str, primes_and_properties.keys()))}.")
  print()
  print("Square-free sufficient condition is not applicable. Starting search for potential orthogonal matrices.")
  print()
  print("Step 2: Level bounds".center(70, "·"))
  print()
  with _time_block("Computing approximate square root of characteristic polynomial"):
    _add_sqrts(primes_and_properties)
  sqrt_degrees = [primes_and_properties[p]["sqrt"].degree() for p in primes_and_properties.keys()]
  print(f"-> Found sqrt polynomials with degrees ranging from {np.min(sqrt_degrees)} to {np.max(sqrt_degrees)}")
  with _time_block("Computing kernel of square root"):
    _add_sqrt_kernel(M, primes_and_properties, number_field)
  with _time_block("Computing vectors with isotropic and contractive Krylov space of level 1"):
    _add_iso_contractiv_1_parallel(M, primes_and_properties,number_field)
  num_vectors = sum(len(primes_and_properties[p]['iso_contractiv_1'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
  print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together. (Here and below, vectors are counted up to  multiplication by units.)")

  if num_vectors == 0:
    return  [identity_matrix(number_field, M.ncols())]
  current_level = 1
  while num_vectors > 0:
    with _time_block(f"Computing minimal polynomials at level {current_level}"):
      _add_minpolys_parallel(current_level, M, primes_and_properties, number_field)
    minpoly_degrees=  [poly.degree() for p in primes_and_properties.keys() for poly_dict in primes_and_properties[p][f"minpoly_{current_level}"].values() for poly in poly_dict.values()]
    print(f"-> Found polynomials with degrees ranging from {np.min(minpoly_degrees)} to {np.max(minpoly_degrees)}")

    with _time_block("Filtering for vectors that admit lift with stronger isotropy"):
      _filter_isoliftable_parallel(current_level,M,primes_and_properties,number_field)
    num_vectors = sum(len(primes_and_properties[p][f'iso_contractiv_{current_level}_liftable'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
    print(f"-> Reduced to {num_vectors} liftable vectors.")
    if num_vectors >0:
      with _time_block(f"Computing vectors with isotropic and contractive Krylov space of level {current_level+1}"):
        _add_iso_contractiv_parallel(M,current_level,primes_and_properties)
      num_vectors = sum(len(primes_and_properties[p][f'iso_contractiv_{current_level+1}'][ideal]) for p in primes_and_properties for ideal in primes_and_properties[p]['ideals'])
      print(f"-> Found a total of {num_vectors} relevant vectors over all prime ideals together.")
      if num_vectors >0:
        current_level += 1
    elif current_level ==1:
      return [identity_matrix(number_field, M.ncols())]
  _add_ideal_exponents(primes_and_properties,number_field)

  print()
  ideal_to_exponent = _get_nonzero_exponent_dict(primes_and_properties)
  level_bound, level_str = _get_level_bound(ideal_to_exponent,number_field)

  print(f"Bound on the level has factorization pattern {level_str} and norm {int(level_bound.absolute_norm())}.")
  print()

  print("Step 3: Construct orthogonal vectors and matrix".center(70, "·"))
  print()
  print("Iterating over exponent sequences for the column vectors.")
  column_candidates = []
  exponent_ranges = [[(P, k) for k in range(e +1)] for P, e in ideal_to_exponent.items()]
  for paired_seq in product(*exponent_ranges):
      local_ideal_to_exponent = dict(paired_seq)
      if all(k ==0 for k in local_ideal_to_exponent.values()):
          continue
      vec_level, level_str = _get_level_bound(local_ideal_to_exponent,number_field)
      print()
      print(f"Considering ideal with factorization pattern {level_str} and norm {int(vec_level.absolute_norm())}.")
      with _time_block("Computing suitable element of ideal"):
        ell, helper_ideal = _get_optimal_element(vec_level,number_field)
        ell_ideal = number_field.ideal(ell)
        OK = number_field.maximal_order()
        ell_quotient = OK.quotient(ell_ideal, names=[f'qbar{i}' for i in range(OK.ngens())])
      print(f"-> Found element with norm {int(abs(ell.norm()))}." )
      with _time_block("Construct residue vectors"):
        residue_vecs = _get_CRT_vecs(primes_and_properties, local_ideal_to_exponent, helper_ideal, ell_ideal, ell_quotient,number_field)
      with _time_block(f"Filtering vectors based on tracial norm costs"):
        residue_to_cost, residue_minimized_rep = _get_closest_vector_cost(ell, number_field, residue_vecs)
        filtered_vecs = [vec for vec in residue_vecs if (sum(residue_to_cost[co] for co in vec) <= number_field.degree())]
      print(f"-> Reduced from {len(residue_vecs)} to {len(filtered_vecs)} vectors." )
      if len(filtered_vecs)>0:
        with _time_block(f"Lifting residue vectors to ring of integers"):
          lifted_vecs = _get_lifts(filtered_vecs, ell, residue_to_cost, residue_minimized_rep,number_field)
        print(f"-> Found {len(lifted_vecs)} lifts.")
        if len(lifted_vecs)>0:
          column_candidates += [v/ell for v in lifted_vecs]
  print()
  print(f"Found {len(column_candidates)} non-trivial candidate column vectors.")
  if len(column_candidates) == 0:
    return  [identity_matrix(number_field, M.ncols())]

  with _time_block("Composing orthogonal matrices"):
    completable_column_sets = _get_completable_subsets(column_candidates)
    if len(completable_column_sets) ==0:
      print(f"-> No orthogonal matrices could be constructed." )
      return  [identity_matrix(number_field, M.ncols())]
    orthogonal_matrices = _completable_subsets_to_orth(completable_column_sets,number_field)
    orthogonal_matrices = _filter_conjugacy(M,orthogonal_matrices, number_field)
  print(f"-> Found {len(orthogonal_matrices)} non-trivial orthogonal matrices whose conjugation action lands in the ring of integers." )
  return orthogonal_matrices + [identity_matrix(number_field, M.ncols())] 