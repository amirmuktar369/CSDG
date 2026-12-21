
import numpy as np
from scipy.stats import beta
from scipy.optimize import brentq

def get_q_target_and_tol(m: int, a: float) -> tuple[float, float]:
    """
    Calculate the target q value and tolerance based on data size and bounds.

    Parameters
    ----------
    m : int
        The size of the data to reconstruct.
    a : float
        The minimum absolute distance of the bounds.

    Returns
    -------
    q_target : float
        The target q value.
    q_tol : float
        The tolerance for the q value.
    """
    q_target: float = (m+2) - (3 * a**2 / 4)
    q_tol: float = a**2 / 2

    return q_target, q_tol

def bounds_violated(bounds: np.ndarray, vals: tuple[float,...] | float) -> bool:
    """
    This checks if the given values fall within the bounds or not.

    Parameters
    ----------
    bounds : np.ndarray
        The bounds of the data.
    vals : tuple[float,...] | float
        The values to check against the bounds.

    Returns
    -------
    bool
        True if bounds are violated, False otherwise.
    """
    vals = np.array(vals)
    return not (np.all(vals >= bounds[0]) and np.all(vals <= bounds[1]))

def delta_q(x_i: float, x_j: float, delta: float) -> float:
    """
    Calculate the change in q based on the values at positions i and j.

    Parameters
    ----------
    x_i : float
        The current value at position i.
    x_j : float
        The current value at position j.
    delta : float
        The change to be applied.

    Returns
    -------
    float
        The change in q after applying the delta.
    """
    return (2 * delta * (x_i - x_j)) + (2 * delta**2)

def solution(m: float, p: float, q: float) -> tuple[float, float]:
    """
    Solve for the two values given m, p and q using the quadratic formula.

    Parameters
    ----------
    m : float
        The size of the data randomly reconstructed.
    p : float
        The sum of the reconstructed values.
    q : float
        The sum of squares of the reconstructed values.

    Returns
    -------
    tuple[float, float]
        The two solved values.
    """
    
    # discriminant = 2*((m+2) - q - 1) - p**2   # mathematically correct implementation
    discriminant = 2*((m+2) - q) - p**2
    if discriminant >= 0:
        x: float = (-p + np.sqrt(discriminant)) / 2
        y: float = -(x + p)

        return (x, y)
    else:
        raise ValueError("Invalid Solution, The reconstruction was unable to converge")

def moments(X: np.ndarray, degree: int | tuple[int,...]) -> tuple[float,...]:
    """
    Calculate the kth moment or sequence of moments of the data.

    Parameters
    ----------
    X : np.ndarray
        The data.
    degree: int | tuple
        The moment's degree, i.e, mean:1, var:2, skew:3, ...

    Returns
    -------
    float | tuple[float]
        The kth moment or sequence of moments.
    """
    if isinstance(degree, int):
        return (np.sum(X ** degree),)

    return tuple([np.sum(X ** k) for k in degree])

