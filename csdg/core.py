
import numpy as np
from .utils import moments, bounds_violated, solution
from .nudger import Nudger

def reconstruct(
        m: int, bounds: np.ndarray, random_state: int | None, max_iter: int 
) -> np.ndarray:
    """
    Canonical CSDG algorithm skeleton.
    
    Parameters
    ----------
    m: int
        The size of the data to reconstruct, given by (m = N - 2).
    bounds : np.ndarray
        Bounds of the data.
    random_state : int | None
        Random state for reproducibility.
    max_iter : int
        Maximum iterations.
    
    Returns
    -------
    X : list or np.array
        Reconstructed data satisfying constraints.
    """

    # initiate a random number generator for reproducibility
    rng = np.random.default_rng(random_state)

    # Define the minimum absolute distance of the bounds
    a: float = np.abs(bounds).min()

    # Defining a constant p_opt (Optimal sum attainable for a given 'a')
    p_opt: float = a / 2

    # Defininig a default resulting array as one containing a gaussian distributed data
    X = rng.normal(loc=0, scale=1.0, size=m)

    X = np.clip(X, bounds[0], bounds[1])

    # Adjust values to fixed p optimal
    # This represents the p ---------------------------↓
    X -= (np.sum(X) - p_opt) / m

    X = Nudger(X, m, bounds, max_iter, rng).begin()

    # --- Final Two Values Calculation ---
    # Solving for last two values to obtain mean ≈ 0 and std ≈ 1

    # Re-evaluating the required variables
    p, q = moments(X, degree=(1,2))
    
    # The values
    x, y = solution(m, p, q)

    # Final bounds check
    if bounds_violated(bounds, (x, y)):
        raise ValueError(
            "Didn't converge to solution set, Final values; x and y exceed bounds."
        )

    # Return the final array containing the z-score values
    # mean ≈ 0, std ≈ 1
    return np.concatenate([X, [x, y]])

