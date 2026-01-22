
import numpy as np
from .utils import anchor_to_X, get_q_target_and_tol, moments, bounds_violated, solution
from .methods import *

def reconstruct(
        m: int, bounds: np.ndarray, modes: np.ndarray, 
        random_state: int | None, max_iter: int = 1000,
) -> np.ndarray:
    """
    Canonical CSDG algorithm skeleton.
    
    Parameters
    ----------
    m: int
        The size of the dataset to reconstruct, given by (m = N - 2).
    bounds : np.ndarray
        Bounds of the dataset.
    modes : np.ndarray
        Modes of the dataset, given by value and frequency.
    random_state : int | None
        Random state for reproducibility.
    max_iter : int
        Maximum iterations.
    
    Returns
    -------
    X : list or np.array
        Reconstructed dataset satisfying constraints.
    """

    # initiate a random number generator for reproducibility
    rng = np.random.default_rng(random_state)

    # Define the minimum absolute distance of the bounds
    a: float = np.abs(bounds).min()

    # Defining a constant p_opt (Optimal sum attainable for a given 'a')
    p_opt: float = a / 2

    # Defininig a default resulting array as one containing a gaussian distributed data
    X = rng.normal(loc=0, scale=0.5, size=m)
    X = np.clip(X, bounds[0], bounds[1])

    # Modes and bounds anchoring at random positions
    # ------------------------------------------------------------------

    X, anchor_indices = anchor_to_X(X, m, modes, bounds, rng)

    # The flexible indices, it is the positions were operations are performed
    flexible_indices = np.setdiff1d(np.arange(m), anchor_indices)
    flexible_indices_size: int = len(flexible_indices)

    # Adjust values to fixed p optimal
    X[flexible_indices] -= (np.sum(X) - p_opt) / flexible_indices_size

    # ------------------------------------------------------------------

    # Calculate P and Q from X
    p, q = moments(X)
    
    # Loop conditions
    q_target, q_tol = get_q_target_and_tol(m, a)

    # Keeps record of the iterations
    iteration: int = 0

    # Uses a hybrid approach of nudging the values to the target
    # Heuristically notice that:
        # A sequencial i, j selection operation works supreme for small 'm'
        # A randomised i, and candidates of j iteratively checking suitable j operation works best for large 'm'
    if (m+2) >= 650:

        # Intellgent Randomized Nudger
        X = intelligent_randomized_nudger(X, flexible_indices, flexible_indices_size, 
                                            a, q, p_opt, q_target, q_tol, bounds, 
                                            iteration, max_iter, rng)

    else:
        # Ordinary unintelligible randomized nudger
        X = unintelligent_randomized_nudger(X, flexible_indices, flexible_indices_size, q,
                                            p_opt, q_target, q_tol, bounds, iteration,
                                            max_iter, rng)


    # --- Final Two Values Calculation ---
    # Solving for last two values to obtain mean = 0 and std = 1

    # Re-evaluating the required variables
    p, q = moments(X)

    # The values
    x, y = solution(m, p, q)

    # Final bounds check
    if bounds_violated(bounds, (x, y)):
        raise ValueError(
            "Didn't converge to solution set, \
            Final values x and y exceed bounds."
        )

    # Return the final array containing the z-score values
    # mean ~ 0, std ~ 1
    return np.concatenate([X, [x, y]])

