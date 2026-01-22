
import numpy as np
from .utils import bounds_violated, delta_q, jump_delta, jump_possible

def unintelligent_randomized_nudger(
        X: np.ndarray, flexible_indices: np.ndarray, flexible_indices_size: int, q: float, 
        p_opt: float, q_target: float, q_tol: float, bounds: np.ndarray, iteration: int, 
        max_iter: int, rng: np.random.Generator
    ) -> np.ndarray:
    """
    Perform an unintelligent randomized nudging process to adjust dataset values.

    Parameters
    ----------
    X : np.array
        The dataset to be adjusted.
    flexible_indices : np.ndarray
        Indices of the dataset that can be modified.
    flexible_indices_size : int
        Size of the flexible indices.
    q : float
        Current q value of the dataset.
    p_opt : float
        Optimal perturbation value.
    q_target : float
        Target q value to achieve.
    q_tol : float
        Tolerance for the q value.
    bounds : np.ndarray
        Bounds of the dataset.
    iteration : int
        Current iteration count.
    max_iter : int
        Maximum number of iterations to perform.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    X : np.ndarray
        The adjusted dataset after the nudging process.
    """
    
    index: int = 0

    while np.abs(q - q_target) > q_tol and iteration < max_iter:
        
        # Getting a random delta between [-a/2, a/2]
        delta: float = rng.uniform(-p_opt, p_opt)

        # i & j are selected sequentially and are wrapped when all indices are access
        i: int = flexible_indices[index]
        j: int = flexible_indices[(index + 1) % flexible_indices_size]

        # Check for bounds violations
        if not bounds_violated(bounds, (X[i]+delta, X[j]-delta)):
            q += delta_q(X[i], X[j], delta)

            X[i] += delta
            X[j] -= delta
        else:
            # Skip to the next position
            continue

        # update the index for the next operation
        index = (index + 1) % flexible_indices_size

        iteration += 1

    return X

def intelligent_randomized_nudger(
        X: np.ndarray, flexible_indices: np.ndarray, flexible_indices_size: int,
        a: float, q: float, p_opt: float, q_target: float, q_tol: float, 
        bounds: np.ndarray, iteration: int, max_iter: int, rng: np.random.Generator
    ) -> np.ndarray:

    """
    Perform an intelligent randomized nudging process to adjust dataset values.

    Parameters
    ----------
    X : np.array
        The dataset to be adjusted.
    flexible_indices : np.ndarray
        Indices of the dataset that can be modified.
    a: float
        The minimum absolute distance of the bounds.
    q : float
        Current q value of the dataset.
    p_opt : float
        Optimal perturbation value.
    q_target : float
        Target q value to achieve.
    q_tol : float
        Tolerance for the q value.
    subset_size : int
        Size of the subset of indices to consider for j.
    bounds : np.ndarray
        Bounds of the dataset.
    iteration : int
        Current iteration count.
    max_iter : int
        Maximum number of iterations to perform.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    X : np.ndarray
        The adjusted dataset after the nudging process.
    """

    # The candidates for the other pair of the operations
    # 1% of the flexible_indices_size with a ceiling of 500 in the case for massive 'm'
    subset_size: int = min(int(0.01*flexible_indices_size), 500)
    
    while np.abs(q_target - q) > q_tol and iteration < max_iter:

        # Select a random index
        i: int = rng.choice(flexible_indices, 1)[0]

        # Select the candidates for j
        subset = rng.choice(flexible_indices, subset_size, replace=False)

        # Direction of q relative to the target
        sign: int = np.sign(q_target - q)
        
        # Proximity is the error normalized by the target
        # clipped to [a/40, a/2] to discourage stalling and overshooting
        proximity: float = np.clip(abs(q_target - q) / q_target, p_opt/20, p_opt)

        # Calculate delta
        delta: float = proximity*sign

        for j in subset:   

            # The residual error of q
            error: float = q_target - q
            # The actual other of operation (add delta to X[i] and subtract delta from X[j])
            diff: float = X[i] - X[j]

            # Checks if error is significantly close to the target for it to be consumed by the diff
            if jump_possible(a, error, diff):

                # The logic before if successful performs some jump to the target

                # Checking if values at i & j are even credible
                # It makes sure that delta is a real number
                delta_exists_for_pair, delta = jump_delta(error, diff, delta)
                if delta_exists_for_pair:

                    # Essentially the same logic as above
                    if not bounds_violated(bounds, X[i] + delta):
                        if not bounds_violated(bounds, X[j] - delta):
                            q += delta_q(X[i], X[j], delta)

                            X[i] += delta
                            X[j] -= delta
                        else:
                            continue
                    else:
                        break
                else:
                    # Go to the next candidate
                    continue

            else:

                # If not, perform the ordinary nudging logic
                
                # First start by checking if adding delta to the point at i violates the bounds or not
                if not bounds_violated(bounds, X[i] + delta):
                    # If it doesn't, check if the reverse operation is true for each jth position
                    if not bounds_violated(bounds, X[j] - delta):
                        q += delta_q(X[i], X[j], delta)

                        X[i] += delta
                        X[j] -= delta
                    else:
                        # Skip to the next position in the subset
                        continue
                else:
                    # Exit this loop if the ith position does violate the bounds restriction.
                    break
                

        # Track the iterations
        iteration += 1

    return X