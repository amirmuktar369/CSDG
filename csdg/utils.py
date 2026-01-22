
import numpy as np

def anchor_to_X(X: np.ndarray, m: int, modes: np.ndarray, bounds: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Anchors the modes and bounds into the dataset X at random positions.

    Parameters
    ----------
    X : np.ndarray
        The dataset to anchor values into.
    modes : np.ndarray
        Modes of the dataset, given by value and frequency.
    bounds : np.ndarray
        Bounds of the dataset.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    X : np.ndarray
        The dataset with anchored values.
    anchor_indices : np.ndarray
        Indices where the anchors were placed.
    """
    
    # Defining the total number of fixed elements (modes + bounds)
    anchors_size: int = modes[:,1].astype(int).sum() + 2 \
                        if len(modes) != 0 else 2
    
    # Randomly choosing indices from X to hold the anchors
    anchor_indices = rng.choice(m, anchors_size, replace=False)

    if anchors_size > 2:
        # Repeat mode values by the frequencies
        mode_vals = np.repeat(modes[:,0], 
                            modes[:,1].astype(int))
        
        # Anchor the mode values to X
        X[anchor_indices[:-2]] = mode_vals

    # Anchor min/max as well
    X[anchor_indices[-2:]] = bounds

    return X, anchor_indices


def get_q_target_and_tol(m: int, a: float) -> tuple[float, float]:
    """
    Calculate the target q value and tolerance based on dataset size and bounds.

    Parameters
    ----------
    m : int
        The size of the dataset to reconstruct.
    a : float
        The minimum absolute distance of the bounds.

    Returns
    -------
    q_target : float
        The target q value.
    q_tol : float
        The tolerance for the q value.
    """
    q_target: float = m - (3 * a**2 / 4)
    q_tol: float = a**2 / 2

    return q_target, q_tol

def bounds_violated(bounds: np.ndarray, vals: tuple[float, float] | float) -> bool:
    """
    This checks if the given values fall within the bounds or not.

    Parameters
    ----------
    bounds : np.ndarray
        The bounds of the dataset.
    vals : tuple[float, float] | float
        The values to check against the bounds.

    Returns
    -------
    bool
        True if bounds are violated, False otherwise.
    """
    if isinstance(vals, tuple):
        x1, x2 = vals
        return not (bounds[0] < x1 < bounds[1]) and (bounds[0] < x2 < bounds[1])
    else:
        return not (bounds[0] <= vals <= bounds[1])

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
        The size of the dataset randomly reconstructed.
    p : float
        The sum of the two values.
    q : float
        The sum of squares of the two values.

    Returns
    -------
    tuple[float, float]
        The two solved values.
    """
    
    
    x: float = (-p + np.sqrt(2*(m - q - 1) - p**2)) / 2
    y: float = -(x + p)

    return (x, y)
    """
    Check if the solved values violate the given bounds.

    Parameters
    ----------
    x : float
        The first solved value.
    y : float
        The second solved value.
    bounds : np.ndarray
        The bounds of the dataset.

    Returns
    -------
    bool
        True if either value violates the bounds, False otherwise.
    """
    return not (bounds[0] <= x <= bounds[1] and bounds[0] <= y <= bounds[1])

def moments(X: np.ndarray) -> tuple[float, float]:
    """
    Calculate the first and second moments (sum and sum of squares) of the dataset.

    Parameters
    ----------
    X : np.ndarray
        The dataset.

    Returns
    -------
    tuple[float, float]
        The first moment (sum) and second moment (sum of squares).
    """
    p: float = X.sum()
    q: float = np.sum(X ** 2)

    return p, q

def jump_possible(a: float, error: float, diff: float) -> bool:
    """
    Determine if a jump is possible.

    Returns
    -------
    bool
        True if a jump is possible, False otherwise.
    """
    return (a*(0.5*a - diff) <= error <= a*(0.5*a + diff))

def jump_delta(error: float, diff: float, defined_delta: float) -> tuple[bool, float]:
    """
    Calculate the jump delta if possible.

    Returns
    -------
    tuple[bool, float]
        A tuple indicating if the delta exists and the delta value.
    """
    delta_exists: bool = error >= -0.5*pow(diff, 2)
    if delta_exists:
        # The delta required for the values at i & j to consume the error
        delta: float = (-diff + np.sqrt(pow(diff, 2) + 2*error)) / 2

        return delta_exists, delta
    else:
        return delta_exists, defined_delta