
import numpy as np
from .utils import get_q_target_and_tol, bounds_violated, delta_q, moments

class Nudger:
    """
    The nudger class, this is where the data that satisfies all the given conditions are created. 
    This is done by taking an initial data (often one that is normally distributed) that is of the 
    required size, and the data is continously adjusted/nudged towards some target (sum of squared of 
    the values nudged toward an open interval while keeping the sum constant).
    If these conditions are met, return the transformed data.

    Parameters
        ----------
        X : np.array
            The data to be adjusted.
        m: int
            The size of the data to be adjusted
        bounds : np.ndarray
            Bounds of the data.
        flexible_indices : np.ndarray
            Indices of the data that can be modified.
        max_iter : int
            Maximum number of iterations to perform.
        rng : np.random.Generator
            Random number generator for reproducibility.
        
    """

    def __init__(self, X: np.ndarray, m: int, bounds: np.ndarray, 
                 max_iter: int, rng: np.random.Generator) -> None:
        self.X = X
        self.bounds = bounds
        self.max_iter = max_iter
        self.rng = rng
        self.m = m

        # Define the minimum absolute distance of the bounds
        self.a: float = np.abs(self.bounds).min()

        # Defining a constant p_opt (Optimal sum attainable for a given 'a')
        self.p_opt: float = self.a / 2

        # Loop conditions
        self.q_target, self.q_tol = get_q_target_and_tol(m, self.a)

        # Keeps record of the iterations
        self.iteration: int = 0

        # Current q value of the data.
        self.q: float = moments(self.X, degree=2)[0]

    def greedy_nudge(self, subset_size: int = 100):
        """
        Perform one randomized-greedy pairwise nudging step.

        The first-moment sum is preserved, while the second-moment
        sum is moved toward q_target.

        Parameters
        ----------
        subset_size : int
            Number of observations randomly sampled for pair evaluation.

        """

        k = min(subset_size, self.m)

        if k < 2:
            raise ValueError("At least two observations are required.")

        # Calculate current second-moment error
        error = self.q_target - self.q

        # Random subset without replacement
        indices = self.rng.choice(self.m, size=k, replace=False)
        values = self.X[indices]

        # Generate all unique pair combinations
        a, b = np.triu_indices(k, k=1)

        xi = values[a]
        xj = values[b]

        # Calculate admissible displacement intervals
        delta_min = np.maximum(self.bounds[0] - xi, xj - self.bounds[1])
        delta_max = np.minimum(self.bounds[1] - xi, xj - self.bounds[0])

        d = xi - xj

        # Calculate minimum achievable Delta q
        vertex = -d / 2
        delta_vertex = np.clip(
            vertex,
            delta_min,
            delta_max
        )

        dq_min = (
            2 * d * delta_vertex
            + 2 * delta_vertex**2
        )

        # Calculate maximum achievable Delta q
        dq_left = (
            2 * d * delta_min
            + 2 * delta_min**2
        )
        dq_right = (
            2 * d * delta_max
            + 2 * delta_max**2
        )

        dq_max = np.maximum(dq_left, dq_right)

        # Score all candidate pairs
        if error > 0:
            # We need to increase q
            capacity = np.maximum(dq_max, 0.0)

        else:
            # We need to decrease q
            capacity = np.maximum(-dq_min, 0.0)

        scores = np.minimum(abs(error), capacity)

        best = np.argmax(scores)

        best_score = scores[best]
        
        if np.isclose(best_score, 0):
            return

        # Retrieve selected pair
        i = indices[a[best]]
        j = indices[b[best]]

        xi_best = self.X[i]
        xj_best = self.X[j]

        d_best = xi_best - xj_best

        lo = delta_min[best]
        hi = delta_max[best]

        # Desired second-moment change
        dq_desired = np.copysign(best_score, error)

        # Calculate displacement
        discriminant = d_best**2 + 2 * dq_desired

        if discriminant < 0:
            return

        sqrt_disc = np.sqrt(max(discriminant, 0.0))

        delta_1 = (-d_best + sqrt_disc) / 2
        delta_2 = (-d_best - sqrt_disc) / 2

        # Check which roots satisfy the displacement bounds
        valid_1 = lo <= delta_1 <= hi
        valid_2 = lo <= delta_2 <= hi

        if valid_1 and valid_2:
            # Prefer the smaller displacement
            delta = delta_1 if abs(delta_1) <= abs(delta_2) else delta_2

        elif valid_1:
            delta = delta_1

        elif valid_2:
            delta = delta_2

        else:
            return

        # Protect against tiny floating-point boundary violations
        delta = np.clip(delta, lo, hi)

        return (i,j,delta)

    def begin(self) -> np.ndarray:

        while np.abs(self.q_target - self.q) > self.q_tol/2 and self.iteration < self.max_iter:

            params = self.greedy_nudge(subset_size=50)
            if params is None:
                continue

            i,j,delta = params

            # confirm that it didn't violate the bounds
            if bounds_violated(self.bounds, (self.X[i], self.X[j])):
                continue

            self.q += delta_q(self.X[i], self.X[j], delta)

            # Update selected observations
            self.X[i] += delta
            self.X[j] -= delta

            self.iteration += 1

        return self.X
    