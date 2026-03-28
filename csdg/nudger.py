
import numpy as np
from .utils import get_q_target_and_tol, bounds_violated, delta_q, jump_delta, jump_possible, moments

class Nudger:
    """
    The nudger class, this is where the dataset that satisfies all the given conditions are created. 
    This is done by taking an initial dataset (often one that is normally distributed) that is of the 
    required size, and the dataset is continously adjusted/nudged towards some target (sum of squared of 
    the values nudged toward an open interval while keeping the sum constant).
    If these conditions are met, return the transformed dataset.

    Parameters
        ----------
        X : np.array
            The dataset to be adjusted.
        m: int
            The size of the dataset to be adjusted
        bounds : np.ndarray
            Bounds of the dataset.
        flexible_indices : np.ndarray
            Indices of the dataset that can be modified.
        max_iter : int
            Maximum number of iterations to perform.
        rng : np.random.Generator
            Random number generator for reproducibility.
        
    """

    def __init__(self, X: np.ndarray, m: int, bounds: np.ndarray, 
                 flexible_indices: np.ndarray, max_iter: int, rng: np.random.Generator) -> None:
        self.X = X
        self.bounds = bounds
        self.flexible_indices = flexible_indices
        self.max_iter = max_iter
        self.rng = rng

        # Define the minimum absolute distance of the bounds
        self.a: float = np.abs(self.bounds).min()

        # Defining a constant p_opt (Optimal sum attainable for a given 'a')
        self.p_opt: float = self.a / 2

        # Loop conditions
        self.q_target, self.q_tol = get_q_target_and_tol(m, self.a)

        # Keeps record of the iterations
        self.iteration: int = 0
        self.flexible_indices_size: int = len(self.flexible_indices)

        # Current q value of the dataset.
        self.q: float = moments(self.X, degree=2)[0]

    # Update X given positions i & j and delta
    def update_X(self, i: int, j: int, delta: float) -> None:

        error: float = self.q_target - self.q
        diff: float = self.X[i] - self.X[j]

        # The first condition makes sure that q is nudged to the target even if 
        # it started off being greater than the target.
        if (error < 0 and diff > 0 and delta > -diff) or error > 0:

            # update q using a derived formula for ∆q instead of recomputing from X
            self.q += delta_q(self.X[i], self.X[j], delta)

            # Appy delta
            self.X[i] += delta
            self.X[j] -= delta

    def sequencially_picking_pairs(self) -> np.ndarray:
        """
        Perform a sequential nudging process where positions are selected in the manner 
        [i, i+1] starting from i=0 and wrapped when X is exhausted (i.e, i or i+1 > size X).
        In this approach, delta is purely random.

        Returns
        -------
        X : np.ndarray
            The adjusted dataset after the nudging process.
        """

        index: int = 0

        while np.abs(self.q_target - self.q) > self.q_tol and self.iteration < self.max_iter:
            
            # Getting a random delta between [-a/2, a/2]
            delta: float = self.rng.uniform(-self.p_opt, self.p_opt)

            # i & j are selected sequentially and are wrapped when all indices are exhausted
            i: int = self.flexible_indices[index]
            j: int = self.flexible_indices[(index + 1) % self.flexible_indices_size]

            # Check for bounds violations
            if not bounds_violated(self.bounds, (self.X[i]+delta, self.X[j]-delta)):
                self.update_X(i, j, delta)
            else:
                # Skip to the next position
                continue

            # update the index for the next operation
            index = (index + 1) % self.flexible_indices_size

            self.iteration += 1

        return self.X

    def randomly_picking_pairs(self) -> np.ndarray:

        """
        Perform randomized nudging process where positions are selected randomly. The second 
        position j is a sequence of random indices with fixed size, where i is paired 
        with each element. This approach is a way to mitigate bias towards some positions, 
        where almost all indices are explored. 
        This approach is unique as delta is computed with the purpose of getting the system 
        to the target as efficiently as possible while allowing flexibility.

        Returns
        -------
        X : np.ndarray
            The adjusted dataset after the nudging process.
        """

        # The candidates for the other pair of the operations
        # 1% of the flexible_indices_size with a ceiling of 500 in the case for massive 'm'
        subset_size: int = min(int(0.01*self.flexible_indices_size), 500)
        
        while np.abs(self.q_target - self.q) > self.q_tol and self.iteration < self.max_iter:

            # Select a random index
            i: int = self.rng.choice(self.flexible_indices, 1)[0]

            # Select the candidates for j
            subset = self.rng.choice(self.flexible_indices, subset_size, replace=False)

            # Direction of q relative to the target
            sign: int = np.sign(self.q_target - self.q)
            
            # Proximity is the error normalized by the target
            # clipped to [a/40, a/2] to discourage stalling and overshooting
            proximity: float = np.clip(abs(self.q_target - self.q) / self.q_target, self.p_opt/20, self.p_opt)

            # Calculate delta
            delta: float = proximity*sign

            for j in subset:   

                # The residual error of q
                error: float = self.q_target - self.q
                # The actual other of operation (add delta to X[i] and from X[j])
                diff: float = self.X[i] - self.X[j]

                # Checks if error is within some range for it to be neutralized by the current pair
                if jump_possible(self.a, error, diff):

                    # Checking if values at i & j are even plausible
                    # It makes sure that delta is a real number
                    delta_exists_for_pair, delta = jump_delta(error, diff, delta)
                    if delta_exists_for_pair:

                        # Perform the nudge operation
                        if not bounds_violated(self.bounds, self.X[i] + delta):
                            if not bounds_violated(self.bounds, float(self.X[j] - delta)):
                                self.update_X(i, j, delta)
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
                    if not bounds_violated(self.bounds, self.X[i] + delta):
                        # If it doesn't, check if the reverse operation is true for each jth position
                        if not bounds_violated(self.bounds, float(self.X[j] - delta)):
                            self.update_X(i, j, delta)
                        else:
                            # Skip to the next position in the subset
                            continue
                    else:
                        # Exit this loop if the ith position does violate the bounds restriction.
                        break
                    
            # Track the iterations
            self.iteration += 1

        return self.X