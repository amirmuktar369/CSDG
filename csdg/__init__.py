
import numpy as np

from .core import reconstruct
from .feasibility_checker import FeasilityChecker

class CSDG:
    """
    Constrained Synthetic Data Generation (CSDG): A Deterministic Framework for Statistical Reconstruction.

    The CSDG class implements a reconstructive reasoning engine that regenerates numerical 
    datasets solely from statistical descriptors (Mean, Std, Bounds, Mode). Unlike stochastic 
    samplers that rely on probabilistic rejection, CSDG solves a geometric problem: fitting 
    a variance structure into a rigid feasibility corridor defined by algebraic symmetry.

    Fundamental Physics:
    --------------------
    1. Feasibility Geometry: The framework operates in the Z-domain, governed by the 
       structural constant 'a' (normalized magnitude of the tightest constraint).
    2. Population Identity: The solver resolves the dissonance between Total Size (N) 
       and Generated Population (m) by defining the feasibility space relative to 
       m = N - 2, ensuring analytical consistency.
    3. Optimal Parameters: Stability is guaranteed by the derived Feasibility Laws:
       - Optimal Sum (p_opt) = a / 2
       - Max Feasibility Width (Delta q) = a^2

    Parameters
    ----------
    N : int
        Total size of the dataset to be reconstructed.
    mean : float
        Desired mean of the reconstructed dataset.
    std : float
        Desired standard deviation of the reconstructed dataset.
    bounds : tuple[float, float]
        Lower and upper bounds of the dataset.
    modes : dict[float, float], optional
        Dictionary specifying mode values and their frequencies.
    random_state : int | None, optional
        Seed for random number generator for reproducibility.
    max_iter : int, optional
        Maximum number of iterations for the reconstruction algorithm.

    Returns
    -------
    X : np.ndarray
        Reconstructed dataset satisfying the specified statistical constraints.

    References
    ----------
    Bello, M. "Constrained Synthetic Data Generation (CSDG): A Deterministic Framework 
    for Statistical Reconstruction." (Journal of Statistical Software).

    Example
    --------
    >>> from csdg import CSDG
    >>> csdg = CSDG(N=1000, mean=50, std=5, bounds=(30, 70), modes={45: 0.1, 55: 0.2}, random_state=42)
    >>> dataset = csdg.dataset()
    >>> print(dataset)
    [48.5 52.3 49.7 ... 51.2 47.8 50.5]
    """

    def __init__(
            self, N: int, 
            mean: float, 
            std: float, 
            bounds: tuple[float, float], 
            modes: dict[float, float] = {}, 
            random_state: int | None = None, max_iter: int = 1000,
        ) -> None:
        
        self.N = N
        self.m = N - 2  # Size of dataset to reconstruct
        self.mean = mean
        self.std = std
        self.bounds = np.array(bounds)
        self.modes = np.array([[val, freq] for val, freq in modes.items()])
        self.random_state = random_state
        self.max_iter = max_iter

    def dataset(self) -> np.ndarray:
        """
        Reconstructs the dataset using the CSDG algorithm.

        Returns
        -------
        X : np.ndarray
            Reconstructed dataset satisfying constraints.
        """

        # Performs sanity checks on the params before starting reconstruction
        findings = FeasilityChecker(
            self.N, self.mean, self.std, 
            self.modes, self.bounds
        )
        # The validate method will test for various input dissimilarity, infeasibilities, inconsistencies, and interralationships
        validated: np.ndarray | None = findings.validate()

        if validated is not None:
            # This is the case where generation need not to be initiated for data to be produced
            # An example is when a/some specific values covers the entire data size
            return validated
        
        else:
            # Proceed to reconstruct the dataset

            # Converting the inputs required to the generation steps to z-score
            bounds_z = (self.bounds - self.mean) / self.std

            if self.modes.size > 0:
                modes_z = (self.modes[:, 0] - self.mean) / self.std
                freqs = self.modes[:, 1]
                if np.sum(freqs < 1) == len(freqs):
                    freqs *= self.N
                freqs = freqs.astype(int)
                modes_z = np.column_stack((modes_z, freqs))
            else:
                modes_z = np.array([])

        Z = reconstruct(
            m=self.m,
            bounds=bounds_z,
            modes=modes_z,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )

        X = Z * self.std + self.mean      # Scale to desired std and mean

        return X
