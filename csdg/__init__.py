
import numpy as np

from .core import reconstruct
from .feasibility_checker import FeasibilityChecker

class CSDG:
    """
    Constrained Synthetic Data Generation (CSDG): A Deterministic Framework for Statistical Reconstruction.

    The CSDG class implements a reconstructive reasoning engine that regenerates numerical 
    datasets solely from statistical descriptors (Mean, Std, Bounds, Mode). Unlike stochastic 
    samplers that rely on probabilistic rejection, CSDG solves a geometric problem: fitting 
    a variance structure into a rigid feasibility corridor defined by algebraic symmetry.

    Fundamental Concepts:
    --------------------
    1. Feasibility Geometry: The framework operates in the Z-domain, governed by the 
       structural constant 'a' (normalized magnitude of the tightest constraint).
    2. Population Identity: The generator resolves the dissonance between Total Size (N) 
       and Generated Population (m) by defining the feasibility space relative to 
       m = N - 2, ensuring analytical consistency.
    3. Optimal Parameters: Stability is guaranteed by the derived Feasibility Laws:
       - Optimal Sum (p_opt) = a / 2
       - Max Feasibility Width (Delta q) = a^2

    Parameters
    ----------
    N : int
        Total size of the data to be reconstructed.
    mean : float
        Desired mean of the reconstructed data.
    std : float
        Desired standard deviation of the reconstructed data.
    bounds : tuple[float, float]
        Lower and upper bounds of the data.
    modes : dict[float, float], optional
        Dictionary specifying mode values and their frequencies.
    random_state : int | None, optional
        Seed for random number generator for reproducibility.
    max_iter : int, optional
        Maximum number of iterations for the reconstruction algorithm.

    Returns
    -------
    X : np.ndarray
        Reconstructed data satisfying the specified statistical constraints.

    References
    ----------
    Bello, M. "Constrained Synthetic Data Generation (CSDG): A Deterministic Framework 
    for Statistical Reconstruction."

    Example
    --------
    >>> from csdg import CSDG
    >>> csdg = CSDG(N=1000, mean=50, std=5, bounds=(30, 70), modes={45: 0.1, 55: 0.2}, random_state=42)
    >>> data = csdg.data()
    >>> print(data)
    [55. 55. 52.09450891 53.03841989 50.14981707 ... 45. 55. 49.43861395 55.64910703 34.35089297]
    >>> print(f"mean: {data.mean()}, std: {data.std()}")
    mean: 50.0, std: 4.992494366546646
    >>> print(f"25%, 50%, 75% percenciles {np.percentile(data, (25,50,75))}")
    25%, 50%, 75% percenciles [45.46632468 49.69963937 55.]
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
        self.m = N - 2  # Size of data to reconstruct
        self.mean = mean
        self.std = std
        self.bounds = np.array(bounds)
        self.modes = np.array([(val, freq) for val, freq in modes.items()])
        self.random_state = random_state
        self.max_iter = max_iter

    def data(self) -> np.ndarray:
        """
        Reconstructs the data using the CSDG algorithm.

        Returns
        -------
        X : np.ndarray
            Reconstructed data satisfying constraints.
        """

        # Performs sanity checks on the params before starting reconstruction
        findings = FeasibilityChecker(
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
            # Proceed to reconstruct the data

            # Converting the inputs required to the generation steps to z-score
            bounds_z = (self.bounds - self.mean) / self.std

            if self.modes.size > 0:
                # Convert the values to the z_value
                modes_z = (self.modes[:, 0] - self.mean) / self.std

                freqs = self.modes[:, 1]
                # Scale the freqs to counts instead of percentages
                if np.sum(freqs < 1) == len(freqs):
                    freqs *= self.N
                freqs = freqs.astype(int)
                modes_z = np.column_stack((modes_z, freqs))
            else:
                modes_z = np.array([])

        # Repeat mode values by the frequencies
        mode_vals = np.repeat(modes_z[:,0], modes_z[:,1].astype(int)) if modes_z.size > 0 else np.array([])
        fixed = np.concatenate((bounds_z, mode_vals))
        na = len(fixed)
        nb = self.N - na
        nc = na + nb
        ma = np.mean(fixed)
        va = np.var(fixed, ddof=1)
        mb = -na * ma / nb
        vb = ((nc - 1) - (na - 1) * va - na * ma**2 * (1 + na / nb)) / (nb - 1)

        Z = reconstruct(
            m=self.m-na,
            bounds=bounds_z,
            modes=modes_z,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )

        Z_ = np.concatenate((Z * np.sqrt(vb) + mb, fixed))
        np.random.shuffle(Z_)

        X = Z_ * self.std + self.mean      # Scale back to desired std and mean

        return X
    

class ExtractDescriptions:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    # Helper function that returns modes
    def mode(self, k: int = -1) -> dict:
        """Returns the modes of the given array. If k is specified, returns the top k modes."""
        modes = np.array(np.unique(self.data, return_counts=True))
        sort_indices = np.argsort(modes[1])
        sorted_modes = np.apply_along_axis(lambda row: row[sort_indices], axis=1, arr=modes)
        
        # Get top k
        if k>0:
            sorted_modes = sorted_modes[:, -k:]

        vals, freqs = sorted_modes

        res = dict()
        for i in range(len(vals)):
            if freqs[i] > 1:
                res[float(vals[i])] = int(freqs[i])

        return res

    def return_discriptions(self, include_mode=False, top_k_freqs=-1) -> dict:

        mean: float = float(np.mean(self.data))
        std: float = float(np.std(self.data))
        bounds: tuple = tuple([float(np.min(self.data)), float(np.max(self.data))])

        description = {
            "N": len(self.data),
            "mean": mean,
            "std": std,
            "bounds": bounds,
        }

        if include_mode:
            mode_ = self.mode(k=top_k_freqs)
            description.update({"modes": mode_})

        return description