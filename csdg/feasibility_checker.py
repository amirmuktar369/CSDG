
import numpy as np
from .utils import bounds_violated

class FeasilityChecker:
    def __init__(
            self, n: int, mu: float, sigma: float, 
            mode: np.ndarray, bounds: np.ndarray):

        """
        A sanity and feasibility checker for the CSDG parameters.

        Parameters
        ----------
        n : int
            Size of the dataset to be generated.
        mu : float
            Desired mean of the dataset.
        sigma : float
            Desired standard deviation of the dataset.
        mode : np.ndarray
            Array of mode values and their frequencies.
        bounds : np.ndarray
            Lower and upper bounds of the dataset.

        Raises
        ------
        ValueError
            If any of the feasibility checks fail.

        Returns
        -------
        Dataset for some special case, i.e, mode dominates the entire datasets (sum(freqs) = N), 
        likewise when some set of modes dominates.
        
        np.ndarray | None
        """

        self.n = n
        self.mu = mu
        self.sigma = sigma
        self.mode = mode
        self.bounds = bounds

        # when the size of the data to be generated is less than 2
        if n<=2:
            raise ValueError(
                """The model can't generate a data with size less than 2. 
                Consider a slightly larger size."""
            )
        
        # when the lower bound is greater than the upper bound
        if bounds[0] > bounds[1]:
            raise ValueError(
                f"The lower bound ({bounds[0]}) can't be greater than the upper bound ({bounds[1]})")
        
        self.validate()
        

    def validate_mean(self):
        # Check is mean lie outside the bounds
        if bounds_violated(self.bounds, self.mu):
            raise ValueError(f"The given mean: ({self.mu}) lie outside the bounds: {self.bounds}.")
        
    def validate_std(self):
        # Not less than 0
        if self.sigma < 0:
            raise ValueError(f"The given standard deviation ({self.sigma}) cannot be less than 0")
        
        if self.sigma==0:
            # No need to start generation, the data is typically the mean repeated n times
            # For this to also hold true, the min=max. the mode is also a unimodal with freq of n
            # the mean, median and mode all have same value

            return np.repeat(self.mu, self.n)

        # variance bound check: the maximum possible variance
        max_var = ((self.bounds[1]-self.bounds[0])/2)**2
        if self.sigma**2 > max_var:
            raise ValueError(
                f"""The requested standard deviation ({self.sigma}) exceeds the maximum possible 
                ({max_var}) for the given bounds {self.bounds}. Consider widening the bounds or 
                reducing the standard deviation."""
            )
        
    def validate_mode(self):
        # Check if the mode(s) are within bounds
        mode_vals = self.mode[:, 0]
        if bounds_violated(self.bounds, tuple(mode_vals)):
            raise ValueError(
                f"""Not all mode values {mode_vals} are within the given bound, consider going 
                through the values again."""
            )
        
        freqs = self.mode[:, 1]
        # Check if the user has mixed 'counts' and 'percentage in size'
        if len(freqs) > 1:
            if np.sum(freqs >= 1) != len(freqs) and np.sum(freqs >= 1) != 0:
                raise ValueError(
                    """Inconsistent frequencies, use counts (frequencies) across all 
                    or 'percent size'. Do not mix"""
                )
        
        # Check consistency of the frequency with the size of the data (n)
        if np.sum(freqs >= 1) == len(freqs):
            freqs = np.array(freqs / self.n)   # converting counts to percentage in size

        if np.sum(freqs) > 1:
            raise ValueError(
                f"The sum of the mode's frequencies given is more than the size of the data!")
        

        if np.sum(freqs) == 1:
            # the given mean must match the weighted mean of the the mode values
            # (where the weight is its corresponding freqs)
            expected_mu: float = np.sum((freqs*self.n)*mode_vals)/self.n   
            if self.mu != expected_mu:
                raise ValueError(
                    f"""The given mean ({self.mu}) doesn't match the weighted mean of the 
                    mode values ({expected_mu}), since the mode occupies the entire data."""
                )
            
            expected_var: float = np.sum((freqs*self.n)*(mode_vals-self.mu)**2)/self.n  
            if not np.isclose(self.sigma**2, expected_var):
                std_dev = np.sqrt(expected_var)     
                raise ValueError(
                    f"""The given standard deviation ({self.sigma}) doesn't match 
                    the weighted standard deviation ({std_dev}) of the the mode values, 
                    since the mode occupies the entire data."""
                )
            
            # In this case also, there's no need to start the generation process.
            # it's highly deterministic
            data = np.repeat(mode_vals, (freqs*self.n).astype(int))     
            return data
        
    def validate(self) -> np.ndarray | None:
        data_when_sumfreqs_equals_size = None
        data_when_std_equal_0 = None

        self.validate_mean()
        data_for_std0 = self.validate_std()

        if self.mode.size > 0:
            data_when_sumfreqs_equals_size = self.validate_mode()

        if data_when_std_equal_0 is not None:
            return data_when_std_equal_0
        
        if data_when_sumfreqs_equals_size is not None:
            return data_when_sumfreqs_equals_size
        
        