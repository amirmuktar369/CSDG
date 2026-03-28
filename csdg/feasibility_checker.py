
import numpy as np
from .utils import bounds_violated

class FeasibilityChecker:
    def __init__(
            self, N: int, mean: float, std: float, 
            modes: np.ndarray, bounds: np.ndarray):

        """
        A sanity and feasibility checker for the CSDG parameters.

        Parameters
        ----------
        N : int
            Size of the dataset to be generated.
        mean : float
            Desired mean of the dataset.
        std : float
            Desired standard deviation of the dataset.
        modes : np.ndarray
            Array of mode values and their frequencies.
        bounds : np.ndarray
            Lower and upper bounds of the dataset.

        Raises
        ------
        ValueError
            If any of the feasibility checks fail.

        Returns
        -------
        Dataset for some special case, i.e, mode dominates the entire datasets (sum(freqs) = N) 
        or zero variance, likewise when some set of modes dominates.
        
        np.ndarray | None
        """

        if isinstance(modes, list) or isinstance(modes, tuple):
            modes = np.array(modes)

        if isinstance(bounds, list) or isinstance(bounds, tuple):
            bounds = np.array(bounds)

        self.N = N
        self.mean = mean
        self.std = std
        self.modes = modes
        self.bounds = bounds

        # when the size of the data to be generated is less than 3
        if N<=3:
            raise ValueError(
                """The model can't generate a data with size less than 3. 
                Consider a slightly larger size."""
            )
        
        # Datatype is neither int nor float
        if len(bounds) != 2 and not isinstance(bounds[0], (int,float)) and not isinstance(bounds[1], (int,float)):
            raise ValueError("The bounds provided has invalid value(s).")
        
        # when the lower bound is greater than the upper bound
        if bounds[0] > bounds[1]:
            raise ValueError(
                f"The lower bound ({bounds[0]}) can't be greater than the upper bound ({bounds[1]})")
        

    def validate_mean(self):
        # Check if mean lie outside the bounds
        if bounds_violated(self.bounds, self.mean):
            raise ValueError(f"The given mean: ({self.mean}) lie outside the bounds: {self.bounds}.")
        
    def validate_std(self):
        # Not less than 0
        if self.std < 0:
            raise ValueError(f"The given standard deviation ({self.std}) cannot be negative")
        
        if self.std==0:
            # No need to start generation, the data is typically the mean repeated N times
            # For this to also hold true, the min=max. the mode is also a unimodal with freq of N
            # the mean, median and mode all have same value

            return np.repeat(self.mean, self.N)

        # variance bound check: the maximum possible variance
        max_var = ((self.bounds[1]-self.bounds[0])/2)**2
        if self.std**2 > max_var:
            raise ValueError(
                f"""The requested standard deviation ({self.std}) exceeds the maximum possible 
                variance ({max_var}) for the given bounds {self.bounds}. Consider widening the 
                bounds or reducing the standard deviation."""
            )
        
    def validate_mode(self):
        # Check if the mode(s) are within bounds
        mode_vals = self.modes[:, 0]
        if bounds_violated(self.bounds, tuple(mode_vals)):
            raise ValueError(
                f"""Not all mode values {mode_vals} are within the given bound, consider going 
                through the values again."""
            )
        
        freqs = self.modes[:, 1]
        # Check if the user has mixed 'counts' and 'percentage in size'
        if len(freqs) > 0:
            if not (np.sum(freqs > 1) != len(freqs) or np.sum(freqs <= 1) != len(freqs)):
                raise ValueError(
                    """Inconsistent frequencies, use counts (frequencies) or 'percent size' across. 
                    Do not mix."""
                )
 
            if np.sum(freqs > 1) == len(freqs):
                freqs = np.array(freqs / self.N)   # converting counts to percentage in size

        if np.sum(freqs) > 1:
            raise ValueError(
                f"The sum of the mode's frequencies given is more than the size of the data!")

        if np.sum(freqs) == 1:
            # the given mean must match the weighted mean of the the mode values
            # (where the weight is its corresponding freqs)
            expected_mean: float = np.sum((freqs*self.N)*mode_vals)/self.N   
            if self.mean != expected_mean:
                raise ValueError(
                    f"""The given mean ({self.mean}) doesn't match the weighted mean of the 
                    mode values ({expected_mean}), since the mode occupies the entire data."""
                )
            
            expected_var: float = np.sum((freqs*self.N)*(mode_vals-self.mean)**2)/self.N  
            if not np.isclose(self.std**2, expected_var):
                std_dev = np.sqrt(expected_var)     
                raise ValueError(
                    f"""The given standard deviation ({self.std}) doesn't match 
                    the weighted standard deviation ({std_dev}) of the mode values, 
                    since the mode occupies the entire data."""
                )
            
            # In this case also, there's no need to start the generation process.
            # it's highly deterministic
            data = np.repeat(mode_vals, (freqs*self.N).astype(int))     
            return data
        
    def validate(self) -> np.ndarray | None:
        data_when_sumfreqs_equals_size = None
        data_when_std_equal_0 = None

        self.validate_mean()
        data_when_std_equal_0 = self.validate_std()

        if self.modes.size > 0:
            data_when_sumfreqs_equals_size = self.validate_mode()

        if data_when_std_equal_0 is not None:
            return data_when_std_equal_0
        
        if data_when_sumfreqs_equals_size is not None:
            return data_when_sumfreqs_equals_size
        
        