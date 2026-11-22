
from csdg import CSDG
import numpy as np
from time import perf_counter
from scipy.stats import skew, kurtosis, ks_2samp, wasserstein_distance

def summary_statistics(real, synthetic):
    return {
        "size": len(real), 
        "mean error": np.abs(np.mean(real)-np.mean(synthetic))/np.mean(real),
        "stdev. error": np.abs(np.std(real)-np.std(synthetic))/np.std(real),
        "bound errors": [
            np.abs(np.min(real)-np.min(synthetic))/np.min(real),
            np.abs(np.max(real)-np.max(synthetic))/np.max(real)
        ],
        "skew error": np.abs(skew(real)-skew(synthetic))/skew(real), 
        "kurt. error": np.abs(kurtosis(real)-kurtosis(synthetic))/kurtosis(real),
        "perc. errors": {
            "25%": np.abs(np.percentile(real, 25)-np.percentile(synthetic, 25))/np.percentile(real, 25),
            "50%": np.abs(np.percentile(real, 50)-np.percentile(synthetic, 50))/np.percentile(real, 50),
            "75%": np.abs(np.percentile(real, 75)-np.percentile(synthetic, 75))/np.percentile(real, 75),
        },
        "ks stat": ks_2samp(real, synthetic),
        "wasserstein": wasserstein_distance(real, synthetic)
    }

def rmse(real, synthetic):
    return np.sqrt(np.mean((real - synthetic) ** 2))

random_state = 42
rng = np.random.default_rng(random_state)

if __name__ == "__main__":

    n = 100
    bounds = (0,100)
    mean = 50
    a = 1
    std = (bounds[1] - mean) / a
    start = perf_counter()
    csdg = CSDG(N=n, mean=mean, std=std, bounds=bounds, random_state=random_state, max_iter=10000)
    y = csdg.data()
    end = perf_counter()
    # print(f"mean: {y.mean()}, std: {y.std(ddof=1)}")
    # print(f'Runtime: {end - start:.4f} secs')
    # print('Successful Reconstruction!')

