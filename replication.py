
from time import perf_counter
import json
import os
from tkinter import filedialog, Tk

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, ks_2samp, wasserstein_distance, entropy
import matplotlib.pyplot as plt

from csdg import CSDG

max_iter: int = 1_000_000
random_state: int = 42

# Helper function that returns modes
def mode(arr: np.ndarray, k: int = -1) -> dict:
    """Returns the modes of the given array. If k is specified, returns the top k modes."""
    modes = np.array(np.unique(arr, return_counts=True))
    sort_indices = np.argsort(modes[1])
    sorted_modes = np.apply_along_axis(lambda row: row[sort_indices], axis=1, arr=modes)
    
    # Get top k
    if k>0:
        sorted_modes = sorted_modes[:, -k:]

    vals, freqs = sorted_modes

    res = dict()
    for i in range(len(vals)):
        res[float(vals[i])] = int(freqs[i])

    return res

def reconstruct(params: dict, dtype = None) -> np.ndarray:
    solver = CSDG(
        max_iter=max_iter, random_state=random_state, **params
    )
    
    return solver.dataset().astype(dtype=dtype)

def plot_comparison_hist(path: str, df_name: str, col_name: str, x: np.ndarray, y: np.ndarray):
    plt.figure(figsize=(12,8))
    plt.hist(x, alpha=0.5, label='Real', density=True)
    plt.hist(y, alpha=0.8, label='Reconstructed', density=True)
    plt.title(f'Histogram of {col_name} from the {df_name} dataset and the reconstructed.')
    plt.legend()
    plt.savefig(os.path.join(path, f'{df_name}_{col_name}.pdf'))

def subplot_comparison_hist(
        path: str, df_name: str, col_name: str, x: np.ndarray, 
        labels: tuple[str,...], ys: tuple[np.ndarray,...]):
    
    if len(labels) == len(ys):
        fig, (ax1, ax2) = plt.subplots(nrows=1,ncols=2,sharex=True,sharey=True,figsize=(12,8))
        fig.suptitle(f'Histogram of {col_name} from the {df_name} dataset and the reconstructed.')

        ax1.hist(x, alpha=0.5, label='Real', density=True)
        ax1.hist(ys[0], alpha=0.8, label='Reconstructed', density=True)
        ax1.set_title(labels[0])
        ax1.legend()

        ax2.hist(x, alpha=0.5, label='Real', density=True)
        ax2.hist(ys[1], alpha=0.8, label='Reconstructed', density=True)
        ax2.set_title(labels[1])
        ax2.legend()

        plt.savefig(os.path.join(path, f'{df_name}_{col_name}.pdf'))

def get_stats_descriptions(arr: np.ndarray) -> dict:
    return {
        'N': len(arr), 'mean': round(float(arr.mean()),4), 'std': round(float(arr.std()),4), 
        'bounds': (round(float(arr.min()),4), round(float(arr.max()),4)), 
        'percentile(20,50,75)': np.round(np.percentile(arr, [25,50,75]).astype(float),4).tolist(), # type: ignore
        'skew': round(float(skew(arr)),4), 'kurtosis': round(float(kurtosis(arr)),4)
    }

def distribution_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    # Kolmogorov Smirnov
    ks = ks_2samp(x, y)
    ks_stats = {
        'stats': round(float(ks.statistic),4), 'pvalue': round(float(ks.pvalue),4) # type: ignore
    }

    # Wasserstein Distance
    wassers_dist = wasserstein_distance(x, y)

    # Relative Entropy
    counts_x, _ = np.histogram(x, bins=10, density=True)
    counts_y, _ = np.histogram(y, bins=10, density=True)

    probabs_x = counts_x / np.sum(counts_x)
    probabs_y = counts_y / np.sum(counts_y)
    relative_entropy = entropy(probabs_x, probabs_y)

    return {
        'ks_stats': ks_stats,
        'wasserstein_dist': round(float(wassers_dist),4),
        'relative_entropy': round(float(relative_entropy),4)
    }

def select_folder(prompt: str) -> str:
    root = Tk()
    root.withdraw()  # Hide the root window
    folder_path = filedialog.askdirectory(title=prompt)
    return folder_path

def process_modal(
        dataset_path: str, plots_path: str, dataset_name: str, cols: tuple[str,...]
    ) -> tuple[list, list]:
    # It looks bimodal, so we will use the top 2 modes as additional parameters

    failed: list = []
    info: list = []

    df = pd.read_csv(dataset_path)
    for col in cols:
        x = df[col].to_numpy()

        # Without mode
        params = {
            'N': len(x), 'mean': x.mean(), 'std': x.std(), 
            'bounds': (x.min(), x.max())
        }
        start = perf_counter()
        try:
            y = reconstruct(params, dtype=x.dtype)
        except:
            failed.append(f'{dataset_name}, column: {col}, mode: false')
        runtime: float = round(perf_counter() - start, 4)

        stats_descs = {
            "x": get_stats_descriptions(x),
            "y": get_stats_descriptions(y)  # type: ignore
        }
        dist_metrics = distribution_metrics(x, y)   # type: ignore
        info.append(
            {
                'dataset': dataset_name[:-4],
                'column': col,
                'mode_aware': 'no',
                'stats_description': stats_descs,
                'dist_metrics': dist_metrics,
                'runtime (secs)': runtime,
                'seed': random_state
            }
        )

        # With mode
        params_mode = params.copy()
        params_mode['modes'] = mode(x, k=2)
        start = perf_counter()
        try:
            y_ = reconstruct(params_mode, dtype=x.dtype)
        except:
            failed.append(f'{dataset_name}, column: {col}, mode: true')
        runtime: float = round(perf_counter() - start, 4)

        stats_descs = {
            "x": get_stats_descriptions(x),
            "y": get_stats_descriptions(y_)  # type: ignore
        }
        dist_metrics = distribution_metrics(x, y_)   # type: ignore
        info.append(
            {
                'dataset': dataset_name[:-4],
                'column': col,
                'mode_aware': ['yes', 'bimodal'],
                'stats_description': stats_descs,
                'dist_metrics': dist_metrics,
                'runtime (secs)': runtime,
                'seed': random_state
            }
        )

        subplot_comparison_hist(plots_path, dataset_name[:-4], col, x, ('', 'mode-aware'), (y,y_))  # type: ignore

    return (failed, info)


class Replicate:
    def __init__(self):
        self.realDatasetSuite()

    def realDatasetSuite(self):
        print('Select the folder containing the datasets...')
        datasets_path = select_folder(prompt='Select the folder containing the datasets')

        print('Select the folder to save the plots to...')
        plots_path = select_folder(prompt='Select the folder to save the plots')

        cols_of_interest = {
            'diabetes.csv': ('Glucose', 'Age'),
            'faithful.csv': ('waiting',),
            'california_housing.csv': ('median_house_value',), 'housing.csv': ('median_house_value',) # Any one among this
        }
        # The faithful dataset looks bimodal, will reconstruct with and without mode awareness to illustrate the effects of mode (when it exists).

        benchmark = {
            'Real Datasets Suite': []
        }
        
        failed = []
        for dataset_name in os.listdir(datasets_path):
            dataset_path = os.path.join(datasets_path, dataset_name)
            if os.path.isfile(dataset_path) and dataset_path.endswith('.csv'):
                print(f'Processing {dataset_name}...')
                if dataset_name == 'faithful.csv':
                    fail, info = process_modal(dataset_path, plots_path, dataset_name, cols_of_interest[dataset_name])
                    failed.extend(fail)
                    benchmark['Real Datasets Suite'].extend(info)
                    continue
                df = pd.read_csv(dataset_path)
                for col in cols_of_interest[dataset_name]:
                    x = df[col].to_numpy()
                    params = {
                        'N': len(x), 'mean': x.mean(), 'std': x.std(), 
                        'bounds': (x.min(), x.max())
                    }
                    start = perf_counter()
                    try:
                        y = reconstruct(params, dtype=x.dtype)
                    except:
                        failed.append(f'{dataset_name}, column: {col}')
                        continue
                    runtime: float = round(perf_counter() - start, 4)

                    plot_comparison_hist(plots_path, dataset_name[:-4], col, x, y)

                    stats_descs = {
                        "x": get_stats_descriptions(x),
                        "y": get_stats_descriptions(y)
                    }

                    dist_metrics = distribution_metrics(x, y)

                    benchmark['Real Datasets Suite'].append(
                        {
                            'dataset': dataset_name[:-4],
                            'column': col,
                            'stats_description': stats_descs,
                            'dist_metrics': dist_metrics,
                            'runtime (secs)': runtime,
                            'seed': random_state
                        }
                    )

        print(f'failed: {failed}')

        print('Select the folder to save the benchmark results')
        data_storage_path = select_folder(prompt='Select the folder to save the benchmark results')
        with open(os.path.join(data_storage_path, 'benchmarks.json'), 'w') as f:
            json.dump(benchmark, f)

        print('Computed, Written and Saved Successfully!')


if __name__ == '__main__':
    Replicate()