
from time import perf_counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, ks_2samp, wasserstein_distance, entropy
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from csdg import CSDG, ExtractDescriptions

# Defining the max_iter and seed to use acroos all generation
max_iter: int = 1_000_000
random_state: int = 42

BASE_DIR = Path(__file__).resolve().parent

# A function that recontruct the data and return it.
def reconstruct(params: dict, dtype = None, max_iter=max_iter, random_state=random_state) -> np.ndarray:
    solver = CSDG(
        max_iter=max_iter, random_state=random_state, **params
    )
    
    return solver.dataset().astype(dtype=dtype)

def plot_comparison_hist(df_name: str, col_name: str, x: np.ndarray, y: np.ndarray):
    plt.figure(figsize=(12,8))
    plt.hist(x, alpha=0.5, label='Real', density=True)
    plt.hist(y, alpha=0.8, label='Reconstructed', density=True)
    plt.title(f'Histogram of {col_name} from the {df_name} dataset and the reconstructed.')
    plt.legend()
    plt.savefig(f'{BASE_DIR}/plots/{df_name}_{col_name}.pdf')

def subplot_comparison_hist(
        df_name: str, col_name: str, x: np.ndarray, 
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

        plt.savefig(f'{BASE_DIR}/plots/{df_name}_{col_name}.pdf')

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

def process_modal(
        dataset_path: str, dataset_name: str, cols: tuple[str,...]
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
        params_mode['modes'] = ExtractDescriptions(x).mode(k=2)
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

        subplot_comparison_hist(dataset_name[:-4], col, x, ('', 'mode-aware'), (y,y_))  # type: ignore

    return (failed, info)

def runtime_small_n(rng, seed):
    sizes = np.arange(50,700,50)
    runtimes = []

    for size in sizes:
        x = rng.normal(0, 1, size)

        start = perf_counter()
        params = {
            "N": size, "mean": x.mean(), "std": x.std(),
            "bounds": (x.min(), x.max())
        }
        runtime = perf_counter() - start
        reconstruct(params, random_state=seed)

        runtimes.append(runtime)

    runtimes = 1000*np.array(runtimes)
    
    return sizes, runtimes

def runtime_large_n(rng, seed):
    sizes = np.arange(1_000,101_000,5_000)
    runtimes = []

    for size in sizes:
        x = rng.normal(0, 1, size)

        start = perf_counter()
        params = {
            "N": size, "mean": x.mean(), "std": x.std(),
            "bounds": (x.min(), x.max())
        }
        runtime = perf_counter() - start
        reconstruct(params, random_state=seed)

        runtimes.append(runtime)

    runtimes = 1000*np.array(runtimes)
    
    return sizes, runtimes
 
def runtime_fixed_n(seed):
    size = 100
    # symmetrical case
    bounds = np.array([0,100])
    mean = 50
    runtimes = []

    a = np.linspace(2, 6, 10)
    for a_ in a:
        std = np.abs((bounds - mean) / a_).min()

        start = perf_counter()
        params = {
            "N": size, "mean": mean, "std": std,
            "bounds": (bounds[0], bounds[1])
        }
        runtime = perf_counter() - start
        try:
            reconstruct(params, random_state=seed)
        except:
            print(f"Failed to reconstruct for a = {a_}")
        runtimes.append(runtime)

    runtimes = 1000*np.array(runtimes)
    
    return a, runtimes


class Replicate:
    def __init__(self):
        # pass
        # self.runtimeAnalysis()
        # self.realDatasetSuite()
        self.createTables()

        print('Computed, Written and Saved Successfully!')

    def realDatasetSuite(self):

        cols_of_interest = {
            'diabetes.csv': ('Glucose', 'Age'),
            'faithful.csv': ('waiting',),
            'housing.csv': ('median_house_value',)
        }
        # The faithful dataset looks bimodal, will reconstruct with and without mode awareness to illustrate the effects of mode (when it exists).

        benchmark = {
            'Real Datasets Suite': []
        }
        
        failed = []
        for dataset_name in cols_of_interest.keys():
            dataset_path = f"{BASE_DIR}/datasets/{dataset_name}"
            print(f'Processing {dataset_name}...')
            if dataset_name == 'faithful.csv':
                fail, info = process_modal(dataset_path, dataset_name, cols_of_interest[dataset_name])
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

                plot_comparison_hist(dataset_name[:-4], col, x, y)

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

        with open(f'{BASE_DIR}/benchmarks.json', 'w') as f:
            json.dump(benchmark, f)

    def runtimeAnalysis(self):
        rng = np.random.default_rng(random_state)
        seed: int = int(rng.integers(11))

        sizes_a, runtimes_a = runtime_small_n(rng, seed)
        sizes_b, runtimes_b = runtime_large_n(rng, seed)

        fig, (ax1, ax2) = plt.subplots(nrows=1,ncols=2,figsize=(12,8))
        fig.suptitle("Size VS Runtime Plots")
        fig.supxlabel("Size (N)")
        fig.supylabel("Runtime (secs)")

        ax1.scatter(sizes_a, runtimes_a)
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:.2f} secs"))
        ax1.set_title("a")

        ax2.scatter(sizes_b, runtimes_b)
        ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:.2f} secs"))
        ax2.set_title("b")

        plt.savefig(f'{BASE_DIR}/plots/runtime_plots.pdf')

        a, runtimes = runtime_fixed_n(seed)

        plt.figure(figsize=(12,8))
        ax = plt.gca()
        ax.scatter(1/a**2, runtimes)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{x:.2f} secs"))
        plt.xlabel("1/a²")
        plt.ylabel("runtime")
        plt.title("Runtime VS 1/a²")
        
        plt.savefig(f'{BASE_DIR}/plots/runtime_fixed_n.pdf')

    def createTables(self):
        # load data source
        with open(f"{BASE_DIR}/benchmarks.json") as f:
            data = json.load(f)["Real Datasets Suite"]

        df = {
            "Dataset": [],
            "Column": [],
            "N": [],
            "KS stat (p-val)": [],
            "|Δμ| (%)": [],
            "|Δσ| (%)": [],
            "Wasserstein": [],
            "Runtime (s)": []
        }

        for dataset in data:
            df["Dataset"].append(dataset["dataset"])
            if dataset["column"]=="waiting" and isinstance(dataset["mode_aware"], list):
                df["Column"].append(f"{dataset["column"]} (mode-aware)")
            else:
                df["Column"].append(dataset["column"].replace("_", "\\_"))
            df["N"].append(dataset["stats_description"]["x"]["N"])
            ks_stats = dataset["dist_metrics"]["ks_stats"]
            df["KS stat (p-val)"].append(f"{ks_stats['stats']:.3f} ({ks_stats['pvalue']:.2f})")
            stats_descr = dataset["stats_description"]
            mean_x = stats_descr["x"]["mean"]
            mean_y = stats_descr["y"]["mean"]
            abs_delta_mean = abs(mean_y-mean_x)*100/mean_x
            df["|Δμ| (%)"].append(f"{abs_delta_mean:.2f}")
            std_x = stats_descr["x"]["std"]
            std_y = stats_descr["y"]["std"]
            abs_delta_std = abs(std_y-std_x)*100/std_x
            df["|Δσ| (%)"].append(f"{abs_delta_std:.2f}")
            df["Wasserstein"].append(f"{dataset["dist_metrics"]["wasserstein_dist"]:.2f}")
            df["Runtime (s)"].append(f"{dataset["runtime (secs)"]:.3f}")

        df = pd.DataFrame(df)
        df.to_latex(f"{BASE_DIR}/tables/summary_table.csv", index=False)
    
if __name__ == '__main__':
    Replicate()