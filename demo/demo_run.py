
from csdg import CSDG
from numpy import percentile

if __name__ == "__main__":
    csdg = CSDG(N=1000, mean=50, std=5, bounds=(30, 70), modes={45: 0.1, 55: 0.2}, random_state=42)
    dataset = csdg.data()

    print(f"mean: {dataset.mean():.4f}, std: {dataset.std():.4f}, min: {dataset.min():.4f}, max: {dataset.max():.4f}")
    print(f"25%, 50%, 75% percentiles: {percentile(dataset, (25, 50, 75))}")