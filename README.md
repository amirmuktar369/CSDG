# Constrained Synthetic Data Generation (CSDG)

## Overview

CSDG (Constrained Synthetic Data Generation) is a framework for reconstructing synthetic datasets from limited statistical descriptors while **guaranteeing feasibility by construction**.

Unlike traditional sampling or generative models, CSDG:

* Enforces **hard constraints** (bounds, mean, variance, etc.)
* Avoids post-processing corrections
* Uses **deterministic, reproducible reconstruction dynamics**
* Operates via **pairwise updates derived from a quadratic energy function**

---

## Key Idea

Given:

* Statistical descriptors (mean, standard deviation, etc.)
* Explicit bounds $[L, U]$

CSDG reconstructs a dataset $\mathbf{x} = (x_1, ..., x_n)$ such that:

* Constraints are satisfied (exactly or near-exactly)
* Values remain within bounds at all times
* The reconstruction process is stable and controlled

The method is based on minimizing a deviation function using pairwise updates $(x_i, x_j)$ and $\delta$, where $i, j$ are indices and $i \ne j$.

$$
q(\mathbf{x}) = \sum_{k} w_kd_k(\mathbf{x}, \mathbf{T}_k)
$$
where each $d_k$ quantifies deviation from a target statistic $\mathbf{T}_k$, and $w_k \ge 0$ are weights.

But the focus in the present work is on a specific instance of this formulation, where q is defined as a quadratic energy function:

$$
q(\mathbf{x}) = \sum_{i=1}^n x_i^2
$$

---

## Repository Structure

```
csdg/
│
├── csdg.py/
│   ├── __init__.py
│   ├── core.py                 # Core 
│   ├── feasibility_checker.py
│   ├── nudger.py               # Nudging (Update)
│   └── utils                   # Logic
├── docs/
│   └── CSDG Master Document.pdf
├── replication/
│   ├── datasets/
│   ├── plots/
│   ├── tables/
│   ├── __init__.py
│   ├── benchmarks.json
│   └── replicate.py
├── tests/
│   └── test.py
├── demo/
│   └── demo_run.py          # Simple demonstration script
├── pyproject.toml
├── setup.cfg
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/amirmuktar369/csdg.git
cd csdg
pip install -e .
```

---

## Quick Demo Run 🚀

Run a simple reconstruction example:

```bash
python demo/demo_run.py
```

### Example Output

```
mean: 50.0000, std: 4.9925, min: 30.0000, max: 70.0000
25%, 50%, 75% percentiles: [45.40878759 50.2734947  55.        ]
```

---

## How It Works (Simplified)

1. Initialize dataset within bounds
2. Select pair $(x_i, x_j)$
3. Compute optimal update $(\delta)$
4. Apply constrained update
5. Repeat until convergence

---

### Run replication:

```bash
py replication/replicate.py
```

### What it does:

* Generates datasets using fixed seeds
* Logs:

  * runtime
  * final statistics
* Produces:

  * convergence plots
  * summary tables

### Outputs:

```
replication/
├── plots/
│   ├── datasetName_colName.pdf
├── tables/
│   ├── summary_table.csv
│   ├── summary_table.tex
├── benchmarks.json
```

---

## Running Tests ✅

Run all tests:

```bash
py -m unittest tests/test.py
```

### Tests include:

* Constraint satisfaction
* Bound preservation
* Convergence behavior
* Stability under different seeds, etc

---

## Reproducibility

CSDG supports deterministic runs via fixed seeds:

```python
seed = 42
csdg = CSDG(**params, random_state=seed)
```

This ensures:

* identical outputs
* consistent benchmarking
* reliable comparisons

---

## Applications

* Privacy-preserving data sharing
* Algorithm testing & validation
* Simulation and modeling
* Machine learning data augmentation
* Educational use

---

## Limitations

* Assumes compatibility of constraints
* Does not model complex feature dependencies
* Convergence is empirical (not strictly guaranteed in all cases)

---

## Citation

If you use this work, please cite:

```
@article{csdg2026,
  title={Constrained Synthetic Data Generation via Pairwise Reconstruction},
  author={Muktar Bello Muhammed},
  year={2026}
}
```

---

## Acknowledgements

All praise and thanks is to Allah, Who granted the wisdom and patience to pursue this work.
Gratitude is extended to my parents for their unwavering support, and to friends who believed in this effort.

---

## Future Work

* Generalization beyond quadratic energy functions
* Parallel scaling and distributed reconstruction
* Theoretical convergence guarantees
* Integration into broader Synthetic Reconstruction Theory (SRT)

---

## Contact

For questions or collaboration:

* Email: [amirmuktar369@gmail.com](mailto:amirmuktar369@gmail.com)
* GitHub: amirmuktar369
