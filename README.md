# Variable Clustering

Hierarchical variable clustering from a correlation matrix. Groups highly correlated features into clusters using scipy's hierarchical clustering, with a CLI and Python API.

## How it works

Given an *n × n* correlation matrix and matching feature names:

1. Take the absolute value of each correlation.
2. Convert to distance: `distance = 1 - |correlation|` (diagonal set to 0).
3. Run hierarchical clustering with the chosen linkage method (default: average).
4. Cut the dendrogram with `fcluster` at distance threshold `1 - corr_threshold`.

Features linked at distance ≤ `1 - corr_threshold` end up in the same cluster — i.e. they are grouped when their absolute correlation is at least `corr_threshold`.

See `variable_clustering.ipynb` for a worked example on the breast cancer dataset.

## Requirements

- Python **≥ 3.13**
- Dependencies (from `pyproject.toml`): `numpy`, `pandas`, `scipy`, `scikit-learn`, `jupyter`

## Installation

With [uv](https://docs.astral.sh/uv/) (recommended; `uv.lock` is provided):

```bash
uv sync
```

With pip:

```bash
pip install -e .
```

## CLI usage

```bash
python variable_clustering.py \
  --corr correlation.csv \
  --features feature_names.txt \
  --output clusters.csv \
  --corr-threshold 0.7 \
  --linkage-method average
```

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--corr` | yes | — | Path to correlation matrix CSV |
| `--features` | yes | — | Path to feature names file |
| `--output` | yes | — | Path to write cluster assignments CSV |
| `--corr-threshold` | no | `0.7` | Minimum absolute correlation within a cluster |
| `--linkage-method` | no | `average` | SciPy linkage method |

On success, prints feature count, cluster count, and output path.

## Input formats

### Correlation matrix (`--corr`)

An *n × n* numeric matrix. The parser tries several CSV layouts and uses the first that yields a valid square numeric matrix:

- Raw numeric grid (no header/index)
- Grid with an extra label row or column
- Grid with both label row and column
- CSV with index column (`index_col=0`)
- CSV with header row only

All values must be numeric; NaNs are rejected.

Example `correlation.csv`:

```csv
1.0,0.8,0.2
0.8,1.0,0.3
0.2,0.3,1.0
```

### Feature names (`--features`)

Plain text, one feature name per non-empty line. Whitespace is stripped. The number of names must match the matrix dimension *n*.

Example `feature_names.txt`:

```text
feature_a
feature_b
feature_c
```

Matrix rows and columns correspond to feature names in the same order.

## Output format

CSV with two columns, sorted by `cluster` then `feat`:

| cluster | feat |
|---------|------|
| 1 | feature_a |
| 1 | feature_b |
| 2 | feature_c |

## Python API

```python
from variable_clustering import variable_clustering

varclus = variable_clustering(
    "correlation.csv",
    "feature_names.txt",
    corr_threshold=0.7,
    linkage_method="average",
)

print(varclus)
#    cluster        feat
# 0        1   feature_a
# 1        1   feature_b
# 2        2   feature_c

varclus.to_csv("clusters.csv", index=False)
```

### Optional parameters

- **`corr_threshold`** (default `0.7`) — Features in the same cluster have absolute correlation ≥ this value.
- **`linkage_method`** (default `"average"`) — Passed to `scipy.cluster.hierarchy.linkage`.

## What this does not include

Representative feature selection (picking one feature per cluster by target correlation or similar) is **not** part of this module. The notebook demonstrates that as a separate downstream step; no ground truth or target variable is required here.

## Other files

- `variable_clustering.ipynb` — Interactive walkthrough of the clustering algorithm and optional representative selection.
