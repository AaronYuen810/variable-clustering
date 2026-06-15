"""Hierarchical variable clustering from a correlation matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def parse_feature_names(feature_names_file: str | Path) -> list[str]:
    """Load feature names from a text file.

    Reads one feature name per non-empty line and strips surrounding whitespace.

    Args:
        feature_names_file: Path to a text file with one feature name per line.

    Returns:
        Ordered list of feature names parsed from the file.

    Raises:
        ValueError: If the file contains no non-empty lines.
    """
    path = Path(feature_names_file)
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not names:
        raise ValueError(f"No feature names found in {path}")
    return names


def _to_numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convert a DataFrame to a square float correlation matrix.

    Coerces all values to numeric and validates that the result is a
    square 2-D array with no missing values.

    Args:
        df: DataFrame whose values represent a correlation matrix.

    Returns:
        Square correlation matrix as a float ndarray.

    Raises:
        ValueError: If values are non-numeric, contain NaNs, or the shape
            is not square.
    """
    numeric = df.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Correlation matrix contains non-numeric values")
    values = numeric.to_numpy(dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(
            f"Correlation matrix must be square; got shape {values.shape}"
        )
    return values


def parse_correlation_matrix(correlation_csv: str | Path) -> np.ndarray:
    """Parse an n x n correlation matrix from a CSV file.

    Attempts several layouts: raw numeric grid, grids with an extra row
    or column of labels, index-based CSV, and header-only CSV. The first
    layout that yields a valid square numeric matrix is returned.

    Args:
        correlation_csv: Path to a CSV file containing the correlation matrix.

    Returns:
        Square correlation matrix as a float ndarray.

    Raises:
        ValueError: If no supported layout produces a square numeric matrix.
    """
    path = Path(correlation_csv)
    raw = pd.read_csv(path, header=None)

    if raw.shape[0] == raw.shape[1]:
        try:
            return _to_numeric_matrix(raw)
        except ValueError:
            pass

    if raw.shape[0] + 1 == raw.shape[1]:
        trimmed = raw.iloc[:, 1:]
        if trimmed.shape[0] == trimmed.shape[1]:
            try:
                return _to_numeric_matrix(trimmed)
            except ValueError:
                pass

    if raw.shape[1] + 1 == raw.shape[0]:
        trimmed = raw.iloc[1:, :]
        if trimmed.shape[0] == trimmed.shape[1]:
            try:
                return _to_numeric_matrix(trimmed)
            except ValueError:
                pass

    if raw.shape[0] == raw.shape[1] + 1 and raw.shape[1] >= 2:
        trimmed = raw.iloc[1:, 1:]
        if trimmed.shape[0] == trimmed.shape[1]:
            try:
                return _to_numeric_matrix(trimmed)
            except ValueError:
                pass

    indexed = pd.read_csv(path, index_col=0)
    if indexed.shape[0] == indexed.shape[1]:
        try:
            return _to_numeric_matrix(indexed)
        except ValueError:
            pass

    with_header = pd.read_csv(path)
    if with_header.shape[0] == with_header.shape[1]:
        try:
            return _to_numeric_matrix(with_header)
        except ValueError:
            pass

    raise ValueError(
        f"Could not parse a square numeric correlation matrix from {path} "
        f"(raw shape {raw.shape})"
    )


def variable_clustering(
    correlation_csv: str | Path,
    feature_names_file: str | Path,
    corr_threshold: float = 0.7,
    linkage_method: str = "average",
) -> pd.DataFrame:
    """Assign features to clusters via hierarchical clustering.

    Converts absolute correlation to distance (1 - |r|), performs
    hierarchical linkage, and cuts the dendrogram at a distance threshold
    derived from ``corr_threshold``.

    Args:
        correlation_csv: Path to the correlation matrix CSV.
        feature_names_file: Path to feature names (one per line).
        corr_threshold: Minimum absolute correlation within a cluster;
            features linked at distance <= (1 - threshold) are grouped.
            Defaults to 0.7.
        linkage_method: SciPy linkage method passed to ``linkage``.
            Defaults to ``"average"``.

    Returns:
        DataFrame with columns ``cluster`` and ``feat``, sorted by cluster
        then feature name.

    Raises:
        ValueError: If feature count does not match matrix dimension, or if
            parsing helpers raise due to invalid input files.
    """
    corr = parse_correlation_matrix(correlation_csv)
    feature_names = parse_feature_names(feature_names_file)

    n = corr.shape[0]
    if len(feature_names) != n:
        raise ValueError(
            f"Feature count ({len(feature_names)}) does not match "
            f"matrix dimension ({n})"
        )

    abs_corr = np.abs(corr)
    dist = (1 - abs_corr).astype(float, copy=True)
    np.fill_diagonal(dist, 0)

    condensed_dist = squareform(dist)
    z = linkage(condensed_dist, method=linkage_method, metric="distance")
    dist_threshold = 1 - corr_threshold
    clusters = fcluster(z, dist_threshold, criterion="distance")

    varclus = pd.DataFrame({"cluster": clusters, "feat": feature_names})
    return varclus.sort_values(["cluster", "feat"], ignore_index=True)


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for this module.

    Returns:
        Configured ``ArgumentParser`` with required correlation, feature,
        and output paths plus optional clustering parameters.
    """
    parser = argparse.ArgumentParser(
        description="Cluster variables from a correlation matrix."
    )
    parser.add_argument(
        "--corr",
        required=True,
        help="Path to correlation matrix CSV (n x n numeric matrix).",
    )
    parser.add_argument(
        "--features",
        required=True,
        help="Path to feature names file (one name per non-empty line).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write cluster assignments CSV.",
    )
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.7,
        help="Absolute correlation threshold for clustering (default: 0.7).",
    )
    parser.add_argument(
        "--linkage-method",
        default="average",
        help="SciPy linkage method (default: average).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run variable clustering from the command line.

    Parses arguments, runs ``variable_clustering``, writes results to CSV,
    and prints a short summary to stdout.

    Args:
        argv: Optional argument list; defaults to ``sys.argv`` when None.
    """
    args = _build_parser().parse_args(argv)
    varclus = variable_clustering(
        args.corr,
        args.features,
        corr_threshold=args.corr_threshold,
        linkage_method=args.linkage_method,
    )
    varclus.to_csv(args.output, index=False)
    print(f"Features: {len(varclus)}")
    print(f"Clusters: {varclus['cluster'].nunique()}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
