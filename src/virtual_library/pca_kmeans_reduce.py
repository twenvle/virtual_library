"""Reduce a virtual product library using RDKit descriptors, PCA and k-means.

Default input:
    enumerated_products.csv (created by create_create_virtual_library.py)

Required input column:
    product_smiles

Run, for example:
    python pca_kmeans_reduce.py --n-clusters 3000 --variance 0.95

The script canonicalizes and deduplicates product SMILES, calculates 13
physicochemical/topological 2D descriptors, standardizes them, retains enough
PCA components to reach the requested explained-variance threshold, and
clusters the PCA scores with MiniBatchKMeans. It selects the real molecule
closest to each occupied cluster center. This is descriptor-space clustering;
it is not a prediction of synthesis feasibility or catalytic activity.

Dependencies:
    RDKit, NumPy, scikit-learn
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROVENANCE_COLUMNS = ("reaction", "acid_id", "partner_id")
DESCRIPTORS: tuple[tuple[str, Callable[[Chem.Mol], float]], ...] = (
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("HBD", Lipinski.NumHDonors),
    ("HBA", Lipinski.NumHAcceptors),
    ("RotatableBonds", Lipinski.NumRotatableBonds),
    ("RingCount", Lipinski.RingCount),
    ("AromaticRings", Lipinski.NumAromaticRings),
    ("AliphaticRings", Lipinski.NumAliphaticRings),
    ("FractionCSP3", rdMolDescriptors.CalcFractionCSP3),
    ("HeavyAtomCount", Lipinski.HeavyAtomCount),
    ("HeteroatomCount", Lipinski.NumHeteroatoms),
    ("FormalCharge", Chem.GetFormalCharge),
)


@dataclass(frozen=True)
class PCAKMeansConfig:
    """入力CSV群、PCA分散率、クラスタ数、再現性・出力先を指定する。

    ``input_paths``には1つのPath/文字列、または複数パスのSequenceを指定できる。
    ``variance=1.0``は全てのPCA成分を使う設定。
    """

    input_paths: Sequence[Path | str] | Path | str
    n_clusters: int = 3000
    variance: float = 0.95
    random_state: int = 42
    batch_size: int = 4096
    n_init: int = 5
    max_iter: int = 200
    output_dir: Path | str | None = None
    representatives_filename: str = "pca_kmeans_representatives.csv"
    assignments_filename: str = "pca_kmeans_assignments.csv"
    variance_filename: str = "pca_explained_variance.csv"

    max_molecular_weight: float | None = None

    def __post_init__(self) -> None:
        raw_paths = (
            (self.input_paths,)
            if isinstance(self.input_paths, (str, Path))
            else self.input_paths
        )
        paths = tuple(Path(path) for path in raw_paths)
        if not paths:
            raise ValueError("input_pathsに少なくとも1つのCSVを指定してください")
        if self.n_clusters < 1:
            raise ValueError("n_clustersは1以上にしてください")
        if not 0 < self.variance <= 1:
            raise ValueError("varianceは0より大きく1以下にしてください")
        if self.batch_size < 1 or self.n_init < 1 or self.max_iter < 1:
            raise ValueError("batch_size、n_init、max_iterは1以上にしてください")
        if not 0 <= self.random_state <= 2_147_483_646:
            raise ValueError("random_stateは0以上2147483646以下にしてください")
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "input_paths", paths)


@dataclass(frozen=True)
class PCAKMeansResult:
    """PCA・k-means出力ファイルと実行結果の要約。"""

    config: PCAKMeansConfig
    n_unique_molecules: int
    n_representatives: int
    n_pca_components: int
    cumulative_explained_variance: float
    representatives_path: Path
    assignments_path: Path
    variance_path: Path


def read_and_deduplicate(input_paths: list[Path]):
    """Return unique canonical products merged across input CSV files."""
    molecules: dict[str, Chem.Mol] = {}
    provenance: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {name: set() for name in PROVENANCE_COLUMNS}
    )

    for input_path in input_paths:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "product_smiles" not in reader.fieldnames:
                raise ValueError(f"{input_path.name} must contain 'product_smiles'.")

            for line_number, row in enumerate(reader, start=2):
                raw_smiles = (row.get("product_smiles") or "").strip()
                if not raw_smiles:
                    print(f"Skip {input_path.name}:{line_number}: empty product_smiles")
                    continue
                mol = Chem.MolFromSmiles(raw_smiles)
                if mol is None:
                    print(f"Skip {input_path.name}:{line_number}: invalid SMILES {raw_smiles}")
                    continue

                canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                molecules.setdefault(canonical, mol)
                for column in PROVENANCE_COLUMNS:
                    value = (row.get(column) or "").strip()
                    if value:
                        provenance[canonical][column].add(value)

    if not molecules:
        raise ValueError("No valid product SMILES were found.")

    smiles = list(molecules)
    mols = [molecules[s] for s in smiles]
    return smiles, mols, provenance


def calculate_descriptor_matrix(mols: list[Chem.Mol]) -> tuple[np.ndarray, list[str]]:
    rows: list[list[float]] = []
    for mol in mols:
        values = []
        for _, descriptor in DESCRIPTORS:
            try:
                value = float(descriptor(mol))
            except Exception:
                value = float("nan")
            values.append(value if math.isfinite(value) else float("nan"))
        rows.append(values)

    matrix = np.asarray(rows, dtype=np.float64)
    # Remove a descriptor if it is unavailable for every molecule or constant.
    keep = np.any(np.isfinite(matrix), axis=0)
    matrix = matrix[:, keep]
    names = [name for (name, _), use in zip(DESCRIPTORS, keep) if use]
    if matrix.shape[1] == 0:
        raise ValueError("No usable molecular descriptors were calculated.")

    # Median imputation for occasional descriptor failures.
    medians = np.nanmedian(matrix, axis=0)
    missing_rows, missing_cols = np.where(~np.isfinite(matrix))
    matrix[missing_rows, missing_cols] = medians[missing_cols]

    variances = np.var(matrix, axis=0)
    nonconstant = variances > 0
    matrix = matrix[:, nonconstant]
    names = [name for name, use in zip(names, nonconstant) if use]
    if matrix.shape[1] == 0:
        raise ValueError("All calculated descriptors are constant.")
    return matrix, names


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def filter_products(smiles, mols, limit):
    if limit is None:
        return smiles, mols
    import math
    from rdkit.Chem import Descriptors
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("reduction.max_molecular_weight must be a positive number or null")
    indices = [i for i, mol in enumerate(mols) if Descriptors.MolWt(mol) <= limit]
    print(f"MW <= {limit}: before={len(mols)}, excluded={len(mols)-len(indices)}, retained={len(indices)}")
    if not indices:
        raise ValueError("No products remain after max_molecular_weight filtering")
    return [smiles[i] for i in indices], [mols[i] for i in indices]


def reduce_library(config: PCAKMeansConfig) -> PCAKMeansResult:
    """設定を受け取り、代表候補・クラスタ割当・PCA分散を出力する。"""
    input_paths = list(config.input_paths)
    smiles, mols, provenance = read_and_deduplicate(input_paths)
    smiles, mols = filter_products(smiles, mols, config.max_molecular_weight)
    n_molecules = len(smiles)
    skip = config.max_molecular_weight is not None and n_molecules <= config.n_clusters
    if skip:
        labels = np.arange(n_molecules)
        descriptor_names = []
        scores = np.empty((n_molecules, 0))
        ratios = np.array([])
    else:
        if n_molecules < 2:
            raise ValueError("PCA・k-meansには重複除去後に2分子以上必要です")
        if config.n_clusters > n_molecules:
            raise ValueError(
                f"Requested {config.n_clusters} clusters, but only {n_molecules} "
                "unique valid molecules are available."
            )

        raw_matrix, descriptor_names = calculate_descriptor_matrix(mols)
        scaled = StandardScaler().fit_transform(raw_matrix)
        pca_components = config.variance if config.variance < 1 else None
        pca = PCA(n_components=pca_components, svd_solver="full")
        scores = pca.fit_transform(scaled)
    
        # MiniBatchKMeans keeps clustering practical for libraries with 100k+ rows.
        batch_size = max(config.batch_size, config.n_clusters)
        clusterer = MiniBatchKMeans(
            n_clusters=config.n_clusters,
            init="k-means++",
            n_init=config.n_init,
            max_iter=config.max_iter,
            batch_size=batch_size,
            random_state=config.random_state,
            reassignment_ratio=0.01,
        )
        labels = clusterer.fit_predict(scores)
    
        ratios = pca.explained_variance_ratio_
    # Pick an actual molecule nearest each occupied centroid.
    representative_rows: list[dict] = []
    assignment_rows: list[dict] = []
    selected_indices: set[int] = set()
    counts = np.bincount(labels, minlength=len(labels) if skip else config.n_clusters)

    for cluster_id in range(len(counts)):
        member_indices = np.flatnonzero(labels == cluster_id)
        if member_indices.size == 0:
            continue
        center = scores[cluster_id] if skip else clusterer.cluster_centers_[cluster_id]
        distances = np.sum((scores[member_indices] - center) ** 2, axis=1)
        representative_index = int(member_indices[np.argmin(distances)])
        selected_indices.add(representative_index)

        rep = {
            "cluster_id": cluster_id,
            "cluster_size": int(counts[cluster_id]),
            "product_smiles": smiles[representative_index],
        }
        for column in PROVENANCE_COLUMNS:
            rep[column] = ";".join(sorted(provenance[smiles[representative_index]][column]))
        representative_rows.append(rep)

    for i, (molecule_smiles, cluster_id) in enumerate(zip(smiles, labels)):
        assignment = {
            "product_smiles": molecule_smiles,
            "cluster_id": int(cluster_id),
            "is_representative": i in selected_indices,
        }
        for column in PROVENANCE_COLUMNS:
            assignment[column] = ";".join(sorted(provenance[molecule_smiles][column]))
        assignment_rows.append(assignment)

    output_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else input_paths[0].resolve().parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    representatives_path = output_dir / config.representatives_filename
    assignments_path = output_dir / config.assignments_filename
    variance_path = output_dir / config.variance_filename

    provenance_fields = list(PROVENANCE_COLUMNS)
    write_csv(
        representatives_path,
        ["cluster_id", "cluster_size", "product_smiles", *provenance_fields],
        representative_rows,
    )
    write_csv(
        assignments_path,
        ["product_smiles", "cluster_id", "is_representative", *provenance_fields],
        assignment_rows,
    )
    variance_rows = [
        {
            "principal_component": i + 1,
            "explained_variance_ratio": float(value),
            "cumulative_explained_variance": float(np.sum(ratios[:i + 1])),
        }
        for i, value in enumerate(ratios)
    ]
    write_csv(
        variance_path,
        ["principal_component", "explained_variance_ratio", "cumulative_explained_variance"],
        variance_rows,
    )

    print(f"Unique valid molecules: {n_molecules}")
    print(f"Descriptors used: {', '.join(descriptor_names)}")
    print(f"PCA components retained: {scores.shape[1]}")
    print(f"Cumulative explained variance: {ratios.sum():.4f}")
    print(f"Occupied clusters / representatives: {len(representative_rows)}")
    if skip:
        print("All remaining products retained without PCA or clustering.")
    elif len(representative_rows) < config.n_clusters:
        print("Some clusters were empty; fewer representatives than requested were written.")
    print(f"Representatives: {representatives_path}")
    print(f"All assignments: {assignments_path}")
    print(f"PCA variance: {variance_path}")

    return PCAKMeansResult(
        config=config,
        n_unique_molecules=n_molecules,
        n_representatives=len(representative_rows),
        n_pca_components=scores.shape[1],
        cumulative_explained_variance=float(ratios.sum()),
        representatives_path=representatives_path,
        assignments_path=assignments_path,
        variance_path=variance_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select representative virtual products by PCA + k-means."
    )
    parser.add_argument(
        "--input", type=Path, nargs="+", default=[Path("enumerated_products.csv")],
    help="One or more product CSVs generated by create_create_virtual_library.py",
    )
    parser.add_argument("--n-clusters", type=int, default=3000)
    parser.add_argument("--variance", type=float, default=0.95)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-init", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-molecular-weight", "--max-mw", type=float)
    cli_args = parser.parse_args()

    if cli_args.n_clusters < 1:
        parser.error("--n-clusters must be at least 1")
    if not 0 < cli_args.variance <= 1:
        parser.error("--variance must be greater than 0 and at most 1")

    reduce_library(PCAKMeansConfig(
        input_paths=cli_args.input,
        max_molecular_weight=cli_args.max_molecular_weight,
        n_clusters=cli_args.n_clusters,
        variance=cli_args.variance,
        random_state=cli_args.random_state,
        batch_size=cli_args.batch_size,
        n_init=cli_args.n_init,
        max_iter=cli_args.max_iter,
        output_dir=cli_args.output_dir,
    ))


if __name__ == "__main__":
    main()
