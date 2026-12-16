#!/usr/bin/env python3
"""Reduce generated virtual products by Morgan fingerprints and Tanimoto MaxMin.

The input format matches create_virtual_library.py:
    required: product_smiles
    optional provenance: reaction, acid_id, partner_id

This uses greedy farthest-first (MaxMin) selection. Unlike a full pairwise
distance matrix, it stores only the fingerprints and one best-similarity value
per molecule. It selects an exact target number of real molecules (unless the
input contains fewer unique valid products). When reaction provenance exists,
one seed per reaction is selected by default before the global MaxMin steps.

This is an unsupervised diversity sampler. It does not predict catalytic
activity, synthetic feasibility, or commercial availability.

Dependencies:
    RDKit, NumPy

Example:
    python fingerprint_tanimoto_reduce.py --input products_suzuki.csv products_sonogashira.csv \
        --n-picks 2500 --radius 2 --n-bits 2048
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


PROVENANCE_COLUMNS = ("reaction", "acid_id", "partner_id")


@dataclass(frozen=True)
class FingerprintMaxMinConfig:
    """Input files, fingerprint settings, selection size, and output paths."""

    input_paths: Sequence[Path | str] | Path | str
    n_picks: int = 2500
    radius: int = 2
    n_bits: int = 2048
    random_state: int = 42
    ensure_each_reaction: bool = True
    output_dir: Path | str | None = None
    representatives_filename: str = "tanimoto_maxmin_representatives.csv"
    assignments_filename: str = "tanimoto_maxmin_assignments.csv"

    max_molecular_weight: float | None = None

    def __post_init__(self) -> None:
        raw_paths = (
            (self.input_paths,)
            if isinstance(self.input_paths, (str, Path))
            else self.input_paths
        )
        paths = tuple(Path(path) for path in raw_paths)
        if not paths:
            raise ValueError("input_paths must contain at least one CSV.")
        if self.n_picks < 1:
            raise ValueError("n_picks must be at least 1.")
        if self.radius < 0:
            raise ValueError("radius must be zero or greater.")
        if self.n_bits < 1:
            raise ValueError("n_bits must be at least 1.")
        if not 0 <= self.random_state <= 2_147_483_646:
            raise ValueError("random_state must be between 0 and 2147483646.")
        object.__setattr__(self, "input_paths", paths)
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir))


@dataclass(frozen=True)
class FingerprintMaxMinResult:
    config: FingerprintMaxMinConfig
    n_unique_molecules: int
    n_selected: int
    representatives_path: Path
    assignments_path: Path


def read_and_deduplicate(input_paths: Sequence[Path]):
    """Read product CSVs, canonicalize SMILES, and merge provenance."""
    molecules: dict[str, Chem.Mol] = {}
    provenance: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {name: set() for name in PROVENANCE_COLUMNS}
    )
    invalid_count = 0
    empty_count = 0

    for input_path in input_paths:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "product_smiles" not in reader.fieldnames:
                raise ValueError(
                    f"{input_path.name} must contain a 'product_smiles' column."
                )

            for line_number, row in enumerate(reader, start=2):
                raw_smiles = (row.get("product_smiles") or "").strip()
                if not raw_smiles:
                    empty_count += 1
                    continue
                mol = Chem.MolFromSmiles(raw_smiles)
                if mol is None:
                    invalid_count += 1
                    continue

                canonical = Chem.MolToSmiles(
                    mol, canonical=True, isomericSmiles=True
                )
                molecules.setdefault(canonical, mol)
                for column in PROVENANCE_COLUMNS:
                    value = (row.get(column) or "").strip()
                    if value:
                        provenance[canonical][column].add(value)

    if not molecules:
        raise ValueError("No valid product SMILES were found.")

    if empty_count:
        print(f"Skipped rows with empty product_smiles: {empty_count}")
    if invalid_count:
        print(f"Skipped rows with invalid product_smiles: {invalid_count}")

    smiles = list(molecules)
    mols = [molecules[s] for s in smiles]
    return smiles, mols, provenance


def make_fingerprints(
    mols: Sequence[Chem.Mol], radius: int, n_bits: int
) -> list:
    """Create fixed-length Morgan bit fingerprints."""
    return [
        AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        for mol in mols
    ]


def _add_pick(
    index: int,
    fingerprints: Sequence,
    best_similarity: np.ndarray,
    nearest_selected_index: np.ndarray,
    selected: set[int],
) -> None:
    """Update each molecule's closest-selected fingerprint similarity."""
    similarities = np.asarray(
        DataStructs.BulkTanimotoSimilarity(fingerprints[index], fingerprints),
        dtype=np.float32,
    )
    improved = similarities > best_similarity
    best_similarity[improved] = similarities[improved]
    nearest_selected_index[improved] = index
    selected.add(index)


def select_maxmin(
    fingerprints: Sequence,
    smiles: Sequence[str],
    provenance: dict[str, dict[str, set[str]]],
    config: FingerprintMaxMinConfig,
) -> tuple[list[int], list[float], np.ndarray, np.ndarray]:
    """Select actual molecules by greedy farthest-first Tanimoto distance.

    At each step, choose the unselected molecule whose Tanimoto similarity to
    its nearest already-selected molecule is smallest. This is equivalent to
    maximizing its minimum Tanimoto distance, 1 - similarity.
    """
    n_molecules = len(fingerprints)
    n_picks = min(config.n_picks, n_molecules)
    rng = random.Random(config.random_state)

    best_similarity = np.full(n_molecules, -1.0, dtype=np.float32)
    nearest_selected_index = np.full(n_molecules, -1, dtype=np.int64)
    selected: set[int] = set()
    pick_order: list[int] = []
    similarity_to_previous: list[float] = []

    def take(index: int) -> None:
        similarity_to_previous.append(
            0.0 if not selected else float(best_similarity[index])
        )
        pick_order.append(index)
        _add_pick(
            index,
            fingerprints,
            best_similarity,
            nearest_selected_index,
            selected,
        )

    # Seed each reaction at least once, so a smaller route is not lost simply
    # because another reaction contributes many more products.
    if config.ensure_each_reaction and n_picks > 0:
        reaction_to_indices: dict[str, list[int]] = defaultdict(list)
        for index, molecule_smiles in enumerate(smiles):
            for reaction in provenance[molecule_smiles]["reaction"]:
                reaction_to_indices[reaction].append(index)
        if len(reaction_to_indices) > n_picks:
            raise ValueError(
                f"{len(reaction_to_indices)} reaction types are present, but "
                f"n_picks={n_picks}; increase n_picks or disable "
                "ensure_each_reaction."
            )
        for reaction in sorted(reaction_to_indices):
            if any(index in selected for index in reaction_to_indices[reaction]):
                continue
            candidates = [
                index
                for index in reaction_to_indices[reaction]
                if index not in selected
            ]
            if candidates:
                take(rng.choice(candidates))

    if not selected and n_picks:
        take(rng.randrange(n_molecules))

    while len(pick_order) < n_picks:
        # Exclude already-selected entries even if fingerprint collisions make
        # their best similarity tie with unselected entries at 1.0.
        scores = best_similarity.copy()
        scores[list(selected)] = np.inf
        next_index = int(np.argmin(scores))
        if not math.isfinite(float(scores[next_index])):
            break
        take(next_index)

    return pick_order, similarity_to_previous, best_similarity, nearest_selected_index


def _joined(values: set[str]) -> str:
    return ";".join(sorted(values))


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


def reduce_library(config: FingerprintMaxMinConfig) -> FingerprintMaxMinResult:
    """Run fingerprint-based MaxMin selection and write two CSV outputs."""
    input_paths = list(config.input_paths)
    smiles, mols, provenance = read_and_deduplicate(input_paths)
    smiles, mols = filter_products(smiles, mols, config.max_molecular_weight)
    if config.n_picks > len(smiles):
        print(
            f"Requested {config.n_picks} picks, but only {len(smiles)} unique "
            "valid products are available; selecting all of them."
        )

    fingerprints = make_fingerprints(mols, config.radius, config.n_bits)
    pick_order, similarity_to_previous, best_similarity, nearest_index = (
        select_maxmin(fingerprints, smiles, provenance, config)
    )
    selected_set = set(pick_order)
    order_by_index = {index: order for order, index in enumerate(pick_order, start=1)}

    output_dir = (
        Path(config.output_dir)
        if config.output_dir is not None
        else input_paths[0].resolve().parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    representatives_path = output_dir / config.representatives_filename
    assignments_path = output_dir / config.assignments_filename

    representative_rows: list[dict] = []
    for order, index in enumerate(pick_order, start=1):
        molecule_smiles = smiles[index]
        row = {
            "selection_order": order,
            "product_smiles": molecule_smiles,
            "reaction": _joined(provenance[molecule_smiles]["reaction"]),
            "acid_id": _joined(provenance[molecule_smiles]["acid_id"]),
            "partner_id": _joined(provenance[molecule_smiles]["partner_id"]),
            "nearest_previous_selected_tanimoto": (
                "" if order == 1 else f"{similarity_to_previous[order - 1]:.6f}"
            ),
        }
        representative_rows.append(row)

    assignment_rows: list[dict] = []
    for index, molecule_smiles in enumerate(smiles):
        nearest = int(nearest_index[index])
        assignment_rows.append({
            "product_smiles": molecule_smiles,
            "is_selected": index in selected_set,
            "selection_order": order_by_index.get(index, ""),
            "nearest_selected_product_smiles": (
                smiles[nearest] if nearest >= 0 else ""
            ),
            "max_tanimoto_to_selected": f"{float(best_similarity[index]):.6f}",
            "reaction": _joined(provenance[molecule_smiles]["reaction"]),
            "acid_id": _joined(provenance[molecule_smiles]["acid_id"]),
            "partner_id": _joined(provenance[molecule_smiles]["partner_id"]),
        })

    write_csv(
        representatives_path,
        [
            "selection_order", "product_smiles", "reaction", "acid_id",
            "partner_id", "nearest_previous_selected_tanimoto",
        ],
        representative_rows,
    )
    write_csv(
        assignments_path,
        [
            "product_smiles", "is_selected", "selection_order",
            "nearest_selected_product_smiles", "max_tanimoto_to_selected",
            "reaction", "acid_id", "partner_id",
        ],
        assignment_rows,
    )

    print(f"Unique valid products: {len(smiles)}")
    print(f"Selected products: {len(pick_order)}")
    print(f"Morgan fingerprint: radius={config.radius}, bits={config.n_bits}")
    print(f"Reaction seeds enabled: {config.ensure_each_reaction}")
    print(f"Representatives: {representatives_path}")
    print(f"Assignments and nearest selected molecule: {assignments_path}")
    print("Selection is structural diversity sampling, not activity prediction.")

    return FingerprintMaxMinResult(
        config=config,
        n_unique_molecules=len(smiles),
        n_selected=len(pick_order),
        representatives_path=representatives_path,
        assignments_path=assignments_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reduce a generated virtual library by Morgan fingerprints and "
            "Tanimoto MaxMin selection."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[Path("enumerated_products.csv")],
        help="One or more product CSVs from create_virtual_library.py.",
    )
    parser.add_argument("--n-picks", type=int, default=2500)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--no-ensure-each-reaction",
        dest="ensure_each_reaction",
        action="store_false",
        help="Do not force an initial representative from every reaction type.",
    )
    parser.set_defaults(ensure_each_reaction=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-molecular-weight", "--max-mw", type=float)
    args = parser.parse_args()

    if args.n_picks < 1:
        parser.error("--n-picks must be at least 1")
    if args.radius < 0:
        parser.error("--radius must be zero or greater")
    if args.n_bits < 1:
        parser.error("--n-bits must be at least 1")

    reduce_library(FingerprintMaxMinConfig(
        input_paths=args.input,
        max_molecular_weight=args.max_molecular_weight,
        n_picks=args.n_picks,
        radius=args.radius,
        n_bits=args.n_bits,
        random_state=args.random_state,
        ensure_each_reaction=args.ensure_each_reaction,
        output_dir=args.output_dir,
    ))


if __name__ == "__main__":
    main()
