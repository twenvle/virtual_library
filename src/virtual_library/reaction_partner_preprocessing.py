#!/usr/bin/env python3
"""前処理：反応1、3、4に用いる相手化合物CSVを反応別にフィルタする。

入力CSVの必須列は Identifier, SMILES。

実行例:
    python reaction_partner_preprocessing.py --reaction 1 --input alcohols_and_phenols.csv --output oxygen_nucleophiles_filtered.csv
    python reaction_partner_preprocessing.py --reaction 3 --input alkynes.csv --output alkynes_filtered.csv
    python reaction_partner_preprocessing.py --reaction 4 --input boronic_acids.csv --output boronic_acids_filtered.csv

必要パッケージ: pandas, RDKit
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any


METAL_ATOMIC_NUMBERS = frozenset(
    {3, 4, 11, 12, 13, 19, 20, 31}
    | set(range(21, 31))
    | set(range(37, 118))
)

REASON_LABELS = {
    "missing_identifier": "Identifierが欠損",
    "missing_smiles": "SMILESが欠損",
    "invalid_smiles": "SMILESが不正またはダミー原子を含む",
    "contains_isotope": "同位体標識を含む",
    "contains_carboxylic_acid": "除外対象のCOOH/COO−を含む",
    "wrong_hydroxyl_count": "反応性OHがちょうど1つでない",
    "contains_fluorine": "F原子を含む（TFA例外を除く）",
    "contains_bromine": "Br原子を含む",
    "contains_extra_alkyne": "炭素－炭素三重結合数が条件外",
    "missing_terminal_alkyne": "末端アルキンを含まない",
    "boronate_count_not_one": "芳香族ボロン酸／エステルが1個でない",
    "contains_sulfonic_acid": "スルホン酸を含む",
    "contains_sulfur_oh": "S－OHを含む",
    "contains_phosphorus_oh": "P－OHを含む",
    "contains_extra_boron_oh": "反応点以外のB－OHを含む",
    "contains_thiocarboxylic_acid": "チオカルボン酸を含む",
    "contains_metal": "金属原子を含む",
    "ionic_smiles": "形式電荷を含む",
    "multiple_components": "複数成分を含む",
    "molecular_weight_exceeded": "分子量上限を超過",
    "3d_generation_failed": "3D構造生成に失敗",
}


@dataclass(frozen=True)
class Config:
    reaction: str
    input_path: Path
    output_path: Path
    max_molecular_weight: float | None = None
    random_seed: int = 42
    check_3d: bool = True


def _deps():
    try:
        import pandas as pd
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors
    except ImportError as exc:
        raise RuntimeError(
            "pandasとRDKitが必要です。例: pip install pandas rdkit"
        ) from exc
    return pd, Chem, AllChem, Descriptors


@lru_cache(maxsize=64)
def _compile(Chem: Any, smarts: str):
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        raise RuntimeError(f"SMARTSを解釈できません: {smarts}")
    return query


def _is_trifluoroacetic_acid(mol: Any, Chem: Any) -> bool:
    """中性のトリフルオロ酢酸を構造一致で判定する。"""
    tfa = _compile(Chem, "O=C(O)C(F)(F)F")
    return mol.GetNumAtoms() == 7 and mol.HasSubstructMatch(tfa)


def _has_carboxylic_acid(mol: Any, Chem: Any) -> bool:
    pattern = _compile(Chem, "[CX3](=[OX1])[O;H1,-1]")
    return mol.HasSubstructMatch(pattern)


def _carbon_oh_matches(mol: Any, Chem: Any) -> tuple[tuple[int, ...], ...]:
    # COOH由来のOHは別途COOH判定するため、カルボニル炭素上のOHを除く。
    pattern = _compile(Chem, "[#6;!$(C=O)]-[O;H1]")
    return mol.GetSubstructMatches(pattern, uniquify=True)


def _reaction_handle_ok(mol: Any, Chem: Any, reaction: str) -> tuple[bool, str | None]:
    if reaction == "1":
        oh_matches = _carbon_oh_matches(mol, Chem)
        if len(oh_matches) != 1:
            return False, "wrong_hydroxyl_count"
        # Both aliphatic alcohols and phenols have one carbon-bound O-H handle.
        return True, None

    if reaction == "3":
        cc_triple_bonds = [
            bond for bond in mol.GetBonds()
            if bond.GetBondType() == Chem.BondType.TRIPLE
            and bond.GetBeginAtom().GetAtomicNum() == 6
            and bond.GetEndAtom().GetAtomicNum() == 6
        ]
        if len(cc_triple_bonds) != 1:
            return False, "contains_extra_alkyne"
        terminal = any(
            atom.GetTotalNumHs() > 0
            for atom in (cc_triple_bonds[0].GetBeginAtom(), cc_triple_bonds[0].GetEndAtom())
        )
        if not terminal:
            return False, "missing_terminal_alkyne"
        return True, None

    if reaction == "4":
        # 芳香族C－B結合を持ち、Bに酸素が2個結合した酸／エステルを1個要求。
        boron_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 5]
        target_boron_indices = []
        for boron in boron_atoms:
            neighbors = list(boron.GetNeighbors())
            aromatic_carbon = any(
                neighbor.GetAtomicNum() == 6 and neighbor.GetIsAromatic()
                for neighbor in neighbors
            )
            oxygen_count = sum(neighbor.GetAtomicNum() == 8 for neighbor in neighbors)
            if aromatic_carbon and oxygen_count == 2:
                target_boron_indices.append(boron.GetIdx())
        if len(target_boron_indices) != 1:
            return False, "boronate_count_not_one"

        target_boron = target_boron_indices[0]
        for boron in boron_atoms:
            if boron.GetIdx() == target_boron:
                continue
            if any(
                neighbor.GetAtomicNum() == 8 and neighbor.GetTotalNumHs() > 0
                for neighbor in boron.GetNeighbors()
            ):
                return False, "contains_extra_boron_oh"
        return True, None

    raise ValueError("reactionは'1', '3', '4'のいずれかにしてください")


def _common_exclusion_reason(
    mol: Any,
    Chem: Any,
    AllChem: Any,
    Descriptors: Any,
    config: Config,
) -> str | None:
    if any(atom.GetIsotope() != 0 for atom in mol.GetAtoms()):
        return "contains_isotope"

    # TFAはユーザー指定により、COOHおよびFによる除外の両方を免除。
    is_tfa = _is_trifluoroacetic_acid(mol, Chem)
    if _has_carboxylic_acid(mol, Chem) and not (config.reaction == "1" and is_tfa):
        return "contains_carboxylic_acid"

    exclusion_patterns = (
        ("contains_sulfonic_acid", "[#6]-[SX4](=[OX1])(=[OX1])[O;H1,-1]"),
        ("contains_sulfur_oh", "[#16]-[O;H1,-1]"),
        ("contains_phosphorus_oh", "[#15]-[O;H1,-1]"),
        ("contains_thiocarboxylic_acid", "[CX3](=[SX1])[O;H1,-1]"),
        ("contains_thiocarboxylic_acid", "[CX3](=[OX1,SX1])[S;H1,-1]"),
    )
    for reason, smarts in exclusion_patterns:
        if mol.HasSubstructMatch(_compile(Chem, smarts)):
            return reason

    if config.reaction == "1":
        if any(atom.GetAtomicNum() == 9 for atom in mol.GetAtoms()) and not is_tfa:
            return "contains_fluorine"
    if config.reaction in {"3", "4"}:
        if any(atom.GetAtomicNum() == 35 for atom in mol.GetAtoms()):
            return "contains_bromine"

    # Route 4's target B(OH)2 group is allowed; other B-OH groups are checked
    # in _reaction_handle_ok. For routes 1-3, retain the source-file rule.
    if config.reaction != "4" and mol.HasSubstructMatch(
        _compile(Chem, "[#5]-[O;H1,-1]")
    ):
        return "contains_extra_boron_oh"

    if any(atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS for atom in mol.GetAtoms()):
        return "contains_metal"
    if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
        return "ionic_smiles"
    if len(Chem.GetMolFrags(mol)) != 1:
        return "multiple_components"
    if config.max_molecular_weight is not None:
        if Descriptors.MolWt(mol) > config.max_molecular_weight:
            return "molecular_weight_exceeded"

    if config.check_3d:
        try:
            mol_3d = Chem.AddHs(Chem.Mol(mol))
            params = AllChem.ETKDGv3()
            params.randomSeed = config.random_seed
            params.enforceChirality = True
            if AllChem.EmbedMolecule(mol_3d, params) != 0:
                return "3d_generation_failed"
        except (RuntimeError, ValueError):
            return "3d_generation_failed"
    return None


def preprocess_csv(config: Config) -> tuple[int, int, Counter[str]]:
    pd, Chem, AllChem, Descriptors = _deps()
    frame = pd.read_csv(config.input_path, encoding="utf-8-sig")
    columns = {str(column).casefold(): str(column) for column in frame.columns}
    if "identifier" not in columns or "smiles" not in columns:
        raise ValueError("入力CSVにはIdentifier列とSMILES列が必要です")
    identifier_column = columns["identifier"]
    smiles_column = columns["smiles"]

    accepted: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    counts: Counter[str] = Counter({key: 0 for key in REASON_LABELS})

    for _, row in frame.iterrows():
        identifier = "" if pd.isna(row[identifier_column]) else str(row[identifier_column]).strip()
        smiles = "" if pd.isna(row[smiles_column]) else str(row[smiles_column]).strip()
        reason = None
        mol = None
        if not identifier:
            reason = "missing_identifier"
        elif not smiles:
            reason = "missing_smiles"
        else:
            try:
                mol = Chem.MolFromSmiles(smiles, sanitize=True)
            except (RuntimeError, ValueError):
                mol = None
            if mol is None or mol.GetNumAtoms() == 0 or any(
                atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()
            ):
                reason = "invalid_smiles"

        if reason is None and mol is not None:
            reason = _common_exclusion_reason(mol, Chem, AllChem, Descriptors, config)
        if reason is None and mol is not None:
            ok, handle_reason = _reaction_handle_ok(mol, Chem, config.reaction)
            if not ok:
                reason = handle_reason

        if reason is None:
            accepted.append({"Identifier": identifier, "SMILES": smiles})
        else:
            counts[reason] += 1
            excluded.append({
                "Identifier": identifier,
                "SMILES": smiles,
                "exclusion_reason": reason,
                "reason_description": REASON_LABELS[reason],
            })

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(accepted, columns=["Identifier", "SMILES"]).to_csv(
        config.output_path, index=False, encoding="utf-8-sig"
    )
    excluded_path = config.output_path.with_name(
        f"{config.output_path.stem}_excluded.csv"
    )
    pd.DataFrame(
        excluded,
        columns=["Identifier", "SMILES", "exclusion_reason", "reason_description"],
    ).to_csv(excluded_path, index=False, encoding="utf-8-sig")

    summary_path = config.output_path.with_name(
        f"{config.output_path.stem}_summary.csv"
    )
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["exclusion_reason", "description", "count"])
        writer.writeheader()
        writer.writerows(
            {"exclusion_reason": key, "description": REASON_LABELS[key], "count": value}
            for key, value in counts.items()
        )

    print(f"Reaction: {config.reaction}")
    print(f"Rows read: {len(frame)}")
    print(f"Rows retained: {len(accepted)}")
    print(f"Rows excluded: {len(excluded)}")
    print(f"Filtered CSV: {config.output_path}")
    print(f"Excluded rows: {excluded_path}")
    print(f"Exclusion summary: {summary_path}")
    return len(frame), len(accepted), counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="反応1、3、4の相手化合物候補をSMARTSと一般条件で前処理します。"
    )
    parser.add_argument("--reaction", required=True, choices=("1", "3", "4"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-mw", type=float, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--skip-3d-check", action="store_true",
        help="添付コードにあったETKDGによる3D生成チェックを省略する",
    )
    args = parser.parse_args()
    if args.max_mw is not None and (
        not isinstance(args.max_mw, Real) or not isfinite(args.max_mw) or args.max_mw <= 0
    ):
        parser.error("--max-mwは正の有限数にしてください")
    if not 0 <= args.random_seed <= 2_147_483_646:
        parser.error("--random-seedは0以上2147483646以下にしてください")

    preprocess_csv(Config(
        reaction=args.reaction,
        input_path=args.input,
        output_path=args.output,
        max_molecular_weight=args.max_mw,
        random_seed=args.random_seed,
        check_3d=not args.skip_3d_check,
    ))


if __name__ == "__main__":
    main()
