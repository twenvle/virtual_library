#!/usr/bin/env python3
"""相手化合物CSVを反応タイプ別に検査・フィルタする。

入力CSVの必須列は Identifier, SMILES。

実行例:
    python preprocessing.py --reaction snar_o_arylation --input alcohols_and_phenols.csv --output oxygen_nucleophiles_filtered.csv
    python preprocessing.py --reaction sonogashira --input alkynes.csv --output alkynes_filtered.csv
    python preprocessing.py --reaction suzuki_miyaura --input boronic_acids.csv --output boronic_acids_filtered.csv
    python preprocessing.py --reaction heck --input terminal_alkenes.csv --output alkenes_filtered.csv

SNAr O-arylation用の入力には、脂肪族アルコールとフェノールの両方を含められる。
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

REACTION_NAMES = {
    "snar_o_arylation": "SNAr O-arylation (aryl fluoride + alcohol/phenol)",
    "sonogashira": "Sonogashira coupling (aryl bromide + terminal alkyne)",
    "suzuki_miyaura": "Suzuki-Miyaura coupling (aryl bromide + aryl boronate)",
    "heck": "Heck coupling (aryl bromide + terminal alkene)",
}

REASON_LABELS = {
    "missing_identifier": "Identifierが欠損",
    "missing_smiles": "SMILESが欠損",
    "invalid_smiles": "SMILESが不正またはダミー原子を含む",
    "contains_isotope": "同位体標識を含む",
    "contains_carboxylic_acid": "除外対象のCOOH/COO−を含む",
    "contains_hydrolysable_group": "アルコール／フェノール相手から除外する加水分解性官能基を含む",
    "wrong_hydroxyl_count": "反応性OHがちょうど1つでない",
    "contains_fluorine": "F原子を含む（TFA例外を除く）",
    "contains_bromine": "Br原子を含む",
    "missing_terminal_vinyl": "末端ビニル基（R–CH=CH2）を含まない",
    "multiple_vinyl_groups": "末端ビニル基（R–CH=CH2）を2個以上含む",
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

ACID_DERIVATIVE_REASON_LABELS = {
    "missing_identifier": "Identifierが欠損",
    "missing_smiles": "SMILESが欠損",
    "invalid_smiles": "SMILESが不正またはダミー原子を含む",
    "three_or_more_carboxyl_groups": "カルボキシ基を3個以上含む",
    "multiple_components": "SMILESに複数成分（.）を含む",
}


def _validate_max_molecular_weight(value: float | None) -> None:
    """Validate an optional positive, finite molecular-weight limit."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError("max_molecular_weightは正の有限数またはNoneにしてください")


@dataclass(frozen=True)
class PartnerPreprocessingConfig:
    """相手化合物の反応タイプ・入力・出力・共通フィルターを指定する。"""

    reaction: str
    input_path: Path | str
    output_path: Path | str
    max_molecular_weight: float | None = None
    random_seed: int = 42
    check_3d: bool = True

    def __post_init__(self) -> None:
        if self.reaction not in REACTION_NAMES:
            raise ValueError(f"reactionは次のいずれかにしてください: {', '.join(REACTION_NAMES)}")
        _validate_max_molecular_weight(self.max_molecular_weight)
        if not 0 <= self.random_seed <= 2_147_483_646:
            raise ValueError("random_seedは0以上2147483646以下にしてください")
        object.__setattr__(self, "input_path", Path(self.input_path))
        object.__setattr__(self, "output_path", Path(self.output_path))


@dataclass(frozen=True)
class PhthalicDerivativePreprocessingConfig:
    """フタル酸・安息香酸誘導体CSVの入力・出力を指定する設定。"""

    input_path: Path | str
    output_path: Path | str

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_path", Path(self.input_path))
        object.__setattr__(self, "output_path", Path(self.output_path))


BenzoicDerivativePreprocessingConfig = PhthalicDerivativePreprocessingConfig


# 以前のNotebook／スクリプトとの互換用。新規利用では明示的な名前を推奨。
Config = PartnerPreprocessingConfig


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


def _has_hydrolysable_group(mol: Any, Chem: Any) -> bool:
    """Detect common hydrolysis-sensitive esters, amides, nitriles and analogues."""
    patterns = (
        "[CX3](=[OX1])[OX2][#6]",       # carboxylic ester
        "[CX3](=[OX1])[NX3]",           # amide, including lactams/imides
        "[C]#[N]",                      # nitrile
        "[OX2][CX3](=[OX1])[OX2]",      # carbonate
        "[OX2][CX3](=[OX1])[NX3]",      # carbamate
    )
    return any(mol.HasSubstructMatch(_compile(Chem, pattern)) for pattern in patterns)


def _reaction_handle_ok(mol: Any, Chem: Any, reaction: str) -> tuple[bool, str | None]:
    if reaction == "snar_o_arylation":
        # Accept one aliphatic alcohol O-H or phenolic O-H; reject enols and extra OH groups.
        valid_oh_count = 0
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 8 or atom.GetTotalNumHs() != 1:
                continue
            neighbors = list(atom.GetNeighbors())
            if len(neighbors) != 1:
                continue
            neighbor = neighbors[0]
            if neighbor.GetAtomicNum() != 6:
                continue
            is_phenol = neighbor.GetIsAromatic()
            is_alcohol = neighbor.GetHybridization() == Chem.HybridizationType.SP3
            if is_phenol or is_alcohol:
                valid_oh_count += 1
        if valid_oh_count != 1:
            return False, "wrong_hydroxyl_count"
        return True, None

    if reaction == "sonogashira":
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

    if reaction == "suzuki_miyaura":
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

    if reaction == "heck":
        # Heck partner is restricted to exactly one terminal vinyl group, R–CH=CH2.
        vinyl = _compile(Chem, "[C;H1]=[C;H2]")
        vinyl_count = len(mol.GetSubstructMatches(vinyl, uniquify=True))
        if vinyl_count == 0:
            return False, "missing_terminal_vinyl"
        if vinyl_count >= 2:
            return False, "multiple_vinyl_groups"
        return True, None

    raise ValueError(f"不明な反応タイプです: {reaction}")


def _common_exclusion_reason(
    mol: Any,
    Chem: Any,
    AllChem: Any,
    Descriptors: Any,
    config: PartnerPreprocessingConfig,
) -> str | None:
    if any(atom.GetIsotope() != 0 for atom in mol.GetAtoms()):
        return "contains_isotope"

    # TFAは指定された例外として、SNAr用相手のCOOHおよびFフィルターを免除。
    is_tfa = _is_trifluoroacetic_acid(mol, Chem)
    if _has_carboxylic_acid(mol, Chem) and not (
        config.reaction == "snar_o_arylation" and is_tfa
    ):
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

    if config.reaction == "snar_o_arylation":
        if any(atom.GetAtomicNum() == 9 for atom in mol.GetAtoms()) and not is_tfa:
            return "contains_fluorine"
        # Apply hydrolysis-sensitive-group exclusions to both phenols and aliphatic alcohols.
        if _has_hydrolysable_group(mol, Chem):
            return "contains_hydrolysable_group"
    if config.reaction in {"sonogashira", "suzuki_miyaura", "heck"}:
        if any(atom.GetAtomicNum() == 35 for atom in mol.GetAtoms()):
            return "contains_bromine"

    # Suzuki-Miyaura requires one target aryl boronate; extra B-OH groups are
    # checked in _reaction_handle_ok. For the other partner types, exclude B-OH.
    if config.reaction != "suzuki_miyaura" and mol.HasSubstructMatch(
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


def _output_smiles(Chem: Any, mol: Any, smiles: str, reason: str | None) -> str:
    """採用・除外とも立体情報を含む正準SMILESで出力し、解析不能時は原文を残す。"""
    if reason == "missing_identifier" and smiles:
        # Identifier 欠損行ではフィルタ時の分子解析が省略される。
        try:
            mol = Chem.MolFromSmiles(smiles, sanitize=True)
        except (RuntimeError, ValueError):
            return smiles
    if mol is None or mol.GetNumAtoms() == 0:
        return smiles
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def preprocess_csv(config: PartnerPreprocessingConfig) -> tuple[int, int, Counter[str]]:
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

        smiles = _output_smiles(Chem, mol, smiles, reason)
        if reason is None:
            accepted.append({"Identifier": identifier, "SMILES": smiles})
        else:
            counts[reason] += 1
            excluded.append({
                "Identifier": identifier,
                "SMILES": smiles,
                "reaction": config.reaction,
                "reaction_name": REACTION_NAMES[config.reaction],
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
        columns=[
            "Identifier", "SMILES", "reaction", "reaction_name",
            "exclusion_reason", "reason_description",
        ],
    ).to_csv(excluded_path, index=False, encoding="utf-8-sig")

    summary_path = config.output_path.with_name(
        f"{config.output_path.stem}_summary.csv"
    )
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["reaction", "reaction_name", "exclusion_reason", "description", "count"],
        )
        writer.writeheader()
        writer.writerows(
            {
                "reaction": config.reaction,
                "reaction_name": REACTION_NAMES[config.reaction],
                "exclusion_reason": key,
                "description": REASON_LABELS[key],
                "count": value,
            }
            for key, value in counts.items()
        )

    print(f"Reaction: {REACTION_NAMES[config.reaction]}")
    print(f"Rows read: {len(frame)}")
    print(f"Rows retained: {len(accepted)}")
    print(f"Rows excluded: {len(excluded)}")
    print(f"Filtered CSV: {config.output_path}")
    print(f"Excluded rows: {excluded_path}")
    print(f"Exclusion summary: {summary_path}")
    return len(frame), len(accepted), counts


def preprocess_phthalic_derivatives_csv(
    config: PhthalicDerivativePreprocessingConfig,
) -> tuple[int, int, Counter[str]]:
    """フタル酸誘導体用。複数成分またはカルボキシ基3個以上を除外。"""
    return _preprocess_acid_csv(config, benzoic=False)


def preprocess_benzoic_derivatives_csv(
    config: PhthalicDerivativePreprocessingConfig,
) -> tuple[int, int, Counter[str]]:
    """安息香酸誘導体用。複数成分またはカルボキシ基2個以上を除外。"""
    return _preprocess_acid_csv(config, benzoic=True)


def _preprocess_acid_csv(config: PhthalicDerivativePreprocessingConfig, *,
                         benzoic: bool) -> tuple[int, int, Counter[str]]:
    labels = ACID_DERIVATIVE_REASON_LABELS.copy()
    reason_key = "three_or_more_carboxyl_groups"
    if benzoic:
        del labels[reason_key]
        reason_key = "two_or_more_carboxyl_groups"
        labels[reason_key] = "カルボキシ基を2個以上含む"
    limit = 2 if benzoic else 3
    acid = "benzoic" if benzoic else "phthalic"
    pd, Chem, _, _ = _deps()
    frame = pd.read_csv(config.input_path, encoding="utf-8-sig")
    columns = {str(column).casefold(): str(column) for column in frame.columns}
    if "identifier" not in columns or "smiles" not in columns:
        raise ValueError("酸誘導体CSVにはIdentifier列とSMILES列が必要です")
    identifier_column = columns["identifier"]
    smiles_column = columns["smiles"]

    carboxyl_query = _compile(Chem, "[CX3](=[OX1])[O;H1,-1]")
    accepted: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    counts: Counter[str] = Counter({key: 0 for key in labels})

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
            if len(Chem.GetMolFrags(mol)) > 1:
                reason = "multiple_components"
            else:
                matches = mol.GetSubstructMatches(carboxyl_query, uniquify=True)
                carboxyl_carbons = {match[0] for match in matches}
                if len(carboxyl_carbons) >= limit:
                    reason = reason_key

        smiles = _output_smiles(Chem, mol, smiles, reason)
        if reason is None:
            accepted.append({"Identifier": identifier, "SMILES": smiles})
        else:
            counts[reason] += 1
            excluded.append({
                "Identifier": identifier,
                "SMILES": smiles,
                "exclusion_reason": reason,
                "reason_description": labels[reason],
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
        writer = csv.DictWriter(
            handle,
            fieldnames=["exclusion_reason", "description", "count"],
        )
        writer.writeheader()
        writer.writerows(
            {
                "exclusion_reason": key,
                "description": labels[key],
                "count": value,
            }
            for key, value in counts.items()
        )

    print(f"Preprocessing: {acid} acid derivatives")
    print(f"Rows read: {len(frame)}")
    print(f"Rows retained: {len(accepted)}")
    print(f"Rows excluded: {len(excluded)}")
    print(f"Filtered CSV: {config.output_path}")
    print(f"Excluded rows: {excluded_path}")
    print(f"Exclusion summary: {summary_path}")
    return len(frame), len(accepted), counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="反応タイプ名を指定し、相手化合物候補をSMARTSと一般条件で前処理します。"
    )
    parser.add_argument("--reaction", required=True, choices=tuple(REACTION_NAMES))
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

    preprocess_csv(PartnerPreprocessingConfig(
        reaction=args.reaction,
        input_path=args.input,
        output_path=args.output,
        max_molecular_weight=args.max_mw,
        random_seed=args.random_seed,
        check_3d=not args.skip_3d_check,
    ))


if __name__ == "__main__":
    main()
