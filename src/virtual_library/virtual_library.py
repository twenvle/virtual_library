"""Enumerate products for one reaction from acid-derivative and partner CSVs.

Both input CSVs may use either Identifier,SMILES or id,smiles column names.
The output has product_smiles and retains the input identifiers and SMILES.

Example:
    python virtual_library.py --reaction 1 --acid-input acid_derivatives.csv \
        --partner-input alcohols_filtered.csv --output products_r1.csv

Only reactions 1, 3 and 4 are included. Reaction 1 covers both aliphatic
alcohols and phenols as O-nucleophile partners. This script enumerates structural hypotheses;
it does not predict experimental feasibility or reaction conditions.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rdkit import Chem
from rdkit.Chem import AllChem


REACTIONS = {
    "1": (
        "aryl_F_alcohol_or_phenol_SNAr",
        "[c:1][F:2].[O;H1:3]-[#6;!$(C=O):4]>>[c:1][O:3]-[#6:4]",
    ),
    "3": (
        "aryl_Br_terminal_alkyne_Sonogashira",
        "[c:1][Br:2].[C:3]#[C;H1:4]>>[c:1][C:4]#[C:3]",
    ),
    "4": (
        "aryl_Br_aryl_boronate_Suzuki",
        "[c:1][Br:2].[c:3][B:4]([O])[O]>>[c:1][c:3]",
    ),
}


@dataclass(frozen=True)
class VirtualLibraryConfig:
    """反応条件・入力・出力をまとめる設定。"""

    reaction: str
    acid_input_path: Path | str
    partner_input_path: Path | str
    output_path: Path | str
    input_encoding: str = "utf-8-sig"
    output_encoding: str = "utf-8-sig"

    def __post_init__(self) -> None:
        if self.reaction not in REACTIONS:
            raise ValueError("reactionは'1', '3', '4'のいずれかにしてください")
        object.__setattr__(self, "acid_input_path", Path(self.acid_input_path))
        object.__setattr__(self, "partner_input_path", Path(self.partner_input_path))
        object.__setattr__(self, "output_path", Path(self.output_path))


@dataclass(frozen=True)
class VirtualLibraryResult:
    """ライブラリ生成結果の要約。"""

    config: VirtualLibraryConfig
    acid_count: int
    partner_count: int
    product_count: int


def _column_name(fieldnames: list[str] | None, requested: str) -> str | None:
    if not fieldnames:
        return None
    matches = [name for name in fieldnames if name.casefold() == requested.casefold()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate column: {requested}")
    return matches[0] if matches else None


def load_molecules(path: Path, encoding: str = "utf-8-sig") -> list[tuple[str, str, Chem.Mol]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    rows: list[tuple[str, str, Chem.Mol]] = []
    with path.open("r", newline="", encoding=encoding) as handle:
        reader = csv.DictReader(handle)
        identifier_col = _column_name(reader.fieldnames, "Identifier")
        if identifier_col is None:
            identifier_col = _column_name(reader.fieldnames, "id")
        if identifier_col is None:
            # Accept the legacy source-preprocessing output column, while all
            # newly produced preprocessing files use the requested Identifier.
            identifier_col = _column_name(reader.fieldnames, "cid")
        smiles_col = _column_name(reader.fieldnames, "SMILES")
        if smiles_col is None:
            smiles_col = _column_name(reader.fieldnames, "smiles")
        if identifier_col is None or smiles_col is None:
            raise ValueError(f"{path.name} must contain Identifier and SMILES columns")

        for line_number, row in enumerate(reader, start=2):
            identifier = (row.get(identifier_col) or "").strip()
            raw_smiles = (row.get(smiles_col) or "").strip()
            if not identifier or not raw_smiles:
                print(f"Skip {path.name}:{line_number}: missing Identifier or SMILES")
                continue
            mol = Chem.MolFromSmiles(raw_smiles)
            if mol is None:
                print(f"Skip {path.name}:{line_number}: invalid SMILES {raw_smiles}")
                continue
            rows.append((identifier, raw_smiles, mol))
    return rows


def product_smiles(reaction: AllChem.ChemicalReaction,
                   mol_a: Chem.Mol,
                   mol_b: Chem.Mol) -> Iterable[str]:
    """Yield unique sanitized products from all matching sites."""
    seen: set[str] = set()
    try:
        outcomes = reaction.RunReactants((mol_a, mol_b))
    except Exception as exc:
        print(f"Reaction application warning: {exc}")
        return

    for outcome in outcomes:
        for product in outcome:
            try:
                Chem.SanitizeMol(product)
                fragments = Chem.GetMolFrags(product, asMols=True, sanitizeFrags=True)
                if not fragments:
                    continue
                largest = max(fragments, key=lambda item: item.GetNumHeavyAtoms())
                smiles = Chem.MolToSmiles(largest, canonical=True, isomericSmiles=True)
                if smiles and smiles not in seen:
                    seen.add(smiles)
                    yield smiles
            except Exception:
                continue


def generate_library(config: VirtualLibraryConfig) -> VirtualLibraryResult:
    """設定を受け取り、反応1・3・4のうち1反応の生成物CSVを作成する。"""
    acid_rows = load_molecules(Path(config.acid_input_path), config.input_encoding)
    partner_rows = load_molecules(Path(config.partner_input_path), config.input_encoding)
    reaction_name, reaction_smarts = REACTIONS[config.reaction]
    reaction = AllChem.ReactionFromSmarts(reaction_smarts)
    if reaction is None:
        raise RuntimeError(f"Could not parse reaction SMARTS for reaction {config.reaction}")

    output_rows: list[dict[str, str]] = []
    deduplication_keys: set[tuple[str, str, str]] = set()
    for acid_id, acid_input, acid_mol in acid_rows:
        for partner_id, partner_input, partner_mol in partner_rows:
            for product in product_smiles(reaction, acid_mol, partner_mol):
                key = (acid_id, partner_id, product)
                if key in deduplication_keys:
                    continue
                deduplication_keys.add(key)
                output_rows.append({
                    "reaction": reaction_name,
                    "acid_id": acid_id,
                    "acid_input_smiles": acid_input,
                    "partner_id": partner_id,
                    "partner_input_smiles": partner_input,
                    "product_smiles": product,
                })

    output_path = Path(config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "reaction", "acid_id", "acid_input_smiles", "partner_id",
        "partner_input_smiles", "product_smiles",
    ]
    with output_path.open("w", newline="", encoding=config.output_encoding) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    result = VirtualLibraryResult(
        config=config,
        acid_count=len(acid_rows),
        partner_count=len(partner_rows),
        product_count=len(output_rows),
    )
    print(f"Reaction: {reaction_name}")
    print(f"Acid derivatives read: {result.acid_count}")
    print(f"Partners read: {result.partner_count}")
    print(f"Products written: {result.product_count}")
    print(f"Output: {output_path}")
    print("Products are structural hypotheses, not feasibility predictions.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enumerate virtual products for reaction 1, 3 or 4."
    )
    parser.add_argument("--reaction", choices=tuple(REACTIONS), required=True)
    parser.add_argument("--acid-input", type=Path, required=True)
    parser.add_argument("--partner-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = generate_library(VirtualLibraryConfig(
        reaction=args.reaction,
        acid_input_path=args.acid_input,
        partner_input_path=args.partner_input,
        output_path=args.output,
    ))


if __name__ == "__main__":
    main()
