"""Enumerate products for one named reaction from two reactant CSVs.

Available reaction keys are ``snar_o_arylation``, ``sonogashira``,
``suzuki_miyaura`` and ``heck``. SNAr O-arylation covers both aliphatic
alcohols and phenols; the former separate phenol pathway has been merged into
the same reaction. Heck enumeration assumes arylation at the terminal carbon
of one R–CH=CH2 group; alkene E/Z stereochemistry is left unspecified.
Input CSVs may use Identifier/SMILES, id/smiles, or legacy cid/SMILES columns.

Example:
    python create_create_virtual_library.py --reaction snar_o_arylation --acid-input acid_derivatives_filtered.csv \
        --partner-input oxygen_nucleophiles_filtered.csv --output products_snar_o_arylation.csv

This script enumerates structural hypotheses; it does not predict experimental
feasibility or reaction conditions. For each acid/partner pair, it repeatedly
uses the same partner molecule until no acid-side reaction handle remains, and
outputs the fully substituted products.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from rdkit import Chem
from rdkit.Chem import AllChem


REACTIONS = {
    "snar_o_arylation": (
        "SNAr_O_arylation_alcohol_or_phenol",
        (
            "[c:1][F:2].[O;H1:3]-[C;X4:4]>>[c:1][O:3]-[C:4]",
            "[c:1][F:2].[O;H1:3]-[c:4]>>[c:1][O:3]-[c:4]",
        ),
    ),
    "sonogashira": (
        "Sonogashira_coupling_terminal_alkyne",
        ("[c:1][Br:2].[C:3]#[C;H1:4]>>[c:1][C:4]#[C:3]",),
    ),
    "suzuki_miyaura": (
        "Suzuki_Miyaura_coupling_aryl_boronate",
        ("[c:1][Br:2].[c:3][B:4]([O])[O]>>[c:1][c:3]",),
    ),
    "heck": (
        "Heck_coupling_aryl_bromide_terminal_alkene",
        ("[c:1][Br:2].[C;H1:3]=[C;H2:4]>>[c:1][C:4]=[C:3]",),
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
            raise ValueError(f"reactionは次のいずれかにしてください: {', '.join(REACTIONS)}")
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


def _apply_reactions_once(
    reactions: Sequence[AllChem.ChemicalReaction],
    acid_mol: Chem.Mol,
    partner_mol: Chem.Mol,
) -> dict[str, Chem.Mol]:
    """Apply one coupling at any remaining acid-side reaction site."""
    products: dict[str, Chem.Mol] = {}
    for reaction in reactions:
        try:
            outcomes = reaction.RunReactants((acid_mol, partner_mol))
        except Exception as exc:
            print(f"Reaction application warning: {exc}")
            continue

        for outcome in outcomes:
            try:
                # The atom-mapped main product is normally the largest fragment;
                # discard detached leaving-group fragments before another round.
                fragments = []
                for product in outcome:
                    Chem.SanitizeMol(product)
                    fragments.extend(
                        Chem.GetMolFrags(product, asMols=True, sanitizeFrags=True)
                    )
                if not fragments:
                    continue
                largest = max(fragments, key=lambda item: item.GetNumHeavyAtoms())
                smiles = Chem.MolToSmiles(largest, canonical=True, isomericSmiles=True)
                if smiles:
                    product = Chem.MolFromSmiles(smiles)
                    if product is not None:
                        products[smiles] = product
            except Exception:
                continue
    return products


def product_smiles(
    reactions: Sequence[AllChem.ChemicalReaction],
    acid_mol: Chem.Mol,
    partner_mol: Chem.Mol,
) -> Iterable[str]:
    """Yield fully substituted products, reusing the same partner at each site."""
    initial_smiles = Chem.MolToSmiles(acid_mol, canonical=True, isomericSmiles=True)
    frontier: dict[str, Chem.Mol] = {initial_smiles: Chem.Mol(acid_mol)}
    completed: set[str] = set()

    while frontier:
        next_frontier: dict[str, Chem.Mol] = {}
        for current_smiles, current_mol in frontier.items():
            products = _apply_reactions_once(reactions, current_mol, partner_mol)
            products.pop(current_smiles, None)
            if not products:
                if current_smiles != initial_smiles:
                    completed.add(current_smiles)
            else:
                next_frontier.update(products)
        frontier = next_frontier

    yield from sorted(completed)


def generate_library(config: VirtualLibraryConfig) -> VirtualLibraryResult:
    """設定を受け取り、指定した1反応の生成物CSVを作成する。"""
    acid_rows = load_molecules(Path(config.acid_input_path), config.input_encoding)
    partner_rows = load_molecules(Path(config.partner_input_path), config.input_encoding)
    reaction_name, reaction_smarts_list = REACTIONS[config.reaction]
    reactions = [AllChem.ReactionFromSmarts(smarts) for smarts in reaction_smarts_list]
    if any(reaction is None for reaction in reactions):
        raise RuntimeError(f"Could not parse reaction SMARTS for {config.reaction}")

    output_rows: list[dict[str, str]] = []
    deduplication_keys: set[tuple[str, str, str]] = set()
    for acid_id, acid_input, acid_mol in acid_rows:
        for partner_id, partner_input, partner_mol in partner_rows:
            for product in product_smiles(reactions, acid_mol, partner_mol):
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
        description="Enumerate virtual products using a named reaction type."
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
