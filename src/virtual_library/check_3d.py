"""RDKit 3D screening. CLI: python check_3d.py products.csv -o check_results --sdf
Notebook: from check_3d import run
          run("products.csv", "check_results", save_sdf=True)
https://www.rdkit.org/docs/source/rdkit.Chem.rdDistGeom.html
"""
import argparse
import csv
import math
from pathlib import Path
from contextlib import ExitStack
from collections import Counter

def embed(smiles, seed=42):
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom as dg
    s = (smiles or "").strip()
    if not s:
        return None, "empty_smiles", ""
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None or not mol.GetNumAtoms():
            return None, "invalid_smiles", ""
        if len(Chem.GetMolFrags(mol)) != 1:
            return None, "skipped_multifragment", "Only single-component products are screened"
        mol = Chem.AddHs(mol)
    except Exception as exc:
        return None, "preparation_error", str(exc)
    errors = []
    for i in range(3):
        try:
            p = dg.ETKDGv3()
            p.randomSeed = seed + i
            p.useRandomCoords = i > 0
            p.maxIterations = 50
            cid = dg.EmbedMolecule(mol, p)
            if cid < 0:
                errors.append("embedding returned -1")
                continue
            conf = mol.GetConformer(cid)
            if conf.Is3D() and all(math.isfinite(v) for xyz in conf.GetPositions() for v in xyz):
                return mol, "success", f"attempt={i+1}"
            errors.append("invalid coordinates")
        except Exception as exc:
            errors.append(str(exc))
    return None, "embedding_failed", " | ".join(errors)

def run(input_csv, output_dir=None, *, smiles_col=None, seed=42, save_sdf=False):
    import rdkit
    from rdkit import Chem
    if not 0 <= seed <= 2147483645:
        raise ValueError("seed must be between 0 and 2147483645")
    src = Path(input_csv)
    dest = Path(output_dir) if output_dir else src.parent / (src.stem + "_3d")
    counts = Counter()
    with ExitStack() as stack:
        reader = csv.DictReader(stack.enter_context(src.open(encoding="utf-8-sig", newline="")))
        fields = reader.fieldnames or []
        lookup = {key.strip().lower(): key for key in fields}
        col = smiles_col or lookup.get("product_smiles") or lookup.get("smiles")
        if col not in fields or len(set(fields)) != len(fields):
            raise ValueError(f"Check SMILES column and duplicate headers: {fields}")
        extra = ["source_row", "status_3d", "detail_3d"]
        if set(extra).intersection(fields):
            raise ValueError("Input already has screening columns. Use the original CSV.")
        dest.mkdir(parents=True, exist_ok=True)
        def writer(name, columns):
            fh = stack.enter_context((dest / name).open("x", newline="", encoding="utf-8-sig"))
            w = csv.DictWriter(fh, fieldnames=columns)
            w.writeheader()
            return w
        report = writer("results_3d.csv", fields + extra)
        passed = writer("passed_3d.csv", fields)
        failed = writer("failed_3d.csv", fields + extra)
        if save_sdf:
            path = dest / "structures_3d.sdf"
            fh = stack.enter_context(path.open("x", encoding="utf-8", newline=""))
            sdf = Chem.SDWriter(fh)
            stack.callback(sdf.close)
        print(f"RDKit {rdkit.__version__}, ETKDGv3, seed={seed}, column={col}")
        for n, row in enumerate(reader, 1):
            mol, status, detail = embed(row[col], seed)
            counts[status] += 1
            result = dict(row, source_row=n, status_3d=status, detail_3d=detail)
            report.writerow(result)
            if mol is None:
                failed.writerow(result)
            else:
                passed.writerow(row)
                if save_sdf:
                    mol.SetProp("_Name", f"row_{n}")
                    mol.SetProp("source_row", str(n))
                    mol.SetProp("input_smiles", row[col])
                    sdf.write(mol)
            if n % 500 == 0:
                print(n, dict(counts), flush=True)
    print(f"Total={sum(counts.values())}, {dict(counts)}, output={dest}")
    return dict(counts)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Screen a product CSV using RDKit ETKDGv3.")
    parser.add_argument("input_csv")
    parser.add_argument("-o", "--output-dir", help="Use a fresh directory for each run")
    parser.add_argument("--smiles-col")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sdf", dest="save_sdf", action="store_true")
    run(**vars(parser.parse_args()))
