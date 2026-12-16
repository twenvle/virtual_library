"""Chemspace v5 (JP) 在庫原料の選別。Python 3.10+ / pip install requests rdkit
Jupyter:
    from chemspace_filter import run
    run("partners.csv", "trial", max_usd=100, mmol=1.53, limit=5)
    run("partners.csv", "trial", max_usd=100, mmol=1.53)
CLI:
    python chemspace_filter.py partners.csv trial --max-usd 100 --mmol 1.53 --limit 5
入力はUTF-8 CSV。元の列を保持。出力先は原料ファイルごとに変更する。
api_key_file または --api-key-file にUTF-8の鍵ファイルを指定可能。SMILESのみ外部送信。
参考 https://api.chem-space.com/docs/  https://wiki.docking.org/index.php?title=Chemspace_API
"""
import argparse
import csv
import json
import math
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://api.chem-space.com"
FIELDS = "status required_mg vendor pack_mg packs total_usd purity shipsWithin csId vendorCode link checked_utc note".split()


def read_api_key(path):
    """UTF-8の1行を読み込む。相対パスはプロジェクト基準。"""
    if path is None or not str(path).strip():
        raise ValueError("APIキーのファイル名を指定してください")
    file = Path(path).expanduser()
    if not file.is_absolute():
        folder = Path(__file__).resolve().parent
        file = (folder.parent if folder.name == "scripts" else folder) / file
    try:
        value = file.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError:
        raise ValueError("APIキーのファイルをUTF-8で保存してください") from None
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ValueError("ファイルにはAPIキーだけを1行で記載してください")
    return value


class Client:
    def __init__(self, interval, api_key_file):
        self.session = requests.Session()
        self.key = read_api_key(api_key_file)
        self.token = None
        self.expiry = self.next_call = 0
        self.interval = interval

    def request(self, path, token, **kwargs):
        for attempt in range(4):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + self.interval
            try:
                r = self.session.request("POST" if kwargs else "GET", BASE + path,
                    headers={"Authorization": "Bearer " + token,
                             "Accept": "application/json"},
                    timeout=(10, 60), allow_redirects=False, **kwargs)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                wait = r.headers.get("Retry-After", "")
                time.sleep(max(2 ** attempt, int(wait) if wait.isdigit() else 0))
                continue
            if r.status_code != 200:
                raise requests.HTTPError(f"HTTP {r.status_code} {path}", response=r)
            return r.json()

    def search(self, smiles):
        rows = []
        seen = set()
        for page in range(1, 101):
            for retry in range(2):
                if time.monotonic() >= self.expiry:
                    auth = self.request("/auth/token", self.key.strip())
                    self.token = auth["access_token"]
                    self.expiry = time.monotonic() + max(1, int(auth.get("expires_in", 3600)) - 60)
                try:
                    data = self.request("/v5/search/exact", self.token, json={
                        "search": {"smiles": smiles, "shipToCountry": "JP"},
                        "categories": ["CSSB"], "count": 10, "page": page})
                    break
                except requests.HTTPError as exc:
                    if retry or exc.response.status_code != 401:
                        raise
                    self.expiry = 0
            # filtered はフィルター適用後の総件数と仮定。構造照合前の件数でページを管理。
            total = int(data["filtered"])
            items = data.get("items", [] if total == 0 else None)
            if not isinstance(items, list) or data.get("error") or total < 0:
                raise ValueError("Unexpected search response")
            signature = tuple(x["csId"] for x in items)
            if signature in seen:
                raise ValueError("Repeated page")
            seen.add(signature)
            rows.extend(items)
            if len(rows) == total:
                return rows
            if len(rows) > total:
                raise ValueError("Inconsistent filtered count")
            if not items:
                raise ValueError("Incomplete results")
        raise ValueError("Too many pages")


def exact_items(items, query):
    """別の塩・立体異性体・類似構造のオファーを混ぜない。"""
    from rdkit import Chem
    for item in items:
        if not item["csId"].startswith("CSSB") or item.get("matchType") != "ExactMatch":
            continue
        mol = Chem.MolFromSmiles(item.get("smiles") or "")
        if mol is not None and Chem.MolToSmiles(mol, isomericSmiles=True) == query:
            yield item


def positive(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise ValueError("Expected positive number")
    return n


def choose(items, need, budget, multi=False):
    """同一包装の複数購入はmulti=Trueのみ。混合包装・送料・純度補正は含めない。"""
    options = []
    uncertain = False
    for item in items:
        if not item.get("offers") or int(item.get("offerCount") or 0) > len(item["offers"]):
            uncertain = True
        for offer in item.get("offers") or []:
            if not offer.get("prices"):
                uncertain = True
            for p in offer.get("prices") or []:
                try:
                    unit = p["uom"].strip().lower()
                    mass = positive(p["pack"]) * {"mg":1, "g":1000, "kg":1e6,
                            "ug":.001, "µg":.001, "μg":.001}[unit]
                    k = max(1, math.ceil(need / mass - 1e-12))
                    if k > 1 and not multi:
                        continue
                    cost = round(positive(p["priceUsd"]) * k, 8)
                except (KeyError, ValueError, TypeError, AttributeError):
                    uncertain = True
                    continue
                options.append(dict(total_usd=cost, vendor=offer.get("vendorName"),
                    pack_mg=mass, packs=k, purity=offer.get("purity"),
                    shipsWithin=offer.get("leadTimeDays"), csId=item.get("csId"),
                    vendorCode=offer.get("vendorCode"), link=item.get("link")))
    if not items:
        return dict(status="no_match")
    if not options:
        return dict(status="unknown" if uncertain else "no_suitable_pack")
    best = min(options, key=lambda x: x["total_usd"])
    best["status"] = ("keep" if best["total_usd"] <= budget else
                      "unknown" if uncertain else "over_budget")
    if uncertain:
        best["note"] = "Some offers unavailable or unreadable"
    return best


def run(source, out, *, max_usd, mmol=None, mg=None, column="SMILES",
        multi=False, interval=2, cache_days=7, limit=None, api_key_file="config/chemspace_api_key.txt"):
    """limitは先頭行数。再実行でCSVを再作成。cache_days=0で再取得。"""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    if (mmol is None) == (mg is None):
        raise ValueError("mmol または mg のどちらか一方を指定してください")
    amount = positive(mg if mmol is None else mmol)
    budget = positive(max_usd)
    client = Client(positive(interval), api_key_file)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    start = time.time()
    if any(Path(source).resolve() == (out / f).resolve() for f in ("all.csv","selected.csv","review.csv")):
        raise ValueError("入力と出力を別にしてください")
    from contextlib import ExitStack, closing
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(out / "cssb_v5_JP.sqlite")))
        db.execute("CREATE TABLE IF NOT EXISTS cache(s TEXT PRIMARY KEY,t REAL,data TEXT)")
        reader = csv.DictReader(stack.enter_context(open(source, encoding="utf-8-sig", newline="")))
        cols = reader.fieldnames or []
        key = next((c for c in cols if c.strip().lower() == column.lower()), None)
        extra = ["cs_" + f for f in FIELDS]
        if not key or set(cols) & set(extra) or len(set(cols)) != len(cols):
            raise ValueError(f"CSV header: {cols}. Check SMILES column and duplicate names.")
        writers = {}
        for name in ("all","selected","review"):
            f = stack.enter_context(open(out / (name + ".csv"), "w", encoding="utf-8-sig", newline=""))
            writers[name] = csv.DictWriter(f, fieldnames=cols + extra)
            writers[name].writeheader()
        (out / "settings.json").write_text(json.dumps(dict(source=str(source), max_usd=budget,
            mmol=mmol, mg=mg, multi=multi, limit=limit, cache_days=cache_days,
            api="v5", shipToCountry="JP", category="CSSB", started_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding="utf8")
        failures = 0
        for i, row in enumerate(reader, 1):
            if limit is not None and i > limit:
                break
            raw = (row[key] or "").strip()
            mol = Chem.MolFromSmiles(raw) if raw else None
            result = dict(status="invalid_smiles")
            fatal = False
            if mol is not None and mol.GetNumAtoms():
                s = Chem.MolToSmiles(mol, isomericSmiles=True)
                need = amount if mmol is None else amount * Descriptors.MolWt(mol)
                result = dict(required_mg=round(need, 6))
                try:
                    hit = db.execute("SELECT t,data FROM cache WHERE s=?", (s,)).fetchone()
                    if hit and hit[0] >= start - cache_days * 86400:
                        t, items = hit[0], json.loads(hit[1])
                    else:
                        items = client.search(s)
                        t = time.time()
                        with db:
                            db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)",(s,t,json.dumps(items)))
                    matches = list(exact_items(items, s))
                    result.update(choose(matches, need, budget, multi))
                    if items and not matches:
                        result.update(status="review_match", note="No verified exact CSSB structure")
                    result["checked_utc"] = datetime.fromtimestamp(t, timezone.utc).isoformat()
                    failures = 0
                except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
                    code = getattr(getattr(exc, "response", None), "status_code", None)
                    detail = type(exc).__name__
                    if isinstance(exc, requests.HTTPError):
                        detail = str(exc)
                        if "/v5/search/exact" in detail:
                            try:
                                msg = str(exc.response.json().get("message", ""))[:200]
                                for secret in (client.key, client.token):
                                    if secret:
                                        msg = msg.replace(secret, "[redacted]")
                                detail += " " + msg
                            except (ValueError, AttributeError):
                                pass
                    result.update(status="api_error", note=detail)
                    failures += 1
                    fatal = code in (401,403,404,415,429) or failures >= 3
            status = result["status"]
            counts[status] += 1
            row.update({"cs_" + k:v for k,v in result.items()})
            writers["all"].writerow(row)
            if status == "keep":
                writers["selected"].writerow(row)
            elif status != "over_budget":
                writers["review"].writerow(row)
            if i % 100 == 0:
                print(i, dict(counts), flush=True)
            if fatal:
                raise RuntimeError(f"Stopped at row {i}: {result['note']}. Check API access and retry.")
    print(dict(counts))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chemspace CSSB price filter")
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--max-usd", type=float, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("mg", "mmol"):
        group.add_argument("--"+name, type=float)
    parser.add_argument("--api-key-file", default="config/chemspace_api_key.txt", help="UTF-8 text file containing the API key")
    parser.add_argument("--column", default="SMILES")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--cache-days", type=float, default=7)
    run(**vars(parser.parse_args()))
