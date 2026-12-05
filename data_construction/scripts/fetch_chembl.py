"""Drug knowledge for the perturbation pipeline from the ChEMBL REST API (politely: one request at a time, a pause
between requests, every response cached on disk).

    python -I scripts/fetch_chembl.py --config datasets/<name>.yaml \
        [--id-column chembl-ID] [--alias LABEL=NAME ...]
    (or --name N --h5ad FILE --column COL [--exclude control nan]: raw labels, stripped)

Per agent (the pert_id parts perturb.standard_obs makes from the adapter): the ChEMBL molecule (the id column if given, else an
exact pref_name / synonym match of the label, of the label without its parentheses, then of each name inside
them, each also without a trailing salt word; else a search hit whose name is equal up to case, spaces and
hyphens), its parent, the mechanisms of the parent in any salt form (mechanism_of_action and
action_type, verbatim) and every mechanism target's components (UniProt accession -> HGNC symbol). Writes
<data root>/downloads/chembl/<name>/: agent_targets.tsv (agent, gene, hgnc_id, target_chembl_id, target_pref_name,
target_type, action_type) and agent_descriptions.tsv (agent, description = the mechanism_of_action texts joined
by '; ', source, chembl_id, names = pref_name and synonyms joined by '|'), resolved.tsv, provenance.txt,
cache/. ChEMBL data: CC BY-SA 3.0. No LLM, no paraphrasing: database text is copied verbatim.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from vcbench import DATA_DIR  # noqa: E402
from vcbench import pools  # noqa: E402

API = "https://www.ebi.ac.uk/chembl/api/data"
PAUSE = 0.35
SALTS = r"\s+(hcl|2hcl|dihydrochloride|hydrochloride|mesylate|dimesylate|tosylate|ditosylate|citrate|phosphate|" \
        r"diphosphate|sodium|sodium salt|free base|maleate|fumarate|sulfate|tartrate|l-\(\+\)-tartaric acid|" \
        r"trihydrate|hydrate|acetate|bromide)$"


def get(path, cache, **params):
    url = f"{API}/{path}.json" + ("?" + urllib.parse.urlencode(params) if params else "")
    f = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + ".json")
    if os.path.exists(f):
        with open(f) as fh:
            return json.load(fh)
    for attempt in range(4):
        try:
            time.sleep(PAUSE)
            req = urllib.request.Request(url, headers={"User-Agent": "vc-benchmark/1.0 (academic; polite)",
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r)
            break
        except Exception as e:                       # noqa: BLE001 (network: retry, then give up loudly)
            if attempt == 3:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    with open(f, "w") as fh:
        json.dump({"url": url, **d} if isinstance(d, dict) else {"url": url, "data": d}, fh)
    return d


def candidates(label, aliases):
    """Names to try, in order: an explicit alias, the label, the label without parentheses, the names inside them;
    each also without a trailing salt word."""
    x = re.sub(r"\s+", " ", label.replace("?", " ")).strip()
    names = list(aliases.get(label, [])) + [x, re.sub(r"\s*\(.*\)\s*", " ", x).strip()]
    for inner in re.findall(r"\(([^)]*)\)", x):
        names += [p.strip() for p in inner.split(",")]
    out = []
    for n in names:
        for v in (n, re.sub(SALTS, "", n, flags=re.I).strip()):
            if v and v not in out and len(v) >= 3:
                out.append(v)
    return out


def resolve(label, chembl_id, cache, aliases):
    """(molecule record, how) for one label; (None, reason) if nothing matches exactly."""
    if isinstance(chembl_id, str) and chembl_id.startswith("CHEMBL"):
        return get(f"molecule/{chembl_id}", cache), "id column"
    for n in candidates(label, aliases):
        for key in ("pref_name__iexact", "molecule_synonyms__molecule_synonym__iexact"):
            hits = get("molecule", cache, **{key: n, "limit": 20})["molecules"]
            if hits:
                hits = sorted(hits, key=lambda m: (-(float(m.get("max_phase") or 0)), m["molecule_chembl_id"]))
                return hits[0], f"{key.split('__')[0]} = '{n}'"
    norm = lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower())                          # noqa: E731
    for n in candidates(label, aliases):     # then ChEMBL search hits whose name equals up to case / spaces / hyphens
        for m in get("molecule/search", cache, q=n, limit=10)["molecules"]:
            if norm(n) in {norm(m.get("pref_name"))} | {norm(x["molecule_synonym"]) for x in m.get("molecule_synonyms") or []}:
                return m, f"search '{n}' (name equal up to case, spaces, hyphens)"
    return None, "no name match"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name")
    ap.add_argument("--h5ad")
    ap.add_argument("--column")
    ap.add_argument("--id-column")
    ap.add_argument("--exclude", nargs="*", default=["control", "nan"])
    ap.add_argument("--alias", nargs="*", default=[], help="LABEL=NAME: try NAME first for LABEL")
    a = ap.parse_args()
    import anndata as ad
    from vcbench import perturb
    if a.config:                                  # agents exactly as the pipeline names them
        cfg = perturb.load_config(a.config)
        a.name, a.h5ad, a.column = cfg["name"], cfg["source"], "pert_id (adapter " + a.config + ")"
        raw = ad.read_h5ad(a.h5ad, backed="r").obs
        so = perturb.standard_obs(raw, cfg)[0]
        lab = so["pert_id"].where(~so["is_control"].to_numpy()).str.split("+").explode().dropna()
        idc = raw[a.id_column].astype(str).to_numpy() if a.id_column else None
        ids = pd.Series(idc[lab.index.to_numpy()] if idc is not None else [], dtype=object).groupby(
            lab.to_numpy() if idc is not None else []).first() if idc is not None else {}
        agents = sorted(set(lab))
    else:
        obs = ad.read_h5ad(a.h5ad, backed="r").obs
        lab = obs[a.column].astype(str).str.strip()
        ids = obs[a.id_column].astype(str).groupby(lab.to_numpy()).first() if a.id_column else {}
        agents = sorted(set(lab) - set(a.exclude))
    aliases = {}
    for x in a.alias:
        k, v = x.split("=", 1)
        aliases.setdefault(k, []).append(v)
    d = os.path.join(DATA_DIR, "downloads", "chembl", a.name)
    cache = os.path.join(d, "cache")
    os.makedirs(cache, exist_ok=True)
    status = get("status", cache)
    sym, uni, _ = pools.hgnc_maps()
    uni = pools.uniprot_fallback(uni)
    hsym = pd.read_csv(pools.KNOWLEDGE["hgnc"][0], sep="\t", dtype=str, usecols=["hgnc_id", "symbol"])
    symbol_of = dict(zip(hsym["hgnc_id"], hsym["symbol"]))
    T, D, Rz = [], [], []
    for x in agents:
        mol, how = resolve(x, ids.get(x) if len(ids) else None, cache, aliases)
        if mol is None:
            Rz.append({"agent": x, "chembl_id": None, "parent": None, "how": how, "n_mechanisms": 0})
            continue
        parent = (mol.get("molecule_hierarchy") or {}).get("parent_chembl_id") or mol["molecule_chembl_id"]
        mech = get("mechanism", cache, parent_molecule_chembl_id=parent, limit=100)["mechanisms"]   # any salt form
        if not mech:
            mech = get("mechanism", cache, molecule_chembl_id=mol["molecule_chembl_id"], limit=100)["mechanisms"]
        pm = mol if parent == mol["molecule_chembl_id"] else get(f"molecule/{parent}", cache)
        names = {x, pm.get("pref_name") or ""} | {s["molecule_synonym"] for m in (mol, pm)
                                                    for s in m.get("molecule_synonyms") or []}
        moa = []
        for m in sorted(mech, key=lambda m: (m.get("mechanism_of_action") or "", m.get("target_chembl_id") or "")):
            if m.get("mechanism_of_action") and m["mechanism_of_action"] not in moa:
                moa.append(m["mechanism_of_action"])
            if not m.get("target_chembl_id"):
                continue
            t = get(f"target/{m['target_chembl_id']}", cache)
            if t.get("organism") != "Homo sapiens":
                continue
            for c in t.get("target_components") or []:
                hid = sorted(uni.get(c.get("accession"), ()))
                gs = [s["component_synonym"] for s in c.get("target_component_synonyms") or []
                      if s.get("syn_type") == "GENE_SYMBOL"]
                hid = hid or sorted({sym[g] for g in gs if g in sym})
                for h in hid:
                    T.append({"agent": x, "gene": symbol_of.get(h, h), "hgnc_id": h, "target_chembl_id": t["target_chembl_id"],
                              "target_pref_name": t.get("pref_name"), "target_type": t.get("target_type"),
                              "action_type": m.get("action_type")})
        D.append({"agent": x, "description": "; ".join(moa) if moa else None,
                  "source": f"{status['chembl_db_version']} mechanism of {parent}" if moa else "none",
                  "chembl_id": parent, "names": "|".join(sorted(n for n in names if n))})
        Rz.append({"agent": x, "chembl_id": mol["molecule_chembl_id"], "parent": parent, "how": how,
                   "pref_name": pm.get("pref_name"), "n_mechanisms": len(mech)})
        print(f"{x}: {parent} {pm.get('pref_name')} ({how}); {len(mech)} mechanisms", flush=True)
    T = pd.DataFrame(T, columns=["agent", "gene", "hgnc_id", "target_chembl_id", "target_pref_name", "target_type",
                                 "action_type"]).drop_duplicates(["agent", "gene"])
    T.to_csv(os.path.join(d, "agent_targets.tsv"), sep="\t", index=False)
    pd.DataFrame(D).to_csv(os.path.join(d, "agent_descriptions.tsv"), sep="\t", index=False)
    Rz = pd.DataFrame(Rz)
    Rz.to_csv(os.path.join(d, "resolved.tsv"), sep="\t", index=False)
    with open(os.path.join(d, "provenance.txt"), "w") as f:
        f.write(f"Source: ChEMBL REST API {API} ({status['chembl_db_version']}, release {status['chembl_release_date']})\n"
                f"Licence: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/); attribution: ChEMBL, EMBL-EBI\n"
                f"Fetched: {datetime.datetime.now().isoformat(timespec='seconds')} by scripts/fetch_chembl.py "
                f"(one request at a time, {PAUSE} s pause, responses cached in cache/)\n"
                f"Agents: {len(agents)} labels of column '{a.column}' in {a.h5ad}; resolved {int(Rz['parent'].notna().sum())}; "
                f"with a mechanism {int((Rz['n_mechanisms'] > 0).sum())}; target genes {len(T)} rows\n"
                f"Rule: exact (case-insensitive) pref_name / synonym match, else a search hit whose name is equal up to case, spaces and hyphens; mechanisms of the parent compound (any salt form); texts verbatim.\n")
    print(f"done: {len(agents)} agents, {int(Rz['parent'].notna().sum())} resolved, {len(T)} target rows -> {d}")


if __name__ == "__main__":
    main()
