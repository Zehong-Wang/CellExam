"""Stage 5 of the perturbation pipeline: readout gene pools of the forward-readout family, frozen before any truth.

Rules: design/sop_readout_pools.md v0.1 with the v0.2 revision (§7b, coordinator 2026-11-09) and the fixes the
prototype (docs/proto_readout_pools.md §6) asked for. No LLM; no data of the perturbed unit itself.
  anchors   genetic: the target gene(s) (a combination: the union); drug: its ChEMBL mechanism targets; cytokine /
            ligand: the ligand gene and its receptors (adapter agents.targets: agent -> gene rows); else none.
  specific  expert knowledge around the anchors only, tiers in the fixed global order TIER_ORDER: Complex Portal
            co-members (smaller complex first), STRING experiments + database >= 700 (prior-corrected; higher first),
            CollecTRI targets only for anchors in the Lambert 2018 TF census (more references first), Reactome leaf
            (lowest-level), non-disease pathways with <= 50 genes (smaller first). A gene keeps its best tier; ties by
            the tier's evidence score, then the HGNC id. Filters BEFORE the cap: measured, control CP10k >= EXPR_FLOOR in
            the unit's context, not an anchor, not within +-100 kb of an anchor (CRISPRi / CRISPRa). Cap 25, no padding.
  global    per context: 10 stable genes (control CP10k >= STABLE_FLOOR; lowest |z| > 3 rate over the TRAIN units of
            split 0, both halves; ties by higher expression; < MIN_TRAIN_UNITS train units: lowest control CV) and
            10 random expressed genes (salted seed). A global gene in a unit's specific set counts once, as specific;
            one within +-100 kb of the unit's anchors is dropped for that unit (not replaced).
  freeze    the shuffled list per unit -> pools.parquet (0600: it names the target and the groups), the train rates,
            the anchor STRING links and the knowledge versions + sha256 -> <out>/prereg.json BEFORE truth.
Tier order: fixed for all datasets (no per-dataset tuning, SOP); qc_pools.json reports the change rate of every tier
on TRAIN / DEV units only (half B, split 0), the only data allowed to revisit the order.
"""
import datetime
import json
import os
import re

import numpy as np
import pandas as pd

from . import perturb, serialize
from .items import salted_seed, sha256_file
from .tasks import replogle as R

Z_THR, WINDOW, SPLIT, MIN_CELLS = 3.0, 100_000, 0, 10
EXPR_FLOOR, STABLE_FLOOR = 0.1, 1.0            # control CP10k (TP10k): any pool gene / stable genes (v0.2)
STRING_CHANNELS, STRING_MIN, STRING_PRIOR = ("experimental", "database"), 700, 0.041
REACTOME_MAX, REACTOME_DISEASE = 50, "R-HSA-1643685"
SPECIFIC_MAX, N_STABLE, N_RANDOM, MIN_TRAIN_UNITS = 25, 10, 10, 30
TIER_ORDER = ("complex", "string", "collectri", "reactome")   # v0.2 default, the same for every dataset
NEIGHBOUR_TYPES = ("CRISPRi", "CRISPRa")
DL = R.DOWNLOADS
KNOWLEDGE = {   # name -> (path, version, licence)
    "hgnc": (os.path.join(DL, "hgnc", "hgnc_complete_set.txt"), "HGNC complete set (2026-11-05)", "CC0 1.0"),
    "uniprot": (os.path.join(DL, "uniprot", "uniprot_human_reviewed_function.tsv.gz"),
                "UniProtKB/Swiss-Prot human 2026_04", "CC BY 4.0"),
    "complexportal": (os.path.join(DL, "complexportal", "9606.tsv"), "Complex Portal ComplexTAB 9606 (2026-10-17)",
                      "CC0"),
    "string_detailed": (os.path.join(DL, "string", "9606.protein.links.detailed.v12.0.txt.gz"), "STRING v12.0",
                        "CC BY 4.0"),
    "string_info": (os.path.join(DL, "string", "9606.protein.info.v12.0.txt.gz"), "STRING v12.0", "CC BY 4.0"),
    "collectri": (os.path.join(DL, "collectri", "CollecTRI_regulons.csv"), "CollecTRI v2.0 (Zenodo 8192729)",
                  "composite; selection only, never shown or redistributed"),
    "lambert_tfs": (os.path.join(DL, "lambert2018", "DatabaseExtract_v_1.01.csv"),
                    "Lambert et al. 2018 Cell 172:650, Human TFs v1.01", "not stated; selection only"),
    "reactome_gmt": (os.path.join(DL, "reactome", "ReactomePathways.gmt"), "Reactome current (v98, 2026-11-08)",
                     "CC0 1.0"),
    "reactome_relation": (os.path.join(DL, "reactome", "ReactomePathwaysRelation.txt"),
                          "Reactome current (2026-10-18)", "CC0 1.0"),
}
_UNIPROT_AC = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")


# ---- SOP §1: anchors --------------------------------------------------------------------------------

def anchors(pert_id, pert_type, agent_targets=None):
    """Anchor gene symbols of one perturbation (sorted; may be empty). agent_targets: agent -> gene symbols
    (drug: ChEMBL mechanism targets; cytokine / ligand: the ligand gene and the receptors, Guide to Pharmacology)."""
    parts = [p for p in str(pert_id).split("+") if p]
    if pert_type in perturb.GENETIC:
        return sorted(set(parts))
    return sorted({g for p in parts for g in (agent_targets or {}).get(p, ())}) if pert_type in perturb.AGENTS else []


def agent_targets(path):
    """agents.targets TSV (columns agent, gene) -> {agent: [genes]}; {} without a file."""
    if not path or not os.path.exists(path):
        return {}
    t = pd.read_csv(path, sep="\t", dtype=str).dropna(subset=["gene"])
    return {a: sorted(set(g["gene"])) for a, g in t.groupby("agent")}


def agent_targets_path(P, cfg):
    """Stage 4's knowledge/agent_targets.tsv (genes as the dataset names them, e.g. a mouse ortholog) if written,
    else the adapter's agents.targets."""
    p = os.path.join(P["out"], "knowledge", "agent_targets.tsv")
    return p if os.path.exists(p) else cfg["agents"]["targets"]


# ---- SOP §0: knowledge, keyed by HGNC id -------------------------------------------------------------

def hgnc_maps(path=None):
    """symbol -> HGNC id (approved, then unique previous symbols), UniProt accession -> {ids}, Ensembl -> id."""
    h = pd.read_csv(path or KNOWLEDGE["hgnc"][0], sep="\t", dtype=str,
                    usecols=["hgnc_id", "symbol", "prev_symbol", "uniprot_ids", "ensembl_gene_id"])
    sym = dict(zip(h["symbol"], h["hgnc_id"]))
    prev = {}
    for p, i in zip(h["prev_symbol"], h["hgnc_id"]):
        for x in str(p).split("|") if isinstance(p, str) else ():
            prev.setdefault(x.strip(), set()).add(i)
    sym.update({x: next(iter(s)) for x, s in prev.items() if x not in sym and len(s) == 1})
    uni = {}
    for u, i in zip(h["uniprot_ids"], h["hgnc_id"]):
        for a in str(u).split("|") if isinstance(u, str) else ():
            uni.setdefault(a.strip(), set()).add(i)
    ens = dict(zip(h["ensembl_gene_id"].dropna(), h.dropna(subset=["ensembl_gene_id"])["hgnc_id"]))
    return sym, uni, ens


def uniprot_fallback(uni, path=None):
    """Add UniProt's own HGNC cross-reference for accessions HGNC does not list."""
    up = pd.read_csv(path or KNOWLEDGE["uniprot"][0], sep="\t", dtype=str, usecols=["Entry", "HGNC"]).dropna()
    for a, x in up.itertuples(index=False):
        if a not in uni:
            ids = set(re.findall(r"HGNC:\d+", x))
            if ids:
                uni[a] = ids
    return uni


def read_complexes(uni, path=None):
    """Complex Portal: [(complex ac, name, frozenset of member HGNC ids)] from the expanded participant list."""
    t = pd.read_csv(path or KNOWLEDGE["complexportal"][0], sep="\t", dtype=str)
    out = []
    for ac, name, parts in t[["#Complex ac", "Recommended name", "Expanded participant list"]].itertuples(index=False):
        mem = set()
        for p in str(parts).split("|"):
            m = _UNIPROT_AC.match(p.strip())
            mem |= uni.get(m.group(1), set()) if m else set()
        if mem:
            out.append((ac, name, frozenset(mem)))
    return out


def lambert_tfs(sym, ens, path=None):
    """HGNC ids of the Lambert 2018 human TFs ('Is TF?' == Yes), by Ensembl id, else symbol."""
    t = pd.read_csv(path or KNOWLEDGE["lambert_tfs"][0], dtype=str)
    t = t[t["Is TF?"].str.strip() == "Yes"]
    return {ens.get(e) or sym.get(s) for e, s in zip(t["Ensembl ID"], t["HGNC symbol"])} - {None}


def read_collectri(sym, tfs, path=None):
    """CollecTRI: TF HGNC id (Lambert TFs only) -> [(target id, number of references)]."""
    c = pd.read_csv(path or KNOWLEDGE["collectri"][0])
    c["tf"], c["tg"] = c["source"].map(sym), c["target"].map(sym)
    c = c.dropna(subset=["tf", "tg"])
    c = c[c["tf"].isin(tfs)]
    c["n_refs"] = c["references"].fillna("").map(lambda s: len({x for x in s.split(";") if x}))
    return {tf: list(zip(g["tg"], g["n_refs"])) for tf, g in c.groupby("tf")}


def reactome_leaves(sym, gmt=None, relation=None, max_size=REACTOME_MAX):
    """Reactome human leaf pathways (no child pathway) outside the Disease branch with <= max_size genes:
    [(id, name, size, frozenset of HGNC ids)]; size = genes listed in the GMT line."""
    rel = pd.read_csv(relation or KNOWLEDGE["reactome_relation"][0], sep="\t", header=None, names=["parent", "child"])
    rel = rel[rel["parent"].str.startswith("R-HSA-")]
    kids = rel.groupby("parent")["child"].agg(list).to_dict()
    disease, todo = set(), [REACTOME_DISEASE]
    while todo:
        p = todo.pop()
        if p not in disease:
            disease.add(p)
            todo += kids.get(p, [])
    out = []
    with open(gmt or KNOWLEDGE["reactome_gmt"][0]) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            genes = set(p[2:])
            if p[1] in kids or p[1] in disease or len(genes) > max_size:
                continue
            out.append((p[1], p[0], len(genes), frozenset(sym[g] for g in genes if g in sym)))
    return out


def string_ed_score(sub):
    """STRING combined score of the given channel subscores (0-1000) with STRING's prior correction (p = 0.041)."""
    one_minus = np.ones(len(sub))
    for ch in sub.columns:
        s = np.maximum(sub[ch].to_numpy(float) / 1000, STRING_PRIOR)
        one_minus *= 1 - (s - STRING_PRIOR) / (1 - STRING_PRIOR)
    return np.floor(((1 - one_minus) * (1 - STRING_PRIOR) + STRING_PRIOR) * 1000 + 0.5).astype(int)


def read_string(sym, anchor_ids, detailed=None, info=None):
    """STRING links from the anchor proteins: DataFrame a, b (HGNC ids), score_ed (experiments + database,
    recomputed), combined (all channels as published; baselines only)."""
    inf = pd.read_csv(info or KNOWLEDGE["string_info"][0], sep="\t", usecols=[0, 1])
    p2h = {p: sym.get(n) for p, n in zip(inf.iloc[:, 0], inf.iloc[:, 1])}
    want = {p for p, h in p2h.items() if h in anchor_ids}
    parts = [ch[ch["protein1"].isin(want)] for ch in
             pd.read_csv(detailed or KNOWLEDGE["string_detailed"][0], sep=" ", chunksize=2_000_000)]
    L = pd.concat(parts)
    L = L.assign(score_ed=string_ed_score(L[list(STRING_CHANNELS)]), a=L["protein1"].map(p2h), b=L["protein2"].map(p2h))
    L = L.dropna(subset=["a", "b"])
    L = L[L["a"] != L["b"]]
    return L.groupby(["a", "b"], as_index=False)[["score_ed", "combined_score"]].max().rename(
        columns={"combined_score": "combined"})


def load_knowledge(anchor_ids):
    """Every tier source, keyed by HGNC id, for the given anchors."""
    sym, uni, ens = hgnc_maps()
    uni = uniprot_fallback(uni)
    tfs = lambert_tfs(sym, ens)
    cpx, pws = read_complexes(uni), reactome_leaves(sym)
    K = {"sym": sym, "tfs": tfs, "collectri": read_collectri(sym, tfs), "cpx_of": {}, "pw_of": {},
         "links": read_string(sym, set(anchor_ids))}
    for x in cpx:
        for m in x[2]:
            K["cpx_of"].setdefault(m, []).append(x)
    for x in pws:
        for m in x[3]:
            K["pw_of"].setdefault(m, []).append(x)
    K["string"] = {a: dict(zip(g["b"], g["score_ed"])) for a, g in K["links"].groupby("a")}
    K["counts"] = {"lambert_tfs": len(tfs), "collectri_tfs": len(K["collectri"]), "complexes": len(cpx),
                   "reactome_leaf_nondisease_le50": len(pws), "string_anchor_links": int(len(K["links"]))}
    return K


def knowledge_versions():
    return {k: {"path": p, "version": v, "licence": lic, "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
            for k, (p, v, lic) in KNOWLEDGE.items()}


def adapter_files(cfg):
    """The adapter's own knowledge tables (agents.targets / descriptions, e.g. ChEMBL; obs.pert_map), frozen with
    the pools: path, provenance first line, sha256."""
    out = {}
    for k, p in (("agents_targets", cfg["agents"]["targets"]), ("agents_descriptions", cfg["agents"]["descriptions"]),
                 ("pert_map", cfg["obs"]["pert_map"])):
        if p:
            prov = os.path.join(os.path.dirname(p), "provenance.txt")
            v = open(prov).readline().strip() if os.path.exists(prov) else "adapter file"
            out[k] = {"path": p, "version": v, "licence": "see provenance.txt" if os.path.exists(prov) else "-",
                      "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    return out


# ---- SOP §2-§3: the specific set ---------------------------------------------------------------------

def _hnum(h):
    m = re.search(r"\d+", str(h))
    return int(m.group(0)) if m else 10 ** 9


def tier_candidates(anchor_ids, K):
    """Every knowledge candidate of the anchors: {HGNC id: {tier, key, sources}}; a gene keeps its best (tier
    position, evidence key); keys sort ascending (sizes; negated scores / reference counts)."""
    cand, anc = {}, set(anchor_ids)

    def add(h, tier, key, detail):
        if h in anc:
            return
        r = cand.setdefault(h, {"tier": tier, "key": key, "sources": {}})
        r["sources"].setdefault(tier, detail)
        if (TIER_ORDER.index(tier), key) < (TIER_ORDER.index(r["tier"]), r["key"]):
            r["tier"], r["key"] = tier, key

    for a in sorted(anc):
        for ac, name, mem in K["cpx_of"].get(a, ()):
            for m in mem:
                add(m, "complex", len(mem), f"{ac} {name} ({len(mem)} genes)")
        for b, s in K["string"].get(a, {}).items():
            if s >= STRING_MIN:
                add(b, "string", -int(s), f"score {int(s)}")
        if a in K["tfs"]:
            for tg, nref in K["collectri"].get(a, ()):
                add(tg, "collectri", -int(nref), f"{int(nref)} refs")
        for pid, name, size, mem in K["pw_of"].get(a, ()):
            for m in mem:
                add(m, "reactome", size, f"{pid} {name} ({size} genes)")
    return cand


def specific_set(cand, gene_of, expressed, excluded, cap=SPECIFIC_MAX):
    """Filter (measured: in gene_of; expressed; not excluded), order by tier, evidence key, HGNC id, then cap.
    Returns (rows, counts of dropped candidates)."""
    keep, drop = [], {"not_measured": 0, "not_expressed": 0, "anchor_neighbour": 0}
    for h, r in cand.items():
        g = gene_of.get(h)
        if g is None:
            drop["not_measured"] += 1
        elif g in excluded:
            drop["anchor_neighbour"] += 1
        elif not expressed.get(g, False):
            drop["not_expressed"] += 1
        else:
            keep.append(h)
    keep.sort(key=lambda h: (TIER_ORDER.index(cand[h]["tier"]), cand[h]["key"], _hnum(h)))
    rows, per = [], {}
    for i, h in enumerate(keep[:cap]):
        r = cand[h]
        per[r["tier"]] = per.get(r["tier"], 0) + 1
        rows.append({"gene": gene_of[h], "hgnc_id": h, "group": "specific", "tier": TIER_ORDER.index(r["tier"]) + 1,
                     "evidence": r["tier"], "tier_rank": per[r["tier"]], "rank": i + 1,
                     "sources": ";".join(t for t in TIER_ORDER if t in r["sources"]),
                     "detail": " | ".join(f"{t}: {r['sources'][t]}" for t in TIER_ORDER if t in r["sources"])})
    return rows, {**drop, "n_candidates": len(cand), "n_after_filters": len(keep)}


# ---- SOP §4: the global set ----------------------------------------------------------------------------

def coords_frame(P):
    """GRCh38 chr / start / end of every readout gene and target (knowledge/genes.tsv)."""
    c = P["gene_table"][["chr", "start", "end"]].dropna()
    return c.assign(chr=c["chr"].astype(str), start=c["start"].astype(float), end=c["end"].astype(float))


def excluded_genes(anchor_genes, pert_type, coords):
    """Genes a unit's lists never show: its anchors and, for CRISPRi / CRISPRa, every gene within +-100 kb of an
    anchor with coordinates."""
    out = set(anchor_genes)
    if pert_type in NEIGHBOUR_TYPES:
        with_c = [g for g in anchor_genes if g in coords.index]
        if with_c:
            out |= serialize.neighbours(coords, with_c, WINDOW)
    return out


def control_expression(P):
    """Readout genes x control units: mean CP10k over all control cells of that context (ingest)."""
    cp = np.load(os.path.join(P["out"], "ingest", "ctrl_cp10k.npy"))
    names = [str(x) for x in np.load(os.path.join(P["out"], "ingest", "cells.npz"))["ctrl_units"]]
    cols = P["var"].set_index(P["var"]["symbol"].astype(str))["col"].reindex(P["genes"]).to_numpy()
    return pd.DataFrame(cp[:, cols].T, index=P["genes"], columns=names)


def z_rows(P, k, h, rows, chunk=400):
    """z (rows x readout genes, float32) of units `rows` in half h of split k (perturb.effects, in chunks)."""
    rows = np.asarray(rows, int)
    out = np.full((len(rows), len(P["genes"])), np.nan, np.float32)
    for s in range(0, len(rows), chunk):
        out[s:s + chunk] = perturb.effects(P, k, h, rows[s:s + chunk])["z"]
    return out


def unit_masks(P, units, excl):
    """Boolean (len(units) x genes): genes excluded for each unit (excl: unit -> set of genes)."""
    col = pd.Series(np.arange(len(P["genes"])), index=P["genes"])
    M = np.zeros((len(units), len(P["genes"])), bool)
    for i, u in enumerate(units):
        M[i, col.reindex(sorted(excl.get(u, ()))).dropna().astype(int).to_numpy()] = True
    return M


def train_rates(P, excl, ctrl):
    """Per readout gene: share of (train unit, half) pairs of split 0 with |z| > Z_THR among the train units of
    control unit `ctrl` (>= MIN_CELLS cells in that half; each unit's excluded genes left out). Returns (DataFrame
    rate / n_obs indexed by gene, number of train units with cells)."""
    ut = P["units"]
    tr = np.flatnonzero(((ut["kind"] == "perturbation") & (ut["split"] == "train") & (ut["ctrl"] == ctrl)).to_numpy())
    M = unit_masks(P, ut.index[tr], excl)
    hit, val, used = np.zeros(len(P["genes"])), np.zeros(len(P["genes"])), set()
    for h in (0, 1):
        z = z_rows(P, SPLIT, h, tr)
        n = np.asarray(P["half_n"][SPLIT, h])[tr]
        ok = (n >= MIN_CELLS)[:, None] & ~M & np.isfinite(z)
        hit += (ok & (np.abs(z) > Z_THR)).sum(0)
        val += ok.sum(0)
        used |= set(tr[n >= MIN_CELLS])
    return pd.DataFrame({"rate": hit / np.maximum(val, 1), "n_obs": val}, index=pd.Index(P["genes"], name="gene")), len(used)


def global_set(rate, expr, cv, n_train_units, seed):
    """10 stable genes (expr >= STABLE_FLOOR; lowest train rate, ties by higher expression; < MIN_TRAIN_UNITS train
    units: lowest control CV) + 10 random genes with expr >= EXPR_FLOOR (seeded draw). rate / expr / cv: Series."""
    e = pd.DataFrame({"rate": rate, "expr": expr, "cv": cv}).dropna(subset=["expr"])
    hi = e[e["expr"] >= STABLE_FLOOR]
    if n_train_units >= MIN_TRAIN_UNITS:
        rule = f"control CP10k >= {STABLE_FLOOR}; lowest train |z|>{Z_THR:g} rate (split 0, both halves); ties: higher CP10k"
        stable = hi.sort_values(["rate", "expr"], ascending=[True, False], kind="stable").index[:N_STABLE].tolist()
    else:
        rule = f"fallback (< {MIN_TRAIN_UNITS} train units): control CP10k >= {STABLE_FLOOR}; lowest control CV"
        stable = hi.sort_values(["cv", "expr"], ascending=[True, False], kind="stable").index[:N_STABLE].tolist()
    pool = sorted(set(e.index[e["expr"] >= EXPR_FLOOR]) - set(stable))
    pick = np.random.default_rng(seed).choice(len(pool), min(N_RANDOM, len(pool)), replace=False)
    return {"stable": stable, "random": [pool[i] for i in sorted(pick)], "stable_rule": rule}


# ---- the stage ------------------------------------------------------------------------------------------

def prereg_path(out):
    return os.path.join(out, "prereg.json")


def read_prereg(out):
    if not os.path.exists(prereg_path(out)):
        return {}
    with open(prereg_path(out)) as f:
        return json.load(f)


def write_prereg(out, d):
    with open(prereg_path(out), "w") as f:
        json.dump(d, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def check_frozen(out):
    """Raise if pools.parquet, train_rates.parquet, string_links.parquet or a knowledge file differs from its
    sha256 in prereg.json; returns the prereg dict."""
    pr = read_prereg(out)
    if "pools" not in pr:
        raise RuntimeError("no frozen pools in prereg.json: run stage 'pools' first")
    bad = [f for f, h in pr["pools"]["files_sha256"].items() if sha256_file(os.path.join(out, "pools", f)) != h]
    bad += [k for k, v in pr["pools"]["knowledge"].items() if sha256_file(v["path"]) != v["sha256"]]
    if bad:
        raise RuntimeError(f"sha256 mismatch, pools not as frozen: {bad}")
    return pr


def unit_anchors(P, cfg):
    """unit -> (anchor gene symbols, anchor HGNC ids) for every perturbation unit."""
    ut, gt = P["units"], P["gene_table"]
    at = agent_targets(agent_targets_path(P, cfg))
    hid = {**gt["hgnc_id"].dropna().to_dict(), **perturb.hgnc_of_targets(P["out"])}   # other species: the ortholog
    sym = None
    out = {}
    for u, p in zip(ut.index[ut["kind"] == "perturbation"], ut.loc[ut["kind"] == "perturbation", "pert_id"]):
        a = anchors(p, cfg["pert_type"], at)
        ids = [hid.get(g) for g in a]
        if any(i is None for i in ids) and cfg["species"] == "human":   # agents' genes may be outside the measured genes
            sym = sym or hgnc_maps()[0]
            ids = [i or sym.get(g) for g, i in zip(a, ids)]
        out[u] = (a, sorted({i for i in ids if i}))
    return out


def build(cfg, out, force=False):
    """Stage 5: pools.parquet, train_rates.parquet, string_links.parquet, qc_pools.json / .md; freezes the pools
    section of prereg.json (refuses once truth exists, unless force; the old freeze then goes to 'history')."""
    t0, d = datetime.datetime.now(), os.path.join(out, "pools")
    pr = read_prereg(out)
    if pr.get("truth_computed") and not force:
        raise RuntimeError("truth was computed from the frozen pools; rebuild only with force (build_perturb "
                           "--force-pools), which keeps the old freeze in prereg.json 'history'")
    os.makedirs(d, exist_ok=True)
    P = load(out)
    ut, name = P["units"], cfg["name"]
    anc = unit_anchors(P, cfg)
    K = load_knowledge({i for _, ids in anc.values() for i in ids})
    coords = coords_frame(P)
    excl = {u: excluded_genes(a, cfg["pert_type"], coords) for u, (a, _) in anc.items()}
    gt = P["gene_table"].reindex(P["genes"])
    gene_of = {}
    for g, h in zip(gt.index, gt["hgnc_id"]):
        if isinstance(h, str):
            gene_of.setdefault(h, g)
    expr = control_expression(P)
    G, rates = {}, []
    for c in expr.columns:
        ic = ut.index.get_loc(c)
        cv = pd.Series(np.sqrt(np.asarray(P["full_var"][ic], float)) / np.maximum(np.asarray(P["full_mean"][ic], float),
                                                                                   1e-9), index=P["genes"])
        rate, n_tr = train_rates(P, excl, c)
        G[c] = {**global_set(rate["rate"], expr[c], cv, n_tr, salted_seed("pools", name, c, "global_random")),
                "n_train_units": n_tr, "random_seed_recipe": f"items.salted_seed('pools', '{name}', '{c}', 'global_random')"}
        rates.append(rate.assign(ctrl=c).reset_index())
    rows, info = [], {}
    for u, (a, ids) in anc.items():
        c = ut.at[u, "ctrl"]
        ex = {g: bool(v >= EXPR_FLOOR) for g, v in expr[c].items()}
        spec, inf = specific_set(tier_candidates(ids, K), gene_of, ex, excl[u])
        have, glob, dropped = {r["gene"] for r in spec}, [], []
        for grp in ("stable", "random"):
            for g in G[c][grp]:
                if g in excl[u]:
                    dropped.append(g)
                elif g not in have:
                    glob.append({"gene": g, "hgnc_id": gt.at[g, "hgnc_id"], "group": grp, "tier": 0, "evidence": "global",
                                 "tier_rank": 0, "rank": 0, "sources": "", "detail": ""})
        lst = spec + glob
        order = np.random.default_rng(salted_seed("pools", name, u, "order")).permutation(len(lst))
        rows += [{"unit": u, "label": f"R{i + 1:02d}", "position": i + 1, **lst[j]} for i, j in enumerate(order)]
        info[u] = {**inf, "anchors": a, "anchor_ids": ids, "n_specific": len(spec), "n_listed": len(lst),
                   "global_dropped_near_anchor": dropped, "global_also_specific": sorted(have & set(G[c]["stable"] +
                                                                                              G[c]["random"]))}
    pools = pd.DataFrame(rows)
    pools["n_listed"] = pools["unit"].map(lambda u: info[u]["n_listed"])
    files = {"pools.parquet": pools, "train_rates.parquet": pd.concat(rates, ignore_index=True),
             "string_links.parquet": K["links"]}
    for f, df in files.items():
        p = os.path.join(d, f)
        if os.path.exists(p):
            os.chmod(p, 0o600)
        df.to_parquet(p, index=False)
    os.chmod(os.path.join(d, "pools.parquet"), 0o600)        # names the target and the groups: truth side
    with open(os.path.join(d, "pool_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    if pr.get("pools"):
        pr.setdefault("history", []).append({"superseded": datetime.datetime.now().isoformat(timespec="seconds"),
                                             "pools": pr["pools"], "truth_computed": pr.get("truth_computed")})
    pr.update({"dataset": name, "truth_computed": None, "filters": {}})
    pr["pools"] = {
        "frozen": datetime.datetime.now().isoformat(timespec="seconds"),
        "sop": "design/sop_readout_pools.md v0.1 + 7b v0.2 (coordinator, 2026-11-09)",
        "parameters": {"z_thr": Z_THR, "window_bp": WINDOW, "split": SPLIT, "min_cells_half": MIN_CELLS,
                       "expr_floor_tp10k": EXPR_FLOOR, "stable_floor_tp10k": STABLE_FLOOR,
                       "string_channels": STRING_CHANNELS, "string_min": STRING_MIN, "reactome_max": REACTOME_MAX,
                       "reactome": "leaf (no child pathway), not under R-HSA-1643685 Disease", "tier_order": TIER_ORDER,
                       "collectri": "only anchors in the Lambert 2018 TF census", "specific_max": SPECIFIC_MAX,
                       "n_stable": N_STABLE, "n_random": N_RANDOM, "min_train_units": MIN_TRAIN_UNITS,
                       "ties": "tier evidence key, then HGNC id", "order_seed": "items.salted_seed('pools', name, unit, "
                                                                               "'order')"},
        "global_sets": G, "knowledge": {**knowledge_versions(), **adapter_files(cfg)}, "knowledge_counts": K["counts"],
        "files_sha256": {f: sha256_file(os.path.join(d, f)) for f in files}}
    write_prereg(out, pr)
    name_priors(P).to_parquet(os.path.join(d, "priors.parquet"))
    qc = qc_pools(P, pools, info, excl)
    with open(os.path.join(d, "qc_pools.json"), "w") as f:
        json.dump(qc, f, indent=1, default=float)
    return perturb._meta(d, t0.timestamp(), {"n_units": len(anc), "n_rows": len(pools), **K["counts"],
                                              "specific_empty": qc["specific_size"]["all"]["empty"],
                                              "pools_sha256": pr["pools"]["files_sha256"]["pools.parquet"]})


def name_priors(P, g2p=None, chronos=None):
    """Name-only priors of every target gene (knowledge/genes.tsv rows with target): PubMed record count (NCBI
    gene2pubmed, human) and the mean DepMap 24Q2 Chronos effect over screened lines, by Entrez id. g2p / chronos:
    a Series GeneID -> count and a DataFrame lines x GeneID (tests); default: the downloads."""
    gt = P["gene_table"]
    t = gt[gt["target"].astype(bool)]
    key = t["entrez"].map(lambda x: str(int(x)) if pd.notna(x) else "-")
    if g2p is None:
        g2p = pd.concat(c.loc[c["#tax_id"] == 9606, "GeneID"] for c in pd.read_csv(
            R.resource("gene2pubmed"), sep="\t", usecols=[0, 1], chunksize=5_000_000)).astype(str).value_counts()
    if chronos is None:
        chronos = pd.read_csv(R.resource("chronos"), index_col=0)
        chronos.columns = chronos.columns.str.extract(r"\((\d+)\)$")[0].to_numpy()
    return pd.DataFrame({"entrez": key.to_numpy(), "pubmed": g2p.reindex(key.to_numpy()).fillna(0).to_numpy(float),
                         "chronos_mean": chronos.mean().reindex(key.to_numpy()).to_numpy(float)},
                        index=t.index.rename("gene"))


def load(out):
    """perturb.load plus the folder (P['out'])."""
    P = perturb.load(out)
    P["out"] = out
    return P


def ortholog_dropped(P):
    """SOP §6: readout genes of a non-human dataset without a one-to-one human ortholog (no knowledge key); 0 for
    human data."""
    if P["config"]["species"] == "human":
        return 0
    gt = P["gene_table"]
    return int(gt.loc[gt["readout"].astype(bool), "hgnc_id"].isna().sum())


def qc_pools(P, pools, info, excl):
    """SOP §6 before truth: specific-set sizes (by PubMed tertile when priors exist), empty / no-anchor shares,
    tier composition; and the change rate of each tier and group on TRAIN / DEV units only (half B, split 0)."""
    ut = P["units"]
    size = pd.Series({u: v["n_specific"] for u, v in info.items()})
    pri_p = os.path.join(P["out"], "pools", "priors.parquet")
    out = {"n_units": len(info), "no_anchor": int(sum(not v["anchor_ids"] for v in info.values())),
           "anchor_without_candidates": int(sum(bool(v["anchor_ids"]) and v["n_candidates"] == 0 for v in info.values())),
           "ortholog_dropped": ortholog_dropped(P), "global_dropped_near_anchor": int(sum(len(v["global_dropped_near_anchor"])
                                                                      for v in info.values())),
           "specific_size": {}}
    strata = {"all": size}
    if os.path.exists(pri_p):
        pri = pd.read_parquet(pri_p)
        pub = pd.Series(pri["pubmed"].reindex(ut.loc[size.index, "pert_id"]).to_numpy(), index=size.index)
        cuts = np.nanquantile(pub, [1 / 3, 2 / 3]) if pub.notna().any() else None
        if cuts is not None:
            t = np.where(pub <= cuts[0], 0, np.where(pub <= cuts[1], 1, 2))
            strata.update({f"pubmed_tertile{k}": size[t == k] for k in (0, 1, 2)})
            out["pubmed_cuts"] = cuts.tolist()
    for k, x in strata.items():
        out["specific_size"][k] = {"units": int(len(x)), "empty": int((x == 0).sum()),
                                   "q25_median_q75": np.quantile(x, [.25, .5, .75]).tolist() if len(x) else [],
                                   "mean": float(x.mean()) if len(x) else None, "at_cap": int((x == SPECIFIC_MAX).sum())}
    sp = pools[pools["group"] == "specific"]
    out["tier_mean_per_unit"] = (sp.groupby(["unit", "evidence"]).size().unstack(fill_value=0)
                                 .reindex(size.index[size > 0]).fillna(0).mean().to_dict())
    td = [u for u in pools["unit"].unique() if ut.at[u, "split"] in ("train", "dev")]
    rows = ut.index.get_indexer(td)
    n = np.asarray(P["half_n"][SPLIT, 1])[rows]
    ok_u = [u for u, m in zip(td, n >= MIN_CELLS) if m]
    if ok_u:
        z = z_rows(P, SPLIT, 1, ut.index.get_indexer(ok_u))
        col = pd.Series(np.arange(len(P["genes"])), index=P["genes"])
        X = pools[pools["unit"].isin(ok_u)].copy()
        ui = pd.Series(np.arange(len(ok_u)), index=ok_u)
        X["changed"] = np.abs(z[ui[X["unit"]].to_numpy(), col[X["gene"]].to_numpy()]) > Z_THR
        out["train_dev_change_rate"] = {
            "units": len(ok_u), "by_group": X.groupby("group")["changed"].mean().to_dict(),
            "by_tier": X.groupby("evidence")["changed"].agg(["mean", "size"]).to_dict("index"),
            "rule": "half B of split 0, |z| > 3, train + dev units only (report; the tier order stays fixed)"}
    return out
