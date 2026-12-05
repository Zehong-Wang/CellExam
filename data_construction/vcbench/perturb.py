"""Perturbation pipeline, stages 1-4 (the backbone): any single-cell perturbation h5ad -> the standard intermediate
that benchmark prompts are made from. Stages 5-7 (pools.py, cards.py, package.py) read it with `load`.

A dataset is a short YAML adapter (datasets/<name>.yaml; keys and defaults in DEFAULTS); scripts/build_perturb.py
runs the stages. Each stage reads the files of the stages before it under `out` and writes its own folder:
  1. ingest     obs.parquet (standard obs), var.csv (current HGNC symbols, readout flag), renamed.csv, targets.csv,
                qc.csv (cells, guides, batches and on-target ratio per unit and target), cells.npz, ctrl_cp10k.npy
  2. units      units.csv (perturbation x context [x time] [x dose], controls, nulls; train / dev / test keyed on
                the HGNC id), split_moves.csv, cells.npz (G3 halves, labels after the null units, balanced cells)
  3. summary    per (split, half, unit) and per unit: moments of log1p CP10k over the readout genes; control CP10k,
                on-target ratio and cells per batch per (split, half); scalars.csv; noise.npz; ctrl_cells.npy
  3b. linear    the same cell groups of split 0 (and all cells): moments of CP10k itself (TP10k, no log), the
                forward-readout fold-change truth (fold_change; design/forward_readout_format.md)
  4. knowledge  genes.tsv (Alliance description, GRCh38 coordinates; other species: their own ids, descriptions and
                coordinates, one-to-one human orthologs as the knowledge key), agents.tsv, agent_targets.tsv

obs.parquet, one row per source cell: cell, pert_id (targets or agents joined by '+', sorted; genetic targets as
current HGNC symbols; 'control'; None = no label), is_control, pert_source, context ('' if none), batch ('0' if none),
dose, time, guide_id, replicate, unit, ctrl_unit (unit_names), lib (counts over all var genes), umi, mito (fraction).
Values are log1p(counts / lib * 1e4); a pseudobulk is the mean over cells, var the per-cell variance (ddof 0), frac
the share of cells with count > 0 (as replogle.build_cache). `effects` contrasts a unit with the control unit of its
context (and time) in the same half of the same split by replogle.contrast (CONTRAST_VERSION).
"""
import datetime
import json
import os
import re
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA_DIR, data, describe, splits
from .controls import stable_seed
from .items import salted_seed
from .tasks import replogle as R
from .tasks.M1 import CC_G2M, CC_S

PIPELINE_DIR = os.path.join(DATA_DIR, "pipeline")
CONTROL, NULL = "control", "null"
GENETIC = ("CRISPRi", "CRISPRa", "KO", "ORF", "deletion")     # deletion: whole-gene deletion strains (yeast)
AGENTS = ("drug", "cytokine", "ligand")                         # ligand: non-protein receptor agonists (LPS, poly(I:C))
NOISE_SIZES = (10, 14, 20, 28, 40, 57, 80, 113, 160, 226, 320, 452, 640, 905, 1280, 1810, 2560)
NOISE_DRAWS, NOISE_THRESHOLDS, NOISE_KMAX = 100, (2.0, 3.0, 4.0, 5.0), 50
Z_CHANGED = 3.0                # scalars.csv n_changed: genes with |z| above this
DESCRIPTION_FILES = {"human": ("alliance", "GENE-DESCRIPTION-JSON_HUMAN_9.2.0.json.gz")}   # species -> downloads/
# Other species (SOP §1): own gene ids, descriptions and coordinates; human one-to-one orthologs only as the knowledge
# key. species -> (Alliance taxon, Alliance 9.2.0 description file, Ensembl 112 GTF); rabbit / pig are not in the
# Alliance: orthologs from Ensembl Compara (COMPARA). Downloads: alliance_species/, ensembl_gtf_species/, ensembl_compara/.
SPECIES = {"mouse": ("NCBITaxon:10090", "GENE-DESCRIPTION-JSON_MGI_105.json.gz", "Mus_musculus.GRCm39.112.gtf.gz"),
           "rat": ("NCBITaxon:10116", "GENE-DESCRIPTION-JSON_RGD_105.json.gz", "Rattus_norvegicus.mRatBN7.2.112.gtf.gz"),
           "yeast": ("NCBITaxon:559292", "GENE-DESCRIPTION-JSON_SGD_104.json.gz",
                     "Saccharomyces_cerevisiae.R64-1-1.112.gtf.gz"),
           "zebrafish": ("NCBITaxon:7955", "GENE-DESCRIPTION-JSON_ZFIN_105.json.gz", None),
           "fly": ("NCBITaxon:7227", "GENE-DESCRIPTION-JSON_FB_105.json.gz", None),
           "worm": ("NCBITaxon:6239", "GENE-DESCRIPTION-JSON_WB_104.json.gz", None),
           "rabbit": (None, None, "Oryctolagus_cuniculus.OryCun2.0.112.gtf.gz"),
           "pig": (None, None, "Sus_scrofa.Sscrofa11.1.112.gtf.gz")}
COMPARA = {"rabbit": "ocuniculus_human_orthologs_112.tsv", "pig": "sscrofa_human_orthologs_112.tsv"}
ORTHOLOGY_FILE = "ORTHOLOGY-ALLIANCE_COMBINED_13.tsv.gz"
HUMAN_TAXON = "NCBITaxon:9606"
# Adapter keys. obs: source columns (context / batch may be a list, joined by '/'); is_control: {column, equals: value
# or list} or {column, regex}; combo_sep: separator of combined targets in pert_id; umi / mito: obs columns (None =
# from X), mito_scale turns mito into a fraction. var.coords: [chr, start, end] columns with GRCh38 coordinates.
# design.halves: 'blocks' deals whole batches, shared by all units (needs enough batches for 5 distinct splits);
# 'strata' deals cells within each batch. nulls: G14 null units carved from the controls in every split and half.
# min_cell_frac: readout genes have count > 0 in at least this share of cells. seed_key: seed namespace (= name).
# readout.library / delivery: card text (what the library targets; how the perturbation was delivered);
# readout.context_cards: context value -> key of factcards/cell_lines.json (default: the context itself if a key).
# design.transfer_from: other pipeline datasets whose measured responses are the raw-transfer classical baseline.
# agents.targets / descriptions: TSV files (agent, gene) and (agent, description, source[, names]) for drugs /
# cytokines (scripts/fetch_chembl.py writes both for drugs).
# Row and label rules (applied in this order): obs.derive {new column: {from: column | 'index' | [columns], regex:
# one capture group, map: {value: new}}} (first present source per cell); obs.keep: [{column, equals | regex | min |
# max}] (all must hold, other cells get no unit); obs.na_values: labels read as missing; obs.pert_map: TSV (label,
# targets: '+'-joined or 'control'); obs.pert_regex: one capture group applied to every label part (guide -> gene).
# is_control may be a list of rules (any). obs.control_match: column(s) within which controls are matched (plate,
# well, experiment): a unit is compared with the control cells of its control unit in the same values.
# readout.control_text: what the controls are (card text; default by pert_type); context_labels: context value ->
# condition text added to the cells line; forbidden: extra G5 terms; dose_unit / time_unit / match_unit: card text.
# licence: data licence (DATASET_CARD). species other than human: symbols are kept as given (no HGNC mapping).
# design.controls_by_time false: controls are one unit per context whatever their time (e.g. only unstimulated 0 h
# controls for a 2 / 4 / 6 h time course); time stays a dimension of the perturbation units.
DEFAULTS = {
    "name": None, "source": None, "layer": None, "species": "human", "pert_type": None, "seed_key": None,
    "licence": None,
    "obs": {"pert_id": None, "pert_ensembl": None, "combo_sep": None, "is_control": None, "batch": None,
            "context": None, "guide_id": None, "dose": None, "time": None, "replicate": None,
            "umi": None, "mito": None, "mito_scale": 1.0, "derive": None, "keep": None, "na_values": ["nan"],
            "pert_map": None, "pert_regex": None, "control_match": None},
    "var": {"symbol": "index", "ensembl": None, "coords": None},
    "readout": {"assay": None, "days_after_perturbation": None, "genes": None, "batch_unit": "batch",
                "library": None, "delivery": None, "context_cards": None, "context_labels": None,
                "control_text": None, "forbidden": None, "dose_unit": None, "time_unit": None, "match_unit": None},
    "design": {"n_splits": 5, "halves": "blocks", "nulls": 0, "null_size": "auto", "min_cell_frac": 0.0,
               "cell_cycle": True, "transfer_from": None, "controls_by_time": True},
    "agents": {"targets": None, "descriptions": None},
}
FULL_TEXT = 10 ** 6            # describe.truncate word cap that keeps the whole Alliance text (user, 2026-11-09)


def make_config(raw):
    """Adapter dict -> config with the defaults filled in; unknown keys or a missing required key raise."""
    cfg = {k: {**v, **(raw.get(k) or {})} if isinstance(v, dict) else raw.get(k, v) for k, v in DEFAULTS.items()}
    bad = [k for k in raw if k not in DEFAULTS] + [f"{k}.{x}" for k, v in DEFAULTS.items() if isinstance(v, dict)
                                                   for x in raw.get(k) or {} if x not in v]
    if bad or not (cfg["name"] and cfg["source"] and cfg["obs"]["pert_id"] and cfg["obs"]["is_control"]) \
            or cfg["pert_type"] not in GENETIC + AGENTS or cfg["design"]["halves"] not in ("blocks", "strata"):
        raise ValueError(f"bad adapter: unknown keys {bad}; name, source, obs.pert_id, obs.is_control, pert_type in "
                         f"{GENETIC + AGENTS} and design.halves in (blocks, strata) are required")
    cfg["seed_key"] = cfg["seed_key"] or cfg["name"]
    return cfg


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = make_config(yaml.safe_load(f))
    for d, k in ((cfg, "source"), (cfg["agents"], "targets"), (cfg["agents"], "descriptions")):
        if d[k] and not os.path.isabs(d[k]):          # file paths in the yaml are relative to the data root
            d[k] = os.path.join(DATA_DIR, d[k])
    return cfg


def out_dir(cfg, out=None):
    return out or os.path.join(PIPELINE_DIR, cfg["name"])


# ---- stage 1: ingest -----------------------------------------------------------------------------------------

def read_hgnc(path=None):
    """HGNC complete set (downloads/hgnc)."""
    return pd.read_csv(path or R.resource("hgnc"), sep="\t", dtype=str, keep_default_na=False, na_values=[""],
                       usecols=["hgnc_id", "symbol", "name", "alias_symbol", "prev_symbol", "prev_name", "entrez_id",
                                "ensembl_gene_id", "locus_group"])


def current_symbols(symbols, ensembl=None, hgnc=None, ensembl_first=True):
    """Current HGNC symbol of each (symbol, Ensembl id), by the first rule that applies: the HGNC entry of the
    Ensembl id; the symbol itself if approved; the one entry with it as a previous symbol; the one entry with it as an
    alias; else unchanged. ensembl_first=False tries the Ensembl id last: for perturbation targets the symbol is what
    was targeted (Replogle's HSPA14 guides carry ENSG00000284024, now MSANTD7), for measured genes the id is the
    feature. One row per input: source, ensembl_id, symbol, hgnc_id, how ('approved' = current and unchanged;
    'ensembl' / 'previous' / 'alias' = renamed; 'unmapped')."""
    h = read_hgnc() if hgnc is None else hgnc

    def unique(col):
        d = {}
        for v, i in zip(h[col], h["hgnc_id"]):
            for x in v.split("|") if isinstance(v, str) else []:
                d.setdefault(x.strip(), set()).add(i)
        return {x: s.pop() for x, s in d.items() if len(s) == 1}

    approved, symbol_of = dict(zip(h["symbol"], h["hgnc_id"])), dict(zip(h["hgnc_id"], h["symbol"]))
    by_ens, prev, alias = unique("ensembl_gene_id"), unique("prev_symbol"), unique("alias_symbol")
    rows = []
    for s, e in zip(map(str, symbols), ensembl or [None] * len(symbols)):
        e = e.split(".")[0] if isinstance(e, str) and e.startswith("ENS") else None
        rules = [(approved, s, "approved"), (prev, s, "previous"), (alias, s, "alias")]
        rules = [(by_ens, e, "ensembl")] + rules if ensembl_first else rules + [(by_ens, e, "ensembl")]
        hid, how = next(((d[x], how) for d, x, how in rules if x in d), (None, "unmapped"))
        new = symbol_of[hid] if hid else s
        rows.append((s, e, new, hid, "approved" if hid and new == s else how))
    return pd.DataFrame(rows, columns=["source", "ensembl_id", "symbol", "hgnc_id", "how"])


def unique_symbols(t):
    """Of rows renamed onto one symbol, the row already called so (else the first) keeps it; the others keep their
    source name and lose the HGNC id (how 'collision')."""
    t = t.copy()
    for _ in range(3):
        lose = t["symbol"].iloc[np.argsort((t["symbol"] != t["source"]).to_numpy(), kind="stable")].duplicated()
        lose = lose.index[lose.to_numpy()]
        if not len(lose):
            return t
        t.loc[lose, "symbol"], t.loc[lose, "hgnc_id"], t.loc[lose, "how"] = t.loc[lose, "source"], None, "collision"
    raise ValueError("var symbols are not unique")


def rule_mask(obs, rule):
    """Cells satisfying one adapter rule {column, equals: value or list | regex | min / max (numeric)}."""
    s = obs[rule["column"]]
    if "min" in rule or "max" in rule:
        v = pd.to_numeric(s, errors="coerce")
        return ((v >= rule.get("min", -np.inf)) & (v <= rule.get("max", np.inf))).to_numpy(bool)
    s = s.astype(str)
    if "regex" in rule:
        return s.str.fullmatch(rule["regex"]).to_numpy(bool)
    return s.isin([str(v) for v in (rule["equals"] if isinstance(rule["equals"], list) else [rule["equals"]])]).to_numpy()


def control_mask(obs, rule):
    """is_control: one rule, or a list of rules of which any marks a control cell."""
    return np.any([rule_mask(obs, r) for r in (rule if isinstance(rule, list) else [rule])], axis=0)


def derive_columns(obs, spec):
    """obs.derive: new columns {name: {from: column | 'index' | [columns], regex, map}}; per cell the first source
    that is present after the regex (one capture group; no match = missing) and the map (unmapped values kept)."""
    obs = obs.copy()
    for name, d in (spec or {}).items():
        out = pd.Series(None, index=obs.index, dtype=object)
        for c in [d["from"]] if isinstance(d["from"], str) else d["from"]:
            s = pd.Series(obs.index.astype(str), index=obs.index) if c == "index" else \
                obs[c].astype(str).where(obs[c].notna(), None)
            if d.get("regex"):
                s = s.astype(object).where(s.notna(), "").str.extract(d["regex"], expand=False)
            m = {str(k): v for k, v in (d.get("map") or {}).items()}
            s = s.map(lambda x: m.get(x, x) if isinstance(x, str) else None).astype(object)
            out = out.where(out.notna(), s)
        obs[name] = out
    return obs


def _text(obs, spec, default=None, na=("nan",)):
    """obs column(s) as str per cell (several joined by '/'; missing or an na value -> None); no column -> default."""
    if not spec:
        return pd.Series(default, index=obs.index, dtype=object)
    out = None
    for c in [spec] if isinstance(spec, str) else spec:
        x = obs[c].astype(str)
        x = x.where(obs[c].notna() & ~x.isin(list(na or ())), None).astype(object)
        out = x if out is None else (out + "/" + x).where(out.notna() & x.notna(), None)
    return out


def read_pert_map(path):
    """obs.pert_map TSV (label, targets) -> {label: targets}; {} without a file."""
    if not path:
        return {}
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return dict(zip(t["label"], t["targets"]))


def as_given(symbols, ensembl=None):
    """current_symbols for a species without an HGNC table: every symbol kept, no id (how 'unmapped')."""
    return pd.DataFrame({"source": list(map(str, symbols)), "ensembl_id": ensembl or [None] * len(symbols),
                         "symbol": list(map(str, symbols)), "hgnc_id": None, "how": "unmapped"})


def unit_names(obs, by_time=True):
    """Unit and control unit per cell: pert_id, then context and time when the dataset has several, then the dose
    of a non-control cell, joined by '|' ('TAF1', 'drugA|A549|100'); controls are one unit per context and time
    ('control', 'control|A549'), or per context only when by_time is False (design.controls_by_time). None where
    pert_id is None."""
    cols = [(c, obs[c].to_numpy(object)) for c in ("context", "time") if obs[c].nunique() > 1]
    dose, ctrl = obs["dose"].to_numpy(float), obs["is_control"].to_numpy(bool)
    unit, cu = [], []
    for i, p in enumerate(obs["pert_id"].to_numpy(object)):
        rest = [str(v[i]) for _, v in cols]
        crest = [str(v[i]) for c, v in cols if by_time or c != "time"]
        cu.append(None if p is None else "|".join([CONTROL] + crest))
        unit.append(None if p is None else "|".join([CONTROL] + crest) if ctrl[i] else
                    "|".join([p] + rest + ([f"{dose[i]:g}"] if dose[i] == dose[i] else [])))
    return np.array(unit, dtype=object), np.array(cu, dtype=object)


def standard_obs(obs, cfg, hgnc=None):
    """Source obs -> standard obs (without the count columns) and, for genetic data, the target table (source
    symbol, Ensembl id, current symbol, hgnc_id, how)."""
    o, na = cfg["obs"], cfg["obs"]["na_values"]
    obs = derive_columns(obs, o["derive"])
    keep = np.all([rule_mask(obs, r) for r in o["keep"]], axis=0) if o["keep"] else np.ones(len(obs), bool)
    src = _text(obs, o["pert_id"], na=na).to_numpy(object)
    pm = read_pert_map(o["pert_map"])
    lab = np.array([pm.get(x, x) if x is not None and k else None for x, k in zip(src, keep)], dtype=object)
    ctrl = (control_mask(obs, o["is_control"]) | np.array([bool(pm) and x == CONTROL for x in lab])) & keep
    ens = _text(obs, o["pert_ensembl"], na=na).groupby(lab).first() if o["pert_ensembl"] else {}
    rx = re.compile(o["pert_regex"]) if o["pert_regex"] else None
    one = lambda t: (rx.fullmatch(t).group(1) if rx and rx.fullmatch(t) else t)                    # noqa: E731
    parts = lambda x: [one(t.strip()) for t in (x.split(o["combo_sep"]) if o["combo_sep"] else [x]) if t.strip()]  # noqa
    tl = {}
    for x in sorted({x for x in lab[~ctrl] if x is not None}):
        t, e = parts(x), parts(ens.get(x)) if isinstance(ens.get(x), str) else []
        tl[x] = list(zip(t, e if len(e) == len(t) else [None] * len(t)))
    tab = None
    if cfg["pert_type"] in GENETIC:
        pairs = sorted({p for v in tl.values() for p in v}, key=lambda p: (p[0], str(p[1])))
        tab = current_symbols([p[0] for p in pairs], [p[1] for p in pairs], hgnc, ensembl_first=False) \
            if cfg["species"] == "human" else as_given([p[0] for p in pairs], [p[1] for p in pairs])
        new = dict(zip(pairs, tab["symbol"]))
        pid = {x: "+".join(sorted({new[p] for p in v})) for x, v in tl.items()}
    else:
        bad = sorted({t for v in tl.values() for t, _ in v if "+" in t})
        if bad:
            raise ValueError(f"agent names may not contain '+' (the combination separator): {bad[:5]}; rename them "
                             "with obs.derive")
        pid = {x: "+".join(sorted({t for t, _ in v})) for x, v in tl.items()}
    df = pd.DataFrame({"cell": obs.index.astype(str),
                       "pert_id": [CONTROL if c else pid.get(x) or None for x, c in zip(lab, ctrl)],
                       "is_control": ctrl, "pert_source": src,
                       **{c: _text(obs, o[c], d, na).to_numpy(object) for c, d in (("context", ""), ("batch", "0"),
                          ("time", None), ("guide_id", None), ("replicate", None), ("control_match", "0"))},
                       "dose": pd.to_numeric(obs[o["dose"]], errors="coerce").to_numpy(float) if o["dose"] else np.nan})
    df = df.rename(columns={"control_match": "match"})
    df["unit"], df["ctrl_unit"] = unit_names(df, cfg["design"]["controls_by_time"])
    return df, tab


def _chunk(X):
    return 2048 if getattr(X, "format", None) == "csc" else 8192      # columns of CSC, else rows (data._blocks)


def ingest(cfg, out, hgnc=None):
    """Stage 1: standard obs and var, renamed symbols, QC table; X is read in blocks by vcbench.data (four passes)."""
    t0, d = time.time(), os.path.join(out, "ingest")
    os.makedirs(d, exist_ok=True)
    hg, L, o, v = read_hgnc() if hgnc is None else hgnc, cfg["layer"], cfg["obs"], cfg["var"]
    a = data.open_h5ad(cfg["source"])
    ch = _chunk(data._matrix(a, L))
    if not data.looks_like_counts(a, L, ch):
        raise ValueError("X is not raw counts: point 'layer' at the counts layer")
    sym = a.var_names if v["symbol"] == "index" else a.var[v["symbol"]]
    ens = [x if isinstance(x, str) else None for x in a.var[v["ensembl"]].astype(object)] if v["ensembl"] else None
    human = cfg["species"] == "human"
    var = unique_symbols(current_symbols(list(map(str, sym)), ens, hg) if human else as_given(list(map(str, sym)), ens))
    var.insert(0, "col", np.arange(len(var)))
    for name, c in zip(("chr", "start", "end"), v["coords"] or ()):
        var[name] = a.var[c].to_numpy()
    obs, targets = standard_obs(a.obs, cfg, hg)
    cells_dropped = int(obs["pert_source"].notna().sum() - obs["pert_id"].notna().sum()) if o["keep"] else 0
    lib = data.library_size(a, L, ch)
    col = pd.Series(var["col"].to_numpy(), index=var["symbol"].to_numpy())
    markers = [g for g in CC_S + CC_G2M if g in col.index]
    mt = list(np.flatnonzero(var["symbol"].str.upper().str.startswith("MT-")))           # mouse: 'mt-'
    raw = data.cell_profiles(a, np.arange(a.n_obs), list(a.var_names[list(col[markers]) + mt]), None, False, L, ch).to_numpy()
    cp, frac, n = data.pseudobulk(a, obs["unit"].to_numpy(object), None, 1e4, False, L, ch, lib)   # CP10k per unit
    a.file.close()
    obs["lib"] = lib
    obs["umi"] = pd.to_numeric(a.obs[o["umi"]]).to_numpy(float) if o["umi"] else lib
    obs["mito"] = (pd.to_numeric(a.obs[o["mito"]]).to_numpy(float) * float(o["mito_scale"]) if o["mito"] else
                   raw[:, len(markers):].sum(1) / np.maximum(lib, 1) if mt else np.nan)
    var["n_cells"] = np.round((frac.to_numpy() * n.to_numpy()[:, None]).sum(0)).astype(int)
    var["frac_cells"] = var["n_cells"] / len(obs)
    # a symbol still holding an Ensembl id (anndata's '_ENSG...' suffix on a duplicated, unmapped name) is never shown
    var["readout"] = (var["frac_cells"] >= cfg["design"]["min_cell_frac"]) & ~var["symbol"].str.contains("ENSG")
    q = _qc(obs, cfg, cp.to_numpy(), cp.index, col)
    cnames = sorted(set(obs.loc[obs["is_control"], "unit"].dropna()))
    ren = [var.assign(kind="var")]
    if targets is not None:
        targets["in_var"] = targets["symbol"].isin(col.index)
        targets.to_csv(os.path.join(d, "targets.csv"), index=False)
        ren.append(targets.assign(kind="target"))
    ren = pd.concat(ren)
    ren[ren["symbol"] != ren["source"]][["kind", "source", "ensembl_id", "symbol", "hgnc_id", "how"]].to_csv(
        os.path.join(d, "renamed.csv"), index=False)
    obs.to_parquet(os.path.join(d, "obs.parquet"), index=False)
    var.to_csv(os.path.join(d, "var.csv"), index=False)
    q.to_csv(os.path.join(d, "qc.csv"), index=False)
    np.save(os.path.join(d, "ctrl_cp10k.npy"), cp.loc[cnames].to_numpy(np.float32))
    np.savez_compressed(os.path.join(d, "cells.npz"), marker_counts=raw[:, :len(markers)].astype(np.float32),
                        markers=np.array(markers, dtype=str), n_s=sum(g in CC_S for g in markers),
                        ctrl_units=np.array(cnames, dtype=str))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return _meta(d, t0, {
        "source": cfg["source"], "source_bytes": os.path.getsize(cfg["source"]), "n_cells": len(obs),
        "n_var": len(var), "n_readout": int(var["readout"].sum()), "cells_without_unit": int(obs["unit"].isna().sum()),
        "n_units": int(obs["unit"].nunique()), "n_controls": {c: int(n[c]) for c in cnames},
        "batches": int(obs["batch"].nunique()), "contexts": sorted(obs["context"].dropna().unique()),
        "var_how": var["how"].value_counts().to_dict(),
        "targets_how": {} if targets is None else targets["how"].value_counts().to_dict(),
        "targets_in_var": None if targets is None else int(targets["in_var"].sum()),
        "markers": {"S": sum(g in CC_S for g in markers), "G2M": sum(g in CC_G2M for g in markers)}, "mt_genes": len(mt),
        "umi": o["umi"] or "X total", "mito": o["mito"] or "X MT- genes", "hgnc": R.RESOURCES["hgnc"][0] if human else
        f"none (species {cfg['species']}: symbols as given)", "cells_filtered_by_keep": int(cells_dropped),
        "readout_dropped_ensembl_named": int(((var["frac_cells"] >= cfg["design"]["min_cell_frac"]) & ~var["readout"]).sum())})


def _qc(obs, cfg, cp, units, col):
    """One row per (unit, target): cells, guides, batches, median UMIs / mito share and, for every measured target of
    a genetic unit, its mean CP10k in the unit's cells, in the controls of its context, and their ratio."""
    g = obs[obs["unit"].notna()].groupby("unit")
    q = g.agg(pert_id=("pert_id", "first"), context=("context", "first"), ctrl_unit=("ctrl_unit", "first"),
              is_control=("is_control", "first"), n_cells=("cell", "size"), n_guides=("guide_id", "nunique"),
              n_batches=("batch", "nunique"), umi_median=("umi", "median"), mito_median=("mito", "median"))
    if cfg["pert_type"] not in GENETIC:
        return q.reset_index()
    t = q.loc[~q["is_control"], "pert_id"].str.split("+").explode().rename("target")
    c, ui, ci = col.reindex(t.to_numpy()).to_numpy(), units.get_indexer(t.index), units.get_indexer(q.loc[t.index, "ctrl_unit"])
    ok = ~np.isnan(c.astype(float))
    tc, ref = np.full(len(t), np.nan), np.full(len(t), np.nan)
    tc[ok], ref[ok] = cp[ui[ok], c[ok].astype(int)], cp[ci[ok], c[ok].astype(int)]
    t = t.reset_index().assign(target_in_var=ok, target_cp10k=tc, ctrl_cp10k=ref,
                               target_ratio=np.where(ref > 0, tc / np.where(ref > 0, ref, 1), np.nan))
    return q.reset_index().merge(t, on="unit", how="left")


# ---- stage 2: units ----------------------------------------------------------------------------------------

def gene_split(key):
    """train / dev / test of a gene, 70 / 10 / 20, by a public hash of its HGNC id ('HGNC:11998'; stable across
    renames, coordinator default 2026-11-09); a gene without an HGNC id is keyed by its symbol."""
    r = stable_seed("gene-split-hgnc", key) % 100
    return "train" if r < 70 else "dev" if r < 80 else "test"


SPLIT_NAMESPACE = {"ligand": "cytokine"}     # ligands were split off cytokines (2026-11-10): same split as before


def unit_split(pert_id, pert_type, hgnc_of=None):
    """train / dev / test of a perturbation (the same for every context, time and dose). A gene: gene_split of its
    HGNC id (hgnc_of: symbol -> id), so it is in the same split in every dataset; a drug / cytokine a salted hash of
    its name (items.salted_seed), 70 / 10 / 20. A combination takes the strictest split of its members, so a test
    target never appears in a train unit."""
    def one(x):
        if pert_type in GENETIC:
            h = (hgnc_of or {}).get(x)
            return gene_split(h if isinstance(h, str) else x)
        r = salted_seed("perturb-split", SPLIT_NAMESPACE.get(pert_type, pert_type), x) % 100
        return "train" if r < 70 else "dev" if r < 80 else "test"
    return max(map(one, pert_id.split("+")), key=("train", "dev", "test").index)


def hgnc_of_targets(out):
    """Current symbol -> HGNC id of every genetic target (ingest/targets.csv); {} if there is none."""
    p = os.path.join(out, "ingest", "targets.csv")
    if not os.path.exists(p):
        return {}
    t = pd.read_csv(p, keep_default_na=False, na_values=[""]).dropna(subset=["hgnc_id"])
    return dict(zip(t["symbol"].astype(str), t["hgnc_id"]))


def units(cfg, out):
    """Stage 2: units, train / dev / test, G3 halves (controls split too), null units and balanced cells."""
    t0, d, D, key = time.time(), os.path.join(out, "units"), cfg["design"], cfg["seed_key"]
    os.makedirs(d, exist_ok=True)
    obs = pd.read_parquet(os.path.join(out, "ingest", "obs.parquet"))
    unit, ctrl, batch = obs["unit"].to_numpy(object), obs["is_control"].to_numpy(bool), obs["batch"].to_numpy(object)
    first = obs[obs["unit"].notna()].groupby("unit").first()
    cnames, pnames = sorted(first.index[first["is_control"]]), sorted(first.index[~first["is_control"]])
    shared = D["halves"] == "blocks"
    try:
        H = splits.half_splits(unit, batch if shared else None, D["n_splits"], 0, None if shared else batch, shared)
    except ValueError as e:
        raise ValueError(f"{e}; design.halves 'strata' splits the cells within each batch instead") from e
    S, nn = len(H), int(D["nulls"])
    prefix = {c: NULL if len(cnames) == 1 else f"{NULL}|{c}|" for c in cnames}
    size, n_null = {}, {c: 0 for c in cnames}
    if nn:                   # auto: median balanced half-A size (split 0) of the perturbations of that control unit
        k0 = splits.balance_cells(unit, H[0], seed=stable_seed("balance", key, 0))
        cnt = pd.Series(unit[k0 & (H[0] == 0) & ~ctrl]).value_counts()
        for c in cnames:
            s_ = cnt[first.loc[cnt.index, "ctrl_unit"].to_numpy() == c].median() if D["null_size"] == "auto" else \
                D["null_size"]
            size[c] = int(s_) if s_ == s_ and s_ > 0 else 0
            pool = min(int(((unit == c) & (H[k] == h)).sum()) for k in range(S) for h in (0, 1))
            n_null[c] = min(nn, pool // 2 // size[c]) if size[c] else 0   # nulls may use at most half the controls
    null_ctrl = [c for c in cnames for _ in range(n_null[c])]
    names = pnames + cnames + [f"{prefix[c]}{i:03d}" for c in cnames for i in range(n_null[c])]
    uix, labels, keeps = pd.Index(names), [], []
    for k in range(S):
        lab = unit
        for c in [c for c in cnames if n_null[c]]:
            seed = stable_seed("null", key, k) if len(cnames) == 1 else stable_seed("null", key, k, c)
            lab = splits.null_units(lab, H[k], c, n_null[c], size[c], seed=seed, prefix=prefix[c])
        labels.append(uix.get_indexer(lab))
        keeps.append(splits.balance_cells(lab, H[k], seed=stable_seed("balance", key, k)))
    label, keep, uorig = np.stack(labels).astype(np.int32), np.stack(keeps), uix.get_indexer(unit).astype(np.int32)
    n_half = np.zeros((S, 2, len(names)), int)
    for k in range(S):
        ok = keep[k] & (H[k] >= 0) & (label[k] >= 0)
        np.add.at(n_half[k], (H[k][ok], label[k][ok]), 1)
    real, f, hg = pnames + cnames, first, hgnc_of_targets(out)
    ut = pd.DataFrame({"kind": ["perturbation"] * len(pnames) + ["control"] * len(cnames) + ["null"] * len(null_ctrl),
                       "pert_id": list(f.loc[real, "pert_id"]) + [""] * len(null_ctrl),
                       "context": f.loc[real + null_ctrl, "context"].to_numpy(),
                       "time": f.loc[real + null_ctrl, "time"].to_numpy(),
                       "dose": list(f.loc[pnames, "dose"]) + [np.nan] * (len(cnames) + len(null_ctrl)),
                       "ctrl": list(f.loc[real, "ctrl_unit"]) + null_ctrl,
                       "split": [unit_split(f.at[u, "pert_id"], cfg["pert_type"], hg) for u in pnames]
                       + [""] * len(cnames) + [R.unit_split(u) for u in names[len(real):]],
                       "n_cells": np.bincount(uorig[uorig >= 0], minlength=len(names)),
                       "n_half_mean": np.where(n_half > 0, n_half, np.nan)[:, 0].mean(axis=0),
                       "n_splits_both_halves": ((n_half[:, 0] > 0) & (n_half[:, 1] > 0)).sum(0)},
                      index=pd.Index(names, name="unit"))
    ut.to_csv(os.path.join(d, "units.csv"))
    np.savez_compressed(os.path.join(d, "cells.npz"), unit=uorig, label=label, halves=H, keep=keep,
                        cell=obs["cell"].to_numpy(str))
    mv = split_moves(ut, cfg, hg, first["pert_source"])
    mv.to_csv(os.path.join(d, "split_moves.csv"), index=False)
    bc = pd.factorize(batch)[0]
    return _meta(d, t0, {
        "split_rule": "genes: gene_split(HGNC id) = stable_seed('gene-split-hgnc', id) % 100, 70/10/20; agents: "
                      "salted; combinations: strictest member",
        "split_moves": {"vs_symbol_rule": int((mv["split"] != mv["split_symbol"]).sum()),
                        "vs_source_symbol_rule": int((mv["split"] != mv["split_source_symbol"]).sum()),
                        "n": len(mv)},
        "n_units": len(names), "kinds": ut["kind"].value_counts().to_dict(),
        "splits": ut.loc[ut["kind"] == "perturbation", "split"].value_counts().to_dict(), "n_splits": S,
        "halves": f"splits.half_splits(unit, {'blocks' if shared else 'strata'}=batch, seed=0, shared={shared})",
        "seeds": f"stable_seed('balance' | 'null', '{key}', k[, control unit])", "null_size": size,
        "nulls_per_control": n_null, "nulls_capped": {c: v for c, v in n_null.items() if v < nn},
        "batches_per_half": [[int(np.unique(bc[H[k] == h]).size) for h in (0, 1)] for k in range(S)],
        "control_cells_per_half": {c: n_half[:, :, uix.get_loc(c)].tolist() for c in cnames},
        "perturbations_in_both_halves": ((n_half[:, 0] > 0) & (n_half[:, 1] > 0))[:, :len(pnames)].sum(1).tolist()})


def split_moves(ut, cfg, hgnc_of, source):
    """Per perturbation unit: its split (HGNC-id rule), the split under the symbol rule of the backbone
    (replogle.unit_split of the current symbol) and under the v1 tasks' rule (replogle.unit_split of the source
    label); combinations take the strictest member under every rule. source: unit -> source label."""
    p = ut[ut["kind"] == "perturbation"]
    strict = lambda xs: max(xs, key=("train", "dev", "test").index)          # noqa: E731
    old = lambda x: strict([R.unit_split(t) for t in x.split("+")]) if cfg["pert_type"] in GENETIC else \
        unit_split(x, cfg["pert_type"])                                      # noqa: E731
    sep = cfg["obs"]["combo_sep"]
    src = [old("+".join(s.split(sep)) if sep else s) for s in source.reindex(p.index).astype(str)]
    return pd.DataFrame({"unit": p.index, "pert_id": p["pert_id"].to_numpy(),
                         "hgnc_id": ["+".join(str(hgnc_of.get(t, "")) for t in x.split("+")) for x in p["pert_id"]],
                         "split": p["split"].to_numpy(), "split_symbol": [old(x) for x in p["pert_id"]],
                         "split_source_symbol": src})


# ---- stage 3: summarize -----------------------------------------------------------------------------------

def _indicator(codes, n_groups):
    """groups x cells 0/1 matrix (CSC) from (rows x cells) group codes, -1 = none."""
    r, c = np.nonzero(codes >= 0)
    return sp.csc_matrix((np.ones(len(c)), (codes[r, c], c)), shape=(n_groups, codes.shape[1]))


def summarize(cfg, out):
    """Stage 3, one pass over X: per (split, half, unit) and per unit (all its cells) the mean / var / frac of log1p
    CP10k over the readout genes; per (split, half) the control CP10k of every gene, each single target's mean CP10k
    (on-target ratio) and the control cells' values (noise reference); then scalars and noise."""
    t0, d = time.time(), os.path.join(out, "summary")
    os.makedirs(d, exist_ok=True)
    obs = pd.read_parquet(os.path.join(out, "ingest", "obs.parquet"))
    var = pd.read_csv(os.path.join(out, "ingest", "var.csv"), keep_default_na=False, na_values=[""])
    iz, P = dict(np.load(os.path.join(out, "ingest", "cells.npz"))), _read_units(out)
    ut, H, keep, label, unit = P["units"], P["cells"]["halves"].astype(int), P["cells"]["keep"], P["cells"]["label"], \
        P["cells"]["unit"]
    S, U, n, m = len(H), len(ut), len(obs), len(var)
    rc = var.loc[var["readout"].astype(bool), "col"].to_numpy()
    G, cidx = len(rc), np.flatnonzero((ut["kind"] == "control").to_numpy())
    codes = np.stack([np.where(keep[k] & (H[k] >= 0) & (label[k] >= 0), k * 2 * U + 2 * label[k] + H[k], -1)
                      for k in range(S)] + [np.where(unit >= 0, 2 * S * U + unit, -1)])
    matched, NP = cfg["obs"]["control_match"] is not None, 0
    if matched:          # control cells per (split, half, control unit x match value): group 2SU + U + (2k + h) NP + pair
        mcode, mvals = pd.factorize(obs["match"].astype(str))
        isc = np.isin(unit, cidx)
        pairs, pinv = np.unique(unit[isc] * len(mvals) + mcode[isc], return_inverse=True)
        pc, NP = np.full(n, -1), len(pairs)
        pc[isc] = pinv
        codes = np.vstack([codes] + [np.where(keep[k] & (H[k] >= 0) & (label[k] == unit) & (pc >= 0),
                                              (2 * S + 1) * U + (2 * k + H[k]) * NP + pc, -1) for k in range(S)])
    Gm = _indicator(codes, (2 * S + 1) * U + 2 * S * NP)       # group (k, h, u) = 2kU + 2u + h; all cells of u = 2SU + u
    Gc = Gm[[k * 2 * U + 2 * u + h for k in range(S) for h in (0, 1) for u in cidx]].tocsc()
    tcol = np.full(U, -1)                                      # var column of a genetic unit's single target
    if cfg["pert_type"] in GENETIC:
        col = pd.Series(var["col"].to_numpy(), index=var["symbol"].astype(str))
        tcol[:] = [col.get(p, -1) if k == "perturbation" and "+" not in p else -1 for p, k in zip(ut["pert_id"], ut["kind"])]
    tc = np.where(unit >= 0, tcol[np.maximum(unit, 0)], -1)
    ccells = np.flatnonzero(obs["is_control"].to_numpy(bool) & (unit >= 0))
    at = np.full(n, -1)
    at[ccells] = np.arange(len(ccells))
    scale = 1e4 / np.maximum(obs["lib"].to_numpy(float), 1e-300)
    s1, s2, pos = (np.zeros((Gm.shape[0], G)) for _ in range(3))
    tsum, lin, CC = np.zeros(Gm.shape[0]), np.zeros((Gc.shape[0], m)), np.zeros((len(ccells), G), np.float32)
    a = data.open_h5ad(cfg["source"])
    X = data._matrix(a, cfg["layer"])
    for rows, cols, b in data._blocks(X, _chunk(X)):          # dense / CSR: row blocks; CSC: column blocks
        cp = sp.csr_matrix(sp.diags(scale[rows]) @ b) if sp.issparse(b) else b * scale[rows, None]
        Gr = Gm[:, rows].tocsr()
        sel = rc[(rc >= cols.start) & (rc < cols.stop)]
        if len(sel):
            g = slice(np.searchsorted(rc, sel[0]), np.searchsorted(rc, sel[-1]) + 1)
            lb = cp[:, sel - cols.start]
            lb = lb.log1p() if sp.issparse(lb) else np.log1p(lb)
            for acc, x in ((s1, lb), (s2, lb.multiply(lb) if sp.issparse(lb) else lb * lb), (pos, (lb > 0) * 1.0)):
                acc[:, g] += data._dense(Gr @ x)
            i = at[rows]
            CC[i[i >= 0], g] = data._dense(lb[np.flatnonzero(i >= 0)])
        t = tc[rows]
        ok = np.flatnonzero((t >= cols.start) & (t < cols.stop))
        if len(ok):                                            # CP10k of each cell's own single target
            v = np.zeros(len(t))
            v[ok] = np.asarray(cp[ok, t[ok] - cols.start]).ravel()
            tsum += Gr @ v
        lin[:, cols] += data._dense(Gc[:, rows] @ cp)
    a.file.close()
    cnt = np.asarray(Gm.sum(axis=1)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean, frac, tmean = s1 / cnt[:, None], pos / cnt[:, None], tsum / cnt
        var_ = np.maximum(s2 / cnt[:, None] - mean * mean, 0)
        ctrl_cp = (lin / cnt[[k * 2 * U + 2 * u + h for k in range(S) for h in (0, 1) for u in cidx]][:, None])
    half = lambda x: x[:2 * S * U].reshape(S, U, 2, *x.shape[1:]).swapaxes(1, 2)       # noqa: E731
    full = slice(2 * S * U, (2 * S + 1) * U)
    P.update({"half_mean": half(mean).astype(np.float32), "half_var": half(var_).astype(np.float32),
              "half_frac": half(frac).astype(np.float32), "half_n": half(cnt).astype(np.int64),
              "full_mean": mean[full].astype(np.float32), "full_var": var_[full].astype(np.float32),
              "full_frac": frac[full].astype(np.float32), "full_n": cnt[full].astype(np.int64),
              "ctrl_cp10k_half": ctrl_cp.reshape(S, 2, len(cidx), m).astype(np.float32)})
    if matched:
        mean_p, var_p = mean[(2 * S + 1) * U:], var_[(2 * S + 1) * U:]
    del s1, s2, pos, mean, var_, frac
    ub = np.zeros((S, 2, U, obs["batch"].nunique()), np.int32)          # cells per batch of each unit and half
    bc = pd.factorize(obs["batch"])[0]
    ratio = np.full((S, 2, U), np.nan)
    ref = np.asarray(P["ctrl_cp10k_half"])[:, :, P["cpos"][P["ctrl_of"]], np.maximum(tcol, 0)]   # S x 2 x U
    for k in range(S):
        ok = keep[k] & (H[k] >= 0) & (label[k] >= 0)
        np.add.at(ub[k], (H[k][ok], label[k][ok], bc[ok]), 1)
    ratio[:, :, tcol >= 0] = np.where(ref > 0, half(tmean) / np.where(ref > 0, ref, 1), np.nan)[:, :, tcol >= 0]
    P["unit_batch_n"], P["target_ratio_half"], P["genes"] = ub, ratio.astype(np.float32), list(var.loc[
        var["readout"].astype(bool), "symbol"].astype(str))
    if matched:
        pm = slice((2 * S + 1) * U, None)
        um = np.zeros((S, 2, U, len(mvals)), np.int32)                     # cells per match value of each unit and half
        for k in range(S):
            ok = keep[k] & (H[k] >= 0) & (label[k] >= 0)
            np.add.at(um[k], (H[k][ok], label[k][ok], mcode[ok]), 1)
        P.update({"pair_mean": mean_p.reshape(S, 2, NP, G).astype(np.float32), "unit_match_n": um,
                  "pair_var": var_p.reshape(S, 2, NP, G).astype(np.float32), "pair_n": cnt[pm].reshape(S, 2, NP),
                  "pair_ctrl": (pairs // len(mvals)).astype(np.int64), "pair_match": (pairs % len(mvals)).astype(np.int64)})
    scal = _scalars(cfg, P, obs, iz)
    noise = _noise(cfg, CC, ccells, unit, H, cidx)
    if matched:
        np.savez_compressed(os.path.join(d, "noise_matched.npz"), **_noise_matched(cfg, P, CC, ccells, unit, H, mcode,
                                                                                     mvals))
    for k_ in ("half_mean", "half_var", "half_frac", "half_n", "full_mean", "full_var", "full_frac", "full_n",
               "ctrl_cp10k_half", "unit_batch_n", "target_ratio_half") + (
            ("pair_mean", "pair_var", "pair_n", "pair_ctrl", "pair_match", "unit_match_n") if matched else ()):
        np.save(os.path.join(d, f"{k_}.npy"), P[k_])
    np.save(os.path.join(d, "ctrl_cells.npy"), CC)
    np.save(os.path.join(d, "ctrl_cells_rows.npy"), ccells)
    np.savez_compressed(os.path.join(d, "noise.npz"), **noise)
    scal.to_csv(os.path.join(d, "scalars.csv"), index=False)
    pd.DataFrame({"gene": P["genes"], "col": rc}).to_csv(os.path.join(d, "genes.csv"), index=False)
    return _meta(d, t0, {
        "n_splits": S, "n_units": U, "n_genes": G, "batches": [str(x) for x in pd.unique(obs["batch"])],
        "contrast": f"replogle.contrast {R.CONTRAST_VERSION}: unit vs the control unit of its context in the same half",
        "phase": "describe.phase_calls vs the control unit of the same half; a unit's own targets are not used as markers"
                 if cfg["design"]["cell_cycle"] else "not called (design.cell_cycle false)",
        "noise": f"{NOISE_DRAWS} draws of n control cells per size (NOISE_SIZES up to half the half's control cells) "
                 "vs the rest of them (leave-out), replogle.contrast; seed items.salted_seed('perturb', seed_key, "
                 "'noise', k, h, control row)", "n_ctrl_cells": len(ccells),
        "control_match": None if not matched else {
            "column": cfg["obs"]["control_match"], "values": len(mvals), "pairs": NP,
            "rule": "a unit is contrasted with the pooled control cells of its control unit in the match values that "
                    "hold its cells in that half; split 0 noise ladders on those matched pools (noise_matched.npz)"}})


def _read_units(out):
    """units.csv and units/cells.npz, plus every unit's control row (ctrl_of) and each control's position (cpos)."""
    ut = pd.read_csv(os.path.join(out, "units", "units.csv"), index_col=0, keep_default_na=False, na_values=[""],
                     dtype={"split": str, "pert_id": str, "context": str, "time": str, "ctrl": str})
    ut = ut.fillna({"split": "", "pert_id": "", "context": "", "time": ""})
    cidx = np.flatnonzero((ut["kind"] == "control").to_numpy())
    cpos = np.full(len(ut), -1)
    cpos[cidx] = np.arange(len(cidx))
    return {"units": ut, "cells": dict(np.load(os.path.join(out, "units", "cells.npz"))),
            "ctrl_of": ut.index.get_indexer(ut["ctrl"]), "cpos": cpos}


def matched_controls(P, k, h, rows, prefix=""):
    """Matched control of each unit in `rows` (adapter obs.control_match) in half h of split k: the pooled cells of
    its control unit in the match values (plates, wells, experiments) that hold the unit's cells in that half.
    Returns mean, var (rows x genes), n and the (rows x pairs) membership W. prefix 'lin_': the TP10k moments."""
    n = np.asarray(P["pair_n"][k, h], float)
    W = (np.asarray(P["unit_match_n"][k, h])[rows][:, P["pair_match"]] > 0) & (n > 0)[None, :] & \
        (P["pair_ctrl"][None, :] == P["ctrl_of"][rows][:, None])
    m, v = (np.asarray(P[f"{prefix}pair_{x}"][k, h], float) for x in ("mean", "var"))
    Wf = W.astype(float)
    nc = Wf @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        mc = (Wf @ (n[:, None] * m)) / nc[:, None]
        vc = np.maximum((Wf @ (n[:, None] * (v + m * m))) / nc[:, None] - mc * mc, 0)
    return mc, vc, nc, W


def effects(P, k, h, rows=None):
    """Units `rows` (default all) in half h of split k vs the control unit of their context in that half (with
    obs.control_match: vs their matched control cells), on the readout genes, by replogle.contrast: lfc (difference of
    mean log1p CP10k), se, z, and log2fc = lfc / ln 2 with its 95% interval lo, hi (lfc -+ 1.96 se, in log2 units),
    as the M2 data card shows them."""
    rows = np.arange(len(P["units"])) if rows is None else np.atleast_1d(rows)
    out = {x: np.full((len(rows), P["half_mean"].shape[-1]), np.nan) for x in ("lfc", "se", "z")}
    mean, var, n = (np.asarray(P[f"half_{x}"][k, h][rows], float) for x in ("mean", "var", "n"))
    if "pair_n" in P:                          # one contrast per distinct matched control
        mc, vc, nc, W = matched_controls(P, k, h, rows)
        _, grp = np.unique(W, axis=0, return_inverse=True)
        groups = [(np.flatnonzero(grp.ravel() == g), (mc, vc, nc)) for g in np.unique(grp)]
        refs = lambda i, r: (r[0][i[0]], r[1][i[0]], r[2][i[0]])                 # noqa: E731
    else:
        ctrl = P["ctrl_of"][rows]
        groups = [(np.flatnonzero(ctrl == c), c) for c in np.unique(ctrl)]
        refs = lambda i, c: tuple(np.asarray(P[f"half_{x}"][k, h][c], float) for x in ("mean", "var", "n"))  # noqa
    for i, ref in groups:
        cm, cv, cn = refs(i, ref)
        res = R.contrast(np.vstack([mean[i], cm]), np.vstack([var[i], cv]), np.append(n[i], cn), len(i))
        for x, v in zip(("lfc", "se", "z"), res):
            out[x][i] = v[:-1]
    out.update({x: (out["lfc"] + f * out["se"]) / np.log(2) for x, f in (("log2fc", 0), ("lo", -1.96), ("hi", 1.96))})
    return out


def _scalars(cfg, P, obs, iz):
    """One row per (split, half, unit) with cells: n, batches, median UMIs / mito share, cell-cycle phase shares,
    genes with |z| > Z_CHANGED (own targets left out) and the on-target ratio."""
    ut, c = P["units"], P["cells"]
    H, keep, label = c["halves"].astype(int), c["keep"], c["label"]
    S, U = len(H), len(ut)
    pert = [p.split("+") if k == "perturbation" and cfg["pert_type"] in GENETIC else [] for p, k in zip(ut["pert_id"], ut["kind"])]
    own = [x[x >= 0] for x in (pd.Index(P["genes"]).get_indexer(p) for p in pert)]
    out = {x: np.full((S, 2, U), np.nan) for x in ("umi_median", "mito_median", "phase_g1", "phase_s", "phase_g2m",
                                                   "n_changed", "n_ctrl")}
    markers, n_s = list(iz["markers"]), int(iz["n_s"])
    if cfg["design"]["cell_cycle"] and 0 < n_s < len(markers):
        Xm = np.log1p(iz["marker_counts"] * (1e4 / np.maximum(obs["lib"].to_numpy(float), 1e-300))[:, None])
        drop = [[markers.index(t) for t in p if t in markers] for p in pert]
    cidx = np.flatnonzero((ut["kind"] == "control").to_numpy())
    for k in range(S):
        ok = keep[k] & (H[k] >= 0) & (label[k] >= 0)
        g = pd.DataFrame({"h": H[k][ok], "u": label[k][ok], "umi": obs["umi"].to_numpy()[ok],
                          "mito": obs["mito"].to_numpy()[ok]}).groupby(["h", "u"])
        for col in ("umi", "mito"):
            md = g[col].median()
            out[f"{col}_median"][k][md.index.get_level_values(0), md.index.get_level_values(1)] = md.to_numpy()
        for h in (0, 1):
            z = effects(P, k, h)["z"]
            for u in range(U):
                z[u, own[u]] = np.nan
            out["n_changed"][k, h] = np.where(P["half_n"][k, h] > 0, (np.abs(np.nan_to_num(z)) > Z_CHANGED).sum(1), np.nan)
            out["n_changed"][k, h, cidx] = np.nan
            out["n_ctrl"][k, h] = matched_controls(P, k, h, np.arange(U))[2] if "pair_n" in P else \
                np.asarray(P["half_n"][k, h])[P["ctrl_of"]]           # control cells each unit is compared with
            if "Xm" not in locals():
                continue
            for cu in cidx:                  # phases called against the control unit's cells of this half
                ref = ok & (H[k] == h) & (label[k] == cu)
                cells = ok & (H[k] == h) & (P["ctrl_of"][np.maximum(label[k], 0)] == cu)
                ph = np.full(len(obs), -1)
                ph[cells] = describe.phase_calls(Xm[cells], ref[cells], np.arange(n_s), np.arange(n_s, len(markers)))
                for u in {u for u in label[k][cells] if drop[u]}:      # a unit's own targets are not markers
                    uc, both = cells & (label[k] == u), ref | (cells & (label[k] == u))
                    keep_m = [i for i in range(len(markers)) if i not in drop[u]]
                    ph[uc] = describe.phase_calls(Xm[both], ref[both], [i for i in keep_m if i < n_s],
                                                  [i for i in keep_m if i >= n_s])[uc[both]]
                f = np.zeros((U, 3))
                np.add.at(f, (label[k][cells], ph[cells]), 1)
                for i, col in enumerate(("phase_g1", "phase_s", "phase_g2m")):
                    sel = f.sum(1) > 0
                    out[col][k, h, sel] = f[sel, i] / f[sel].sum(1)
    kk, hh, uu = np.nonzero(np.asarray(P["half_n"]) > 0)
    df = pd.DataFrame({"split": kk, "half": hh, "unit": ut.index.to_numpy()[uu], "n": P["half_n"][kk, hh, uu],
                       "n_batches": (P["unit_batch_n"] > 0).sum(-1)[kk, hh, uu]})
    for col, x in out.items():
        df[col] = x[kk, hh, uu]
    df["target_ratio"] = P["target_ratio_half"][kk, hh, uu]
    return df


def _ladder(L, rng, kmax=NOISE_KMAX):
    """One noise ladder on a pool L (cells x genes): for each n in NOISE_SIZES up to half the pool, NOISE_DRAWS sets
    of n cells vs the rest of the pool (leave-out) by replogle.contrast; per draw the genes with |z| above each
    threshold and the kmax largest / smallest z. Returns count (sizes x draws x thresholds), top, bottom."""
    NS, p = len(NOISE_SIZES), len(L)
    count = np.full((NS, NOISE_DRAWS, len(NOISE_THRESHOLDS)), np.nan, np.float32)
    top, bottom = (np.full((NS, NOISE_DRAWS, kmax), np.nan, np.float32) for _ in range(2))
    T1, T2 = L.sum(0), (L * L).sum(0)
    for si, s in enumerate(x for x in NOISE_SIZES if x <= p // 2):
        idx = np.concatenate([rng.choice(p, s, replace=False) for _ in range(NOISE_DRAWS)])
        Gd = sp.csr_matrix((np.ones(len(idx)), (np.repeat(np.arange(NOISE_DRAWS), s), idx)), shape=(NOISE_DRAWS, p))
        A1, A2 = Gd @ L, Gd @ (L * L)
        for t in range(NOISE_DRAWS):
            m1, m0 = A1[t] / s, (T1 - A1[t]) / (p - s)
            v = [np.maximum(A2[t] / s - m1 * m1, 0), np.maximum((T2 - A2[t]) / (p - s) - m0 * m0, 0)]
            z = R.contrast(np.vstack([m1, m0]), np.vstack(v), np.array([s, p - s], float), 1)[2][0]
            z = np.sort(z[np.isfinite(z)])
            q = min(kmax, len(z))
            count[si, t] = [(np.abs(z) > x).sum() for x in NOISE_THRESHOLDS]
            top[si, t, :q], bottom[si, t, :q] = z[::-1][:q], z[:q]
    return count, top, bottom


def _noise(cfg, CC, ccells, unit, H, cidx):
    """Control-vs-control noise per (split, half, control unit): _ladder on all control cells of that context in
    the half (seed items.salted_seed('perturb', seed_key, 'noise', k, h, control row))."""
    S, C, NS = len(H), len(cidx), len(NOISE_SIZES)
    out = {"sizes": np.array(NOISE_SIZES), "thresholds": np.array(NOISE_THRESHOLDS), "pool_n": np.zeros((S, 2, C), int),
           "count": np.full((S, 2, C, NS, NOISE_DRAWS, len(NOISE_THRESHOLDS)), np.nan, np.float32),
           "top": np.full((S, 2, C, NS, NOISE_DRAWS, NOISE_KMAX), np.nan, np.float32),
           "bottom": np.full((S, 2, C, NS, NOISE_DRAWS, NOISE_KMAX), np.nan, np.float32)}
    for k in range(S):
        for h in (0, 1):
            for j, c in enumerate(cidx):
                L = CC[(unit[ccells] == c) & (H[k][ccells] == h)].astype(np.float64)
                out["pool_n"][k, h, j] = len(L)
                rng = np.random.default_rng(salted_seed("perturb", cfg["seed_key"], "noise", k, h, int(c)))
                out["count"][k, h, j], out["top"][k, h, j], out["bottom"][k, h, j] = _ladder(L, rng)
    return out


MATCHED_KMAX = 15          # matched ladders keep the 15 largest / smallest z (the card shows the 15th)


def _noise_matched(cfg, P, CC, ccells, unit, H, mcode, mvals):
    """Split 0 only: one ladder per distinct matched pool (half, control unit, match values of a unit's cells) on
    those control cells; set_of[h, u] = the pool of unit u in half h (-1: a control or no cells)."""
    ut, um = P["units"], np.asarray(P["unit_match_n"][0]) > 0
    sets, set_of = {}, np.full((2, len(ut)), -1)
    for h in (0, 1):
        for u in np.flatnonzero((ut["kind"] != "control").to_numpy() & um[h].any(1)):
            set_of[h, u] = sets.setdefault((h, int(P["ctrl_of"][u]), tuple(np.flatnonzero(um[h, u]))), len(sets))
    NS, D = len(NOISE_SIZES), NOISE_DRAWS
    out = {"sizes": np.array(NOISE_SIZES), "thresholds": np.array(NOISE_THRESHOLDS), "set_of": set_of,
           "pool_n": np.zeros(len(sets), int),
           "count": np.full((len(sets), NS, D, len(NOISE_THRESHOLDS)), np.nan, np.float32),
           "top": np.full((len(sets), NS, D, MATCHED_KMAX), np.nan, np.float32),
           "bottom": np.full((len(sets), NS, D, MATCHED_KMAX), np.nan, np.float32)}
    for (h, c, ms), j in sets.items():
        L = CC[(unit[ccells] == c) & (H[0][ccells] == h) & np.isin(mcode[ccells], ms)].astype(np.float64)
        out["pool_n"][j] = len(L)
        rng = np.random.default_rng(salted_seed("perturb", cfg["seed_key"], "noise-matched", h, c,
                                                "|".join(str(mvals[m]) for m in ms)))
        out["count"][j], out["top"][j], out["bottom"][j] = _ladder(L, rng, MATCHED_KMAX)
    return out


def noise_reference(P, k, h, ctrl, n, k_list=15, thr=3.0, unit=None):
    """The data card's noise line at n cells (half h of split k, control unit `ctrl`, name or row): describe.noise_at
    on the stored ladder (mean / 95th percentile of genes with |z| > thr, median k_list-th largest / smallest z).
    With matched controls and a unit (name or row), split 0: the ladder of the unit's matched pool, if it has one.
    NaN values if the pool is too small for any ladder size (the cards then leave the unit out)."""
    z, c = P["noise"], P["units"].index.get_loc(ctrl) if isinstance(ctrl, str) else int(ctrl)
    j, ti = P["cpos"][c], list(z["thresholds"]).index(thr)
    cnt, top, bot = z["count"][k, h, j], z["top"][k, h, j], z["bottom"][k, h, j]
    zm = P.get("noise_matched")
    if unit is not None and zm is not None and k == 0:
        s = zm["set_of"][h, P["units"].index.get_loc(unit) if isinstance(unit, str) else int(unit)]
        if s >= 0 and np.isfinite(zm["count"][s, :, 0, 0]).any():
            cnt, top, bot = zm["count"][s], zm["top"][s], zm["bottom"][s]
    ok = np.isfinite(cnt[:, 0, 0])
    if not ok.any():                          # a pool under 20 cells has no ladder: no noise reference
        return {"noise_mean": np.nan, "noise_q95": np.nan, "noise_up": np.nan, "noise_dn": np.nan}
    return describe.noise_at({"size": z["sizes"][ok], "count": cnt[ok][..., ti].astype(float),
                              "up": top[ok][..., k_list - 1].astype(float),
                              "dn": bot[ok][..., k_list - 1].astype(float)}, n)


# ---- stage 3b: linear moments (forward-readout truth) -----------------------------------------------------

PSEUDO_TP10K = 0.01           # fold_change pseudocount in TP10k (design/forward_readout_format.md §2)


def linear(cfg, out):
    """Stage 3b, one pass over X: mean and variance (ddof 0) of CP10k (= TP10k, no log) over the readout genes in the
    cell groups summarize uses for split 0: every unit in half A / B, every unit over all its cells and (control_match)
    every matched control pool per half; the cell counts must equal summarize's. linear/lin_*.npy keep a split axis
    of length 1, so matched_controls(P, 0, h, rows, 'lin_') reads them."""
    t0, d = time.time(), os.path.join(out, "linear")
    os.makedirs(d, exist_ok=True)
    P = load(out)
    obs, ut, c = P["obs"], P["units"], P["cells"]
    H, keep, label, unit = c["halves"][0].astype(int), c["keep"][0], c["label"][0], c["unit"]
    U, rc = len(ut), P["var"].loc[P["var"]["readout"].astype(bool), "col"].to_numpy()
    codes, NP = [np.where(keep & (H >= 0) & (label >= 0), H * U + label, -1), np.where(unit >= 0, 2 * U + unit, -1)], 0
    if "pair_n" in P:                                          # the pairs of summarize (control unit x match value)
        mcode, mvals = pd.factorize(obs["match"].astype(str))
        isc = np.isin(unit, np.flatnonzero((ut["kind"] == "control").to_numpy()))
        pairs, pinv = np.unique(unit[isc] * len(mvals) + mcode[isc], return_inverse=True)
        if not np.array_equal(pairs, P["pair_ctrl"] * len(mvals) + P["pair_match"]):
            raise RuntimeError("matched control pools differ from summarize's")
        pc, NP = np.full(len(obs), -1), len(pairs)
        pc[isc] = pinv
        codes.append(np.where(keep & (H >= 0) & (label == unit) & (pc >= 0), 3 * U + H * NP + pc, -1))
    Gm = _indicator(np.stack(codes), 3 * U + 2 * NP)
    s1, s2 = np.zeros((Gm.shape[0], len(rc))), np.zeros((Gm.shape[0], len(rc)))
    scale = 1e4 / np.maximum(obs["lib"].to_numpy(float), 1e-300)
    a = data.open_h5ad(cfg["source"])
    X = data._matrix(a, cfg["layer"])
    for rows, cols, b in data._blocks(X, _chunk(X)):
        sel = rc[(rc >= cols.start) & (rc < cols.stop)]
        if not len(sel):
            continue
        g = slice(np.searchsorted(rc, sel[0]), np.searchsorted(rc, sel[-1]) + 1)
        x = b[:, sel - cols.start]
        x = sp.csr_matrix(sp.diags(scale[rows]) @ x) if sp.issparse(x) else x * scale[rows, None]
        Gr = Gm[:, rows].tocsr()
        s1[:, g] += data._dense(Gr @ x)
        s2[:, g] += data._dense(Gr @ (x.multiply(x) if sp.issparse(x) else x * x))
    a.file.close()
    cnt = np.asarray(Gm.sum(axis=1)).ravel()
    same = np.array_equal(cnt[:2 * U].reshape(2, U), P["half_n"][0]) and np.array_equal(cnt[2 * U:3 * U], P["full_n"])
    if not (same and (not NP or np.array_equal(cnt[3 * U:].reshape(2, NP), P["pair_n"][0]))):
        raise RuntimeError("cell groups differ from summarize's")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt[:, None]
        var_ = np.maximum(s2 / cnt[:, None] - mean * mean, 0)
    G = len(rc)
    arr = {"lin_half_mean": mean[:2 * U].reshape(1, 2, U, G), "lin_half_var": var_[:2 * U].reshape(1, 2, U, G),
           "lin_full_mean": mean[2 * U:3 * U], "lin_full_var": var_[2 * U:3 * U]}
    if NP:
        arr.update(lin_pair_mean=mean[3 * U:].reshape(1, 2, NP, G), lin_pair_var=var_[3 * U:].reshape(1, 2, NP, G))
    for k_, v in arr.items():
        np.save(os.path.join(d, f"{k_}.npy"), v.astype(np.float32))
    return _meta(d, t0, {"split": 0, "n_units": U, "n_genes": G, "pairs": NP, "values": "CP10k (TP10k), no log; "
                         "var ddof 0", "groups": "summarize's split-0 half / all-cell / matched-pool groups (counts checked)"})


def fold_change(P, h, rows):
    """Forward-readout effect of units `rows` on the readout genes from the linear moments: half h of split 0 vs the
    unit's control in that half (matched pools with obs.control_match), or h=None: all its cells vs its control unit
    (secondary truth, as cards.full_z). log2fc = log2((m + c) / (m_ctrl + c)), c = PSEUDO_TP10K; delta-method SE in
    log2 units sqrt(v / n / (m + c)^2 + v_ctrl / n_ctrl / (m_ctrl + c)^2) / ln 2; lo / hi = log2fc -+ 1.96 se.
    Zero-count guard: a group in which the gene has no counts (variance 0) takes the other group's variance (both:
    MIN_VAR), else a gene absent from a small unit would get a confident 'down-strong'. replogle.contrast's floor
    (v >= v_ctrl) is not used: on the linear scale the variance grows with the mean, so it would widen every
    decrease (the 5x knockdown of tests/test_perturb.py, 51 cells: CI upper end -0.5 instead of -2.0)."""
    rows, c = np.atleast_1d(rows), PSEUDO_TP10K
    if h is None:
        ctrl = P["ctrl_of"][rows]
        (m, v, mc, vc), n, nc = (np.asarray(P[f"lin_full_{x}"][r], float) for x, r in (
            ("mean", rows), ("var", rows), ("mean", ctrl), ("var", ctrl))), P["full_n"][rows], P["full_n"][ctrl]
    else:
        m, v = (np.asarray(P[f"lin_half_{x}"][0, h][rows], float) for x in ("mean", "var"))
        n = np.asarray(P["half_n"][0, h])[rows]
        if "pair_n" in P:
            mc, vc, nc, _ = matched_controls(P, 0, h, rows, "lin_")
        else:
            ctrl = P["ctrl_of"][rows]
            mc, vc = (np.asarray(P[f"lin_half_{x}"][0, h][ctrl], float) for x in ("mean", "var"))
            nc = np.asarray(P["half_n"][0, h])[ctrl]
    v, vc = (np.maximum(np.where(a > 0, a, b), R.MIN_VAR) for a, b in ((v, vc), (vc, v)))    # zero-count guard
    with np.errstate(invalid="ignore", divide="ignore"):
        l2 = np.log2((m + c) / (mc + c))
        se = np.sqrt(v / np.asarray(n, float)[:, None] / (m + c) ** 2 +
                     vc / np.asarray(nc, float)[:, None] / (mc + c) ** 2) / np.log(2)
    return {"log2fc": l2, "se": se, "lo": l2 - 1.96 * se, "hi": l2 + 1.96 * se}


# ---- stage 4: knowledge ----------------------------------------------------------------------------------

def knowledge_resources(species="human"):
    """Stage 4 sources (downloads with provenance under <data root>/downloads); {} for a species without any yet.
    Another species gets the human sources (its orthologs' knowledge) plus 'species' (species_resources)."""
    if species != "human" and species not in SPECIES:
        return {}
    folder, fname = DESCRIPTION_FILES["human"]
    al, meta = describe.read_alliance(os.path.join(R.DOWNLOADS, folder, fname))
    gi = pd.read_csv(R.resource("gene_info"), sep="\t", dtype=str, keep_default_na=False, na_values=[""],
                     usecols=["GeneID", "Symbol", "Synonyms", "dbXrefs", "type_of_gene", "description",
                              "Full_name_from_nomenclature_authority"])
    up = describe.read_uniprot(os.path.join(R.DOWNLOADS, "uniprot", "uniprot_human_reviewed_function.tsv.gz"))
    res = {"alliance": al, "alliance_meta": meta, "alliance_file": fname, "gene_info": gi, "uniprot": up,
           "hgnc": read_hgnc()}
    if species == "human":
        return {**res, "annotations": R.grch38_annotations(), "hgnc_ensembl": R.hgnc_ensembl()}
    return {**res, "species": species_resources(species, res["hgnc"])}


def read_species_alliance(path):
    """Alliance GENE-DESCRIPTION-JSON of a non-human species -> DataFrame (index Alliance id): symbol, description
    ('' if none) and best_orthologs (the human HGNC ids its orthology sentence names, from stats)."""
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    rows = [(e["gene_id"], e["gene_name"], e.get("description") or "",
             [o[0] for o in ((e.get("stats") or {}).get("set_best_orthologs") or []) if str(o[0]).startswith("HGNC:")])
            for e in d["data"]]
    t = pd.DataFrame(rows, columns=["id", "symbol", "description", "best_orthologs"]).set_index("id")
    return t, d["overall_properties"]


def human_orthologs(species, hgnc, path=None):
    """One-to-one human orthologs: DataFrame key (the species gene's Alliance id, or its Ensembl id for species
    outside the Alliance), hgnc_id. Alliance stringent pairs in which each gene is the other's best match
    (IsBestScore and IsBestRevScore) and neither gene has another such pair; Ensembl Compara: ortholog_one2one."""
    if species in COMPARA:
        t = pd.read_csv(path or os.path.join(R.DOWNLOADS, "ensembl_compara", COMPARA[species]), sep="\t", dtype=str)
        t = t[t["Human homology type"] == "ortholog_one2one"]
        e2h = hgnc.dropna(subset=["ensembl_gene_id"]).drop_duplicates("ensembl_gene_id").set_index(
            "ensembl_gene_id")["hgnc_id"]
        p = pd.DataFrame({"key": t["Gene stable ID"], "hgnc_id": t["Human gene stable ID"].map(e2h)}).dropna()
    else:
        t = pd.read_csv(path or os.path.join(R.DOWNLOADS, "alliance_species", ORTHOLOGY_FILE), sep="\t", comment="#",
                        dtype=str)
        tx, best = SPECIES[species][0], (t["IsBestScore"] == "Yes") & (t["IsBestRevScore"] == "Yes")
        a = t[best & (t["Gene1SpeciesTaxonID"] == tx) & (t["Gene2SpeciesTaxonID"] == HUMAN_TAXON)]
        b = t[best & (t["Gene2SpeciesTaxonID"] == tx) & (t["Gene1SpeciesTaxonID"] == HUMAN_TAXON)]
        p = pd.concat([pd.DataFrame({"key": a["Gene1ID"], "hgnc_id": a["Gene2ID"]}),
                       pd.DataFrame({"key": b["Gene2ID"], "hgnc_id": b["Gene1ID"]})])
    p = p.drop_duplicates()
    return p[~p["key"].duplicated(keep=False) & ~p["hgnc_id"].duplicated(keep=False)].reset_index(drop=True)


def species_resources(species, hgnc):
    """Own knowledge of a non-human species: Alliance descriptions (or None), Ensembl 112 gene table (or None), the
    one-to-one human orthologs and the file names (for meta)."""
    _, desc, gtf = SPECIES[species]
    al, meta = read_species_alliance(os.path.join(R.DOWNLOADS, "alliance_species", desc)) if desc else (None, {})
    return {"name": species, "alliance": al, "alliance_meta": meta, "alliance_file": desc,
            "gtf": R.gtf_genes(os.path.join(R.DOWNLOADS, "ensembl_gtf_species", gtf)) if gtf else None, "gtf_file": gtf,
            "orthologs": human_orthologs(species, hgnc),
            "orthology_file": COMPARA.get(species, ORTHOLOGY_FILE)}


def species_ids(genes, ensembl, sp):
    """Per gene of a non-human dataset (index = gene, kept as given): ensembl_id (given, or the gene itself / its
    unique gene name in the species GTF), species_id (Alliance id found by the gene's symbol, else by the GTF name of
    its Ensembl id; species outside the Alliance: the Ensembl id), species_symbol and hgnc_id (one-to-one human
    ortholog, SOP §1; None without one)."""
    gtf = sp["gtf"] if sp["gtf"] is not None else pd.DataFrame(columns=["ensembl", "symbol"])
    name_of = dict(zip(gtf["ensembl"], gtf["symbol"]))
    u = gtf.dropna(subset=["symbol"]).drop_duplicates("symbol", keep=False)
    ens_of = dict(zip(u["symbol"], u["ensembl"]))
    al = sp["alliance"]
    if al is not None:
        ua = al.reset_index().drop_duplicates("symbol", keep=False)
        al_of = dict(zip(ua["symbol"], ua["id"]))
    o2o = dict(zip(sp["orthologs"]["key"], sp["orthologs"]["hgnc_id"]))
    rows = []
    for g, e in zip(map(str, genes), ensembl):
        e = e if isinstance(e, str) else g if g in name_of else ens_of.get(g)
        if al is None:
            key, sym = e, name_of.get(e) or g
        else:
            key = next((al_of[x] for x in (g, name_of.get(e)) if x in al_of), None)
            sym = al.at[key, "symbol"] if key else name_of.get(e) or g
        rows.append({"gene": g, "ensembl_id": e, "species_id": key, "species_symbol": sym, "hgnc_id": o2o.get(key)})
    return pd.DataFrame(rows).set_index("gene")


HUMAN_ORTHOLOG_MARK = "(human ortholog) "      # cards: prefix of a description taken from the human ortholog


def species_descriptions(ids, res):
    """Descriptions of non-human genes (ids: species_ids): the species' own Alliance text (names masked: the gene's
    own symbols and every human gene its orthology sentence names), else the Alliance text of its one-to-one human
    ortholog (that gene's names masked too; desc_source 'human_ortholog'), else NO_ANNOTATION ('none'). Also the
    names a hidden view must not show, and the ortholog's Entrez id / kind (name priors use the human gene)."""
    sp, h = res["species"], res["hgnc"]
    al = sp["alliance"] if sp["alliance"] is not None else pd.DataFrame(columns=["description", "best_orthologs"])
    best = {g: list(al.at[k, "best_orthologs"]) if isinstance(k, str) and k in al.index else []
            for g, k in ids["species_id"].items()}
    hids = sorted({x for v in best.values() for x in v} | set(ids["hgnc_id"].dropna()))
    sym = dict(zip(h["hgnc_id"], h["symbol"]))
    hids = [x for x in hids if x in sym]
    hn = gene_names([sym[x] for x in hids], [None] * len(hids), hids, res["gene_info"], res["uniprot"], h) if hids \
        else pd.DataFrame(columns=["entrez", "kind", "names", "full_names"])
    hn.index = hids
    rows = []
    for g, r in ids.iterrows():
        hs = [x for x in [r["hgnc_id"]] + best[g] if isinstance(x, str) and x in hn.index]
        names = sorted({g, str(r["species_symbol"])} | {n for x in hs for n in hn.at[x, "names"]})
        full = sorted({n for x in hs for n in hn.at[x, "full_names"]}, key=len, reverse=True)
        own = al.at[r["species_id"], "description"] if isinstance(r["species_id"], str) and r["species_id"] in al.index \
            else ""
        hum = res["alliance"].get(r["hgnc_id"], "") if isinstance(r["hgnc_id"], str) else ""
        src = "own" if own else "human_ortholog" if hum else "none"
        desc, n = describe.alliance_description(own or hum, full, names, FULL_TEXT)
        ho = hn.loc[r["hgnc_id"]] if isinstance(r["hgnc_id"], str) and r["hgnc_id"] in hn.index else None
        rows.append({"gene": g, "description": desc, "desc_source": src, "has_alliance": src != "none",
                     "alliance": own or hum, "n_masked": n, "names": "|".join(names), "full_names": "|".join(full),
                     "entrez": ho["entrez"] if ho is not None else None, "kind": ho["kind"] if ho is not None else
                     "unmapped"})
    return pd.DataFrame(rows).set_index("gene")


def species_targets(human_genes, var, sp, hgnc):
    """Human genes of an agents.targets TSV in a non-human dataset -> the measured gene whose one-to-one human
    ortholog each is, else that ortholog's own symbol (Alliance) or Ensembl id; genes without one are dropped.
    Returns source (human symbol), symbol (dataset gene), ensembl_id, hgnc_id."""
    hid, vi = dict(zip(hgnc["symbol"], hgnc["hgnc_id"])), species_ids(var.index, var["ensembl_id"], sp)
    by_h = {}
    for g, h in vi["hgnc_id"].dropna().items():
        by_h.setdefault(h, g)
    key_of, al = dict(zip(sp["orthologs"]["hgnc_id"], sp["orthologs"]["key"])), sp["alliance"]
    rows = []
    for s in human_genes:
        h = hid.get(s)
        k = key_of.get(h)
        g = by_h.get(h) or (al.at[k, "symbol"] if al is not None and k in al.index else k)
        if g:
            rows.append((s, g, vi.at[g, "ensembl_id"] if g in vi.index else None, h))
    return pd.DataFrame(rows, columns=["source", "symbol", "ensembl_id", "hgnc_id"])


def species_knowledge(genes, res):
    """genes.tsv of a non-human dataset (genes: index = readout genes and targets as given): species_ids,
    species_descriptions and coordinates from the species' own Ensembl 112 GTF (by Ensembl id, else a unique gene
    name; replogle.grch38_coords on that table). Returns (table, meta)."""
    sp = res["species"]
    ids = species_ids(genes.index, genes["ensembl_id"], sp)
    out = genes.drop(columns=["ensembl_id", "hgnc_id", "description"]).join(ids).join(species_descriptions(ids, res))
    src = f"ensembl_112_{sp['name']}"
    co = R.grch38_coords(ids["ensembl_id"].tolist(), list(ids.index), {src: sp["gtf"]}, {}) if sp["gtf"] is not None \
        else pd.DataFrame({"chr": None, "start": np.nan, "end": np.nan, "coord_source": "none"}, index=ids.index)
    out = out.join(co)
    cnt = lambda c, r: {str(k): int(v) for k, v in out.loc[out[r], c].value_counts(dropna=False).items()}   # noqa
    return out, {
        "descriptions": {"rule": "the species' own Alliance text if any, else the one-to-one human ortholog's (marked in "
                                 "the cards); names of the gene and of the human genes its text names masked; whole text",
                         "source": sp["alliance_file"] or "none (species not in the Alliance)",
                         "human_source": f"Alliance of Genome Resources, {res['alliance_file']}",
                         "file_properties": sp["alliance_meta"],
                         "desc_source": {r: cnt("desc_source", r) for r in ("readout", "target")}},
        "orthologs": {"source": sp["orthology_file"], "one_to_one_pairs": len(sp["orthologs"]),
                      "readout_with_ortholog": int(out.loc[out["readout"], "hgnc_id"].notna().sum()),
                      "readout_without_ortholog": int(out.loc[out["readout"], "hgnc_id"].isna().sum()),
                      "targets_with_ortholog": int(out.loc[out["target"], "hgnc_id"].notna().sum()),
                      "species_id_found": int(out["species_id"].notna().sum())},
        "coordinates": {"source": sp["gtf_file"] or "none", "found": cnt("coord_source", "readout")}}


def gene_names(genes, ensembl, hgnc_ids, gene_info, uniprot, hgnc):
    """Per gene: Entrez id, kind, HGNC id and the names its description must not show (symbols / aliases / previous
    symbols of NCBI, UniProt and HGNC, filtered by describe.aliases; full and previous names of NCBI and HGNC). The
    Entrez id comes from the NCBI symbol, else the Ensembl id, else a unique synonym (describe.gene_table); the masking
    sets are those of desc_v2 (scripts/compare_gene_desc_sources.gene_frame), for any gene list."""
    gi = gene_info.assign(syn=gene_info["Synonyms"].map(lambda s: s.split("|") if isinstance(s, str) and s != "-" else []),
                          ens=gene_info["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)")[0])
    by_s = gi.drop_duplicates("Symbol").set_index("Symbol")["GeneID"]
    by_e = gi.dropna(subset=["ens"]).drop_duplicates("ens", keep=False).set_index("ens")["GeneID"]
    by_y = gi[["GeneID", "syn"]].explode("syn").dropna().drop_duplicates("syn", keep=False).set_index("syn")["GeneID"]
    info_of = gi.set_index("GeneID")
    up = uniprot.explode("geneids").dropna(subset=["geneids"])
    up = up.assign(has=up["function"] != "").sort_values(["has", "accession"], ascending=[False, True])
    by_g = dict(tuple(up.groupby("geneids", sort=False)))
    h = hgnc.assign(names=[[x for x in f"{a}|{p}|{s}".split("|") if x and x != "nan"]
                           for a, p, s in zip(hgnc["alias_symbol"], hgnc["prev_symbol"], hgnc["symbol"])])
    hx = {c: h.dropna(subset=[c]).drop_duplicates(c).set_index(c, drop=False) for c in ("entrez_id", "ensembl_gene_id",
                                                                                        "hgnc_id")}
    rows = []
    for g, e, hid in zip(genes, ensembl, hgnc_ids):
        gid = by_s.get(g) if g in by_s.index else by_e.get(e) if e in by_e.index else by_y.get(g)
        info = info_of.loc[gid] if gid in info_of.index else None
        hits = by_g.get(gid, up.iloc[:0])
        if info is not None and (hits["primary"] == info["Symbol"]).any():
            hits = hits[hits["primary"] == info["Symbol"]]
        u = hits.iloc[0] if len(hits) else None
        hr = next((hx[c].loc[x] for c, x in (("entrez_id", gid), ("ensembl_gene_id", e), ("hgnc_id", hid))
                   if isinstance(x, str) and x in hx[c].index), None)
        names = describe.aliases({g} | ({info["Symbol"]} if info is not None else set()) | ({u["primary"]} if u is not None
                                                                                          else set()),
                                 (info["syn"] if info is not None else []) + (list(u["synonyms"]) if u is not None else [])
                                 + (hx["entrez_id"].loc[gid, "names"] if gid in hx["entrez_id"].index else []))
        full = set()
        if info is not None:
            auth, desc = info["Full_name_from_nomenclature_authority"], info["description"]
            full |= {auth if isinstance(auth, str) and auth != "-" else desc, desc, auth}
        if hr is not None:
            names |= describe.aliases({hr["symbol"]}, [x for c in ("alias_symbol", "prev_symbol")
                                                       for x in str(hr[c]).split("|") if x and x != "nan"])
            full |= {hr["name"]} | set(re.findall(r'"([^"]+)"', str(hr["prev_name"]))) | set(str(hr["prev_name"]).split("|"))
        sym = info["Symbol"] if info is not None else hr["symbol"] if hr is not None else g
        m = re.search(r"HGNC:(HGNC:\d+)", str(info["dbXrefs"])) if info is not None else None
        rows.append({"gene": g, "entrez": gid, "hgnc_id": hr["hgnc_id"] if hr is not None else m.group(1) if m else hid,
                     "kind": "unmapped" if info is None and hr is None else "protein-coding" if (
                         info["type_of_gene"] == "protein-coding" if info is not None else
                         hr["locus_group"] == "protein-coding gene") else "non-coding",
                     "names": sorted({x for x in names | {g, sym} if x}),
                     "full_names": sorted({x for x in full if isinstance(x, str) and len(x) >= 6 and x not in ("-", "nan")},
                                          key=len, reverse=True)})
    return pd.DataFrame(rows).set_index("gene")


def agent_descriptions(agents, pert_type, path=None):
    """Drug / cytokine descriptions: the adapter's agents.descriptions TSV (agent, description, source[, names]; e.g.
    the ChEMBL mechanism-of-action texts of a drug), copied verbatim; agents without a row get no text (source
    'none'). names ('|'-joined: the agent's label and database names) must not appear in a hidden-name view."""
    t = pd.read_csv(path, sep="\t", dtype=str).set_index("agent") if path else pd.DataFrame(
        columns=["description", "source"])
    a = sorted(agents)
    nm = t["names"] if "names" in t else pd.Series(dtype=object)
    return pd.DataFrame({"agent": a, "pert_type": pert_type, "description": [t["description"].get(x) for x in a],
                         "source": [t["source"].get(x, "none") if x in t.index else "none" for x in a],
                         "names": ["|".join(sorted({x} | set(str(nm.get(x)).split("|") if isinstance(nm.get(x), str)
                                                              else set()))) for x in a]})


def knowledge(cfg, out, resources=None):
    """Stage 4: per readout gene and target, the Alliance description (describe.alliance_table: own names masked,
    whole sentences up to describe.MAX_WORDS words) and GRCh38 coordinates (var columns if the adapter names them,
    else replogle.grch38_coords: GENCODE v32, Ensembl 112, by Ensembl id then symbol); per agent a placeholder.
    resources: knowledge_resources(species) by default (tests pass small tables)."""
    t0, d = time.time(), os.path.join(out, "knowledge")
    os.makedirs(d, exist_ok=True)
    res = knowledge_resources(cfg["species"]) if resources is None else resources
    sp, human = res.get("species"), cfg["species"] == "human"
    rd = lambda f: pd.read_csv(os.path.join(out, "ingest", f), keep_default_na=False, na_values=[""])   # noqa: E731
    var = rd("var.csv")
    var = var[var["readout"].astype(bool)].set_index("symbol")
    tg = rd("targets.csv").drop_duplicates("symbol").set_index("symbol") if cfg["pert_type"] in GENETIC else var.iloc[:0]
    at = None
    if cfg["pert_type"] in AGENTS and cfg["agents"]["targets"]:      # drug targets / ligand + receptors: target rows
        at = pd.read_csv(cfg["agents"]["targets"], sep="\t", dtype=str).dropna(subset=["gene"])
        ag = sorted(at["gene"].unique())
        if sp is not None:              # the TSV names human genes: take the dataset's gene of their ortholog
            ag = species_targets(ag, var, sp, res["hgnc"])
            tg = ag.drop_duplicates("symbol").set_index("symbol")
        else:
            ag = current_symbols(ag, None, res["hgnc"]) if "hgnc" in res and human else as_given(ag)
            tg = ag.drop_duplicates("symbol").set_index("symbol")
        at = at.assign(gene=at["gene"].map(dict(zip(ag["source"], ag["symbol"])))).dropna(subset=["gene"])
    genes = pd.concat([var[["ensembl_id", "hgnc_id"]], tg.loc[~tg.index.isin(var.index), ["ensembl_id", "hgnc_id"]]])
    genes.index = genes.index.astype(str).rename("gene")
    genes["readout"], genes["target"] = genes.index.isin(var.index), genes.index.isin(tg.index)
    if "hgnc" in res and human:           # a target known by symbol only takes the Ensembl id of its HGNC entry
        e = res["hgnc"].dropna(subset=["ensembl_gene_id"]).set_index("hgnc_id")["ensembl_gene_id"]
        genes["ensembl_id"] = genes["ensembl_id"].fillna(genes["hgnc_id"].map(e))
    meta = {"species": cfg["species"], "n_genes": len(genes), "n_readout": int(genes["readout"].sum()),
            "n_targets": int(genes["target"].sum()), "descriptions": f"no source for species '{cfg['species']}' yet"}
    if at is not None:
        at.to_csv(os.path.join(d, "agent_targets.tsv"), sep="\t", index=False)
        meta["agent_targets"] = {"rows": len(at), "agents": int(at["agent"].nunique())}
    genes["description"] = None
    if sp is not None:
        genes, m = species_knowledge(genes, res)
        meta.update(m)
    elif "alliance" in res:
        nm = gene_names(genes.index, genes["ensembl_id"], genes["hgnc_id"], res["gene_info"], res["uniprot"], res["hgnc"])
        tab = describe.alliance_table(nm.index, nm["hgnc_id"], nm["full_names"], nm["names"], res["alliance"],
                                      max_words=FULL_TEXT)        # whole text; cards cut only over the token budget
        genes = genes.drop(columns=["hgnc_id", "description"]).join(nm[["entrez", "hgnc_id", "kind"]]).join(
            tab[["has_alliance", "description", "n_masked", "alliance"]])
        genes["names"], genes["full_names"] = nm["names"].map("|".join), nm["full_names"].map("|".join)
        meta["descriptions"] = {"source": f"Alliance of Genome Resources, {res['alliance_file']}",
                                "file_properties": res["alliance_meta"],
                                "rule": "describe.alliance_table, own names masked, whole text (no 30-word cut)",
                                "with_text": {r: int(genes.loc[genes[r], "has_alliance"].sum()) for r in ("readout", "target")}}
    if "annotations" in res:
        co = R.grch38_coords(genes["ensembl_id"].tolist(), list(genes.index), res["annotations"], res["hgnc_ensembl"])
        if cfg["var"]["coords"]:
            vc = var[["chr", "start", "end"]].dropna()
            inv = co.index.isin(vc.index)
            co.loc[inv, ["chr", "start", "end"]] = vc.loc[co.index[inv]].to_numpy()
            co.loc[inv, "coord_source"] = "var"
        genes = genes.join(co)
        meta["coordinates"] = co["coord_source"].value_counts().to_dict()
    genes.to_csv(os.path.join(d, "genes.tsv"), sep="\t")
    if cfg["pert_type"] in AGENTS:
        ut = _read_units(out)["units"]
        ag = {a for p in ut.loc[ut["kind"] == "perturbation", "pert_id"] for a in p.split("+")}
        agent_descriptions(ag, cfg["pert_type"], cfg["agents"]["descriptions"]).to_csv(
            os.path.join(d, "agents.tsv"), sep="\t", index=False)
        meta["agents"] = {"n": len(ag), "source": cfg["agents"]["descriptions"] or "none"}
    return _meta(d, t0, meta)


# ---- reading it back (stages 5-7) --------------------------------------------------------------------------

STAGES = {"ingest": ingest, "units": units, "summarize": summarize, "linear": linear, "knowledge": knowledge}


def load(out):
    """Everything stages 5-7 read from `out`: config, obs, var, qc, targets, units, cells, ctrl_of / cpos, the summary
    arrays (memory-mapped), genes (readout symbols = the gene axis of every array), scalars, noise, gene_table,
    agent_table, each stage's meta and the stage-3b linear arrays (lin_*, if built). Use it with effects,
    noise_reference and fold_change."""
    rd = lambda *p: pd.read_csv(os.path.join(out, *p), keep_default_na=False, na_values=[""])   # noqa: E731
    with open(os.path.join(out, "config.json")) as f:
        P = {"config": json.load(f), "obs": pd.read_parquet(os.path.join(out, "ingest", "obs.parquet")),
             "var": rd("ingest", "var.csv"), "qc": rd("ingest", "qc.csv"), "meta": {}}
    for st, sub in (("ingest", "ingest"), ("units", "units"), ("summarize", "summary"), ("linear", "linear"),
                    ("knowledge", "knowledge")):
        if os.path.exists(os.path.join(out, sub, "meta.json")):
            with open(os.path.join(out, sub, "meta.json")) as f:
                P["meta"][st] = json.load(f)
    if os.path.exists(os.path.join(out, "ingest", "targets.csv")):
        P["targets"] = rd("ingest", "targets.csv")
    if "units" in P["meta"]:
        P.update(_read_units(out))
    if "summarize" in P["meta"]:
        s = os.path.join(out, "summary")
        P.update({f[:-4]: np.load(os.path.join(s, f), mmap_mode="r") for f in os.listdir(s) if f.endswith(".npy")})
        P.update(genes=rd("summary", "genes.csv")["gene"].astype(str).tolist(), scalars=rd("summary", "scalars.csv"),
                 noise=dict(np.load(os.path.join(s, "noise.npz"))))
        if os.path.exists(os.path.join(s, "noise_matched.npz")):
            P["noise_matched"] = dict(np.load(os.path.join(s, "noise_matched.npz")))
    if "linear" in P["meta"]:
        s = os.path.join(out, "linear")
        P.update({f[:-4]: np.load(os.path.join(s, f), mmap_mode="r") for f in os.listdir(s) if f.endswith(".npy")})
    if "knowledge" in P["meta"]:
        P["gene_table"] = pd.read_csv(os.path.join(out, "knowledge", "genes.tsv"), sep="\t", index_col=0,
                                      keep_default_na=False, na_values=[""])
        if os.path.exists(os.path.join(out, "knowledge", "agents.tsv")):
            P["agent_table"] = pd.read_csv(os.path.join(out, "knowledge", "agents.tsv"), sep="\t")
    return P


def _meta(d, t0, meta):
    meta.update(seconds=round(time.time() - t0, 1), built=datetime.datetime.now().isoformat(timespec="seconds"))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return meta
