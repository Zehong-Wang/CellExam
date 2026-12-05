"""Shared Replogle 2022 CRISPRi cache and gene resources (M1, M2, M3, M7, T0 import this module).

`build_cache(screen)` reads one screen once and writes <data root>/cache/replogle/<screen>/:
    units.csv      one row per unit (target genes, the control unit, null pseudo-perturbations):
                   kind, split (train/dev/test by gene), cells, target coordinates, the target's
                   expression in controls and its measured knockdown
    targets_<COORDS_VERSION>.csv  GRCh38 coordinates of every target (write_target_coords); load()
                   puts them into units in place of the units.csv coordinates (caches built before
                   2026-11-08 gave non-readout targets an hg19 sgRNA position on the GRCh38 map)
    var.csv        readout genes with chr / start / end / ensembl_id and the control mean
    full_{mean,var,frac}.npy  units x genes, all cells of each unit;  full_n.npy (units)
    half_{mean,var,frac}.npy  splits x 2 x units x genes: half A (0) / half B (1) of each G3 split;
                              half_n.npy (splits x 2 x units)
    kd_full.npy, kd_half.npy  knockdown = mean CP10k of the target in its own cells / in the control
                              cells of the same half (NaN if the target is not a readout gene)
    bal_{mean,var,frac,n}.npy (K562_gwps only) targets shared with K562_essential, subsampled to the
                              essential half size: the cross-screen C_bio prediction (G2)
    cells.npz      per-cell split (int8, splits x cells), kept-after-balancing mask, null labels
    meta.json      settings, seeds and counts
Values are means over cells of log1p(counts / cell total * 1e4) (total = sum over the screen's
readout genes); var is the per-cell variance (ddof 0); frac the fraction of cells with count > 0.
Splits (G3): gem groups are dealt whole and shared by all units (splits.half_splits, shared=True),
so the two halves share no gem group; controls are a unit and are split too; cell counts are
balanced per unit and split (splits.balance_cells). In every split, `n_null` sets of control cells
per half become null000.. (splits.null_units); the control unit is the controls left over.
Units on one side only in a split have n = 0 there (NaN values).

`load(screen)` returns these files (arrays memory-mapped); `contrast` turns a half into LFC / z with
the one frozen rule (CONTRAST_VERSION) that every task uses.
"""
import datetime
import functools
import gzip
import hashlib
import json
import os
import re
import urllib.request

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import DATA_DIR, splits
from ..controls import stable_seed

SRC = os.path.join(DATA_DIR, "downloads", "scperturb")
SCREENS = {  # screen -> (file, fact-card key, day of readout after transduction)
    "K562_essential": ("ReplogleWeissman2022_K562_essential.h5ad", "K562", 6),
    "RPE1": ("ReplogleWeissman2022_rpe1.h5ad", "RPE1", 7),
    "K562_gwps": ("ReplogleWeissman2022_K562_gwps.h5ad", "K562", 8),
}
CONTROL = "non-targeting"
NULL = "null"            # G14 pseudo-perturbation prefix (null000, null001, ...)
CACHE = os.path.join(DATA_DIR, "cache", "replogle")
DOWNLOADS = os.path.join(DATA_DIR, "downloads")
COORDS_VERSION = "grch38-v1"        # targets_grch38-v1.csv: GENCODE v32 / Ensembl 112 target coordinates
CONTRAST_VERSION = "ctrl-floor-v1"  # contrast(): the rule frozen on 2026-11-08 (18:17); bump on any change
MIN_VAR = 1e-4                      # contrast(): floor of the control's per-cell variance


# ---- downloads with provenance ------------------------------------------------------------

def download(url, source, name, note=""):
    """Fetch url into <data root>/downloads/<source>/<name> (once) and append URL, date, size and md5
    to that folder's provenance.txt. Returns the local path."""
    folder = os.path.join(DOWNLOADS, source)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return path
    tmp = path + ".part"
    md5 = hashlib.md5()
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0 (vcbench)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            md5.update(block)
            f.write(block)
    os.replace(tmp, path)
    with open(os.path.join(folder, "provenance.txt"), "a", encoding="utf-8") as f:
        f.write(f"file: {name}\nurl: {url}\ndate: {datetime.datetime.now():%Y-%m-%d %H:%M}\n"
                f"size_bytes: {os.path.getsize(path)}\nmd5: {md5.hexdigest()}\nnote: {note}\n\n")
    return path


RESOURCES = {  # name -> (url, source folder, file, note)
    "string_links": ("https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
                     "string", "9606.protein.links.v12.0.txt.gz", "STRING v12.0 human links (combined score)"),
    "string_info": ("https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
                    "string", "9606.protein.info.v12.0.txt.gz", "STRING v12.0 protein id -> preferred name"),
    "go": ("https://current.geneontology.org/annotations/goa_human.gaf.gz", "go", "goa_human.gaf.gz",
           "GO annotations, human (GOA GAF 2.2)"),
    "gene2pubmed": ("https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz", "ncbi", "gene2pubmed.gz",
                    "NCBI gene2pubmed (all taxa)"),
    "gene_info": ("https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz", "ncbi",
                  "Homo_sapiens.gene_info.gz", "NCBI gene_info, human (GeneID -> symbol)"),
    "chronos": ("https://ndownloader.figshare.com/files/46489063", "depmap", "CRISPRGeneEffect_24Q2.csv",
                "DepMap 24Q2 Public CRISPRGeneEffect (Chronos), figshare 10.25452/figshare.plus.25880521.v1"),
    "depmap_models": ("https://ndownloader.figshare.com/files/46489732", "depmap", "Model_24Q2.csv",
                      "DepMap 24Q2 Public Model.csv"),
    "gencode_v32": ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.annotation.gtf.gz",
                    "gencode_v32", "gencode.v32.annotation.gtf.gz",
                    "GENCODE v32 (Ensembl 98), GRCh38: the reference of Cell Ranger GRCh38-2020-A"),
    "ensembl_112": ("https://ftp.ensembl.org/pub/release-112/gtf/homo_sapiens/Homo_sapiens.GRCh38.112.gtf.gz",
                    "ensembl_gtf", "Homo_sapiens.GRCh38.112.gtf.gz", "Ensembl 112 GRCh38 GTF"),
    "hgnc": ("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt", "hgnc",
             "hgnc_complete_set.txt", "HGNC complete set"),
}


def resource(name):
    """Local path of a downloaded resource (downloaded on first use)."""
    url, source, fname, note = RESOURCES[name]
    return download(url, source, fname, note)


# ---- splits of units into train / dev / test ---------------------------------------------

def unit_split(name):
    """train / dev / test for a unit, by a stable hash of its name: genes 70/10/20 (the same in
    every screen and task, so a test gene is never a training gene elsewhere), nulls 40/20/40."""
    r = stable_seed("replogle-split", name) % 100
    if name.startswith(NULL):
        return "train" if r < 40 else "dev" if r < 60 else "test"
    return "train" if r < 70 else "dev" if r < 80 else "test"


# ---- one pass over X ------------------------------------------------------------------------

def accumulate(path, codes, n_groups, target_col, ctrl_groups, rows_per_block=8000):
    """Single pass over the dense X of an h5ad. codes: (rows x cells) group of each cell in each row
    (-1 = none), so a cell can count in one group per row (one row per split, plus full data, ...).
    Returns per group: sum, sum of squares and count > 0 of log1p(CP10k) (float32, groups x genes),
    the cell count, the sum of each cell's CP10k of its own target (target_col per cell, -1 = none),
    and the CP10k sums of the groups in ctrl_groups (the knockdown reference)."""
    C = np.atleast_2d(codes)
    with h5py.File(path, "r") as f:
        X = f["X"]
        n, m = X.shape
        step = X.chunks[0] * max(1, rows_per_block // X.chunks[0]) if X.chunks else rows_per_block
        r, c = np.nonzero(C >= 0)
        G = sp.csc_matrix((np.ones(len(c), np.float32), (C[r, c], c)), shape=(n_groups, n))
        Gc = sp.csc_matrix(G[ctrl_groups], dtype=np.float64)
        s1, s2, pos = (np.zeros((n_groups, m), np.float32) for _ in range(3))
        kd, lin = np.zeros(n_groups), np.zeros((len(ctrl_groups), m))
        for a in range(0, n, step):
            b = X[a:a + step].astype(np.float64)
            tot = b.sum(axis=1)
            cp = b * np.divide(1e4, tot, out=np.zeros_like(tot), where=tot > 0)[:, None]
            Gr = G[:, a:a + step].tocsr()
            present = np.flatnonzero(np.diff(Gr.indptr))
            Gp = Gr[present]
            lb = np.log1p(cp).astype(np.float32)
            s1[present] += Gp @ lb
            s2[present] += Gp @ (lb * lb)
            pos[present] += Gp @ (b > 0).astype(np.float32)
            t = target_col[a:a + step]
            v = np.where(t >= 0, cp[np.arange(len(t)), np.maximum(t, 0)], 0.0)
            kd += Gr.astype(np.float64) @ v
            lin += Gc[:, a:a + step] @ cp
    return s1, s2, pos, np.asarray(G.sum(axis=1)).ravel().astype(int), kd, lin


def _moments(s1, s2, pos, n):
    n2 = n[:, None].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n2
        var = np.maximum(s2 / n2 - mean * mean, 0)
        frac = pos / n2
    return mean.astype(np.float32), var.astype(np.float32), frac.astype(np.float32)


# ---- target coordinates (for +-100 kb CRISPRi neighbour masking, G4) ------------------------

def gene_info():
    """NCBI gene_info (human): GeneID, Symbol, chromosome ('chr1' ...), ensembl id."""
    g = pd.read_csv(resource("gene_info"), sep="\t", usecols=["GeneID", "Symbol", "dbXrefs", "chromosome"],
                    dtype=str)
    g["ensembl"] = g["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)")[0]
    g["chr"] = "chr" + g["chromosome"].str.split("|").str[0]
    return g.drop(columns=["dbXrefs", "chromosome"])


def gtf_genes(path):
    """Gene features of a (gzipped) GTF: ensembl (id without version; PAR_Y copies dropped), symbol,
    chr ('chr1' ...), start, end (1-based, inclusive)."""
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.split("\t", 8)
            if line[0] == "#" or p[2] != "gene" or "_PAR_Y" in p[8]:
                continue
            name = re.search(r'gene_name "([^"]+)"', p[8])
            rows.append((re.search(r'gene_id "([^".]+)', p[8]).group(1), name.group(1) if name else None,
                         p[0] if p[0].startswith("chr") else "chr" + p[0], int(p[3]), int(p[4])))
    return pd.DataFrame(rows, columns=["ensembl", "symbol", "chr", "start", "end"])


@functools.lru_cache(maxsize=1)
def grch38_annotations():
    """The GRCh38 gene tables used for target coordinates, in priority order: GENCODE v32 (the 10x
    reference the Replogle var was built on; every var row with an id in v32 matches it exactly), then
    Ensembl 112 for ids v32 lacks."""
    return {"gencode_v32": gtf_genes(resource("gencode_v32")), "ensembl_112": gtf_genes(resource("ensembl_112"))}


@functools.lru_cache(maxsize=1)
def hgnc_ensembl():
    """HGNC approved and previous symbol -> set of Ensembl gene ids."""
    h = pd.read_csv(resource("hgnc"), sep="\t", usecols=["symbol", "prev_symbol", "ensembl_gene_id"], dtype=str)
    out = {}
    for sym, prev, ens in h.dropna(subset=["ensembl_gene_id"]).itertuples(index=False):
        for s in [sym] + (prev.split("|") if isinstance(prev, str) else []):
            out.setdefault(s.strip(), set()).add(ens)
    return out


def grch38_coords(ensembl_ids, symbols, annotations=None, hgnc=None):
    """GRCh38 chr / start / end and coord_source per gene (index = symbols), for +-100 kb masking.

    By Ensembl id in each annotation in order (grch38_annotations: 'gencode_v32', then 'ensembl_112');
    then, for genes still missing, by symbol ('<annotation>_symbol': GTF gene_name, or an HGNC approved /
    previous symbol mapped to its Ensembl id), as the span of all hits when they lie on one chromosome.
    Anything else gets NaN and coord_source 'none' (callers drop such genes, G4 cannot mask them)."""
    ann = grch38_annotations() if annotations is None else annotations
    hgnc = hgnc_ensembl() if hgnc is None else hgnc
    sym = [str(s) for s in symbols]
    ids = pd.Series(list(ensembl_ids), index=sym, dtype=object)
    out = pd.DataFrame({"chr": None, "start": np.nan, "end": np.nan, "coord_source": "none"},
                       index=pd.Index(sym, name="gene"))
    for name, g in ann.items():
        by_id = g.drop_duplicates("ensembl").set_index("ensembl")
        hit = (out["coord_source"] == "none").to_numpy() & ids.isin(by_id.index).to_numpy()
        out.loc[hit, ["chr", "start", "end"]] = by_id.loc[ids[hit], ["chr", "start", "end"]].to_numpy()
        out.loc[hit, "coord_source"] = name
    for name, g in ann.items():
        for s in out.index[out["coord_source"] == "none"]:
            rows = g[(g["symbol"] == s) | g["ensembl"].isin(hgnc.get(s, ()))]
            if len(rows) and rows["chr"].nunique() == 1:
                out.loc[s] = [rows["chr"].iloc[0], rows["start"].min(), rows["end"].max(), f"{name}_symbol"]
    out[["start", "end"]] = out[["start", "end"]].astype(float)
    return out


def target_coords(targets, ensembl_ids, var, annotations=None, hgnc=None):
    """GRCh38 coordinates of targets: the readout gene's var row ('var') when the target is measured,
    else grch38_coords. The hg19 sgRNA position (guide_pos) is never used as a coordinate."""
    targets = [str(t) for t in targets]
    out = grch38_coords(ensembl_ids, targets, annotations, hgnc)
    inv = out.index.isin(var.index)
    out.loc[inv, ["chr", "start", "end"]] = var.loc[out.index[inv], ["chr", "start", "end"]].to_numpy()
    out.loc[inv, "coord_source"] = "var"
    out[["start", "end"]] = out[["start", "end"]].astype(float)
    return out


def target_table(obs, var):
    """Per target gene: Ensembl id, number of guide ids, the median sgRNA position parsed from guide_id
    (guide_pos; hg19 / GRCh37, NOT comparable with the GRCh38 var), and GRCh38 coordinates
    (target_coords: the var row if the target is a readout gene, else GENCODE v32 / Ensembl 112)."""
    o = obs.loc[obs["gene"].astype(str) != CONTROL, ["gene", "gene_id", "guide_id"]].astype(str)
    pos = o.drop_duplicates("guide_id").assign(
        p=lambda d: d["guide_id"].map(lambda s: np.median([int(x) for x in re.findall(r"_[+-]_(\d+)\.", s)])))
    t = pd.DataFrame({"ensembl_id": o.groupby("gene")["gene_id"].first(),
                      "n_guide_ids": o.groupby("gene")["guide_id"].nunique(),
                      "guide_pos": pos.groupby("gene")["p"].median()})
    t["target_in_var"] = t.index.isin(var.index)
    return t.join(target_coords(t.index, t["ensembl_id"], var))


def write_target_coords(folder, annotations=None, hgnc=None):
    """Write <folder>/targets_<COORDS_VERSION>.csv (+ .json: version, sources, counts) from the cache's
    units.csv / var.csv, without touching them; load() then uses these coordinates. Returns the json."""
    u = pd.read_csv(os.path.join(folder, "units.csv"), index_col=0)
    var = pd.read_csv(os.path.join(folder, "var.csv"), index_col=0)
    t = u[u["kind"] == "target"]
    c = target_coords(t.index, t["ensembl_id"].where(t["ensembl_id"].notna(), None), var, annotations, hgnc)
    c.insert(0, "ensembl_id", t["ensembl_id"])
    c["guide_pos_hg19"] = t["guide_pos"]
    c.index.name = "unit"
    base = os.path.join(folder, f"targets_{COORDS_VERSION}")
    c.to_csv(base + ".csv")
    old = t["coord_source"].astype(str)
    guide = old == "gene_info+guide"
    off = np.maximum(0, np.maximum(c["start"] - t["start"], t["start"] - c["end"]))     # guide point vs gene
    far = guide & c["start"].notna() & ((t["chr"] != c["chr"]) | (off > 1e5))
    info = {"version": COORDS_VERSION, "file": os.path.basename(base) + ".csv",
            "rule": "var row if the target is a readout gene, else GRCh38 gene by Ensembl id in GENCODE v32, then "
                    "Ensembl 112, then by symbol (GTF gene_name / HGNC previous symbol); else none (NaN)",
            "sources": {k: RESOURCES[k][0] for k in ("gencode_v32", "ensembl_112", "hgnc")},
            "n_targets": int(len(c)), "coord_source": {k: int(v) for k, v in c["coord_source"].value_counts().items()},
            "units_csv_coord_source": {k: int(v) for k, v in old.value_counts().items()},
            "n_hg19_guide_rows_off_by_more_than_100kb": int(far.sum()),
            "built": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(base + ".json", "w") as f:
        json.dump(info, f, indent=1)
    return info


# ---- the cache ------------------------------------------------------------------------------

def _subsample(labels, n_per_unit, seed):
    """Keep at most n_per_unit[label] random cells of each label in n_per_unit (others dropped)."""
    keep = np.zeros(len(labels), dtype=bool)
    rng = np.random.default_rng(seed)
    s = pd.Series(np.arange(len(labels))).groupby(np.asarray(labels))
    for u, idx in s:
        if u in n_per_unit:
            idx = idx.to_numpy()
            keep[rng.choice(idx, min(len(idx), int(n_per_unit[u])), replace=False)] = True
    return keep


def build_cache(screen, n_splits=5, n_null=40, null_size=None, bal_from=None, out=None, path=None):
    """Build the cache of one screen (see the module docstring). bal_from: an already built cache
    (load(...)) whose balanced half sizes the 'bal' rows copy (K562_gwps <- K562_essential).
    path / out override the source h5ad and the output folder (tests)."""
    fname, card, day = SCREENS[screen]
    path = path or os.path.join(SRC, fname)
    out = out or os.path.join(CACHE, screen)
    os.makedirs(out, exist_ok=True)
    a = ad.read_h5ad(path, backed="r")
    obs, var = a.obs, a.var.copy()
    gene = obs["gene"].astype(str).to_numpy()
    gem = obs["batch"].astype(int).to_numpy()
    H = splits.half_splits(gene, blocks=gem, n_splits=n_splits, seed=0, shared=True)
    targets = sorted(set(gene) - {CONTROL})
    if null_size is None:  # median balanced half size of the targets in split 0
        k0 = splits.balance_cells(gene, H[0], seed=stable_seed("balance", screen, 0))
        cnt = pd.Series(gene[k0 & (H[0] == 0)]).value_counts()
        null_size = int(cnt.drop(CONTROL, errors="ignore").median())
    nulls = [f"{NULL}{i:03d}" for i in range(n_null)]
    units = targets + [CONTROL] + nulls
    uidx = pd.Series(np.arange(len(units)), index=units)
    U, S = len(units), n_splits
    labels, keeps = [], []
    for k in range(S):
        lab = splits.null_units(gene, H[k], CONTROL, n_null, null_size, seed=stable_seed("null", screen, k),
                                prefix=NULL)
        labels.append(lab)
        keeps.append(splits.balance_cells(lab, H[k], seed=stable_seed("balance", screen, k)))
    rows = [np.where(keeps[k] & (H[k] >= 0), k * 2 * U + 2 * uidx[labels[k]].to_numpy() + H[k], -1) for k in range(S)]
    rows.append(2 * S * U + uidx[gene].to_numpy())
    n_rows = 2 * S + 1
    bal_n = None
    if bal_from is not None:  # cross-screen C_bio: match the other screen's balanced half size
        hn = bal_from["half_n"]
        ref = pd.Series(np.round(np.where(hn > 0, hn, np.nan)[:, 0].astype(float).mean(axis=0)),
                        index=bal_from["units"].index)
        want = ref[ref.index.isin(targets + [CONTROL])].dropna()
        keep_bal = _subsample(gene, want.to_dict(), seed=stable_seed("bal", screen))
        rows.append(np.where(keep_bal, n_rows * U + uidx[gene].to_numpy(), -1))
        n_rows += 1
    codes = np.stack(rows).astype(np.int64)
    tt = target_table(obs, var)
    col = pd.Series(np.arange(a.n_vars), index=var.index)
    tcol_unit = np.array([col.get(u, -1) if u in tt.index and tt.at[u, "target_in_var"] else -1 for u in units])
    target_col = tcol_unit[uidx[gene].to_numpy()]
    ctrl_groups = [k * 2 * U + 2 * uidx[CONTROL] + h for k in range(S) for h in (0, 1)] + [2 * S * U + uidx[CONTROL]]
    a.file.close()
    s1, s2, pos, n, kd_sum, lin = accumulate(path, codes, n_rows * U, target_col, ctrl_groups)
    mean, var_, frac = _moments(s1, s2, pos, n)
    del s1, s2, pos
    ctrl_lin = lin / n[ctrl_groups][:, None]                       # control CP10k mean per gene
    with np.errstate(invalid="ignore", divide="ignore"):
        kd_mean = kd_sum / n
        ref = np.full(n_rows * U, np.nan)                            # control of the same half / full
        blocks = [slice(k * 2 * U + h, (k + 1) * 2 * U, 2) for k in range(S) for h in (0, 1)]
        for j, blk in enumerate(blocks + [slice(2 * S * U, (2 * S + 1) * U)]):
            ref[blk] = np.where(tcol_unit >= 0, ctrl_lin[j, np.maximum(tcol_unit, 0)], np.nan)
        kd = (kd_mean / ref).astype(np.float32)
    hs = slice(0, 2 * S * U)
    half = lambda x: x[hs].reshape(S, U, 2, *x.shape[1:]).swapaxes(1, 2)  # (S, 2, U, ...)
    np.save(f"{out}/half_mean.npy", half(mean)); np.save(f"{out}/half_var.npy", half(var_))
    np.save(f"{out}/half_frac.npy", half(frac)); np.save(f"{out}/half_n.npy", half(n))
    np.save(f"{out}/kd_half.npy", half(kd))
    fs = slice(2 * S * U, (2 * S + 1) * U)
    for name, x in (("mean", mean), ("var", var_), ("frac", frac), ("n", n)):
        np.save(f"{out}/full_{name}.npy", x[fs])
    np.save(f"{out}/kd_full.npy", kd[fs])
    if bal_from is not None:
        bs = slice((2 * S + 1) * U, (2 * S + 2) * U)
        for name, x in (("mean", mean), ("var", var_), ("frac", frac), ("n", n)):
            np.save(f"{out}/bal_{name}.npy", x[bs])
    np.savez_compressed(f"{out}/cells.npz", halves=H, keep=np.stack(keeps),
                        null=np.stack([np.where(np.char.startswith(np.asarray(l, dtype=str), NULL),
                                                uidx.reindex(l).fillna(-1).to_numpy() - uidx[nulls[0]], -1)
                                       for l in labels]).astype(np.int16),
                        cell_barcode=obs.index.to_numpy().astype(str))
    hn = half(n)
    ut = pd.DataFrame(index=pd.Index(units, name="unit"))
    ut["kind"] = ["target"] * len(targets) + ["control"] + ["null"] * n_null
    ut["split"] = [unit_split(u) if u != CONTROL else "" for u in units]
    ut["n_cells"] = n[fs]
    ut["n_half_mean"] = np.where(hn > 0, hn, np.nan)[:, 0].mean(axis=0)
    ut["n_splits_both_halves"] = ((hn[:, 0] > 0) & (hn[:, 1] > 0)).sum(axis=0)
    ut = ut.join(tt)
    ic = int(uidx[CONTROL])
    ut["ctrl_cp10k"] = np.where(tcol_unit >= 0, ctrl_lin[-1, np.maximum(tcol_unit, 0)], np.nan)
    ut["ctrl_frac"] = np.where(tcol_unit >= 0, frac[fs][ic, np.maximum(tcol_unit, 0)], np.nan)
    ut["kd_full"] = kd[fs]
    ut.to_csv(f"{out}/units.csv")
    v = var[["chr", "start", "end", "ensembl_id"]].copy()
    v["ctrl_mean"] = mean[fs][ic]
    v["ctrl_frac"] = frac[fs][ic]
    v["ctrl_cp10k"] = ctrl_lin[-1]
    v.index.name = "gene"
    v.to_csv(f"{out}/var.csv")
    write_target_coords(out)
    meta = {"screen": screen, "source": path, "source_bytes": os.path.getsize(path), "fact_card": card,
            "readout_day": day, "n_splits": S, "split": "splits.half_splits(gene, blocks=gem group, seed=0, shared=True)",
            "balance_seed": "stable_seed('balance', screen, k)", "null_seed": "stable_seed('null', screen, k)",
            "n_null": n_null, "null_size": null_size, "n_units": U, "n_targets": len(targets),
            "n_genes": int(a.n_vars), "normalisation": "log1p(counts / cell total * 1e4)",
            "gem_groups_per_half": [[int(np.unique(gem[H[k] == h]).size) for h in (0, 1)] for k in range(S)],
            "control_cells_per_half": hn[:, :, ic].tolist(), "bal_from": None if bal_from is None else
            bal_from["meta"]["screen"], "built": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def var_names(screen):
    """Readout gene names of a screen, read from the source h5ad (no cache needed)."""
    with h5py.File(os.path.join(SRC, SCREENS[screen][0]), "r") as f:
        return [x.decode() if isinstance(x, bytes) else str(x) for x in f["var"][f["var"].attrs["_index"]][:]]


def load(screen, root=None):
    """The cache of one screen: arrays (memory-mapped), 'units' and 'var' DataFrames, 'meta'."""
    d = os.path.join(root or CACHE, screen)
    out = {f[:-4]: np.load(os.path.join(d, f), mmap_mode="r") for f in os.listdir(d) if f.endswith(".npy")}
    out["units"] = pd.read_csv(os.path.join(d, "units.csv"), index_col=0, keep_default_na=False,
                               na_values=[""], dtype={"split": str})
    out["units"]["split"] = out["units"]["split"].fillna("")
    out["var"] = pd.read_csv(os.path.join(d, "var.csv"), index_col=0)
    with open(os.path.join(d, "meta.json")) as f:
        out["meta"] = json.load(f)
    tpath = os.path.join(d, f"targets_{COORDS_VERSION}.csv")
    if os.path.exists(tpath):        # GRCh38 target coordinates replace the units.csv ones
        tc = pd.read_csv(tpath, index_col=0)
        cols = ["chr", "start", "end", "coord_source"]
        u = out["units"]
        u[cols] = u[cols].astype(object)
        u.loc[tc.index, cols] = tc[cols].to_numpy(object)
        u[["start", "end"]] = u[["start", "end"]].astype(float)
        out["meta"]["coords_version"] = COORDS_VERSION
    elif (out["units"]["coord_source"] == "gene_info+guide").any():
        raise ValueError(f"{d}: units.csv has hg19 sgRNA positions as coordinates; run write_target_coords('{d}')")
    else:
        out["meta"]["coords_version"] = None
    return out


def contrast(mean, var, n, ctrl):
    """LFC (difference of mean log1p CP10k), its SE and z of every unit (rows) vs the control row
    `ctrl` of the same half. mean / var: units x genes, n: units.

    Frozen rule CONTRAST_VERSION = 'ctrl-floor-v1' (in use since 2026-11-08 18:17):
        lfc = mean - mean[ctrl];  vc = max(var[ctrl], MIN_VAR);  se = sqrt(max(var, vc) / n + vc / n[ctrl]).
    A unit's per-cell variance is floored at the control's: for a small unit and a sparse gene the
    sample variance is often 0 (every cell zero), which made |z| absurdly large (~25 in null units).
    Every task takes LFC / SE / z from here (no local copies) and records CONTRAST_VERSION with its
    outputs; tests/test_replogle.py pins the numbers, so a change needs a new version and a rebuild
    of every consumer."""
    mean, var, n = np.asarray(mean, float), np.asarray(var, float), np.asarray(n, float)
    lfc = mean - mean[ctrl]
    vc = np.maximum(var[ctrl], MIN_VAR)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(np.maximum(var, vc) / n[:, None] + vc / n[ctrl])
    return lfc, se, lfc / se


# ---- name-level gene resources (classical / trivial baselines) --------------------------------

def string_scores(genes, min_score=150):
    """STRING v12 combined scores (0-1000) among `genes` (STRING preferred names), both directions:
    DataFrame a, b, score."""
    info = pd.read_csv(resource("string_info"), sep="\t", usecols=[0, 1])
    name = dict(zip(info.iloc[:, 0], info.iloc[:, 1]))
    links = pd.read_csv(resource("string_links"), sep=" ")
    links = links[links["combined_score"] >= min_score]
    a, b = links["protein1"].map(name), links["protein2"].map(name)
    g = set(map(str, genes))
    keep = a.isin(g) & b.isin(g)
    return pd.DataFrame({"a": a[keep].to_numpy(), "b": b[keep].to_numpy(),
                         "score": links.loc[keep, "combined_score"].to_numpy()})


def go_terms():
    """GO terms per gene symbol (GOA human GAF; all three aspects; NOT-qualified lines dropped)."""
    gaf = pd.read_csv(resource("go"), sep="\t", comment="!", header=None, usecols=[2, 3, 4], dtype=str)
    gaf = gaf[~gaf[3].str.contains("NOT", na=False)]
    return gaf.groupby(2)[4].agg(lambda s: frozenset(s))


def name_priors(ensembl_ids):
    """Name-only priors per target (index = Ensembl id): PubMed record count (NCBI gene2pubmed),
    DepMap 24Q2 Chronos gene effect in K562 (ACH-000551, looked up in Model.csv) and its mean over
    all screened lines (no RPE1 parent line is screened in DepMap)."""
    info = gene_info().dropna(subset=["ensembl"]).drop_duplicates("ensembl").set_index("ensembl")
    gid = info["GeneID"].reindex(list(ensembl_ids))
    counts = pd.concat(c.loc[c["#tax_id"] == 9606, "GeneID"] for c in
                       pd.read_csv(resource("gene2pubmed"), sep="\t", usecols=[0, 1], chunksize=5_000_000)
                       ).astype(str).value_counts()
    models = pd.read_csv(resource("depmap_models"), usecols=["ModelID", "StrippedCellLineName"])
    k562 = models.loc[models["StrippedCellLineName"] == "K562", "ModelID"].iloc[0]
    ch = pd.read_csv(resource("chronos"), index_col=0)
    ch.columns = ch.columns.str.extract(r"\((\d+)\)$")[0].to_numpy()
    out = pd.DataFrame(index=pd.Index(list(ensembl_ids), name="ensembl_id"))
    out["entrez"] = gid.to_numpy()
    out["pubmed"] = counts.reindex(gid.fillna("-").to_numpy()).fillna(0).to_numpy()
    out["chronos_K562"] = ch.loc[k562].reindex(gid.fillna("-").to_numpy()).to_numpy()
    out["chronos_mean"] = ch.mean().reindex(gid.fillna("-").to_numpy()).to_numpy()
    out.attrs["k562_model"] = k562
    return out
