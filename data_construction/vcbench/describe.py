"""Gene descriptions and data cards for expression-list prompts (prototype desc_v1; M2 first).

No model is involved anywhere: every description is database text with fixed, rule-based edits.

Descriptions (`gene_table`): NCBI Gene full name (Full_name_from_nomenclature_authority, else the
`description` column) + the first sentence(s) of the UniProtKB/Swiss-Prot 'Function [CC]' comment,
cut to MAX_WORDS words in total (a sentence that does not fit is cut at a word and ends with '...').
Edits: evidence tags ({ECO:...}) and citation parentheses ((PubMed:...), (By similarity), (Probable),
(Ref.n)) are removed; '(Microbial infection)' blocks are skipped when another block exists; the
gene's own symbol and its aliases are replaced by 'this gene' (full name) / 'this protein'
(function). Genes without a UniProt function get the full name only, genes with neither
NO_ANNOTATION.

Leak measures (`leak_flags`): after the edits a description can still nearly spell its hidden
symbol, because HGNC symbols abbreviate HGNC names ('prefoldin subunit 4' -> PFDN4). `stem_shown`:
the symbol's letter stem is a word of the text (HAUS3 <- 'HAUS augmin like complex subunit 3');
`decoded`: a fixed abbreviation decoder (`decode`) picks the true symbol as its unique best match
among a list of symbols (e.g. every gene of the screen). Both are lower bounds for a reader that
knows gene nomenclature.

Data card (`technical_block`, `gene_line`, `noise_ladder`, `phase_calls`): technical context (cells,
depth, mitochondrial fraction, cell-cycle phase, number of changed genes and a control-vs-control
noise reference of matched cell number) and one line per listed gene with control expression,
log2 fold change [95% CI] and z. Views: D = IDs + descriptions, N = names, ND = names +
descriptions, C = IDs only, Dk = descriptions without data.

desc_v2 (`read_alliance`, `alliance_description`, `alliance_table`): the Alliance of Genome Resources
automated gene description is the only source (Kishore et al. 2020, Database baaa037: template
sentences built from GO / Disease Ontology annotations). No full name is shown; the gene's own full and
previous names (case-insensitive phrases) and its symbols / aliases / previous symbols (case-sensitive
words) are replaced by 'this gene' (`mask_own`); whole sentences up to MAX_WORDS words (`truncate`);
genes without an Alliance description get NO_ANNOTATION.
"""
import gzip
import json
import re
import urllib.request

import numpy as np
import pandas as pd

MAX_WORDS = 30
NO_ANNOTATION = "No functional annotation available."
UNIPROT_URL = ("https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=tsv&query=%28organism_id%3A9606%29"
               "%20AND%20%28reviewed%3Atrue%29&fields=accession%2Cgene_primary%2Cgene_synonym%2Cprotein_name%2C"
               "cc_function%2Cxref_geneid%2Cxref_hgnc")
# aliases that are ordinary scientific abbreviations: never replaced (the official symbol always is)
STOP_ALIASES = {"DNA", "RNA", "MRNA", "TRNA", "RRNA", "ATP", "ADP", "AMP", "GTP", "GDP", "NAD", "NADH", "NADP",
                "NADPH", "FAD", "FMN", "COA", "MHC", "CELL", "CAN", "SET", "MAX", "MAP", "ALL", "AIM", "ACT"}


# ---- sources ----------------------------------------------------------------------------------

def download_uniprot(download):
    """Fetch UniProtKB/Swiss-Prot human entries (accession, genes, protein name, function, GeneID,
    HGNC) as gzipped TSV with `download(url, source, name, note)` (replogle.download: provenance)."""
    try:
        req = urllib.request.Request(UNIPROT_URL.replace("/stream?", "/search?size=1&"), method="HEAD")
        release = urllib.request.urlopen(req, timeout=60).headers.get("X-UniProt-Release", "unknown")
    except OSError:
        release = "unknown"
    return download(UNIPROT_URL, "uniprot", "uniprot_human_reviewed_function.tsv.gz",
                    f"UniProtKB/Swiss-Prot human (reviewed), release {release}; fields accession, gene_primary, "
                    "gene_synonym, protein_name, cc_function, xref_geneid, xref_hgnc")


def read_uniprot(path):
    """One row per reviewed entry: accession, primary, synonyms (list), protein, function (raw),
    geneids (list of str)."""
    u = pd.read_csv(path, sep="\t", dtype=str, compression="gzip").fillna("")
    u.columns = ["accession", "primary", "synonyms", "protein", "function", "geneid", "hgnc"]
    u["synonyms"] = u["synonyms"].str.split()
    u["geneids"] = u["geneid"].map(lambda s: [x for x in s.split(";") if x.strip()])
    return u


def read_gene_info(path):
    """NCBI gene_info (human): GeneID, Symbol, synonyms (list), full_name, ensembl."""
    g = pd.read_csv(path, sep="\t", dtype=str, usecols=["GeneID", "Symbol", "Synonyms", "dbXrefs", "description",
                                                       "Full_name_from_nomenclature_authority"])
    full = g["Full_name_from_nomenclature_authority"]
    g["full_name"] = full.where(full.notna() & (full != "-"), g["description"]).replace("-", "")
    g["synonyms"] = g["Synonyms"].map(lambda s: [] if s == "-" or not isinstance(s, str) else s.split("|"))
    g["ensembl"] = g["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)")[0]
    return g[["GeneID", "Symbol", "synonyms", "full_name", "ensembl"]]


def read_hgnc(path):
    """HGNC complete set: entrez_id -> aliases + previous symbols (list)."""
    h = pd.read_csv(path, sep="\t", dtype=str, usecols=["symbol", "alias_symbol", "prev_symbol", "entrez_id"])
    names = (h["alias_symbol"].fillna("") + "|" + h["prev_symbol"].fillna("") + "|" + h["symbol"])
    return {e: [x for x in n.split("|") if x] for e, n in zip(h["entrez_id"], names) if isinstance(e, str)}


# ---- text edits ---------------------------------------------------------------------------------

_CITE = re.compile(r"^(PubMed:\d+|Ref\.\d+|By similarity|Probable|Similarity)$")
_ABBR = r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bal\.)(?<!\bapprox\.)(?<!\bca\.)"


def clean_function(text):
    """UniProt 'Function [CC]' -> plain text: blocks split at 'FUNCTION:', '(Microbial infection)'
    blocks dropped when another exists, '[Isoform n]:' labels, {ECO:...} tags and citation parentheses
    removed, spaces normalised."""
    blocks = [b.strip(" ;") for b in re.split(r"FUNCTION:\s*", text or "") if b.strip(" ;")]
    own = [b for b in blocks if not b.startswith("(Microbial infection)")]
    out = []
    for b in own or blocks:
        b = re.sub(r"\s*\{ECO:[^}]*\}", "", b)
        b = re.sub(r"\s*\(([^()]*)\)",
                   lambda m: "" if all(_CITE.match(x.strip()) for x in re.split(r"[,;]| and ", m.group(1))) else m.group(0), b)
        b = re.sub(r"^\[[^\]]*\]:\s*", "", b)
        out.append(b)
    t = " ".join(out)
    t = re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s+", " ", t))
    return re.sub(r"\.{2,}", ".", t).strip()


def sentences(text):
    """Split at '. ' before a capital letter or '(' (not after e.g., i.e., vs., al., approx., ca.)."""
    return [s for s in re.split(_ABBR + r"(?<=\.)\s+(?=[A-Z(])", text) if s]


def mask_names(text, names, repl):
    """Replace whole-word, case-sensitive occurrences of any name by repl (longest first).
    Returns (text, number of replacements)."""
    n = 0
    for nm in sorted(set(names), key=len, reverse=True):
        text, k = re.subn(rf"(?<![A-Za-z0-9]){re.escape(nm)}(?![A-Za-z0-9])", repl, text)
        n += k
    return text, n


def aliases(official, others):
    """Names replaced in a gene's description: every official symbol, plus aliases of >= 3 characters
    that contain a digit or have >= 4 characters and are not ordinary abbreviations (STOP_ALIASES)."""
    keep = {x for x in official if x}
    keep |= {x for x in others if len(x) >= 3 and (any(c.isdigit() for c in x) or len(x) >= 4)
             and x.upper() not in STOP_ALIASES}
    return keep


def short_description(full_name, function, names, max_words=MAX_WORDS):
    """'<full name>: <first sentence(s) of the function>' with names masked, at most max_words words.
    Returns (description, number of masked names)."""
    name, n1 = mask_names(full_name or "", names, "this gene")
    func, n2 = mask_names(function or "", names, "this protein")
    words = name.split()[:max_words]
    left = max_words - len(words)
    body = []
    for s in sentences(func):
        w = s.split()
        if len(w) <= left:
            body += w
            left -= len(w)
        else:
            if not body and left >= 4:
                body += w[:left - 1] + [w[left - 1].rstrip(".,;:") + "..."]
            break
    if not words and not body:
        return NO_ANNOTATION, 0
    text = " ".join(words) + (": " + " ".join(body) if body else "")
    return text if body else text + ".", n1 + n2


def gene_table(genes, ensembl, gene_info, uniprot, hgnc, max_words=MAX_WORDS):
    """One row per gene symbol of the data: entrez, uniprot accession, full name, cleaned function,
    description, masked-name count. GeneID by current NCBI symbol (what a reader of the name assumes), else
    by Ensembl id (renamed / clone-named genes), else a unique NCBI synonym;
    the UniProt entry is the reviewed entry carrying that GeneID (primary gene name equal to the NCBI
    symbol first, then one with a function, then the lowest accession)."""
    by_e = gene_info.dropna(subset=["ensembl"]).drop_duplicates("ensembl", keep=False).set_index("ensembl")["GeneID"]
    by_s = gene_info.drop_duplicates("Symbol").set_index("Symbol")["GeneID"]
    syn = gene_info.explode("synonyms").dropna(subset=["synonyms"]).drop_duplicates("synonyms", keep=False)
    by_y = syn.set_index("synonyms")["GeneID"]
    gi = gene_info.set_index("GeneID")
    up = uniprot.explode("geneids").dropna(subset=["geneids"])
    up = up.assign(has=up["function"] != "").sort_values(["has", "accession"], ascending=[False, True])
    by_g = dict(tuple(up.groupby("geneids", sort=False)))
    rows = []
    for g, e in zip(genes, ensembl):
        gid = by_s.get(g) if g in by_s.index else by_e.get(e) if isinstance(e, str) and e in by_e.index else by_y.get(g)
        info = gi.loc[gid] if gid in gi.index else None
        hits = by_g.get(gid, up.iloc[:0])
        if info is not None and (hits["primary"] == info["Symbol"]).any():
            hits = hits[hits["primary"] == info["Symbol"]]
        u = hits.iloc[0] if len(hits) else None
        official = {g} | ({info["Symbol"]} if info is not None else set()) | ({u["primary"]} if u is not None else set())
        others = (list(info["synonyms"]) if info is not None else []) + (list(u["synonyms"]) if u is not None else []) \
            + hgnc.get(gid, [])
        names = aliases(official, others)
        full = info["full_name"] if info is not None else ""
        func = clean_function(u["function"]) if u is not None else ""
        desc, nm = short_description(full, func, names, max_words)
        rows.append({"gene": g, "entrez": gid, "uniprot": u["accession"] if u is not None else None,
                     "full_name": full, "function": func, "has_function": bool(func), "description": desc,
                     "n_masked": nm, "names": "|".join(sorted(names))})
    return pd.DataFrame(rows).set_index("gene")


# ---- desc_v2: Alliance automated gene descriptions only ------------------------------------------

def read_alliance(path):
    """Alliance GENE-DESCRIPTION-JSON file of one species (gzipped): {gene id ('HGNC:n' for human):
    description} for the entries with a non-empty description, and the file's overall_properties."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    return {e["gene_id"]: e["description"] for e in d["data"] if e.get("description")}, d["overall_properties"]


def mask_own(text, full_names, names, repl="this gene"):
    """A gene's own full / previous names (case-insensitive whole phrases, longest first), then its own
    symbols / aliases / previous symbols (case-sensitive whole words, mask_names) -> repl.
    Returns (text, number of replacements)."""
    n = 0
    for nm in sorted({x for x in full_names if x}, key=lambda x: (-len(x), x)):
        text, k = re.subn(rf"(?<![A-Za-z0-9]){re.escape(nm)}(?![A-Za-z0-9])", repl, text, flags=re.I)
        n += k
    text, k = mask_names(text, names, repl)
    return text, n + k


def truncate(text, max_words=MAX_WORDS):
    """Whole sentences (`sentences`) while they fit in max_words words; a first sentence that does not
    fit is cut at a word and ends with '...'."""
    body, left = [], max_words
    for s in sentences(text):
        w = s.split()
        if len(w) <= left:
            body += w
            left -= len(w)
        else:
            if not body:
                body = w[:max_words - 1] + [w[max_words - 1].rstrip(".,;:") + "..."]
            break
    return " ".join(body)


def alliance_description(text, full_names, names, max_words=MAX_WORDS):
    """Shown description of one gene from its verbatim Alliance text: own names masked (mask_own ->
    'this gene'), cut to whole sentences (truncate); NO_ANNOTATION if there is no Alliance text.
    Returns (description, number of masked names)."""
    if not text or not text.strip():
        return NO_ANNOTATION, 0
    t, n = mask_own(text, full_names, names)
    return truncate(t, max_words) or NO_ANNOTATION, n


def alliance_table(genes, hgnc_ids, full_names, names, alliance, max_words=MAX_WORDS):
    """One row per gene (index = gene): hgnc_id, the verbatim Alliance text ('' if none), has_alliance,
    the shown description (alliance_description) and the masked-name count. alliance: read_alliance()[0];
    full_names / names: per gene, the phrases / symbols that mask_own replaces."""
    rows = []
    for g, h, fn, nm in zip(genes, hgnc_ids, full_names, names):
        raw = alliance.get(h, "") if isinstance(h, str) else ""
        desc, n = alliance_description(raw, fn, nm, max_words)
        rows.append({"gene": g, "hgnc_id": h if isinstance(h, str) else None, "alliance": raw,
                     "has_alliance": bool(raw), "description": desc, "n_masked": n})
    return pd.DataFrame(rows).set_index("gene")


# ---- leak measures --------------------------------------------------------------------------------

def stem(symbol):
    """Leading letters of a symbol (PFDN4 -> PFDN, MAPKAPK5-AS1 -> MAPKAPK) and its digit groups."""
    s = str(symbol)
    m = re.match(r"[A-Za-z]+", s)
    return (m.group(0) if m else ""), re.findall(r"\d+", s)


def spell_score(symbol, text):
    """Abbreviation score of symbol for text, or None: the stem's letters must appear in order in the
    text's letters starting with its first letter, each digit group of the symbol must be a number in
    the text, and a final digit group with trailing letters must appear with them (7B in 'subunit 7B',
    7a in 'L7a'). Score = (digit groups, stem letters on word starts, stem length)."""
    st, digits = stem(symbol)
    letters = re.sub(r"[^a-z]", "", text.lower())
    if not st or not letters or letters[0] != st[0].lower():
        return None
    nums = set(re.findall(r"\d+", text))
    if any(d not in nums for d in digits):
        return None
    tail = re.search(r"(\d+[A-Za-z]+)$", str(symbol))
    if tail and not re.search(rf"(?<!\d){tail.group(1)}(?![A-Za-z0-9])", text, re.I):
        return None
    starts = {0}
    pos = 0
    for w in re.findall(r"[A-Za-z]+", text):
        starts.add(pos)
        pos += len(w)
    i, hit = 0, 0
    for ch in st.lower():
        i = letters.find(ch, i)
        if i < 0:
            return None
        hit += i in starts
        i += 1
    return len(digits), hit, len(st)


def symbol_index(symbols):
    """Symbols grouped by lower-case first letter (decode only scores symbols sharing the text's)."""
    out = {}
    for s in sorted(set(map(str, symbols))):
        out.setdefault(s[:1].lower(), []).append(s)
    return out


def decode(text, symbols):
    """Symbols with the best spell_score for text (several on a tie; empty if none spells). symbols:
    a list, or a symbol_index (faster)."""
    if isinstance(symbols, dict):
        m = re.search(r"[A-Za-z]", text)
        symbols = symbols.get(m.group(0).lower(), []) if m else []
    best, out = None, []
    for s in symbols:
        sc = spell_score(s, text)
        if sc is not None and (best is None or sc > best):
            best, out = sc, [s]
        elif sc is not None and sc == best:
            out.append(s)
    return out


def leak_flags(symbol, text, symbols, names=()):
    """shown: an official symbol / alias is still a word of the text; stem_shown: the symbol's stem
    (>= 3 letters) is a word (case-insensitive); decoded: decode(text, symbols) is exactly [symbol]."""
    words = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)}
    toks = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-.]*[A-Za-z0-9]|[A-Za-z0-9]", text))
    st = stem(symbol)[0]
    return {"shown": any(n in toks for n in set(names) | {symbol}),
            "stem_shown": len(st) >= 3 and st.lower() in words,
            "decoded": decode(text, symbols) == [symbol]}


# ---- data card --------------------------------------------------------------------------------------

def fmt_expr(x):
    """Control expression (transcripts per 10k), two significant digits."""
    if not np.isfinite(x) or x <= 0:
        return "0"
    d = max(0, 1 - int(np.floor(np.log10(x))))
    return f"{round(x, d):,.{d}f}"


def fmt_signed(x, d):
    return f"{round(float(x), d) + 0.0:+.{d}f}"


def gene_line(label, desc, ctrl, l2, lo, hi, z):
    """'<label>[ - <desc>]; control 4.2 TP10k; log2FC +0.31 [+0.17, +0.45]; z +4.3' (the description's
    final period is dropped, an ellipsis kept)."""
    if desc and desc.endswith(".") and not desc.endswith("..."):
        desc = desc[:-1]
    head = label + (f" — {desc}" if desc else "")
    return (f"{head}; control {fmt_expr(ctrl)} TP10k; log2FC {fmt_signed(l2, 2)} [{fmt_signed(lo, 2)}, "
            f"{fmt_signed(hi, 2)}]; z {fmt_signed(z, 1)}")


def pct(x):
    return f"{100 * x:.0f}%"


def technical_block(t):
    """Technical context lines from a dict (keys: n, n_ctrl, channels, channels_total, umi, umi_ctrl,
    mito, mito_ctrl, phase, phase_ctrl (G1 / S / G2M fractions), n_changed, n_genes, noise_mean,
    noise_q95, noise_up, noise_dn, k)."""
    ph = lambda p: f"G1 {pct(p[0])}, S {pct(p[1])}, G2/M {pct(p[2])}"          # noqa: E731
    return "\n".join([
        f"- Cells: {t['n']:,} in this population and {t['n_ctrl']:,} control cells (guides that target no gene); "
        f"the population's cells come from {t['channels']} of the {t['channels_total']} 10x channels that also hold "
        "the control cells, so channel (batch) effects largely cancel in the comparison.",
        f"- Sequencing depth: median {t['umi']:,.0f} UMIs per cell in this population and {t['umi_ctrl']:,.0f} in the "
        f"controls; median mitochondrial share of UMIs {t['mito']:.1f}% and {t['mito_ctrl']:.1f}%.",
        f"- Cell-cycle phase (called per cell from S-phase and G2/M marker genes): {ph(t['phase'])} in this "
        f"population; {ph(t['phase_ctrl'])} in the controls.",
        f"- Changed genes: {t['n_changed']:,} of {t['n_genes']:,} measured genes have |z| > 3.",
        f"- Noise reference: comparing two random sets of control cells, one of the same size as this population, "
        f"gives on average {t['noise_mean']:.0f} genes with |z| > 3 (95% of such comparisons: at most "
        f"{t['noise_q95']:.0f}); there the {t['k']}th most increased gene has z about {fmt_signed(t['noise_up'], 1)} "
        f"and the {t['k']}th most decreased about {fmt_signed(t['noise_dn'], 1)}."])


def noise_ladder(pool, ref_mean, ref_var, ref_n, sizes, draws, seed, contrast, k=15, thr=3.0):
    """Control-vs-control reference: for each size n, `draws` sets of n cells drawn from `pool`
    (cells x genes, log1p CP10k; cells disjoint from the reference) are contrasted with the reference
    (mean / var / n) by `contrast` (replogle.contrast). Per draw: genes with |z| > thr, the k-th
    largest z and the k-th smallest z. Returns {size, count, up, dn} arrays (sizes x draws)."""
    rng = np.random.default_rng(seed)
    out = {"size": np.asarray(sizes), "count": [], "up": [], "dn": []}
    for n in sizes:
        c, u, d = [], [], []
        for _ in range(draws):
            x = pool[rng.choice(len(pool), min(n, len(pool)), replace=False)]
            z = contrast(np.vstack([x.mean(0), ref_mean]), np.vstack([x.var(0), ref_var]),
                         np.array([len(x), ref_n]), 1)[2][0]
            z = z[np.isfinite(z)]
            c.append(int((np.abs(z) > thr).sum()))
            u.append(np.sort(z)[-k])
            d.append(np.sort(z)[k - 1])
        for key, v in (("count", c), ("up", u), ("dn", d)):
            out[key].append(v)
    return {key: np.asarray(v, float) for key, v in out.items()}


def noise_at(ladder, n):
    """Noise reference at n cells (linear interpolation in log n of the per-size summaries):
    mean and 95th percentile of the count, median k-th largest / smallest z."""
    x, f = np.log(ladder["size"]), lambda v: float(np.interp(np.log(n), x, v))
    return {"noise_mean": f(ladder["count"].mean(1)), "noise_q95": f(np.quantile(ladder["count"], 0.95, axis=1)),
            "noise_up": f(np.median(ladder["up"], 1)), "noise_dn": f(np.median(ladder["dn"], 1))}


def phase_calls(X, ctrl, s_cols, g_cols, min_sd=0.05):
    """Cell-cycle phase per cell (0 = G1, 1 = S, 2 = G2/M): S / G2M score = mean over the phase's
    marker genes of the z of log1p CP10k against the control cells `ctrl` (rows of X); G1 when both
    scores are < 0, else the larger (Seurat's rule)."""
    mu, sd = X[ctrl].mean(0), np.maximum(X[ctrl].std(0), min_sd)
    Z = (X - mu) / sd
    s, g = Z[:, s_cols].mean(1), Z[:, g_cols].mean(1)
    return np.where((s < 0) & (g < 0), 0, np.where(s >= g, 1, 2))
