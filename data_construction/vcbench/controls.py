"""Control arms (design draft section 5) as pure, seeded functions.

A0 full | A1 no data | A2a genes renamed | A2b + entities anonymised | A2g renamed +
glossary | A2p per-item renaming | A3a data shuffled across items | A3b values shuffled
within a profile | A4 counterfactual metadata swap | A5 metadata stripped.
"""
import csv
import hashlib
import itertools
import os
import string

import numpy as np

from . import DATA_DIR

ARMS = ("A0", "A1", "A2a", "A2b", "A2g", "A2p", "A3a", "A3b", "A4", "A5")
NO_DATA = "(data not provided)"  # data block text for arm A1

_CONSONANTS = "BDFGKLMNPRSTVZ"
_VOWELS = "AEIOU"


def stable_seed(*parts):
    """Deterministic 32-bit seed from strings / ints (Python's hash() is salted per process). It is
    public: anyone can recompute it from the raw strings. Use it only for draws no prompt shows
    (splits, balancing, bootstrap); a draw a prompt shows uses items.salted_seed (G5)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _word(rng, n_letters):
    w = "".join((_CONSONANTS if i % 2 == 0 else _VOWELS)[rng.integers(5 if i % 2 else 14)]
                for i in range(n_letters))
    return w + str(rng.integers(1, 10)) if rng.random() < 0.4 else w


def make_code_table(genes, seed, vocabulary, style="word"):
    """Map every real gene name to a unique random code, consistently for a whole run.

    style 'word': pronounceable tokens (e.g. 'KOBAR2') whose letter count is drawn from the
    real names' lengths; style 'numeric': 'G004127'. No code equals (case-insensitively) a
    gene name or any symbol in `vocabulary` -- pass every real symbol you have. The table
    depends only on the set of genes and the seed.
    """
    genes = sorted({str(g) for g in genes})
    taken = {str(v).upper() for v in vocabulary} | {g.upper() for g in genes}
    rng = np.random.default_rng(seed)
    if style == "numeric":
        width = max(4, len(str(len(genes))) + 1)
        pool = [c for c in (f"G{i:0{width}d}" for i in range(10 ** width)) if c not in taken]
        codes = [pool[i] for i in rng.choice(len(pool), len(genes), replace=False)]
    elif style == "word":
        lengths = [min(max(len(g), 3), 6) for g in genes]
        codes, seen = [], set(taken)
        while len(codes) < len(genes):
            w = _word(rng, lengths[rng.integers(len(lengths))])
            if w not in seen:
                seen.add(w)
                codes.append(w)
    else:
        raise ValueError(f"unknown style {style!r}")
    return dict(zip(genes, codes))


def hgnc_vocabulary(path=None):
    """Every HGNC approved, alias and previous symbol: the vocabulary for make_code_table, so no
    code equals a real or former human gene name. Default file (download with provenance):
    <data root>/downloads/hgnc/hgnc_complete_set.txt. Add the var names of non-human data."""
    path = path or os.path.join(DATA_DIR, "downloads", "hgnc", "hgnc_complete_set.txt")
    vocab = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for col in ("symbol", "alias_symbol", "prev_symbol"):
                vocab.update(s.strip() for s in (row.get(col) or "").split("|") if s.strip())
    return vocab


def rename(names, table):
    """Map names through a table. A name missing from the table raises KeyError (no real name leaks)."""
    return [table[str(n)] for n in names]


def glossary(table, names=None):
    """'CODE = REAL' lines sorted by code (arm A2g), restricted to real `names` if given."""
    names = table.keys() if names is None else {str(n) for n in names}
    return "\n".join(f"{c} = {n}" for c, n in sorted((table[n], n) for n in names))


def entity_table(names, prefix, seed):
    """Anonymise entity names (cell line, perturbation, cell type) as '<prefix>-<letters>',
    e.g. {'K562': 'Line-P'}; labels are assigned at random, not in name order."""
    names = sorted({str(n) for n in names})
    width = 1
    while 26 ** width < len(names):
        width += 1
    labels = ["".join(t) for t in itertools.product(string.ascii_uppercase, repeat=width)]
    pick = np.random.default_rng(seed).choice(len(labels), len(names), replace=False)
    return {n: f"{prefix}-{labels[i]}" for n, i in zip(names, pick)}


def derangement(n, seed):
    """Uniform random permutation of range(n) with no fixed points (rejection sampling)."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2")
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def shuffle_across(n_items, seed, groups=None):
    """A3a: for each item, the index of the item whose data block it shows. A derangement,
    taken within `groups` if given (e.g. keep data inside the same context / gene panel)."""
    if groups is None:
        return derangement(n_items, seed)
    groups = np.asarray(groups)
    src = np.empty(n_items, dtype=int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        src[idx] = idx[derangement(len(idx), stable_seed(seed, g))]
    return src


def shuffle_within(values, seed):
    """A3b: permute values across genes; gene names stay where they are."""
    return np.random.default_rng(seed).permutation(np.asarray(values))


def strip_metadata(meta, keep=()):
    """A5: drop all metadata fields except `keep`."""
    return {k: v for k, v in meta.items() if k in keep}


def counterfactual_swap(item_ids, labels, seed):
    """A4: pair each item i with a random item j whose label differs; item i is shown with
    i's data and j's metadata. Returns (data_id, meta_id) pairs; score against both truths."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    pairs = []
    for i, iid in enumerate(item_ids):
        cand = np.flatnonzero(labels != labels[i])
        if not len(cand):
            raise ValueError("counterfactual swap needs at least two distinct labels")
        pairs.append((iid, item_ids[cand[rng.integers(len(cand))]]))
    return pairs
