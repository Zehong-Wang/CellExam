"""Run the perturbation pipeline on one dataset adapter: stages 1-4 and 3b linear (vcbench/perturb.py), 5 pools
(vcbench/pools.py), 6 cards (vcbench/cards.py), 7 package (vcbench/package.py).

    OMP_NUM_THREADS=4 python -I scripts/build_perturb.py \
        --config datasets/<name>.yaml [--stages all | ingest,units,summarize,linear,knowledge,pools,cards,package]
        [--out DIR] [--force-pools]

--out defaults to <data root>/pipeline/<name>. Seeds are fixed by the adapter (seed_key) and the private id salt;
every stage prints and appends its wall time to <out>/build_log.jsonl. Stage 5 refuses to rebuild pools once truth
has been computed from them (prereg.json), unless --force-pools (the old freeze is kept in prereg.json 'history').
No LLM, foundation model, tokenizer or model API is used.
"""
import argparse
import datetime
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                          # -I ignores PYTHONPATH
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = str(min(4, int(os.environ.get(v) or 4)))

from vcbench import package, perturb  # noqa: E402
from vcbench.items import _out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="ingest,units,summarize,linear,knowledge")
    ap.add_argument("--out")
    ap.add_argument("--force-pools", action="store_true")
    a = ap.parse_args()
    cfg = perturb.load_config(a.config)
    out = _out_dir(perturb.out_dir(cfg, a.out))          # refuses the code folder
    stages = list(package.STAGES) if a.stages == "all" else [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in package.STAGES]
    if bad:
        sys.exit(f"unknown stages {bad}; choose from {list(package.STAGES)} or 'all'")
    for s in stages:
        if s != "ingest" and os.path.exists(os.path.join(out, "config.json")):
            with open(os.path.join(out, "config.json"), "w") as f:      # the adapter as used by this run
                json.dump(cfg, f, indent=1)
        t0 = time.time()
        print(f"[{datetime.datetime.now():%H:%M:%S}] {cfg['name']}: {s} ...", flush=True)
        meta = package.STAGES[s](cfg, out, force=True) if s == "pools" and a.force_pools else package.STAGES[s](cfg, out)
        dt = round(time.time() - t0, 1)
        print(f"[{datetime.datetime.now():%H:%M:%S}] {cfg['name']}: {s} done in {dt} s", flush=True)
        with open(os.path.join(out, "build_log.jsonl"), "a") as f:
            f.write(json.dumps({"stage": s, "seconds": dt, "config": os.path.abspath(a.config),
                                "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                                "summary": {k: v for k, v in meta.items() if isinstance(v, (int, float, str))}}) + "\n")


if __name__ == "__main__":
    main()
