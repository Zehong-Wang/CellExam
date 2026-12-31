# Data construction

The code that built the CellExam questions from 18 public datasets. No step calls a language model.

## Setup

```bash
pip install -r requirements.txt      # Python 3.11
export VCB_DATA=/path/to/data        # downloads and intermediate files
export VCB_OUT=/path/to/questions    # built question sets
```

Two steps also need R with Seurat (`scripts/signal/inspect_seurat.R`, `scripts/microenv/export_ln28.R`).

Question ids and the random draws use a private salt in `$VCB_DATA/prereg/id_salt.txt`, which is not released. A new salt gives new ids and may draw different questions and option orders.

## Sources

Place the downloads under `$VCB_DATA/downloads/`.

| Task | Data | Source | Folder |
| --- | --- | --- | --- |
| Cell annotation | Lung, kidney, blood, gut, and brain atlases | CELLxGENE (URLs in `scripts/annotation/v1_atlases.tsv`) | any |
| All | Gene descriptions | Alliance of Genome Resources, `GENE-DESCRIPTION-JSON_HUMAN_9.2.0.json.gz` | `alliance/` |
| Cell–cell interaction | Immune Dictionary | `scripts/signal/fetch.sh` | `immune_dictionary/` |
| Perturbation | K562, RPE1, Jurkat, HepG2, sci-Plex 3, Norman 2019 | scPerturb (names in `datasets/*.yaml`) | `scperturb/` |
| Perturbation | Gene classes | HGNC, Complex Portal, Reactome | `hgnc/`, `complexportal/`, `reactome/` |
| Perturbation | Drug targets | ChEMBL (`scripts/fetch_chembl.py`) | `chembl/` |
| Microenvironment | Colon CosMx | Zenodo 15574384 | `heyn2025_colon_wtx/` |
| Microenvironment | Lymph node CosMx | Bruker LN28_6k, `seurat.rds` | `bruker_ln28_6k/` |
| Lineage | LARRY | GEO GSE140802 | `larry_gse140802/` |
| Lineage | CellTag reprogramming | figshare 25503773, saved as `morris_reprogramming.h5ad` | `morris_reprogramming/` |

## Build

Run from this folder.

**Cell annotation.** For each atlas in `scripts/annotation/v1_atlases.tsv`:

```bash
python scripts/annotation/cxg_read_obs.py $VCB_DATA/annotation_v1/obs <dataset_id> <url>
python scripts/annotation/v1_cluster.py <key> <atlas.h5ad> <label cols> $VCB_OUT/annotation_v1/<key>
python scripts/annotation/v1_ruler.py $VCB_OUT/annotation_v1/<key> <obs.parquet> <label cols>
python scripts/annotation/v1_items.py $VCB_OUT/annotation_v1/<key> <obs.parquet> <label cols> "<dataset text>" 1 <out>/L1
```

Levels 2 and 3 depend on the model: run `v1_items.py` with level 2 or 3 and a JSON file of the model's answers one level up.

**Cell–cell interaction.**

```bash
bash scripts/signal/fetch.sh
python scripts/signal/build_signal.py
```

**Perturbation.**

```bash
python scripts/fetch_chembl.py --config datasets/srivatsan2020_sciplex3.yaml
for d in replogle_k562_essential replogle_rpe1 nadig2024_jurkat_essential nadig2024_hepg2_essential srivatsan2020_sciplex3 norman2019_k562_crispra; do
  python scripts/build_perturb.py --config datasets/$d.yaml --stages ingest,units,summarize,linear,knowledge
done
python scripts/perturbation/build_p0.py
python scripts/perturbation/build_p1.py
python scripts/perturbation/double_dist.py
python scripts/perturbation/build_double.py
```

`build_p0.py` reads one admission table per dataset (`$VCB_DATA/perturb_v0/data/<dataset>.admission.parquet`). The gate is computed in `vcbench/cards.py`, but no script writes these files, so this step cannot yet be rerun from the release.

**Microenvironment.**

```bash
python scripts/microenv/build_t3.py
python scripts/microenv/build_t3avg.py
Rscript scripts/microenv/export_ln28.R
python scripts/microenv/build_ln.py prep
python scripts/microenv/build_ln.py niches
python scripts/microenv/build_ln.py build
```

**Lineage.**

```bash
python scripts/lineage/prep_larry.py
python scripts/lineage/analysis_larry.py
python scripts/lineage/build_lineage.py
python scripts/lineage/analysis_reprog.py
python scripts/lineage/build_reprog.py
```
