#!/bin/bash
# Cell-cell interaction, step 1: download the Immune Dictionary (Cui et al., Nature 2024) from immune-dictionary.org,
# export the 14 per-cell-type Seurat objects (inspect_seurat.R) and write the pseudobulk counts per cell type x mouse
# (to_h5ad.py). Same downloads and steps as the original cluster job, without the cluster and backup lines.
# Needs R with Seurat and SeuratObject, and the Python environment of requirements.txt.
#   VCB_DATA=... VCB_OUT=... bash scripts/signal/fetch.sh
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
W=$VCB_DATA/downloads/immune_dictionary; OUT=$VCB_OUT/signal_v0
SITE=https://www.immune-dictionary.org/static
mkdir -p "$W/export" "$OUT/ref"
cd "$W"
for f in lig_seurat.Rda B_cell cDC1 cDC2 Langerhans Macrophage MigDC Monocyte Neutrophil NK_cell pDC T_cell_CD4 T_cell_CD8 T_cell_gd Treg; do
    [ "$f" = lig_seurat.Rda ] || f=ligands-seurat-$f.RDS
    [ -s "$f" ] || curl -sSfL --retry 3 -o "$f" "$SITE/downloadableData/$f"
done
f=SuppTable3_Cytokine_Signatures.xlsx                # the authors' differential expression per cell type and cytokine
[ -s "$OUT/ref/$f" ] || curl -sSfL --retry 3 -o "$OUT/ref/$f" "$SITE/dataFiles/$f"
Rscript "$H/inspect_seurat.R" "$W" "$W/export" > "$OUT/inspect.txt" 2>&1
python -I "$H/to_h5ad.py" "$W/export" "$W/idict.h5ad" "$OUT/pseudobulk.npz"
