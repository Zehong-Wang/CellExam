# Immune Dictionary Seurat objects -> what they contain + plain files for Python (cell-cell signalling task, 2026-11-29).
#   Rscript inspect_seurat.R <folder with lig_seurat.Rda and ligands-seurat-*.RDS> <export folder>
# lig_seurat.Rda (all cell types) is a DOWNSAMPLED object (110,378 cells, most types capped near 8,700), so it is only
# reported; the 14 per-cell-type files are exported, each to <export>/<type>/: the RNA counts as a column-compressed
# sparse matrix (i.bin, p.bin int32; x.bin float32), genes.txt, cells.txt, meta.csv.
suppressMessages({ library(SeuratObject); library(Seurat) })
a <- commandArgs(TRUE); w <- a[1]; out <- a[2]

layer <- function(o, s, l) tryCatch(suppressWarnings(LayerData(o, assay = s, layer = l)), error = function(e) NULL)

show <- function(o, name) {
  cat("\n==", name, "| genes x cells", dim(o), "| assays", Assays(o), "| default", DefaultAssay(o), "\n")
  for (s in Assays(o)) for (l in Layers(o[[s]])) {
    m <- layer(o, s, l); if (is.null(m) || !length(m)) next
    x <- head(if (inherits(m, "dgCMatrix")) m@x else as.vector(m[seq_len(min(nrow(m), 50)), ]), 1e6)
    cat("  ", s, l, class(m)[1], dim(m), "| integer:", all(x == round(x)), "| max", max(x), "\n")
  }
  md <- o@meta.data
  cat("  metadata columns:", names(md), "\n")
  for (cn in names(md)) {
    v <- md[[cn]]
    if (is.numeric(v)) cat("   ", cn, ": numeric", signif(range(v, na.rm = TRUE), 4), "\n")
    else { u <- sort(unique(as.character(v))); cat("   ", cn, ":", length(u), "values:", head(u, 12), if (length(u) > 12) "...", "\n") }
  }
  if (all(c("sample", "rep") %in% names(md))) {
    t <- table(md$sample, md$rep); t <- t[t > 0]
    cat("  cells per (sample, rep) with cells:", length(t), "groups; quantiles", quantile(t, c(0, .1, .25, .5, .75, 1)), "\n")
    cat("  PBS reps:", sort(unique(as.character(md$rep[md$sample == "PBS"]))), "\n")
  }
}

o <- suppressWarnings(UpdateSeuratObject(readRDS(file.path(w, "lig_seurat.Rda"))))   # a saveRDS file despite the name
show(o, "lig_seurat.Rda (downsampled, report only)"); rm(o); invisible(gc())

for (f in Sys.glob(file.path(w, "ligands-seurat-*.RDS"))) {
  ct <- sub("^ligands-seurat-(.*)\\.RDS$", "\\1", basename(f))
  o <- suppressWarnings(UpdateSeuratObject(readRDS(f))); show(o, basename(f))
  s <- if ("RNA" %in% Assays(o)) "RNA" else DefaultAssay(o)
  m <- layer(o, s, "counts"); stopifnot(inherits(m, "dgCMatrix"), length(m@x) > 0)
  cat("  export", s, "counts", dim(m), "nnz", length(m@x), "integer", all(head(m@x, 1e7) == round(head(m@x, 1e7))), "\n")
  d <- file.path(out, ct); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  writeBin(m@i, file.path(d, "i.bin"), size = 4); writeBin(m@p, file.path(d, "p.bin"), size = 4)
  writeBin(m@x, file.path(d, "x.bin"), size = 4)
  writeLines(rownames(m), file.path(d, "genes.txt")); writeLines(colnames(m), file.path(d, "cells.txt"))
  write.csv(o@meta.data, file.path(d, "meta.csv"))
  rm(o, m); invisible(gc())
}
