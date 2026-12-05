# Export the Bruker CosMx human lymph node 6K release (LN28_6k/seurat.rds) once, as binary sparse parts + tables.
#   Rscript scripts/microenv/export_ln28.R        (R 4.5, SeuratObject, Matrix)
# Writes next to the download (OUT): counts_{i,p,x}.bin (the RNA counts, genes x cells, dgCMatrix parts: int32 i and x,
# int64 p), genes.txt, cells.csv.gz (per cell: id, fov, slide position in mm, cell type, counts, features, area) and
# meta_columns.txt (every metadata column with its number of distinct values, to check for donor / sample columns).
DATA <- Sys.getenv("VCB_DATA"); stopifnot(nzchar(DATA)); .libPaths(c(file.path(DATA, "Rlib"), .libPaths()))
suppressMessages({library(SeuratObject); library(Matrix)})
D <- file.path(DATA, "downloads/bruker_ln28_6k")
OUT <- file.path(D, "export"); dir.create(OUT, showWarnings = FALSE)
o <- readRDS(file.path(D, "seurat.rds"))
cnt <- LayerData(o, assay = "RNA", layer = "counts")
stopifnot(inherits(cnt, "dgCMatrix"), all(cnt@x == round(cnt@x)))
writeBin(as.integer(cnt@i), file.path(OUT, "counts_i.bin"), size = 4)
writeBin(as.integer(cnt@x), file.path(OUT, "counts_x.bin"), size = 4)
writeBin(as.double(cnt@p), file.path(OUT, "counts_p.bin"), size = 8)
writeLines(rownames(cnt), file.path(OUT, "genes.txt"))
m <- o@meta.data
keep <- c("cell_id", "fov", "x_slide_mm", "y_slide_mm", "cell_type", "nCount_RNA", "nFeature_RNA", "Area.um2",
          "Run_Tissue_name", "slide_ID_numeric", "tissue", "Run_name")
stopifnot(identical(m$cell_id, colnames(cnt)) || identical(rownames(m), colnames(cnt)))
m$cell_id <- colnames(cnt)
write.csv(m[, keep], gzfile(file.path(OUT, "cells.csv.gz")), row.names = FALSE)
u <- vapply(m, function(x) length(unique(x)), 1L)
writeLines(sprintf("%s\t%s\t%d", names(u), vapply(m, function(x) class(x)[1], ""), u), file.path(OUT, "meta_columns.txt"))
cat(sprintf("exported %d genes x %d cells, %d non-zero entries\n", nrow(cnt), ncol(cnt), length(cnt@x)))
