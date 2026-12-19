#!/usr/bin/env Rscript

if (getRversion() < "4.2.0") stop("R 4.2 or newer is required.")

required <- c(
  "dplyr", "ggplot2", "readr", "stringr", "tidyr", "yaml",
  "ggridges", "cowplot", "sf", "tigris", "scales"
)
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  if (file.access(.libPaths()[1], 2) != 0) {
    personal <- path.expand(Sys.getenv("R_LIBS_USER"))
    dir.create(personal, recursive = TRUE, showWarnings = FALSE)
    .libPaths(c(personal, .libPaths()))
  }
  install.packages(missing, repos = "https://cloud.r-project.org")
  unavailable <- missing[!vapply(missing, requireNamespace, logical(1), quietly = TRUE)]
  if (length(unavailable)) stop("Could not install ", paste(unavailable, collapse = ", "))
}
