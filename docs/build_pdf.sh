#!/usr/bin/env bash
# Build manuscript.pdf and supplement.pdf from the markdown (run from docs/)
set -e
for f in manuscript supplement; do
  pixi exec -s pandoc -s typst -- pandoc $f.md -o $f.pdf --pdf-engine=typst --metadata-file=pdf_style.yaml --lua-filter=spacing.lua
done
