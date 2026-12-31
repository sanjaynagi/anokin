#!/usr/bin/env bash
# Build manuscript.{pdf,docx} and supplement.{pdf,docx} from the markdown (run from docs/)
set -e
for f in manuscript supplement; do
  pixi exec -s pandoc -s typst -- pandoc "$f.md" -o "$f.pdf" --pdf-engine=typst --metadata-file=pdf_style.yaml --lua-filter=spacing.lua
  pixi exec -s pandoc -- pandoc "$f.md" -o "$f.docx" --resource-path=.
  python3 style_docx.py "$f.docx"
done
