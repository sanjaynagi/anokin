# AnoKin

Close-kin mark–recapture (CKMR) analysis of *Anopheles funestus* from reduced-representation (DArTseq) genotyping around Lake Kanyaboli, western Kenya.

## Repository layout

- `docs/` — Manuscript (`manuscript.md`), Supplementary Information (`supplement.md`), dataset notes (`anokin-dataset.md`), and Typst/Pandoc PDF build files (`build_pdf.sh`, `coloured-template.typ`, `pdf_style.yaml`, `spacing.lua`).
- `anokin/` — Workflow definition (`workflow.py`).
- `notebooks/` — Analysis notebooks covering QC, population context (MalariaGEN Af1), dropout simulation, kinship inference, pedigree simulations (`ped-sim`), and power/dispersal simulations.
- `scripts/` — Reproducible calling, diagnostic, notebook-builder, and figure scripts:
  - `call_ibd2_hmm.py` — Runs the three-state unphased diploid GP HMM (`helixx.ancibd_gp_ibd2`, [`sanjaynagi/helixx`](https://github.com/sanjaynagi/helixx) commit `cb8d690`) across AnoKin, `ped-sim` pedigrees, and Siaya Af1 whole genomes.
  - `diag_contamination_scan.py`, `diag_grm_dropout_theory.py`, `diag_grm_missing_sensitivity.py` — Supporting diagnostics for allelic dropout, missingness handling, and well-to-well contamination.
  - `fig1_study_map.py`, `fig2_af1_pca.py`, `fig4_kin_ibd.py`, `fig5_power.py`, `figS8_ibd2_validation.py` — Main and supplementary figure scripts (plus `build_nb11.py`, `build_nb12.py`).
- `sampling/` — Field sampling design files.

## Reproducing key outputs

Raw data (`data/`, `resources/`), generated outputs (`results/`), satellite basemaps (`spatial/`), and compiled third-party binaries (`tools/`) are excluded from Git.

- **Diploid HMM IBD2 calling** (requires `helixx` at commit `cb8d690` or newer):
  ```bash
  python scripts/call_ibd2_hmm.py
  ```
- **Main and supplementary figures** (run from the repository root with `pixi`):
  ```bash
  pixi run python scripts/fig1_study_map.py
  pixi run python scripts/fig2_af1_pca.py
  pixi run python scripts/fig4_kin_ibd.py
  pixi run python scripts/fig5_power.py
  pixi run python scripts/figS8_ibd2_validation.py
  ```
- **Manuscript and supplement PDFs** (requires Pandoc and Typst via `pixi`):
  ```bash
  cd docs && bash build_pdf.sh
  ```

> **Note on `pixi.toml`:** `ginkgo` currently references a local checkout path in `pixi.toml`. If installing from a clean clone, replace that entry or run the standalone scripts above directly.

## Data access

- **MalariaGEN Af1** whole-genome reference and Siaya County comparison data are publicly available via MalariaGEN (`malariagen_data`).
- **AnoKin DArTseq genotypes** and derived outputs: repository/embargo details pending final submission (see `docs/manuscript.md`).
