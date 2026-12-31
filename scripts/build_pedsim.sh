#!/usr/bin/env bash
# Build ped-sim (https://github.com/williamslab/ped-sim, GPL-3.0) into tools/ped-sim. Run from the project root.
# ped-sim is not on bioconda/conda-forge. It needs the Boost math headers (conda-forge libboost-headers, in pixi.toml), zlib and a C++17 compiler.
set -euo pipefail
mkdir -p tools
[ -d tools/ped-sim ] || git clone https://github.com/williamslab/ped-sim tools/ped-sim
cd tools/ped-sim
git checkout 44d0c7abf6206479d5d6df926ecca086a8bbee32          # version used for the AnoKin simulations (v1.4.7)
make clean >/dev/null 2>&1 || true
pixi run --manifest-path ../../pixi.toml bash -c 'make CPPFLAGS="-std=c++17 -O2 -I$CONDA_PREFIX/include" CFLAGS="-O2"'
./ped-sim 2>&1 | head -2
