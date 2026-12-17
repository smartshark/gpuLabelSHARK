#!/usr/bin/env bash
set -euo pipefail

PLUGIN_PATH="${1:?plugin_path is required}"
cd "$PLUGIN_PATH"

export APPTAINER_CONFIGDIR="/shared/$USER/.apptainer"
export APPTAINER_TMPDIR="/local/$USER/apptainer_tmp"
export APPTAINER_CACHEDIR="/local/$USER/apptainer_cache"
mkdir -p "$APPTAINER_CONFIGDIR" "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

apptainer build --force "$PLUGIN_PATH/gpuLabelSHARK.sif" "$PLUGIN_PATH/gpuLabelSHARK.def"
