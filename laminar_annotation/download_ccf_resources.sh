#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/ccf_resources" "$DIR/reference_upstream"

curl -fL --retry 3 --max-time 180 \
  -o "$DIR/ccf_resources/annotation_10.nrrd" \
  "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_10.nrrd"

curl -fL --retry 3 --max-time 120 \
  -o "$DIR/ccf_resources/structure_graph_1.json" \
  "https://api.brain-map.org/api/v2/structure_graph_download/1.json"

curl -fL --retry 2 --max-time 60 \
  -o "$DIR/reference_upstream/build_master_unit_table.py" \
  "https://raw.githubusercontent.com/AllenInstitute/VBN-Manuscript/main/vbn_code/utilities/build_master_unit_table.py"
