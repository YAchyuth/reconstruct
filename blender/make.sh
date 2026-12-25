#!/bin/bash
# Build the model, bake the light and write the web files.
#   ./make.sh [samples]     BLENDER and PYTHON can point to other installs
set -e
cd "$(dirname "$0")"; BLENDER=${BLENDER:-blender}; PYTHON=${PYTHON:-python3}; SPP=${1:-1024}
[ -d pylib ] || "$PYTHON" setup_pylib.py "$BLENDER"
[ -d tex/out ] || { "$PYTHON" fetch_textures.py; "$PYTHON" textures.py; }
[ -f cover_bed.npz ] || "$BLENDER" -b --python cloth.py
"$BLENDER" -b --python scene.py
"$BLENDER" -b home.blend --python bake.py -- bake "$SPP"
"$BLENDER" -b bake/baked.blend --python web_export.py -- bake web
"$PYTHON" route.py bake web -0.3
