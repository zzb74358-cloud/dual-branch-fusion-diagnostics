#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${1:-$(pwd)}
cd "$REPO"
patch -R -p1 < "$HERE/dlinear_alpha.patch"
rm -f models/DLinearAlpha.py
echo "reverted $REPO"