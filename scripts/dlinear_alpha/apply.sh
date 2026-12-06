#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${1:-$(pwd)}
cd "$REPO"
cp "$HERE/DLinearAlpha.py" models/DLinearAlpha.py
if grep -q DLinearAlpha exp/exp_main.py; then
  echo "already applied"
  exit 0
fi
patch -p1 < "$HERE/dlinear_alpha.patch"
echo "applied to $REPO"