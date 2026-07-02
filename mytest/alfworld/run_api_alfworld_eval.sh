#!/usr/bin/env bash
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sdar

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

export ALFWORLD_DATA="${ALFWORLD_DATA:-/mnt/afs/zhouhanshu/data/alfworld}"
export CONTROLLER_BASE_URL="${CONTROLLER_BASE_URL:-https://tokenhub.sensetime.com}"

python3 mytest/alfworld/eval_api_alfworld.py "$@"
