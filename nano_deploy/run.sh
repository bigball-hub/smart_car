#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  check) exec python3 check_env.py "$@" ;;
  line) exec python3 line_follow.py "$@" ;;
  psmnet) exec python3 psmnet.py --camera --device cuda --precision fp32 --scale 0.5 "$@" ;;
  image) exec python3 psmnet_infer.py --scale 0.5 "$@" ;;
  *) echo "Usage: bash run.sh {check|line|psmnet|image} [options]"; exit 2 ;;
esac
