#!/usr/bin/env bash
# Called by run-maak.bat / run-analyse.bat (or: wsl -- bash wsl-run.sh check): runs the sorter in the env from setup-wsl.sh. Analysis only, moves no music.
set -uo pipefail
cd "$(dirname "$0")"
PY="$HOME/djsorter/bin/python"
[ -x "$PY" ] || { echo "No env in ~/djsorter: run setup-wsl.bat first."; exit 1; }
case "${1:-}" in
  maak) exec "$PY" -u appdata.py maak "${@:2}" ;;               # optional: keuzes.csv
  py) exec "$PY" -u "${@:2}" ;;                                   # any script, e.g. py sorteer.py mappen
  analyse)                               # works in chunks of ~140 s: repeat until it prints KLAAR
    out=$(mktemp)
    for i in $(seq 50); do
      echo "== analyse, round $i"
      "$PY" -u sorteer.py analyse | tee "$out"; rc=${PIPESTATUS[0]}
      [ "$rc" -ne 0 ] && { echo "Stopped: error (exit $rc)."; exit "$rc"; }
      grep -q KLAAR "$out" && exit 0
    done
    echo "Stopped after 50 rounds without KLAAR."; exit 1 ;;
  check) exec "$PY" -u portfolio/fingerprint_check.py "${2:-3}" ;;   # re-fingerprint n tracks, compare with the stored ones
  *) echo "usage: wsl-run.sh maak [keuzes.csv] | analyse | check [n] | py <script> [args]"; exit 2 ;;
esac
