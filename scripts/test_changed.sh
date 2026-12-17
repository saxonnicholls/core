#!/usr/bin/env bash
#
#  test_changed.sh
#  snicholls-core
#
#  Copyright 2010-2026 Saxon Herschel Nicholls
#
#  The incremental gate on this machine: build, with warnings as errors, only what changed since the last green CI
#  on main and what it reaches (scripts/changed_since_green.py), then run its CTests. Everything when the change
#  reaches beyond headers, tests, demos and benchmarks. `make test-werror` is the full gate.
#
#      scripts/test_changed.sh            from the last green CI
#      scripts/test_changed.sh <rev>      from <rev>
#

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ $# -gt 0 ]; then
    ONLY="$(python3 "$ROOT/scripts/changed_since_green.py" --explain --base "$1")"
else
    ONLY="$(python3 "$ROOT/scripts/changed_since_green.py" --explain)"
fi
if [ "$ONLY" = ALL ]; then
    ONLY=""
    echo "test_changed: the change reaches everything: the full suite runs"
fi

BUILD="$ROOT/build-changed"
cmake -S "$ROOT" -B "$BUILD" -DSNICHOLLS_CORE_WERROR=ON -DSNICHOLLS_CORE_ONLY="$ONLY"
cmake --build "$BUILD" --parallel
ctest --test-dir "$BUILD" --output-on-failure
