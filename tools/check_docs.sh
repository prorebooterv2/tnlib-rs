#!/usr/bin/env bash
# Executable-docs gate: every Rust block and Python doctest in the user guide
# must actually run. Part of the standing milestone gate since M5b.
# CI runs only the Rust part, tools/test_book.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

. "$HOME/.cargo/env" 2>/dev/null || true

tools/test_book.sh
.venv/bin/python -m pytest --doctest-glob='*.md' docs/book/src -q
echo "docs check: OK"
