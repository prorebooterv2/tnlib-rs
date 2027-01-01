#!/usr/bin/env bash
# End-to-end example runner (M19). Not part of the standing gate (release
# builds); run at milestone close and before releases.
set -euo pipefail
cd "$(dirname "$0")/.."
. "$HOME/.cargo/env" 2>/dev/null || true

for ex in dmrg_heisenberg ising_classical ipeps_heisenberg; do
    echo "== cargo example: $ex =="
    cargo run --quiet --release --example "$ex"
done

for py in examples/python/*.py; do
    echo "== python example: $py =="
    .venv/bin/python "$py"
done
echo "examples: OK"
