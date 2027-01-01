#!/usr/bin/env bash
# Runs every Rust block of the user guide. Used by CI (the docs job) and by
# tools/check_docs.sh, so that both link the book in the same way.
#
# `mdbook test` needs one directory with the libraries the book links. Cargo's
# build directory isn't a stable interface: Cargo 1.100 moved the libraries
# out of `debug/deps` into a directory per crate. So ask Cargo which files it
# built (its JSON messages) and link those into a fresh directory. As that
# holds only the current build, stale or duplicate rlibs can't cause E0464
# (multiple candidates).
set -euo pipefail
cd "$(dirname "$0")/.."

out=target/docs-deps
libs=$out/book-libs
mkdir -p "$out"

# Build ONLY the crates the book links. `--workspace` would pull tn-viz's
# GUI tree in, whose different feature unification can create duplicate
# external rlibs (E0464 on e.g. num_complex). The separate target dir keeps
# the dev-dependency features of `cargo test` out.
CARGO_TARGET_DIR=$out cargo build --message-format=json-render-diagnostics \
    -p tn-core -p tn-linalg -p tn-sym -p tn-net -p tn-alg -p tnlib \
    > "$out/build.json"

rm -rf "$libs"
mkdir "$libs"
python3 - "$out/build.json" "$libs" <<'EOF'
import json
import os
import sys

messages, libs = sys.argv[1:]
with open(messages, encoding="utf-8") as lines:
    for line in lines:
        message = json.loads(line)
        if message["reason"] != "compiler-artifact":
            continue
        for path in message["filenames"]:
            # Libraries, and proc macros (.so, .dylib, .dll).
            if path.endswith((".rlib", ".so", ".dylib", ".dll")):
                os.symlink(path, os.path.join(libs, os.path.basename(path)))
EOF

mdbook test docs/book -L "$libs"
