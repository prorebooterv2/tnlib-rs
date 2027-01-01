#!/bin/bash
# Compares the Rattle crate's results with the Rust crate's. It fails if a hash differs, or a value by more than
# the tolerance.
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release --locked --jobs 8
(cd .. && bazel build --jobs=8 //bits)

work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
target/release/bits >"$work/rust"
../bazel-bin/bits/bits >"$work/rattle"

paste -d ' ' <(grep -v '^value' "$work/rust" | tr ' ' '~') <(grep -v '^value' "$work/rattle" | tr ' ' '~') |
    awk '$1 != $2 { print "differs:", $1, $2; bad++ }
         END { print NR, "results compared,", bad + 0, "differ in some bit"; exit NR == 0 || bad > 0 }'

# 1e-15 for exp and 1e-12 for the others are what the Rust tests allow in f64. For f32 we take 1e-6 for all.
paste -d ' ' <(grep '^value' "$work/rust") <(grep '^value' "$work/rattle") |
    awk 'function gap(x, y) { return x > y ? x - y : y - x }
         { real = gap($4, $9); imaginary = gap($5, $10); error = real > imaginary ? real : imaginary
           name = $2 " " $3
           allowed = $2 ~ /^(f32|c64)$/ ? 1e-6 : ($3 == "exp" ? 1e-15 : 1e-12)
           if (error > worst[name]) worst[name] = error
           if (error > 0) unequal[name]++
           count[name]++
           if ($2 " " $3 != $7 " " $8 || !(error <= allowed)) { print "differs:", $0; bad++ } }
         END { for (name in count)
                   printf "%s: %d of %d values differ, by at most %.2g\n", name, unequal[name], count[name], worst[name]
               exit NR == 0 || bad > 0 }'
