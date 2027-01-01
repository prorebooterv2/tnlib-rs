#!/bin/bash
# Compares symmetric tensors and networks with the Rust crates'. Legs, keys, shapes, errors and the bits of all elements
# have to be the same. For the decompositions, it fails if an error of ours, or the difference between two singular values
# relative to the largest, is over the bound of `accuracy/compare.sh`, 32 sqrt(max(m, n)) units of rounding.
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release --locked --jobs 8
(cd .. && bazel build --jobs=8 //blocks)

work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
RAYON_NUM_THREADS=8 target/release/blocks >"$work/rust"
../bazel-bin/blocks/blocks >"$work/rattle"
[ "$(wc -l <"$work/rust")" = "$(wc -l <"$work/rattle")" ] || { echo "the two print different lines"; exit 1; }

paste -d '\n' "$work/rust" "$work/rattle" | awk '
    function size(x) { return x < 0 ? -x : x }
    function limit() { return 32 * sqrt($5 > $6 ? $5 : $6) }
    function worse(name, x) { if (x + 0 >= worst[name] + 0) worst[name] = x }
    NR % 2 { whole = $0; split($0, rust, " "); next }
    { lines++ }
    $1 == "same" { same++; if ($0 != whole) { print "differs:", $0; bad++ }; next }
    $1 == "close" {
        # As in bits/compare.sh: 1e-6 in single precision, and 1e-12 in double.
        gap = size($3 - rust[3]); allowed = $2 ~ /^(f32|c64)~/ ? 1e-6 : 1e-12
        worse("largest elements, difference", gap)
        if ($2 != rust[2] || !(gap <= allowed)) { print "differs:", $0; bad++ }
        next
    }
    {
        for (i = 1; i <= 6; i++) if ($i != rust[i]) { print "differs:", $0; bad++; next }
        kind = $2 " " $3
        if ($1 == "errors") {
            for (i = 7; i <= 9; i++) {
                worse(kind " error " i - 6 " Rattle, in units", $i); worse(kind " error " i - 6 " Rust, in units", rust[i])
                if (!($i + 0 <= limit()) || $i ~ /[Nn]a[Nn]/) { print "over the bound:", $0; bad++ }
            }
            next
        }
        if (split(whole, rust, " ") != NF) { print "differs:", $0; bad++; next }
        unit = $3 == "f32" || $3 == "c64" ? 2 ^ -23 : 2 ^ -52
        largest = 0
        for (i = 7; i <= NF; i++) if (size($i) > largest) largest = size($i)
        for (i = 7; i <= NF; i++) {
            gap = size($i - rust[i]) / (largest > 0 ? largest : 1) / unit
            worse(kind " values, difference in units", gap)
            if (!(gap <= limit())) { print "over the bound:", $2, $3, $4, $5, $6, "value", i - 7, "by", gap; bad++ }
        }
    }
    END {
        for (name in worst) printf "%s: at most %.3g\n", name, worst[name] | "sort"
        close("sort")
        print lines, "lines compared,", same + 0, "of them exactly.", bad + 0, "bad"
        exit same == 0 || bad > 0
    }'
