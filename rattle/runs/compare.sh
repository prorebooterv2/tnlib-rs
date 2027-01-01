#!/bin/bash
# Compares whole runs of the algorithms with the Rust crate's: energies, spectra, free energies, magnetizations, truncation
# errors, the bonds' dimensions and the numbers of sweeps. src/main.rs states each bound and why it holds, and what the
# argument `general` adds.
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release --locked --jobs 8
(cd .. && bazel build --jobs=8 //runs)

work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
RAYON_NUM_THREADS=8 target/release/runs "$@" >"$work/rust"
../bazel-bin/runs/runs "$@" >"$work/rattle"
[ "$(wc -l <"$work/rust")" = "$(wc -l <"$work/rattle")" ] || { echo "the two print different lines"; exit 1; }

paste -d '\n' "$work/rust" "$work/rattle" | awk '
    function size(x) { return x < 0 ? -x : x }
    NR % 2 { whole = $0; split($0, rust, " "); next }
    { lines++ }
    $1 == "same" { same++; if ($0 != whole) { print "differs:", substr($0, 1, 200); print "in Rust:", substr(whole, 1, 200); bad++ }; next }
    {
        if (split(whole, rust, " ") != NF || $2 != rust[2]) { print "other values:", substr($0, 1, 200); bad++; next }
        for (i = 4; i <= NF; i++) {
            values++
            gap = size($i - rust[i]) / (size(rust[i]) > 1 ? size(rust[i]) : 1)
            if (!($2 in worst) || gap > worst[$2]) worst[$2] = gap
            bound[$2] = $3
            if (!(gap <= $3 + 0) || $i ~ /[Nn]a[Nn]|inf/) { print "over the bound:", $2, "value", i - 3, $i, "in Rust", rust[i]; bad++ }
        }
    }
    END {
        for (name in worst) printf "%s: at most %.1e, with a bound of %s\n", name, worst[name], bound[name] | "sort"
        close("sort")
        print lines, "lines compared,", same + 0, "of them exactly, and", values + 0, "values.", bad + 0, "bad"
        exit same == 0 || values == 0 || bad > 0
    }'
