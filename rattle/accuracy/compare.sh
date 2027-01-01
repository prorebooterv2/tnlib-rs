#!/bin/bash
# Compares the Rattle crate's decompositions with the Rust crate's, which are faer's. It fails if an error of ours, or
# the difference between two singular values or eigenvalues relative to the largest, is over 32 sqrt(max(m, n)) units of
# rounding, or if only one of the two refuses a matrix. A unit is 2^-52, or 2^-23 in single precision.
#
# With a size as argument, it takes only square matrices of f64 of that size.
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release --locked --jobs 8
(cd .. && bazel build --jobs=8 //accuracy)

work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
RAYON_NUM_THREADS=8 target/release/accuracy "$@" >"$work/rust"
../bazel-bin/accuracy/accuracy "$@" >"$work/rattle"
[ "$(wc -l <"$work/rust")" = "$(wc -l <"$work/rattle")" ] || { echo "the two print different lines"; exit 1; }

paste -d '\n' "$work/rust" "$work/rattle" | awk '
    function size(x) { return x < 0 ? -x : x }
    function limit() { return 32 * sqrt($5 > $6 ? $5 : $6) }
    function worse(name, x) { if (x + 0 >= worst[name] + 0) { worst[name] = x; where[name] = $4 " " $5 " by " $6 } }
    BEGIN {
        parts["svd"] = "product, U, V"; parts["qr"] = "product, Q"; parts["eigh"] = "product, V"; parts["eig"] = "residual"
    }
    NR % 2 { whole = $0; split($0, rust, " "); next }
    {
        lines++
        if ($1 == "same") { same++; if ($0 != whole) { print "differs:", $0; bad++ }; next }
        for (i = 1; i <= 6; i++) if ($i != rust[i]) { print "differs:", $0; bad++; next }
        if ($1 == "fails") { refused++; if ($0 != whole) { print "other words:", $0, "In Rust:", whole; bad++ }; next }
        kind = $2 " " $3
        if ($1 == "solver") {
            products[$7 == rust[7] ? "the same number of" : "other numbers of"]++
            if ($7 != rust[7]) print "products with the operator, Rust and Rattle:", $2, $3, $4, $5, rust[7], $7
            # The residual of an eigenvector is about the root of the value'\''s error, and the Rust tests allow 100 times.
            if (!(size($8 - rust[8]) <= $10 * (1 + size($8)) && $9 <= 100 * $10)) { print "over the bound:", $0; bad++ }
            next
        }
        if ($1 == "errors") {
            count = split(parts[$2], names, ", ")
            for (i = 1; i <= count; i++) {
                worse(kind " " names[i] " Rattle", $(i + 6)); worse(kind " " names[i] " Rust", rust[i + 6])
                if (!($(i + 6) + 0 <= limit()) || $(i + 6) ~ /[Nn]a[Nn]/) { print "over the bound:", $0; bad++ }
            }
            if ((!(rust[7] + 0 <= limit()) || rust[7] ~ /[Nn]a[Nn]/) && $2 != "qr") print "an error in Rust is over the bound:", $2, $3, $4, $5, $6, rust[7]
            next
        }
        unit = $3 == "f32" || $3 == "c64" ? 2 ^ -23 : 2 ^ -52
        if ($2 == "eig") {
            # Only the eigenvalues of normal matrices are well conditioned. They have no order, so each one is matched with
            # the closest one that is left.
            if ($4 !~ /^(normal|identity|all-equal|zero)/) next
            largest = 0
            for (i = 7; i <= NF; i += 2) {
                near = -1
                for (j = 7; j <= NF; j += 2) if (!((NR, j) in used)) {
                    gap = ($i - rust[j]) ^ 2 + ($(i + 1) - rust[j + 1]) ^ 2
                    if (near < 0 || gap < best) { near = j; best = gap }
                }
                used[NR, near]
                size2 = $i ^ 2 + $(i + 1) ^ 2
                if (size2 > largest) largest = size2
                if (i == 7 || best > furthest) furthest = best
            }
            delete used
            gap = sqrt(furthest / (largest > 0 ? largest : 1)) / unit
            worse(kind " values of normal matrices, difference", gap)
            if (!(gap <= limit())) { print "over the bound:", $2, $3, $4, $5, $6, "a value by", gap; bad++ }
            next
        }
        largest = 0
        for (i = 7; i <= NF; i++) if (size($i) > largest) largest = size($i)
        for (i = 7; i <= NF; i++) {
            gap = size($i - rust[i]) / (largest > 0 ? largest : 1) / unit
            worse(kind " values, difference", gap)
            if (!(gap <= limit())) { print "over the bound:", $2, $3, $4, $5, $6, "value", i - 7, "by", gap; bad++ }
        }
    }
    END {
        for (name in worst) printf "%s: at most %.1f units, in %s\n", name, worst[name], where[name] | "sort"
        close("sort")
        for (name in products) print "solvers with", name, "products:", products[name]
        print lines, "lines compared,", same + 0, "of them bit by bit. Both refuse", refused + 0 ".", bad + 0, "bad"
        exit NR == 0 || bad > 0
    }'
