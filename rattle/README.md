# tnlib-rs in Rattle

An experimental and mostly **unproved** version of `crates/tn-core`, `crates/tn-linalg`, `crates/tn-sym`, `crates/tn-net` and `crates/tn-alg` in [Rattle](https://github.com/anthropics/rattle), a Rust-like language with formal verification. The Rust crates stay the main version. Only one small crate is proved, `tn_mpo_plan`, and [PROOFS.md](PROOFS.md) says what that means. The others have no spec and no proof, so Rattle guarantees nothing about them, not even memory safety.

| Folder | Contents |
|---|---|
| `tn_core/` | Scalars, tensors, `matmul`, `tensordot` and einsum. `src/gemm/` has the matrix products. |
| `tn_linalg/` | `svd`, `qr`, `eigh`, `eig`, truncation and the iterative solvers, without a library such as faer |
| `tn_sym/` | Symmetries, tensors with blocks, their contraction, fusing, `svd` and `qr`, and their use in the iterative solvers |
| `tn_net/` | Tensors with labels, `ncon` and network files |
| `tn_alg/` | Matrix product states and operators, DMRG, TEBD, TDVP, iDMRG, TRG, HOTRG, CTMRG and iPEPS |
| `tn_mpo_plan/` | **Proved**: how `AutoMpo::build` in `tn_alg` turns a sum of terms into a matrix product operator |
| `num_complex/` | Complex numbers, under the names of the Rust crate |
| `tests/` | The Rust crates' fixture tests. Each `src/lib.rs` is a link to the Rust file, which Rattle compiles as it is. Four are ports: `tn_sym_invariants/`, since the Rust file needs proptest, and `core_large_shapes/`, `linalg_gmres_exhausted/` and `linalg_scales/`, whose Rust files catch panics or have bounds that Rattle doesn't take. `alg_heavy/` has the tests that the Rust crate ignores because they are heavy. |
| `bits/` | Compares the results of `tn_core` with the Rust crate's, bit by bit |
| `accuracy/` | Compares the errors and values of `tn_linalg` with the Rust crate's |
| `blocks/` | Compares the results of `tn_sym` and `tn_net` with the Rust crates' |
| `runs/` | Compares whole runs of the algorithms in `tn_alg` with the Rust crate's |
| `bench/` | Times both versions, with the benches of `crates/tn-core` and `crates/tn-linalg`, whole runs of the algorithms and more |

## Building

You need x86-64 Linux with AVX2 and FMA, [Bazelisk](https://bazel.build/install/bazelisk) as `bazel`, and a clone of Rattle whose compiler is built, in its `rattle/build/rattle`. Say where the clone's `rattle/` folder is in `user.bazelrc` in this folder, which git ignores:

```
common --override_module=rattle=/path/to/clone/rattle
```

Then run, from this folder:

```sh
bazel test --jobs=8 //...    # the tests, at O3, and the proofs of tn_mpo_plan
bits/compare.sh              # the comparisons with the Rust crates, which also need cargo
accuracy/compare.sh
blocks/compare.sh
runs/compare.sh              # with the argument `general`, also many iPEPS without the lattice's symmetry
```

The heavy tests take about two minutes. They run only if you name them, and need more time than the usual minute for each:

```sh
bazel test --jobs=8 //tests/alg_heavy:alg_heavy_test --test_arg=600 --test_output=all
cargo test --release -p tn-alg -- --ignored --nocapture    # the same in Rust, from the repository's root
```

## What is checked at run time

In an unproved build, plain Rattle checks no index and no overflow. Code in the Rust dialect does. The tests in `tn_core/src/checks.rt` show that with `proved = False`, `o3 = True` and `whole_program = True`, a false `assert!`, a bad index or range, an overflow and an `unwrap` of `None` still stop the program.

So all the crates without proofs are in the dialect, except for the innermost loops of two, which are private:

- **`gemm/real.rt` and `gemm/complex.rt` in `tn_core`**: The public functions in `gemm.rt` first assert that each matrix fits in its slice, with a product that can't overflow.
- **`kernels.rt` in `tn_linalg`**: Only `scalar.rt` and `svd/checked.rt` call these loops, and they first check every length.

The errors that the Rust crates return are returned here too, and the comparisons below check many of their words. That includes a product of sizes that overflows, or a tensor with more bytes than a buffer can have: `from_vec`, `reshape`, `matmul`, `tensordot` and `einsum` return an error, and functions without a `Result`, such as `zeros`, panic. In `tn_sym`, a multiplicity that overflows is an error. A sum of charges that overflows panics here, where a release build of `tn-sym` wraps around.

## Threads

`tn_core` uses one thread, as the Rust crate does. The decompositions in `tn_linalg` share out large matrix products and the passes over a large matrix. Small problems, below about 100 by 100, use one thread. `tn_sym`, `tn_net` and `tn_alg` start no threads of their own, so blocks and sectors are taken one after the other.

`tn_linalg::threads::set_threads` sets the most threads for the whole program. By default, that is one for each processor that the program may run on, but at most 8. The number changes no bit of a result, since the work is cut up by the matrix's size alone. A test shows this for 1, 2, 3 and 8 threads.

## Speed

### One thread

Each cell has the median of Rust, that of Rattle, both in microseconds, and Rattle's divided by Rust's. Both ran on one core of an i9-13900K. `bench/` timed them in turn, for two rounds, and these are from the second. The time includes the allocation of the result.

The products up to 64 by 64, `tensordot`, `einsum` and the decompositions were timed again on 2026-12-29, after both versions had changed, on a core with nothing else on it (`taskset -c 10`). The load average was about 2, since another program kept one other core busy. From round to round, `matmul` of 4 by 4 moved by 15% in Rust, `svd` at 2048 by 7% in Rust, and all other medians by less than 5%. The other rows are older, at a load average of about 1 (`taskset -c 4`). In the new ones, most times of both versions are 5 to 10% longer than they were then. The random matrices of the two versions have the same distribution, but not the same numbers.

| Bench | `f32` | `f64` | `Complex32` | `Complex64` |
|---|---|---|---|---|
| `matmul`, 2 by 2 | | 0.177 / 0.127 (0.72) | | 0.187 / 0.125 (0.67) |
| `matmul`, 4 by 4 | | 0.19 / 0.136 (0.71) | | 0.212 / 0.165 (0.78) |
| `matmul`, 8 by 8 | | 0.231 / 0.172 (0.75) | | 0.357 / 0.224 (0.63) |
| `matmul`, 16 by 16 | | 0.381 / 0.367 (0.96) | | 1.27 / 0.799 (0.63) |
| `matmul`, 32 by 32 | | 1.34 / 1.33 (1.00) | | 8.3 / 5.06 (0.61) |
| `matmul`, 64 by 64 | | 8.86 / 9.28 (1.05) | | 62.1 / 34.9 (0.56) |
| `matmul`, 256 by 256 | | 459.4 / 410.6 (0.89) | | 3614 / 1840 (0.51) |
| `matmul`, 512 by 512 | | 3632 / 3136 (0.86) | | |
| `matmul`, 1024 by 1024 | | 28720 / 25036 (0.87) | | |
| `permute` and `contiguous`, 1024 by 1024 | | 4677 / 936.9 (0.20) | | |
| `tensordot` of two (8, 2, 8) | | 0.674 / 0.536 (0.80) | | |
| The same, over axes that have to be permuted | | 1.47 / 0.788 (0.54) | | |
| `einsum` of two (8, 2, 8) | | 2.08 / 1.04 (0.50) | | |
| `svd`, 16 by 16 | 18.9 / 12.7 (0.67) | 23.8 / 15.1 (0.63) | 23.2 / 20.9 (0.90) | 28.4 / 22 (0.77) |
| `svd`, 64 by 64 | 320.9 / 180.2 (0.56) | 359.1 / 220.4 (0.61) | 405.8 / 310.2 (0.76) | 518.6 / 420 (0.81) |
| `svd`, 128 by 128 | | 1674 / 903.1 (0.54) | | |
| `svd`, 256 by 256 | 7021 / 2661 (0.38) | 8243 / 4308 (0.52) | 10636 / 6591 (0.62) | 15373 / 11663 (0.76) |
| `svd`, 512 by 512 | 28733 / 14334 (0.50) | 45134 / 26375 (0.58) | 55521 / 41174 (0.74) | 97260 / 83577 (0.86) |
| `svd`, 1024 by 1024 | 172145 / 104317 (0.61) | 313421 / 207944 (0.66) | 378358 / 312337 (0.83) | 684222 / 654641 (0.96) |
| `svd`, 2048 by 2048 | | 2427723 / 1613600 (0.66) | | |
| `svd`, 512 by 256 | | 12106 / 7165 (0.59) | | |
| `svd`, 1024 by 128 | | 4543 / 3329 (0.73) | | |
| `svd`, 128 by 1024 | | 5240 / 3200 (0.61) | | |
| `svd_truncated`, 64 by 64 | | 359.4 / 219 (0.61) | | |
| `svd_truncated`, 512 by 512 | | 44672 / 26930 (0.60) | | |
| `qr`, 16 by 16 | 6.58 / 2.06 (0.31) | 7.3 / 2.13 (0.29) | 8.55 / 3.54 (0.41) | 10.4 / 3.88 (0.37) |
| `qr`, 64 by 64 | 91.1 / 32.7 (0.36) | 106.7 / 43.3 (0.41) | 144.3 / 67.7 (0.47) | 190.4 / 108 (0.57) |
| `qr`, 256 by 256 | 1395 / 758.2 (0.54) | 1893 / 1279 (0.68) | 3143 / 2562 (0.82) | 5032 / 4437 (0.88) |
| `qr`, 512 by 512 | 6849 / 4248 (0.62) | 10908 / 7961 (0.73) | 18442 / 15584 (0.85) | 32178 / 29246 (0.91) |
| `qr`, 1024 by 1024 | 42555 / 29427 (0.69) | 71826 / 57441 (0.80) | 124844 / 109203 (0.87) | 226896 / 212604 (0.94) |
| `qr`, 1024 by 128 | 5696 / 1311 (0.23) | 9498 / 2124 (0.22) | 16997 / 4513 (0.27) | 31606 / 7558 (0.24) |
| `qr`, 128 by 1024 | 1304 / 735.8 (0.56) | 1738 / 1202 (0.69) | 2685 / 2481 (0.92) | 4127 / 4220 (1.02) |
| `eigh`, 16 by 16 | 10.4 / 8.09 (0.78) | 13 / 8.92 (0.69) | 11.7 / 11.5 (0.99) | 14.7 / 12.6 (0.86) |
| `eigh`, 64 by 64 | 144.9 / 129.3 (0.89) | 206.1 / 149.6 (0.73) | 187.3 / 196.5 (1.05) | 278.1 / 256.4 (0.92) |
| `eigh`, 256 by 256 | 3020 / 1905 (0.63) | 4513 / 2797 (0.62) | 4756 / 4002 (0.84) | 7752 / 6619 (0.85) |
| `eigh`, 512 by 512 | 13207 / 9079 (0.69) | 22825 / 15379 (0.67) | 25852 / 22530 (0.87) | 46483 / 42225 (0.91) |
| `eigh`, 1024 by 1024 | 75290 / 56505 (0.75) | 136546 / 109194 (0.80) | 168397 / 156706 (0.93) | 313218 / 302456 (0.97) |
| `eig`, 8 by 8 | | | 10.5 / 6.71 (0.64) | 12.4 / 7.9 (0.64) |
| `eig`, 16 by 16 | | | 40.1 / 25.8 (0.64) | 48.7 / 34 (0.70) |
| `eig`, 32 by 32 | | | 193.9 / 123.4 (0.64) | 226.7 / 171.5 (0.76) |
| `eig`, 64 by 64 | | | 1062 / 683.1 (0.64) | 1297 / 1073 (0.83) |
| `eig`, 128 by 128 | | | 4612 / 4406 (0.96) | 8192 / 8612 (1.05) |
| `eig`, 256 by 256 | | | 21709 / 20460 (0.94) | 41278 / 44018 (1.07) |
| `eig`, 512 by 512 | | | 108088 / 107442 (0.99) | 217472 / 246896 (1.14) |
| `eig`, 1024 by 1024 | | | 665558 / 616323 (0.93) | 1364172 / 1454860 (1.07) |
| `lanczos_ground`, 64 by 64, 30 steps | | 1472 / 483.3 (0.33) | | |
| `lanczos_ground`, 512 by 512, 30 steps | | 8119 / 3617 (0.45) | | |
| `lanczos_expm`, 64 by 64, 30 steps | | 907.8 / 160.8 (0.18) | | |
| `lanczos_expm`, 512 by 512, 30 steps | | 7447 / 3266 (0.44) | | |
| `gmres`, 64 by 64, 30 steps | | 495.6 / 115.1 (0.23) | | |
| `gmres`, 512 by 512, 30 steps | | 4975 / 3302 (0.66) | | |

Our target is at most 10% more time than Rust. `eig` of `Complex64` at 512 is over it, at 1.14, and 1.12 in the first round. Before, it was at 1.10. `f32` and `Complex32` products aren't timed.

### Symmetric tensors and networks, one thread

These were timed later, in the same way, at a load average of 1.1 to 1.9, before any tuning. The Rust times of `qr_sym` for `Complex64` moved between the rounds, by 14% at 256 and by 7% at 16, and all other medians by at most 5%. We chose the cases before we had any times, and all are here.

The bonds have a U(1) symmetry with 7 sectors, as in a spin chain, and their states are in no order. A site is a tensor of shape (n, 2, n), and `theta`, of shape (n, 2, 2, n), is the contraction of two.

| Bench | `f64`, n = 16 | `f64`, n = 256 | `Complex64`, n = 16 | `Complex64`, n = 256 |
|---|---|---|---|---|
| `contract` two sites over their bond | 8.79 / 2.94 (0.33) | 131.2 / 117.8 (0.90) | 10.4 / 3.31 (0.32) | 762.4 / 450.1 (0.59) |
| `contract` a site and its `bar` over two legs | 7.28 / 2.89 (0.40) | 330.9 / 107.9 (0.33) | 8.61 / 3.12 (0.36) | 694.5 / 306.7 (0.44) |
| `fuse_indices` of the first two legs of `theta` | 19.4 / 2.41 (0.12) | 3050 / 19.3 (0.006) | 22.4 / 2.55 (0.11) | 3612 / 31.3 (0.009) |
| `split_index` of the result | 20.3 / 2.00 (0.10) | 3067 / 13.6 (0.004) | 23.2 / 2.06 (0.09) | 3708 / 19.0 (0.005) |
| `svd_sym` of `theta`, with n values kept | 29.8 / 11.7 (0.39) | 3557 / 1934 (0.54) | 33.8 / 16.7 (0.49) | 5862 / 5085 (0.87) |
| `qr_sym` of a site | 14.7 / 4.00 (0.27) | 1144 / 413.6 (0.36) | 17.2 / 5.05 (0.29) | 2319 / 1323 (0.57) |
| `ncon` of an environment, two sites and an operator, not symmetric | 36.6 / 10.2 (0.28) | 14390 / 9200 (0.64) | 61.3 / 24.1 (0.39) | 81797 / 41818 (0.51) |

At 256, 8 threads don't help `svd_sym` or `qr_sym` in either version, since the sectors are small. Ours take the same time as on one thread, and the Rust crate's take longer: 4.8 and 12.4 ms for `f64`, and 7.0 and 11.2 ms for `Complex64`.

### Whole algorithms

These are the median times of whole runs in milliseconds, Rust's first, and Rattle's divided by Rust's. They were measured as above and as in the next section, at a load average of 0.8 to 2.5, and are from the second of two rounds. We chose the cases before we had any times for them, except for DMRG without symmetry, whose large case we shortened from 4 sweeps to 2. All are here, and nothing was tuned for them.

| Bench | One thread | Eight threads |
|---|---|---|
| DMRG, 32 spins, χ = 8, 2 sweeps | 1060 / 136.2 (0.13) | 1058 / 136.1 (0.13) |
| DMRG, 32 spins, χ = 64, 2 sweeps | 41036 / 3279 (0.08) | 41326 / 3286 (0.08) |
| DMRG with U(1), 32 spins, χ = 8, 4 sweeps | 2084 / 448.7 (0.22) | 2087 / 447.3 (0.21) |
| DMRG with U(1), 32 spins, χ = 64, 4 sweeps | 12287 / 1542 (0.13) | 12292 / 1396 (0.11) |
| iDMRG, χ = 8, 20 steps | 76.8 / 9.74 (0.13) | 77.5 / 9.73 (0.13) |
| iDMRG, χ = 32, 20 steps | 896.7 / 95.3 (0.11) | 918.3 / 95.2 (0.10) |
| TEBD, 16 spins, χ = 8, 10 steps | 4.94 / 2.23 (0.45) | 4.85 / 2.24 (0.46) |
| TEBD, 16 spins, χ = 32, 10 steps | 30.8 / 16.5 (0.54) | 62.5 / 16.5 (0.26) |
| TDVP, `Complex64`, 16 spins, χ = 8, 1 step | 119.9 / 17.1 (0.14) | 119.5 / 17.1 (0.14) |
| TDVP, `Complex64`, 16 spins, χ = 32, 1 step | 1023 / 145.0 (0.14) | 1052 / 145.2 (0.14) |
| TRG, χ = 8, 10 steps | 4.97 / 2.83 (0.57) | 6.48 / 2.83 (0.44) |
| TRG, χ = 40, 10 steps | 13388 / 8614 (0.64) | 5851 / 3458 (0.59) |
| HOTRG, χ = 8, 10 steps | 8.08 / 2.95 (0.36) | 8.87 / 2.94 (0.33) |
| HOTRG, χ = 24, 10 steps | 1469 / 939.5 (0.64) | 1423 / 937.0 (0.66) |
| CTMRG with `Svd`, D = 2, χ = 8, 10 steps | 12.1 / 5.28 (0.44) | 12.4 / 5.28 (0.43)\* |
| CTMRG with `Svd`, D = 4, χ = 32, 10 steps | 6298 / 3471 (0.55) | 5420 / 2991 (0.55)\* |
| CTMRG with `SvdCorners`, D = 2, 10 steps | 1.10 / 0.471 (0.43) | 1.11 / 0.472 (0.43)\* |
| CTMRG with `SvdCorners`, D = 4, 10 steps | 276.3 / 102.8 (0.37) | 264.8 / 104.2 (0.39)\* |
| CTMRG with `Eigh`, D = 2, χ = 8, 10 steps | 4.05 / 1.53 (0.38) | 4.05 / 1.53 (0.38)\* |
| CTMRG with `Eigh`, D = 4, χ = 32, 10 steps | 2019 / 1091 (0.54) | 1903 / 1048 (0.55)\* |
| Simple update, D = 2, 10 cycles | 1.30 / 0.575 (0.44) | 1.30 / 0.575 (0.44) |
| Simple update, D = 4, 10 cycles | 59.0 / 30.3 (0.51) | 66.1 / 30.3 (0.46) |

\* The rows of CTMRG were timed again on 2026-12-29, since the default `Svd` is a new method with larger matrices. The one before is `SvdCorners` now. Another program kept one core busy, at a load average of 2 to 6, so these have **six** threads on six other cores (`taskset -c 0,2,8,10,12,14`), and not eight.

From round to round, DMRG with U(1) at χ = 64 moved by 10% in Rattle, Rust's TEBD at χ = 32 with eight threads by 8%, and all others by less than 3%. Both versions of all but iDMRG, which starts from other random numbers, end with the same number to all 10 digits that are printed.

### Eight threads

By default, faer uses every thread of rayon's pool, which is one per logical core unless `RAYON_NUM_THREADS` or the process's affinity says less. Here both have 8 threads on the same 8 performance cores (`taskset -c 0,2,4,6,8,10,12,14`). The times are medians in milliseconds, from the second of two rounds in turn.

| Bench | Rust | Rattle | Rattle / Rust |
|---|---|---|---|
| `svd`, `f64`, 512 by 512 | 29.4 | 16.0 | 0.54 |
| `svd`, `f64`, 1024 by 1024 | 159.2 | 82.2 | 0.52 |
| `svd`, `f64`, 2048 by 2048 | 797.7 | 426.9 | 0.54 |
| `svd`, `Complex64`, 1024 by 1024 | 262.5 | 245.0 | 0.93 |
| `eigh`, `f32`, 1024 by 1024 | 37.7 | 32.2 | 0.85 |
| `eigh`, `f64`, 1024 by 1024 | 60.4 | 51.1 | 0.85 |
| `eigh`, `Complex32`, 1024 by 1024 | 64.0 | 82.9 | **1.29** |
| `eigh`, `Complex64`, 1024 by 1024 | 107.3 | 157.7 | **1.47** |
| `eig`, `Complex64`, 512 by 512 | 211.1 | 197.2 | 0.93 |
| `eig`, `Complex64`, 1024 by 1024 | 709.7 | 885.4 | **1.25** |

Criterion, in `cargo bench -p tn-linalg`, gives the Rust crate 29.3, 154.8 and 787.5 ms for the first three. At 1024 and 2048, some of our runs took up to 1.6 times the median. The Rust times of `qr` move by up to a factor of 2 between rounds, so they aren't here. Ours was faster in all but one of 16 such comparisons.

These are older than the rest: on 2026-12-29, no eight performance cores were free.

**Threads need cores of their own.** With another program on one of the eight cores, `svd` of 1024 by 1024 took 1.4 s in place of 0.08, and `eigh` 0.47 s in place of 0.05, since the threads spin while they wait for each other. On six free cores, they took 0.075 and 0.054 s. The Rust crate had this too, but for other shapes: 0.4 s for `svd` of 1024 by 128. So on a shared machine, set fewer threads than there are free cores.

**Complex `eigh` and large `eig` don't gain enough from threads.** `eigh` updates the matrix in many small products, which each start their threads anew, and in `eig`, the rotations next to the diagonal run on one thread.

### Where the gains come from

They come from the algorithms, and not from the language:

- **Real products**: The Rust crate calls `matrixmultiply` 0.3.11, without its `threading` feature. Its microkernel has 8 accumulators, and ours has 12.
- **Complex products**: `matrixmultiply` leaves its complex kernel to the compiler's vectorizer. Ours is written with vectors. In `tn_linalg`, a large complex product takes three real ones and some sums.
- **Permutations**: The Rust crate steps through the view one element at a time. Ours copies it in blocks of 8 by 8.
- **`svd`**: For each column, faer passes over the rest of the matrix twice, and writes to it once. Ours reads it once, and puts the writes off to a product of matrices for each 16 columns. For `f64` from 512 to 2048 on one thread, this reduction takes 36 to 47% of the time, divide and conquer 19 to 27%, and the multiplication by the reflectors 34 to 37%.
- **`eigh`**: The same divide and conquer finds the eigenvectors, as the right singular vectors of a bidiagonal matrix. `eigh.rt` says why.
- **Iterative solvers**: Their vectors are lists, which the Rust crate goes through one index at a time. This is most of the gain in DMRG and TDVP. For two sites with χ = 64, an inner product takes 114 µs in Rust and 5.7 here, a sum 126 and 2.5, and a product with the effective Hamiltonian 1670 and 743. Lanczos needs two inner products and two sums for each pair of its vectors.
- **Fusing and splitting**: The Rust crate goes through the dense tensor, one element at a time, as its comments say. Ours copies rows of each block to their places.
- **Contracting blocks**: The Rust crate permutes both blocks again for each pair. Ours permutes each block once, and reuses the memory for the products that are added.
- **Symmetric `svd` and `qr`**: Besides the gains of `svd` and `qr`, blocks are copied row by row, and not through `get` and `set`.

### Rerunning

From this folder, with nothing else running:

```sh
bazel build --jobs=8 //bench
cargo build --release --manifest-path bench/Cargo.toml    # the same program, with the Rust crates
RAYON_NUM_THREADS=1 taskset -c 4 bench/target/release/bench
taskset -c 4 bazel-bin/bench/bench
```

Words after `bench` choose the benches whose names contain one of them. The letters `s`, `d`, `c` and `z` stand for the four types, as in `dsvd_512`, `small_` is for the small products, `sym_` for the symmetric tensors, `ncon` for the network, and `alg_` for the whole algorithms. For 8 threads, change both `RAYON_NUM_THREADS` and the list of cores.

## Agreement with the Rust crates

### `tn_core`

`bits/` is one program that Cargo builds with the Rust crates and Bazel with these. `compare.sh` compares 3,244 results in all four types, by a hash of their bits or by their errors: `matmul` for 785 shapes each, up to 1024 by 1024 by 1024, and `tensordot`, einsum, views, elementwise operations and results that are too large. All are equal on a processor with FMA, since `gemm` adds up blocks of 256 terms, each a chain of fused multiply-adds from zero, as `matrixmultiply` does.

These differ:

- **`exp`, and the `abs` and `sqrt` of complex numbers**: The two standard libraries round them differently. `compare.sh` allows the Rust tests' tolerances, 1e-15 for `exp` and 1e-12 for the others, and 1e-6 in single precision, for which the Rust crate has no such test. The largest difference that we saw was 4.4e-16, or 3e-7 in single precision.
- **Complex products that overflow or underflow**: At the end, `matrixmultiply` multiplies each entry by 1 + 0i. That can turn an infinite part's partner into a NaN, or change a zero's sign. We leave that step out.
- **Random tensors**: `rand_normal` and `rand_uniform` have the same distributions, but use another generator than `StdRng`, so a seed gives other numbers.

### Decompositions

These can't agree with faer's bit for bit. `accuracy/compare.sh` runs both on 12 shapes up to 512 by 512 in all four types, and at 1024 for `f64`, with many kinds of matrices: random, graded, half rank, rank one, equal and clustered values, zero, very large and small numbers, and others. We allow each error `32 sqrt(max(m, n))` units, since rounding errors add up about like a random walk. That is an empirical bound, and not a derived one. A unit is 2^-52, or 2^-23 in single precision, so at 512 the bound is 724.

These are the worst errors in units, with Rust's first:

| Error | `f32` | `f64` | `Complex32` | `Complex64` |
|---|---|---|---|---|
| `svd`: `U diag(S) Vh - A`, relative to `A` | 5244 / 64 | 375 / 111 | 4808 / 66 | 385 / 96 |
| `svd`: largest number in `Uᴴ U - 1` | 139 / 108 | 182 / 160 | 141 / 115 | 149 / 154 |
| `svd`: the same for `Vh` | 133 / 113 | 177 / 125 | 146 / 111 | 153 / 221 |
| `svd`: difference of two values, relative to the largest | 220 | 62 | 146 | 75 |
| `qr`: `Q R - A`, relative to `A` | 4393 / 96 | 5286 / 145 | 5215 / 87 | 2213 / 179 |
| `qr`: largest number in `Qᴴ Q - 1` | 9 / 78 | 44 / 117 | 11 / 73 | 44 / 120 |
| `eigh`: `V diag(w) Vᴴ - A`, relative to `A` | 102 / 43 | 203 / 95 | 98 / 93 | 204 / 137 |
| `eigh`: largest number in `Vᴴ V - 1` | 162 / 15 | 153 / 24 | 102 / 19 | 136 / 20 |
| `eigh`: difference of two values, relative to the largest | 113 | 145 | 98 | 139 |
| `eig`: `A V - V diag(w)`, relative to `A`, for columns of norm 1 | | | 678 / 69 | 678 / 86 |
| `eig`: difference of two values of a normal matrix, relative to the largest | | | 88 | 94 |

For `eig`, the kinds include triangular matrices and Jordan blocks of size 2, 5 and `n`, also perturbed by 1e-10 and in other coordinates. The eigenvalues of these can't be compared, since rounding errors move them much more, so only the errors `A V - V diag(w)` count. `eig` gives its values in no order, so each one is matched with the closest one that is left.

At 2048, with `accuracy/compare.sh 2048`, our worst error in `svd`, `qr` and `eigh` is 172, with a bound of 1448.

- **The Rust errors over the bound** are those of `svd` in single precision for three graded matrices that aren't square, and of `qr` for graded ones. The singular values still agree, so all are compared.
- **`eig` of a defective matrix**: In the Rust crate, the eigenvectors of a Jordan block of size 30 or more have infinities or NaNs, with no error, since they grow by a factor for each row. So do some of a random triangular matrix of size 512 in `Complex32`. The table leaves these out. The eigenvalues are finite. Ours scales a vector while it grows.
- **Our Q in `qr` is less orthogonal than faer's,** though well inside the bound. The worst case is a matrix of ones.
- **A NaN or an infinity**: Both versions of `svd`, `eigh` and `eig` give the same error, and both versions of `qr` spread NaNs.
- **Results that are too large for the type**: Both give the same error, also from `qr` if the matrix was finite.
- **Limits**: Each iteration has one, and gives the same error if it gets there.
- **Tiny numbers**: Below about 1e-140 times the largest, or 1e-16 in single precision, a number may count as zero. In `eig`, that goes for numbers next to the diagonal below 5e-32 times the largest, or 1.4e-14 in single precision.

### Truncation and iterative solvers

`accuracy/compare.sh` also shows that `truncate_spectrum` gives the same bits for 5,000 spectra and limits.

It runs Lanczos and GMRES on 72 problems, and counts their products with the operator. We keep the Rust crate's order of operations, so 71 of the counts are the same. The other is 24 instead of 22, for `lanczos_expm` in `Complex32`, where both go on after the space is exhausted, and rounding errors decide when to stop. Arnoldi isn't compared there, since its number of products is an argument.

Some of the GMRES problems have a `restart` larger than the space. There, `gmres` stops once what is left of a product is only rounding errors.

### Symmetric tensors and networks

`blocks/compare.sh` runs both versions on random inputs in all four types, with U(1), Z2, Z3, Z5, products of two groups and the fermionic groups. Of its 212,704 lines, 199,846 have to be the same, and are: legs, keys and shapes of the blocks in their order, words of the errors, and a hash of the bits of all elements. That covers contractions, sums, fusing, splitting, dense tensors, `ncon`, labels, network files and input that both refuse. The bits of contractions agree because we add up the products of blocks in the Rust crate's order.

The other lines are the errors and singular values of `svd_sym` and `qr_sym`, on matrices of up to 100 by 120, the lowest eigenvalues from Lanczos, and `max_abs`, whose `hypot` the standard libraries round differently. No error is over the bound of `accuracy/`. The worst of ours is 11.5 units, and the largest difference between two values is 61.

These differ:

- **`norm` without blocks** is -0 in Rust and 0 here.
- **A network with several labels or bonds that are used too often**: The error in Rust names any one of them, and ours the first.
- **Singular values that are zero but for rounding errors**: `svd_sym` puts all values in order, so for a matrix without full rank, rounding decides which sector comes first among those near 1e-16. None of the inputs of `blocks/` depends on that.

One thing is the same in both, though it may surprise: `split_index` after `bar` or `flip_flow` gives the parents the directions that they had before the flip. With U(1), that is mostly an error, but with Z2 it gives a tensor whose legs have the wrong directions.

### Algorithms

`runs/compare.sh` starts both versions from the same states and compares what doesn't depend on the signs of singular vectors. For DMRG with and without symmetry, that is the energy, the spectrum, the truncation error and the spins after each of the steps, and also the bonds' dimensions, the sectors and the number of sweeps. For the others, it is energies, spectra, free energies, magnetizations, density matrices and environments. `runs/src/main.rs` states each bound and why it holds.

Of its 4,426 lines, 216 have to be the same, and are. The others have 32,282 values, which are within their bounds. Where both do a fixed number of steps, the largest difference is 1.5e-13, with a bound of 1e-10. iDMRG draws other random numbers in the two versions, and its energies differ by up to 2.3e-10 for a tolerance of 1e-10.

With `runs/compare.sh general`, there are 4,938 lines, 336 of them the same, and 35,908 values. That adds 40 iPEPS without the lattice's symmetry for each of `Svd`, `SvdCorners` and `Eigh`. Their energies and density matrices differ by at most 3.0e-11, for `Svd`, with a bound of 1e-7.

Apart from the random numbers, we know of no difference. The mistakes of the Rust crates that this section used to list are corrected there.

One thing is the same in both, though it may surprise: with `ProjectorMethod::SvdCorners`, the environment's bonds keep the dimension of the site's legs, however large `chi` is. For an iPEPS that is D². `Svd`, which is the default, and `Eigh` have no such limit.

## Tests

None of the Rust tests' tolerances is changed, and none of the tests depends on `StdRng`'s exact numbers.

**`tn-core`**: All 63 tests are ported, 41 unit tests beside the code, 16 fixture tests and the 6 of `large_shapes.rs`. Those catch panics, which stop a program here, so in `tests/core_large_shapes` each panic has a test of its own. The tests of these names draw other random inputs than in Rust:

- **By proptest**: `permute_then_inverse_is_identity` checks 256 cases of our generator. `tensordot_matches_naive` and `einsum_matches_naive` check every case that proptest can draw.
- **By `rand_normal`**: Those that check a property of random tensors, in `contract`, `einsum`, `rng_is_seed_deterministic_and_type_correct` and `opt_einsum_paths`.

**`tn-linalg`**: Of its 37 tests, 34 are ported: 20 unit tests beside the code, 3 fixture tests, the 4 of `gmres_exhausted.rs` and 7 of `scales.rs`. The other three are about how the Rust crate scales a matrix for faer. Tests of our own compare `svd` with a plain method, and check `qr`, `eigh` and `eig`, on many kinds of matrices of every type.

**`tn-sym`**: All 104 tests are ported, 44 unit tests beside the code, 44 tests of the four tenax files, the 8 of `rejected_input.rs`, and the 8 property tests of `invariants.rs`. Those need proptest, so `tests/tn_sym_invariants` draws other cases:

- **Every case that proptest can draw**, a symmetry and a seed: `every_stored_block_conserves`, `dense_roundtrip_is_identity`, `fuse_then_split_is_identity` and `densify_parity`. The legs are the same as in Rust, but not the elements.
- **128 cases of our generator for each symmetry**: `construction_yields_sorted_unique_canonical`, `dual_is_involution_on_sectors` and `closing_leg_restores_conservation`. Proptest takes 128 in all.
- **Every charge, with 6 others**: `product_pack_roundtrip`.

The unit tests that use `rand_normal` check properties, with other numbers than in Rust.

**`tn-net`**: All 16 tests are ported, 14 unit tests beside the code and the 2 of `relabel.rs`.

**`tn-alg`**: All 67 tests are ported, 57 unit tests and 10 in `tests/`. Of these, the Rust crate ignores 7 as heavy. Six are in `tests/alg_heavy`, where the two of iDMRG are one. The seventh, `more_rotated_asymmetric_sites_have_the_same_energy`, is part of `rotated_asymmetric_site_has_the_same_energy` and runs with the others. Also, `identity_gate_su_step_preserves_bond_theta` checks all four bonds.

## Differences in the interface

- `GemmScalar` has a safe `gemm` on slices in place of `gemm_raw` on pointers, so it takes no strides, `alpha` or `beta`.
- `Tensor<T>` has no bound on `T`. With one, Rattle refuses code with two bounds that both imply `Scalar`. For the same reason, `LinalgScalar` has its own associated type `Part` with the bound `LinalgReal`, which `Real` can't have.
- `eig` and `arnoldi_dominant` are generic over `Complex32` and `Complex64` themselves, and not over their real type.
- `contiguous_slice` is public, for `tn_linalg`.
- Shapes are `Vec`s, and not `SmallVec`s. `Dims` and `Strides` are gone.
- `RandomScalar` is in `random`, and takes that module's `Rng`.
- `Scalar` has `widen`, which turns a `Real` into an `f64`. A bound `Real: RealScalar` would be a second way to `Scalar`.
- `SymmetricTensor`, `SymSvd`, `SymQr`, `LabeledTensor` and `NetworkBlueprint` have no bound on `T` either, and `fuse_indices` and `split_index` need only `Scalar`.
- `Mps`, `Mpo` and the other types of `tn_alg` have no bound on `T`, and DMRG doesn't ask for `RandomScalar`, which it never uses.

## Sources

`num_complex/` adapts `sqrt`, `exp`, division and the format from [num-complex 0.4.6](https://github.com/rust-num/num-complex), copyright 2014 The Rust Project Developers, under MIT or Apache-2.0. `tn_core/`, `tn_sym/`, `tn_net/` and `tn_alg/` are ports of this repository's crates. The blocking of the matrix products is the usual algorithm of Goto and van de Geijn, with no code copied.

In `tn_linalg/`, the QR iteration, the deflation and the first guess of each root in `svd` adapt LAPACK's `dbdsqr`, `dlas2`, `dlasd2` and `dlasd4`, and `eig` adapts its `zgehrd`, `zlahr2`, `zlahqr`, `zlaqr0`, `zlaqr2` and `ztrexc`, under the modified BSD license in `tn_linalg/COPYING.LAPACK`. The papers that the methods come from are named in the files. We read faer's (MIT) reduction to a bidiagonal matrix to learn how it works. Its divide and conquer comes with a notice of Eigen's MPL-2.0, so we took nothing from it.
