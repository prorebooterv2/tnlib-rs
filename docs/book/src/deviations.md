# Deviations from tenax and Cytnx

tnlib-rs follows tenax for semantics and algorithms, and Cytnx for some of its
network conventions. Where it behaves differently on purpose, the difference is
listed here, followed by the upstream bugs and limits we know of. A difference
that is not on this page should be treated as a mistake and reported.

- Statements about tenax and Cytnx refer to the versions pinned as submodules
  of this repository.
- "Recorded in" names the source file or note that states the difference, and
  the test that pins our behaviour if there is one. Numbers like #834 are tenax
  issue numbers.
- Features that are simply not ported, such as autodiff iPEPS optimization or
  two-site TDVP, are not deviations. `ROADMAP.md` gives the scope.

## Deliberate deviations

### Tensors

#### Four element types

Cytnx tensors can hold eleven element types, including integers and booleans.
Ours hold `f32`, `f64`, `Complex32` or `Complex64`, because those are the types
the algorithms use, and a small closed set avoids per-type dispatch tables.
Integer data has to be converted before it goes into a tensor. See
[Conventions and Errors](conventions.md#the-closed-scalar-universe).

*Recorded in:* `crates/tn-core/src/scalar.rs`, `ROADMAP.md` (Key decisions).

#### Copies never alias

Cytnx tensors are shared handles, so writing through one handle can change
another. Ours share storage only until the first write, which then copies the
buffer. Cloning is cheap, and changing a clone never changes the original.

*Recorded in:* `crates/tn-core/src/tensor.rs`, `ROADMAP.md` (Key decisions);
test `clone_shares_write_unshares`.

### Contraction and networks

#### `ORDER:` lines do not set the order

tenax and Cytnx contract a `.net` network in the order its `ORDER:` line gives.
We check that the names on the line exist, then ignore it and use our own path
planner. The result is the same up to rounding, but cost and memory use can
differ from what the file's author planned. See
[Networks](networks.md#net-files-in-rust).

*Recorded in:* `crates/tn-net/src/netfile.rs`, `docs/refs/m06-netfile.md`;
test `parse_order_and_errors`, and the `ORDER` case in
`blueprint_end_to_end_matmul_with_tout_permutation`.

#### Our own path planner

tenax asks opt_einsum for a contraction path. We search all pairwise orders for
up to 14 tensors and use a greedy search above that, so the path is optimal
under our cost model only up to 14 tensors. No Rust equivalent of opt_einsum was
mature enough to depend on. The chosen path can differ from tenax's. See
[Contraction](contraction.md).

*Recorded in:* `crates/tn-core/src/einsum.rs`, `ROADMAP.md` (Key decisions);
tests in `crates/tn-core/tests/opt_einsum_paths.rs` check that our path never
costs more than opt_einsum's greedy one.

#### `;` in `TOUT:` is only a separator

In Cytnx, the semicolon in `TOUT: a; b` splits the output legs into row and
column legs. We accept it so that Cytnx files parse, but read it as a comma,
because our tensors have no row/column split. tenax does not treat it specially.

*Recorded in:* `crates/tn-net/src/netfile.rs`, `docs/refs/m06-netfile.md`;
test `parse_tout_variants_and_cytnx_semicolon`.

#### A label may appear on three or more tensors

tenax's `contract` rejects a label that appears more than twice. Our
`tn_net::contract` sums over it, as einsum does. A label typed once too often is
therefore not caught there. `.net` files keep tenax's limit of two.

*Recorded in:* `docs/refs/m06-netfile.md`; test `hyper_label_and_outer_product`
in `crates/tn-net/src/labeled.rs`.

#### No partial traces

tenax contracts two legs of the same tensor when they share a label. We return
an error from `einsum`, `ncon` and `LabeledTensor::new`, because our einsum has
no traces. Take the trace before contracting.

*Recorded in:* `crates/tn-core/src/einsum.rs`, `crates/tn-net/src/ncon.rs`,
`docs/refs/m06-netfile.md`; tests `ncon_validation_errors` and
`construction_and_output_errors`.

### Symmetries

#### Leg pairing is always checked

tenax contracts block-sparse tensors without checking that the paired legs line
up, unless `TENAX_STRICT_CONTRACT` is set. We always require opposite flows and
equal charges in the same order, and return an error otherwise, because a
mismatch can give a wrong answer silently (see
[the upstream entry](#block-sparse-contraction-can-be-silently-wrong)).

Our check looks only at the legs, not at which blocks are filled, so it also
refuses some contractions that would have been exact. Build the second leg with
`flip_flow()` or `bar()` and it always passes. See
[Symmetries](symmetries.md#contracting-symmetric-tensors).

*Recorded in:* `crates/tn-sym/src/contract.rs`, `docs/refs/m09-contract.md`;
tests `strict_validation_refuses_unsanctioned_pairings` and `densify_parity`.

#### Fermionic tensors are gated

tenax applies the fermionic exchange signs when it permutes or contracts. We
have the charge arithmetic but not the signs, so on a fermionic symmetry
`transpose`, `dagger`, `contract`, `fuse_indices`, `split_index`, `svd_sym` and
`qr_sym` return an error instead of an unsigned result. `conj` and `bar` work.

*Recorded in:* `docs/refs/m08-symtensor.md`, `docs/refs/m09-contract.md`; tests
`fermionic_transpose_and_dagger_are_gated`, `fermionic_contraction_is_gated`
and `fermionic_is_gated`. No test covers the fuse and split gates.

#### One tensor per block

tenax keeps all blocks of a `SymmetricTensor` in one flat buffer, which suits
JAX tracing. We keep a sorted map from charges to separate tensors, which is
simpler without tracing. Blocks come out in charge order, and there is no single
buffer to borrow.

*Recorded in:* `docs/refs/m08-symtensor.md`, `ROADMAP.md` (Key decisions).

#### Fusing and splitting go through a dense tensor

tenax fuses and splits legs block by block. We expand to a dense tensor, reshape
and extract the blocks again. The blocks are the same, but both operations need
memory for the full dense tensor.

*Recorded in:* `crates/tn-sym/src/fuse.rs`, `docs/refs/m08-symtensor.md`; tests
`fuse_then_split_is_identity` and `crates/tn-sym/tests/tenax_tensor_fixtures.rs`.

#### Splitting a reordered leg is an error

When the charges of a fused leg no longer match its parents, tenax tries to undo
the reordering for dense tensors. We return an error, since the original order
cannot be known for certain.

*Recorded in:* `crates/tn-sym/src/fuse.rs`, `docs/refs/m08-symtensor.md`. No
test covers this error.

### Decompositions

#### No fixed bond charges in the truncated SVD

tenax's `svd` takes an optional `base_charges` argument that fixes how many
singular values each charge sector keeps. `svd_sym` has no such option and
always keeps the largest values across all sectors, which is also tenax's
default. We treat the option as a product of JAX's static shapes. See
[Symmetries](symmetries.md#block-sparse-truncated-svd).

*Recorded in:* `docs/refs/m03-truncation.md`, `docs/refs/m10-block-decomp.md`;
the default is compared with tenax in
`crates/tn-sym/tests/tenax_decomp_fixtures.rs`.

#### Iterative solvers without ARPACK

Cytnx uses ARPACK for its Lanczos and Arnoldi solvers. Ours are written in Rust,
so there is no system library to install, and the same code runs on dense and
block-sparse vectors. See
[Decompositions](decompositions.md#iterative-solvers).

*Recorded in:* `crates/tn-linalg/src/iterative.rs`, `ROADMAP.md` (Key
decisions); the tests in that file compare with dense solvers.

### Algorithms

#### `AutoMpo` takes one- and two-site terms

tenax's AutoMPO accepts products of any number of operators and can compress the
result. Ours accepts terms on one or two sites, at any distance, returns an
error for longer ones, and does not compress. See
[Hamiltonians](algorithms.md#hamiltonians).

*Recorded in:* `crates/tn-alg/src/mpo.rs`; tests
`heisenberg_mpo_matches_ed_l4_l6_l8` and `tfim_and_long_range_match_ed` cover
the supported terms. No test covers the error for longer terms.

#### iDMRG energy is a mean over two sweeps

tenax reports the energy per site from the last sweep. The two bonds of the
unit cell have slightly different energies at finite χ, so that value alternates
between sweeps. We report the mean of the last two values and test convergence
on that mean. tenax also re-orthogonalizes the unit cell and recomputes its
environments, every 10 sweeps by default; we compute fixed-point environments
once, before the sweeps.

Energies per site therefore differ from tenax's at the same χ. For the
Heisenberg chain at χ = 32, our error against the exact value is 1.0e-5 and
tenax's is 3.5e-4 after 200 sweeps, without converging.

*Recorded in:* `crates/tn-alg/src/idmrg.rs`, `benches/RESULTS.md` (M15); test
`idmrg_chi32_parity_with_tenax` (ignored by default).

#### iDMRG finds the start and done channels itself

tenax expects the start channel of the bulk MPO tensor last and the done channel
first. We detect both from the structure of the tensor, so other orders work
too. A tensor without identifiable channels is an error.

*Recorded in:* `crates/tn-alg/src/idmrg.rs`; tests
`heisenberg_bulk_w_matches_finite_autompo` and
`exp_zz_bulk_has_self_loop_and_detects_channels`, both in tenax's order.

#### TRG and HOTRG include the last tensor

tenax sums the normalization factors of each step and drops what is left at the
end. We also add the trace of the final tensor, ln(tr T)/2ⁿ after n steps. The
extra term vanishes as n grows, so results differ visibly only for few steps.

*Recorded in:* `crates/tn-alg/src/trg.rs`; no test isolates the term.

#### HOTRG projectors

tenax truncates with an SVD of the two-site tensor whose outer legs are closed
into a ring. We follow Xie et al.: we compute the projector for each of the two
sides from its own environment and use the one that discards less. Free energies
differ from tenax's at the same χ.

*Recorded in:* `crates/tn-alg/src/trg.rs`, `benches/RESULTS.md` (M16); tests
`hotrg_matches_onsager_chi8` and `trg_hotrg_roadmap_ac_three_temperatures`
(ignored by default) compare with the exact solution.

#### CTMRG convergence ignores small singular values

Both libraries can test convergence on the corner singular values. We leave out
values below 1e-4 of the largest (`sv_metric_floor`), because nearly equal
values in the tail keep swapping after observables have settled. `converged`
therefore says nothing about that tail; set the floor to 0 to include it.

*Recorded in:* `crates/tn-alg/src/ctmrg.rs` (`CtmConfig`); no test isolates the
floor.

#### CTMRG projectors conjugate no corner

In its old recipe (`recipe="1x1"`), tenax computes the `svd` projectors from
C1†·C4. The bond between the two grown corners conjugates neither of them, so our
`SvdCorners` uses C1ᵀ·C4, and `Eigh` takes the conjugate of C4's part. The two
agree for real tensors. For a site with complex elements, only ours gives the
result that doesn't depend on the basis of the bonds. tenax's default recipe
(`"2x2"`) conjugates neither half of the network, like our `Svd`. All of this is
from reading tenax's code; we haven't run it with complex sites.

*Recorded in:* `crates/tn-alg/src/ctmrg.rs`; test
`complex_bond_bases_keep_the_magnetization`.

#### The energy operator isn't transposed

tenax's `compute_energy_ctm` sums the elements of the density matrix (ket, bra)
times those of the Hamiltonian at the same place, so its Hamiltonian has the
legs (in, out). Our `energy_ctm` takes the legs (o1, o2, i1, i2), as
`two_site_gate` returns them. The two agree for symmetric operators. For one with
imaginary elements, such as Sy, transpose the operator when you port code.

*Recorded in:* `crates/tn-alg/src/ctmrg.rs`; test
`energy_of_a_complex_operator_is_not_transposed`.

#### iPEPS simple update keeps four bond spectra

The checkerboard cell has four different bonds. tenax's `ipeps()` stores one
horizontal and one vertical spectrum by default, with four as an option. We
always store four, so the result does not depend on which bond was updated last
(see [the upstream entry](#shared-bond-spectra-in-simple-update)). tenax gives a
reason for its default: at D = 3, four free spectra ended in a dimerized state
more often from random starts. Start from `low_entanglement` instead.

*Recorded in:* `crates/tn-alg/src/ipeps.rs`; test
`heisenberg_d2_matches_tenax_fixed_point` checks that both sublattices agree.

#### iPEPS simple update reaches a different fixed point

tenax's newer simple-update code stores no spectra and recomputes the gauge from
the tensors at every step. Ours is the classic Vidal form with stored spectra.
For the 2D Heisenberg model at D = 2, χ = 16 and dt = 0.05, we get −0.659334 per
site and tenax gets −0.658880; the variPEPS reference is −0.6593. The difference
is in the sites, not in their environments: for our site, tenax's CTMRG gives our
energy to 1e-12. Expect agreement of the whole calculation with tenax to about
5e-4, not to rounding.

*Recorded in:* `crates/tn-alg/src/ipeps.rs`, `benches/RESULTS.md` (M18); test
`heisenberg_d2_matches_tenax_fixed_point`.

## Upstream bugs and limits

### Bugs

#### TRG plaquette wiring in tenax

tenax's `trg` joins the four half-tensors of a plaquette up-to-up and
down-to-down. On the lattice, an up leg meets a down leg. The free energy of the
2D Ising model is then off by up to about 1e-2, and a larger χ does not fix it.
tenax's tests allow errors of 0.5% to 2%, and a comment there attributes the
plateau near the critical point to TRG itself.

We derived the wiring from the lattice instead, and reach 1e-6 or better at
three temperatures with χ = 40. Do not use tenax's `trg` as a reference for
ours; compare with the exact solution.

*Recorded in:* `crates/tn-alg/src/trg.rs` (our wiring), `benches/RESULTS.md`
(M16); tests `trg_matches_onsager_chi8` and
`trg_hotrg_roadmap_ac_three_temperatures` (ignored by default).

### Limits

#### Block-sparse contraction can be silently wrong

tenax pairs blocks by charge value but dense legs by position (#834). If two
legs carry the same charges in a different order, or negated charges as
`dual()` and `dagger()` produce, the block-sparse result can differ from the
dense one without an error. tenax documents this, and leaves its check off by
default because the check also refuses correct contractions in its own CTM code.
We [always check](#leg-pairing-is-always-checked).

*Recorded in:* `docs/refs/m09-contract.md`, `crates/tn-sym/src/contract.rs`;
test `densify_parity`.

#### Shared bond spectra in simple update

With tenax's default of two shared spectra, two different bonds write to the
same slot. Before convergence, the result depends on the number of steps modulo
four (#851). tenax keeps this default on purpose, because the bonds agree at the
fixed point of a uniform model. We [store four](#ipeps-simple-update-keeps-four-bond-spectra).

*Recorded in:* `crates/tn-alg/src/ipeps.rs`.

#### A loose error budget keeps everything

This quirk of tenax's truncation is copied on purpose, so that results match. If
`max_truncation_err` is so large that every value but the first could be
dropped, all values are kept instead of one. Set `max_singular_values` as well
to bound the bond dimension. See
[Decompositions](decompositions.md).

*Recorded in:* `crates/tn-linalg/src/truncate.rs`, `docs/refs/m03-truncation.md`;
test `keep_all_quirk_when_budget_never_exceeded`.

#### CTMRG projectors from the corners alone keep the bonds small

Projectors from the product of the two grown corners have at most the rank of
the present bond, so the environment never grows, whatever χ is. Our `Svd` did
this up to version 0.2.0. The bonds kept the dimension of the site's legs, which
gave an error of 2e-4 in the Ising magnetization at β = 0.5, at any χ, although
the run reported convergence. `Svd` now takes the network of 2 × 2 sites
around the bond, and the bonds grow up to χ. The old projectors are still there
as `ProjectorMethod::SvdCorners`.

tenax has both as well. Its default, `recipe="2x2"`, is the same as our `Svd`.
Its old `recipe="1x1"` is like our `SvdCorners`, but starts from a bond of 1. We
ran it at the pinned commit: the corners keep rank 1 at any χ, and the run
doesn't converge. tenax's documentation of `ctm_tensor` warns about that, so don't
use that recipe as a reference. See
[CTMRG environments](algorithms.md#ctmrg-environments).

*Recorded in:* `crates/tn-alg/src/ctmrg.rs`, `benches/RESULTS.md`; tests
`bonds_reach_chi_unless_the_spectrum_ends_first`,
`ising_ctm_magnetization_matches_yang_exact`, which pins the size of the error
with `SvdCorners`, and `ctm_observables_match_tenax_on_identical_input`.
