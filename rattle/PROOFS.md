# What is proved

One crate has proofs, `tn_mpo_plan`. It decides how `AutoMpo::build` in `tn_alg` turns a sum of terms on one or two sites into a matrix product operator. All other crates in this folder have `proved = False`, and Rattle guarantees nothing about them.

`bazel build //tn_mpo_plan`, from this folder, checks the proofs, and fails unless all hold. The crate uses no `unproved`, no axioms and no `proved = False`.

## The claim

Rust and Rattle build the operator as a finite automaton. Each bond has a state: 0 if no term has started, the last state if one is over, and between them the channels, which carry a term from its first site to its second. A step leads from a state on a site's left to one on its right, and puts an operator on the site. The operator is the sum over all paths from state 0 at the left end to the last state at the right end.

`plan(sites, spans)` gets the first and last site of each term, and gives the number of channels and the list of steps. Its contract has no `requires`, and says four things. `tn_mpo_plan/specs/Promise.antt` defines the words.

```
ensures fits { result ≢ None ↔ specs.Fits sites spans.now }
```

There is a plan just if each term's sites are in order and on the chain.

```
ensures paths {
    (it : types.Plan) → result ≡ Some it
    → specs.Perm (specs.paths it.steps (it.channels + 1) sites 0 0) (specs.words sites 0 spans.now)
}
```

Write down the operators along each path from state 0 to the last state. Up to order, that gives each term once and nothing else: its `First` operator, with the coefficient, on its first site, its `Second` one on its last site if that is another, and the identity on all others. A path that can be taken in two ways counts twice, so nothing is added twice.

```
ensures channels { (it : types.Plan) → result ≡ Some it → it.channels ≡ specs.most_crossing sites spans.now }
```

There are as many channels as terms cross the bond that most terms cross. So the bonds have 2 states more than that.

```
ensures inside {
    (it : types.Plan) → result ≡ Some it → specs.Inside sites (it.channels + 2) spans.now it.steps
}
```

Each step is at a site of the chain and between two of the states, and its operator is one that a term has.

`plan` is also total: it never panics, no index or sum in it goes wrong, and it ends.

### From paths to the operator

`is_sum_of_terms`, in `tn_mpo_plan/lemmas/Sums.antt`, takes the clauses `paths` and `inside` to matrices. Fix a row and a column of the operator, so that each operator is one number at each site. Let the matrix at a site have the sum of its steps' numbers as its entries. Then the entry (0, last) of the product of these matrices is the sum over the terms of the products of their numbers. This is proved for any numbers with the laws of a semiring.

Floats don't have these laws, so it says nothing about rounding.

### What a hostile `plan` could still do

- Give the steps in any order, and number the channels as it likes. The order can change how sums of floats are rounded.
- Add steps that no path from the start to the end takes. They change nothing in exact arithmetic, but cost time and memory, and there could be very many. An infinity in one would give NaNs.
- Take very long, or run out of stack or memory.
- Use more states than some other operator would need. Terms such as `A B + A C` could share a channel, and `channels` counts them as two.

## What is only tested

- **From terms to spans, and from steps to tensors.** This is `AutoMpo::build` itself, with `Site::add` and `Site::part`. It could mix up two legs, or take the wrong term's operator. `whole_numbers_match_exactly` compares the dense operator with a sum of Kronecker products, exactly, for all lists of up to 2 or 3 terms on up to 4 sites. The other tests compare longer sums with a tolerance.
- **The call.** `tn_alg` has no proofs, so nothing would check a `requires` there. `plan` has none: it checks the sites when it runs, and that check is proved. A build of `tn_alg` compiles `tn_mpo_plan` without checking its proofs, so build `//tn_mpo_plan` or `//...` too.
- **The contract.** `plans_have_one_path_for_each_term` reads it once more in code of its own, and checks it for 3,256 lists of terms.
- **The Rust crate.** Its `build` uses the same algorithm, and gives the same numbers in `runs/compare.sh`, but no proof is about it.

## What the verdict rests on

[Rattle's threat model](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md) says what is trusted. The main points here:

- **The checker and the front end.** AnTT, the translation of the source to what is proved, and the library's contracts are trusted. They are new and have known bugs.
- **A library gets no full verdict.** Some checks run only on a whole proved program, and none of ours is one. The programs that use this crate are built without proofs, so no theorem covers their machine code. A wrong write to memory elsewhere in such a program could break this crate too.

## Planted bugs

We put each of these into a copy of the crate, one at a time, and `bazel build` refused all of them. The unchanged copy passed.

| Bug in `src/lib.rt` | Refused at |
|---|---|
| `<=` to `<` in the search for a channel | `free_channel`, goal `loop-channel-preserved` |
| A channel is free again from its term's first site, so that two terms that overlap share it | The answer for `assign`, goal `loop-term-preserved` |
| Each term gets channel 0 | The same |
| The identity is missing on the site after a term's first | `add_route`, goal `loop-site-init` |
| The second operator leads to the channel, and not to the last state | `add_route`, goal `returns` |
| No identity in the last state | `lay_out`, goal `loop-site-preserved` |
| A term on one site leads to state 0 | `lay_out`, goal `loop-span-preserved` |
| A term on one site is added twice | The same |
| The coefficient is taken at both sites | `add_route`, goal `returns` |
| The second operator of another term | The same |
| The terms aren't sorted | `sorted_pairs`, goal `returns-clause-moves`, and its answer for `returns-clause-rises` |
| A term may end one site past the chain | `fit`, goal `loop-span-preserved` |
| One channel too many in the result | The answers for `plan`'s clauses |

These mostly fail where the code no longer matches the private definitions in `specs/Routes.antt`. So we also made the same mistake there, to see that the public contract refuses it: the wrong end state, the missing identity in the last state, the term that is added twice, and terms that share a channel though they overlap. The proofs in `Ways`, `Paths` or `Channels` then failed.

## How the proof is laid out

| File | Contents |
|---|---|
| `src/lib.rt` | The code, in small functions with contracts |
| `specs/Promise.antt` | What `plan`'s contract means. Read this one. |
| `specs/Routes.antt` | What the private functions' contracts mean, such as the exact list of steps |
| `proofs/Invariants.antt` | The loops' invariants |
| `proofs/Lib.antt` | Answers to the goals that the default tactic leaves, which are a few lines each |
| `proofs/Ways.antt`, `Paths.antt` | The list of steps has the right paths |
| `proofs/Channels.antt` | No overlap, and the number of channels |
| `proofs/Terms.antt` | From the list of terms to those on one and two sites, sorted, and back |
| `lemmas/Sums.antt` | From paths to matrices, for other crates to import |

This order worked, and may serve for later proofs:

1. Move the part that needs no floats into a crate of its own, in plain Rattle, and have it check its input.
2. State the contract in terms of what the result means. Test it with code that shares none of its definitions.
3. Give the private functions contracts that say exactly which list they return, so that the default tactic proves most of the code.
4. Prove the rest as lemmas about lists, which mention no goal and no code. They need only AnTT's own library, so `antt check` can try them in a second.
5. Plant bugs, in the code and in the private definitions.
