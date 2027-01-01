## Summary

<!-- What does this change and why? Link the ROADMAP milestone if applicable. -->

## Gate checklist

- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` (run bare, not piped)
- [ ] `cargo test --workspace`
- [ ] `./tools/check_docs.sh` — book chapters updated for any public-API change
- [ ] Tests written first for new behavior; oracle/differential coverage where numerics mirror tenax
