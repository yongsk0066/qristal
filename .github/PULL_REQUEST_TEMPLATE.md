## Summary

<!-- Briefly describe the architectural or algorithmic change and why it is needed. -->

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features`
- [ ] `cargo test --release --workspace` and `cargo test --release --workspace --all-features`
- [ ] Rebuilt `packages/web/wasm/qristal_wasm.wasm` (if Rust core crates changed)
- [ ] No third-party Rust crates added
- [ ] Reported relevant regression checks, false positives and deadline overruns with denominators
- [ ] Checked affected documentation and removed private inputs and logs
