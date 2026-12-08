## Summary

<!-- Briefly describe the architectural or algorithmic change and why it is needed. -->

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features`
- [ ] `cargo test --release --workspace`
- [ ] Rebuilt `packages/web/wasm/qristal_wasm.wasm` (if Rust core crates changed)
- [ ] Preserves zero third-party crate dependencies and `0.0%` non-QR false-positive rate
