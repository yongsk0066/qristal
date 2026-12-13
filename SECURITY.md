# Security policy

## Reporting a vulnerability

Report suspected memory-safety errors, denial of service, incorrect acceptance or unsafe handle use through [private vulnerability reporting](https://github.com/yongsk0066/qristal/security/advisories/new). Keep these reports out of public issues. We aim to acknowledge reports within 48 hours and publish a fix and advisory promptly once verified.

Include the component and version, target architecture, toolchain, observation policy, frame dimensions, stride and the smallest input or call sequence that reproduces the issue. Remove credentials, location and unrelated people or QR data. A synthetic reproducer is ideal.

## Supported line

Security fixes target the 0.5.x line. Earlier lines have no ongoing maintenance commitment. See the [changelog](CHANGELOG.md) for release status.

## Trust boundaries

- Treat pixels, decoded bytes and URLs as untrusted input. QR error correction checks consistency. Applications are responsible for authenticating content and deciding whether to open a link.
- Validate dimensions, strides and buffer lifetimes. Native callers must uphold the [C pointer and ownership contract](crates/qristal-ffi/include/qristal.h), including during cancellation. Length checks cannot establish the validity of a raw pointer.
- Set an input size limit, a search budget and a limit on concurrent requests. The engine checks costs and cancellation at work boundaries. Offline search permits substantially more work. Provide independent resource limits when isolating untrusted workloads.
- Traces and field records can contain original pixels, decoded data, camera metadata and coordinates. Restrict access and remove sensitive attachments before sharing a report.
- The seven Rust crates use only local crate dependencies and the JavaScript package has no runtime npm dependencies. Review native toolchains, Android libraries, package workflows and optional development tools separately.
