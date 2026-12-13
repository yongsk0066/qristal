"""Check both workspaces and every package built from this release."""
import json
import os
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[2]


def toml(path):
    with (ROOT / path).open("rb") as f:
        return tomllib.load(f)


def check(actual, label):
    if actual != version:
        raise SystemExit(f"{label} has version {actual!r}, expected {version!r}")


version = toml("Cargo.toml")["workspace"]["package"]["version"]
if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", version):
    raise SystemExit("Unexpected release version")
for root in (Path("."), Path("bench")):
    workspace = toml(root / "Cargo.toml")["workspace"]
    check(workspace["package"]["version"], root)
    for member in workspace["members"]:
        manifest = root / member / "Cargo.toml"
        crate = toml(manifest)
        if crate["package"]["version"] != {"workspace": True}:
            raise SystemExit(f"{manifest} must inherit the workspace version")
        for name, spec in crate.get("dependencies", {}).items():
            if not isinstance(spec, dict) or "path" not in spec:
                raise SystemExit(f"{manifest} must use a local dependency for {name}")
            check(spec.get("version"), f"{manifest} dependency {name}")
    for crate in toml(root / "Cargo.lock")["package"]:
        if "source" in crate or not crate["name"].startswith("qristal-"):
            raise SystemExit(f"External Rust package in {root / 'Cargo.lock'}")
        check(crate["version"], crate["name"])

for path in ("packages/web/package.json", "packages/web/jsr.json", "bench/package.json"):
    check(json.loads((ROOT / path).read_text())["version"], path)
android = "packages/android/build.gradle.kts"
match = re.search(r'^version = "([^"]+)"$', (ROOT / android).read_text(), re.M)
check(match and match.group(1), android)
ref = os.environ.get("GITHUB_REF", "")
if ref.startswith("refs/tags/v"):
    check(ref.removeprefix("refs/tags/v"), "Git tag")
print(version)
