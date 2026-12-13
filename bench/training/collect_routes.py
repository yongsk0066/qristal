"""Measure alternative routes after a *real* failed probe in a private build.

Only audited training images are accepted. The runner receives unlabeled
paths. An intervened row has a replayed prefix, a controlled wait and a
wall-timed suffix. It is not an end-to-end wall-clock benchmark.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

from action_trials import COHORTS, require
from decision_replay import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

HOOK = """
impl Refit {
    pub(crate) fn intervention(
        &self, budget: &qristal_hal::BudgetTracker<'_>, graph: &LatticeTransportState,
    ) -> (Admission, Option<DecisionEstimate>) {
        use crate::paired_route_clock::{CLOCK, RECOMMENDATION};
        use std::sync::atomic::Ordering::SeqCst;
        if CLOCK.entered() || self.waiting || self.requested.is_some() {
            return self.admit(budget.remaining_us());
        }
        budget.completed("branch", "first-refit", u64::from(self.parent));
        let time = budget.remaining_us();
        if time < self.threshold {
            return self.admit(time);
        }
        let arm = CLOCK.arm(
            budget, graph, self.x,
            [self.threshold, self.first as u64, u64::from(self.reads), self.fit_us,
                self.early_price, self.reserve_price.unwrap_or(0), u64::from(self.scale)],
        );
        let (base, forecast) = self.admit(arm.map_or(time, |a| a.0));
        let chosen = match base {
            Admission::Open(Remeasure::Angular) => 0,
            Admission::Open(_) => 1,
            Admission::Declined => 2,
            Admission::Held => unreachable!(),
        };
        RECOMMENDATION.store(chosen, SeqCst);
        let Some((_, arm)) = arm else { return (base, forecast); };
        let forced = match arm {
            0 => Admission::Open(Remeasure::Angular),
            1 => Admission::Open(Remeasure::Reciprocal),
            2 => Admission::Declined,
            _ => unreachable!(),
        };
        (forced, forecast)
    }
}
"""


def replace(path, old, new):
    src = path.read_text()
    require(src.count(old) == 1, f"Inspect intervention point in {path.name}")
    path.write_text(src.replace(old, new))


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / name, out / name)
    shutil.copytree(ROOT / "crates", out / "crates", ignore=shutil.ignore_patterns("target"))
    v = out / "crates/qristal-vision/src"
    (v.parent / "examples").mkdir(exist_ok=True)
    shutil.copy2(HERE / "paired_route_runner.rs", v.parent / "examples")
    shutil.copy2(HERE / "paired_route_clock.rs", v)
    with (v / "lib.rs").open("a") as f:
        f.write("\npub mod paired_route_clock;\n")
    for name in ("FinderAnchorRings", "LatticeTransportState"):
        head = "#[derive(Clone, Debug)]\npub struct " + name + " {"
        replace(v / "lattice_transport.rs", head, head.replace("Debug", "Debug, PartialEq"))
    with (v / "lattice_transport/observation/decision.rs").open("a") as f:
        f.write(HOOK)
    replace(v / "engine/lattice/portfolio.rs", "let (action, forecast) = bid.admit(budget.remaining_us());",
            "let (action, forecast) = bid.intervention(budget, &graph);")
    subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "-p", "qristal-vision",
                    "--example", "paired_route_runner", "--features", "learned-lattice,qristal-hal/action-clock"],
                   cwd=out, env=dict(os.environ, CARGO_TARGET_DIR=str(out / "target")), check=True)
    exe = out / "target/release/examples/paired_route_runner"
    files = [exe, *sorted((out / "crates").rglob("*.rs"))]
    (out / "sha256.txt").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))
    return exe


def manifest(out, source):
    rows = load()
    paths = []
    for r in rows:
        key = r["key"]
        require(r["campaign"] in COHORTS and Path(key).name == key, "Unknown exposure")
        path = source / r["campaign"] / "fixtures" / (key + ".pgm")
        magic, wh, peak, data = path.read_bytes().split(b"\n", 3)
        w, h = map(int, wh.split())
        require(magic == b"P5" and peak == b"255" and w*h == len(data), "Not Gray8")
        require(sha256(data).hexdigest() == r["pixels"], "Wrong exposure")
        paths.append(str(path.resolve()))
    (out / "index.json").write_text(json.dumps([
        {k: r[k] for k in ("key", "family", "campaign", "parent", "pixels", "label")}
        for r in rows], sort_keys=True))
    (out / "input.txt").write_text("".join(p + "\n" for p in paths))


def collect(out, source):
    exe = build(out)
    manifest(out, source)
    for ms in (16, 42):
        dst = out / f"routes-{ms}.tsv"
        with (out / "input.txt").open() as f, dst.with_suffix(".part").open("xb") as log:
            subprocess.run([exe, str(ms)], stdin=f, stdout=log, check=True, cwd=out)
        dst.with_suffix(".part").rename(dst)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    collect(args.out.resolve(), args.source.resolve())
