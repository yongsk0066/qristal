"""Measure both transports on identical scenes with no production hooks.

This script writes to a NEW output directory and leaves the instrumented
source and raw evidence there. The engine sees Gray8 data only. Labels are
read by action_trials.pack afterwards. Never point it at evaluation data.
"""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import time

from action_trials import COHORTS, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / name, out / name)
    shutil.copytree(ROOT / "crates", out / "crates", ignore=shutil.ignore_patterns("target"))
    v = out / "crates/qristal-vision/src"
    (v.parent / "examples").mkdir(exist_ok=True)
    shutil.copy2(HERE / "intervention_runner.rs", v.parent / "examples")
    shutil.copy2(HERE / "paired_probe.rs", v / "chart_atlas")
    with (v / "chart_atlas.rs").open("a") as f:
        f.write("\nmod paired_probe;\npub(crate) use paired_probe::intervene;\n")
    with (v / "lib.rs").open("a") as f:
        f.write("\npub static SAMPLED:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);\n")
    p = v / "chart_atlas/proposals.rs"
    code = p.read_text()
    require(code.count("\npub(super) fn function_evidence(") == 1, "Inspect function evidence visibility")
    require(code.count("\nfn retain_supported(") == 1, "Inspect support filter before instrumenting")
    p.write_text(code.replace("\nfn retain_supported(", "\npub(super) fn retain_supported("))
    p = v / "engine/lattice/portfolio.rs"
    code = p.read_text()
    trigger = "    let mut coverage = match checkpoint.as_ref() {"
    require(code.count(trigger) == 1, "Inspect first lattice acquisition before instrumenting")
    p.write_text(code.replace(trigger, """    if !crate::SAMPLED.swap(true,std::sync::atomic::Ordering::Relaxed) {
        crate::chart_atlas::intervene(gray,width,height,pose,pool);
    }
    if crate::SAMPLED.load(std::sync::atomic::Ordering::Relaxed) {return None;}
""" + trigger))
    subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "-p", "qristal-vision",
                    "--example", "intervention_runner", "--features", "learned-lattice"],
                   cwd=out, env=dict(os.environ, CARGO_TARGET_DIR=str(out / "target")), check=True)
    exe = out / "target/release/examples/intervention_runner"
    files = [exe, *sorted((out / "crates").rglob("*.rs"))]
    (out / "sha256.txt").write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n"
                                                   for p in files))
    return exe


def run(out, source):
    exe = build(out)
    for cohort in COHORTS:
        print("start", cohort, time.strftime("%FT%TZ", time.gmtime()), flush=True)
        tmp = out / (cohort + ".part")
        with tmp.open("xb") as log:
            subprocess.run([exe, source / cohort], stderr=log, cwd=out, check=True)
        tmp.replace(out / (cohort + ".log"))
    print("finished", time.strftime("%FT%TZ", time.gmtime()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    run(args.out.resolve(), args.source.resolve())
