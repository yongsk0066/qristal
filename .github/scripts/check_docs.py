"""Check documentation links and the release measurement summaries."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def check_links():
    # Include new sources during local review. Ignore build outputs even if a
    # stale file at the destination would otherwise make a bad link look valid.
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode().split("\0")
    sources = {ROOT / p for p in files if p and (ROOT / p).is_file()}
    targets = sources | {d for p in sources for d in p.parents if d.is_relative_to(ROOT)}
    links = 0
    for doc in sorted(p for p in sources if p.suffix == ".md"):
        fenced = None
        for number, line in enumerate(read(doc).splitlines(), 1):
            marker = line.lstrip()[:3]
            if marker in ("```", "~~~") and fenced in (None, marker):
                fenced = None if fenced else marker
                continue
            if fenced:
                continue
            for link in re.findall(r"\]\(([^()\s]+)\)", line):
                url = urlsplit(link)
                if url.scheme in ("https", "http", "mailto"):
                    continue
                target = (doc.parent / unquote(url.path)).resolve() if url.path else doc
                label = f"{doc.relative_to(ROOT)}:{number} invalid link {link}"
                require(target in targets and not url.scheme and not url.netloc, label)
                if url.fragment and target.suffix == ".md":
                    headers = re.findall(r"^#{1,6}\s+(.+)$", read(target), re.M)
                    anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headers}
                    require(unquote(url.fragment) in anchors, label)
                links += 1
        require(not fenced, f"Unclosed code block in {doc.relative_to(ROOT)}")
    return links


def check_saved_inputs(comparison, doc):
    saved = comparison["savedHost"]
    for group, trial in saved["wholeSet"].items():
        count = 2 * trial["targetsEachPass"]
        totals = []
        for arm in ("control", "candidate"):
            row = trial[arm]
            matches = row["matches"]
            require(len(matches) == 2 and all(0 <= v <= count // 2 for v in matches)
                    and 0 <= row["wrongOrOtherTarget"] <= count - sum(matches),
                    f"Check saved targets for {group}")
            if trial["limitMs"] is None:
                require(row["late"] is None, f"Unexpected deadline for {group}")
            else:
                require(0 <= row["late"] <= count - sum(matches), f"Check saved late calls for {group}")
            totals.append(sum(matches))
        before, after = totals
        cells = (f"| {count:,} | {before:,} → {after:,} | "
                 f"{trial['gains']} / {trial['losses']} |")
        require(after - before == trial["gains"] - trial["losses"] and cells in doc,
                f"Check saved deltas for {group}")
    for group, trial in saved["blocks"].items():
        before, after = trial["control"], trial["candidate"]
        require(before["n"] == after["n"] <= before["calls"] == after["calls"]
                and after["ok"] - before["ok"] == trial["gains"] - trial["losses"]
                and 0 <= trial["repeatedLoss"] * 2 <= trial["losses"], f"Check saved blocks for {group}")
    for group, trial in saved["separate"].items():
        before, after = trial["control"], trial["candidate"]
        a, b = before["matches"], after["matches"]
        require(len(a) == len(b) == 2 and before["targets"] == after["targets"]
                and before["calls"] == after["calls"], f"Check separate runs for {group}")
        cells = (f"| {before['targets']:,} / {before['calls']:,} | {a[0]:,} → {b[0]:,} | "
                 f"{a[1]:,} → {b[1]:,} | {sum(a):,} → {sum(b):,} |")
        require(cells in doc, f"Check separate table for {group}")


def check_runtime(version, arena, grand, comparison):
    """Tie the public summary to the same binaries, clocks and denominators."""
    control, current = "v" + comparison["control"].split()[0], f"v{version}"
    data = comparison["arena"]
    images, targets = data["imagesPerPass"], data["positiveInstancesPerPass"]
    require(comparison["policy"] == arena["observationPolicy"], "Mismatched measurement policy")
    require(comparison["sha256"]["arenaLock"] == arena["datasetLockSha256"], "Different corpus")
    for path, digest in [
        ("bench/synthetic-514.lock.json", comparison["sha256"]["syntheticLock"]),
        ("packages/web/wasm/qristal_wasm.wasm", comparison["sha256"][current]["repositoryWebAnalytic"]),
    ]:
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"Stale hash for {path}")

    require(images == arena["totalCorpusImages"], "Different Arena size")
    doc = read("docs/BENCHMARKS.md")
    clocks = {"native-42ms": "nativeEngine", "wasm-42ms": "wasmEngine", "web-call": "webCall"}
    for profile, clock in clocks.items():
        ref = arena["deadline"][clock]
        a = data["sequential"][profile]
        require(ref["calls"] == images and ref["totalPositiveInstances"] == targets
                and ref["matchedOnTime"] == a["matchesPerRound"][0][current],
                f"Different first-run score for {clock}")
    for protocol in ("interleaved", "sequential"):
        for name in (*clocks, "native-offline", "wasm-offline"):
            profile = data[protocol][name]
            runs = profile["matchesPerRound"]
            total, count = profile["expectedEach"], profile["callsEach"]
            require(len(runs) == 2 and total == len(runs) * targets and count == len(runs) * images,
                    f"Wrong denominator for {protocol}/{name}")
            field = "onTime" if name in clocks else "matched"
            for index, arm in enumerate((control, current)):
                v = profile[arm]
                require(0 <= v[field] <= v["matched"] <= total and sum(x[arm] for x in runs) == v[field],
                        f"Check score for {protocol}/{name}/{arm}")
                require(sum(g["matches"][index] for g in profile["byInstanceCount"].values()) == v[field],
                        f"Check density totals for {protocol}/{name}/{arm}")
                if name in clocks:
                    require(profile["limitMs"] == arena["deadline"]["limitMs"] == 42
                            and 0 <= v["lateCalls"] <= count, f"Check deadline for {name}")
            scores = profile[control][field], profile[current][field]
            change = profile["imageDeltas"]
            require(scores[1] - scores[0] == change["gains"] - change["losses"],
                    f"Check regression totals for {protocol}/{name}")
            require(f"| {scores[0]:,} → {scores[1]:,} |" in doc, f"Missing result for {protocol}/{name}")

    g = comparison["grandStandard"]
    require(g["runs"][1]["matched"] == grand["qristalSummary"]["matchedPositiveInstances"]
            and g["frames"] == grand["totalEvaluatedFrames"], "Check first Grand run")
    paired = g["pairedTotal"]
    require(paired["expected"] == 2 * g["graded"]
            and paired["candidate"]["matches"] - paired["control"]["matches"] == paired["gained"] - paired["lost"],
            "Check Grand repeats")
    groups = comparison["diagnostics"]["grandByGroup"]
    require(len(groups) == 4, "Check Grand groups")
    for field in ("expected", "n", "gained", "lost"):
        require(sum(r[field] for r in groups.values()) == paired[field], "Check Grand groups")
    for arm in ("control", "candidate"):
        require(sum(r[arm]["matches"] for r in groups.values()) == paired[arm]["matches"],
                "Check Grand group matches")
    for r in groups.values():
        old, new = r["control"], r["candidate"]
        cells = (f"| {r['expected']:,} | {old['matches']:,} → {new['matches']:,} "
                 f"| {r['gained']} / {r['lost']} | {old['time'][0]:.2f} → {new['time'][0]:.2f} |")
        require(new["matches"] - old["matches"] == r["gained"] - r["lost"] and cells in doc,
                "Check Grand group table")

    check_saved_inputs(comparison, doc)
    device = comparison["androidStudy"]
    for arm in (control[1:], current[1:]):
        for test in ("live", "replay"):
            row = device[test][arm]
            scope = row["onTarget"]["crease-fast"] if test == "live" else row
            require(sum(r["calls"] for r in row["rounds"]) == row["calls"]
                    and sum(r["late"] for r in row["rounds"]) == row["late"]
                    and scope["strictPrefix"] <= scope["acquired"] <= scope["presentations"],
                    f"Check Android denominators for {test}/{arm}")


def check_reports():
    version = tomllib.loads(read("Cargo.toml"))["workspace"]["package"]["version"]
    prefix = f"bench/baselines/v{version}"
    arena = load(f"{prefix}-benchmark.json")
    grand = load(f"{prefix}-grand-standard.json")
    check_runtime(version, arena, grand, load(f"{prefix}-runtime.json"))
    front = read("README.md")
    report = read("docs/BENCHMARKS.md")
    for doc in (front, report, read("docs/ARCHITECTURE.md"), read("docs/INTEGRATION.md")):
        require(f"qristal {version}" in doc, f"Document does not identify qristal {version}")
    require(f"## [{version}]" in read("CHANGELOG.md"), "Missing changelog entry")
    for run in (arena, grand):
        require(run["benchmarkVersion"] == version and run["ratchetPassed"], "Unexpected baseline")
    require(arena["datasetLockSha256"] == load("bench/datasets.lock.json")["externalMerkleSha256"],
            "Arena data lock differs from the reference run")
    require(arena["observationPolicy"] == arena["wasmObservationPolicy"] == grand["observationPolicy"],
            "Inconsistent observation policy")
    for name in ("native", "wasm"):
        row = []
        for setting in ("42ms", "offline"):
            result = arena["engines"][f"qristal-{name}-{setting}"]
            hit, total = result["matchedPositiveInstances"], result["totalPositiveInstances"]
            row.append(f"{hit:,} / {total:,}")
            require(f"| {hit:,} | {100 * hit / total:.2f}% |" in report,
                    f"Check Arena percentage for {name} {setting}")
        require(" | ".join(row) in front, f"Check README Arena row for {name}")
    summary = grand["qristalSummary"]
    for field, overall in (("matchedInstances", "matchedPositiveInstances"),
                           ("expectedInstances", "totalPositiveInstances")):
        require(sum(x[field] for x in summary["suites"].values()) == summary[overall],
                f"Grand {overall} does not match the suite totals")
    for doc in (front, report):
        for n in (summary["matchedPositiveInstances"], summary["totalPositiveInstances"],
                  grand["totalEvaluatedFrames"]):
            require(f"{n:,}" in doc, f"Check Grand total {n}")
    for path in (ROOT / "bench/baselines").glob("*grand*.json"):
        for item in load(path).get("headToHeadBrokenQr104", {}).get("qristalExploratoryDiscoveries", []):
            require(set(item) == {"id", "symbols"}, f"Check exploratory fields in {path.name}")
            for symbol in item["symbols"]:
                require(set(symbol) == {"channel", "corners"}, "Remove exploratory payloads before sharing")
    return version


if __name__ == "__main__":
    print(f"Checked {check_links()} local links and qristal {check_reports()} benchmark summaries.")
