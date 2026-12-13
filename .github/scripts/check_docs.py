"""Check local Markdown links and the release numbers quoted from the two reports."""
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


def check_reports():
    version = tomllib.loads(read("Cargo.toml"))["workspace"]["package"]["version"]
    prefix = f"bench/baselines/v{version}"
    arena = load(f"{prefix}-benchmark.json")
    grand = load(f"{prefix}-grand-standard.json")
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
