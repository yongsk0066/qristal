"""Compare the saved blind phone outputs with the physically presented cases."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def distribution(values):
    values = sorted(v for v in values if v is not None)
    def nearest(p):
        return values[max(0, math.ceil(p * len(values)) - 1)]
    if not values:
        return {"n": 0}
    return dict(n=len(values), min=values[0], median=median(values), p95=nearest(.95), max=values[-1])

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path, help="frames.jsonl, session.json, clock-{before,after}.json and scene-intervals.jsonl")
args = parser.parse_args()
root = args.directory
before, after = [json.loads((root / ("clock-"+s+".json")).read_text())["best"] for s in ["before","after"]]
def offset(host_ms):
    span = after["hostMs"] - before["hostMs"]
    t = min(1, max(0, (host_ms - before["hostMs"]) / span)) if span else 0
    return before["offsetMs"] * (1-t) + after["offsetMs"] * t

def host(phone_ms):
    return phone_ms - offset(phone_ms - before["offsetMs"])

frames = lines(root / "frames.jsonl")
observations = []
fallback = 0
for f in frames:
    perf = f["frame"]
    # Sensor-to-system elapsedRealtime offset is only used for devices declaring REALTIME.
    capture_age = perf.get("captureToAnalyzerUs")
    if capture_age is None:
        fallback += 1
    exposure = host(f["atMs"] - (capture_age or 0) / 1000.)
    sdk_return = host(f["atMs"] + perf["sdkWallUs"] / 1000.)
    observations.append((exposure, sdk_return, f))
guards = 250
groups = defaultdict(list)
records, relevant = [], []
for case in lines(root / "scene-intervals.jsonl"):
    start, end = case["hostStartMs"], case["hostEndMs"]
    truth = case["expected"]
    digest = hashlib.sha256(truth.encode()).hexdigest() if truth is not None else None
    sample = [(exp, result, f) for exp, result, f in observations if start+guards <= exp < end-guards]
    relevant.extend(f for _,_,f in sample)
    correct, wrong, miss = 0, 0, 0
    for _,_,f in sample:
        outputs = f["payloadSha256"]
        if not outputs: miss += 1
        if digest is not None and digest in outputs: correct += 1
        if any(d != digest for d in outputs): wrong += 1
    early = [result-start for exp,result,f in observations if start+50 <= exp < end-guards and digest in f["payloadSha256"]]
    d = dict(id=case["id"],group=case["group"],trial=case["trial"],expectQr=truth is not None,
             seconds=round((end-start)/1000,3), frames=len(sample), exact=correct, wrong=wrong, noDecode=miss,
             firstExactAfter50ms=round(min(early),1) if early else None,
             sdkP50Ms=distribution([f["sdkUs"]["total"]/1000 for _,_,f in sample]).get("median"),
             sdkP95Ms=distribution([f["sdkUs"]["total"]/1000 for _,_,f in sample]).get("p95"),
             paintCalls=case["paintCalls"],amplitudePt=case["amplitudePt"],frequencyHz=case["frequencyHz"])
    groups[case["group"]].append(d); records.append(d)

def summarize(ds):
    positives = [x for x in ds if x["expectQr"]]
    return dict(cases=len(set(x["id"] for x in ds)),presentations=len(ds),frames=sum(x["frames"] for x in ds),
                withCoverage=sum(x["frames"]>0 for x in ds),presentationsExact=sum(x["exact"]>0 for x in positives),
                uniqueCasesExact=len(set(x["id"] for x in positives if x["exact"])),positiveFrames=sum(x["frames"] for x in positives),
                exactFrames=sum(x["exact"] for x in ds),wrongFrames=sum(x["wrong"] for x in ds),
                noDecodeFrames=sum(x["noDecode"] for x in ds))
with (root/"per-presentation.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader();writer.writerows(records)
perfs = [f["frame"] for f in relevant]
devices = {f["device"]["elapsedMs"]:f["device"] for f in relevant if f.get("device")}
def field(ds,key): return distribution([f.get(key) for f in ds])
metrics = {
    "eligibleFrames":len(relevant),"guardMs":guards,"sensorClockFallbackSessionFrames":fallback,
    "clock":{"before":before,"after":after},
    "sdkStagePositiveMs":{kind:{key:distribution([f["sdkUs"][key]/1000 for f in relevant
        if bool(f["payloadSha256"]) == hits and f["sdkUs"].get(key,0)>0]) for key in ["condition","finder","manifold","warp","sample","decode"]}
        for kind,hits in [("hit",True),("miss",False)]},
    "overBudgetFrames":sum(f["sdkUs"]["total"]>42000 for f in relevant),
    "sdkTotalMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant]),
    "sdkHitMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant if f["payloadSha256"]]),
    "sdkMissMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant if not f["payloadSha256"]]),
    "frameUs":{k:field(perfs,k) for k in ["sdkWallUs","sdkThreadCpuUs","copyUs","readWallUs","captureToAnalyzerUs","analyzedSensorIntervalUs"]},
    "camera":{k:field([p.get("capture",{}) for p in perfs],k) for k in ["exposureNs","iso","frameDurationNs","focusDiopters"]},
    "device":{k:field(devices.values(),k) for k in ["appPssKiB","processCpuPctOneCore","thermalStatus","batteryTempC","batteryPct",
        "batteryVoltageMv","deviceBatteryCurrentUa","javaHeapUsedBytes","nativeHeapBytes","memoryAvailableBytes"]},
    "deviceSnapshots":len(devices),"pluggedValues":sorted(set(d.get("plugged") for d in devices.values())),
    "aggregate":summarize(records),"groups":{g:summarize(ds) for g,ds in groups.items()},
    "session":json.loads((root/"session.json").read_text()),
}
(root/"optical-summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
print(json.dumps(metrics["groups"],ensure_ascii=False))
