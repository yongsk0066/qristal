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
    return dict(n=len(values), min=values[0], median=median(values), p95=nearest(.95),
                p99=nearest(.99), max=values[-1])

def sdk_ns(f):
    perf = f["frame"]
    if perf["sdkWallUs"] < 0 or (("sdkStartNs" in perf) != ("sdkEndNs" in perf)):
        raise ValueError("incomplete SDK timestamps")
    if "sdkStartNs" in perf:
        span = perf["sdkEndNs"] - perf["sdkStartNs"]
        if span < 0 or span // 1000 != perf["sdkWallUs"]:
            raise ValueError("inconsistent SDK timestamps")
        return span
    return 1000 * perf["sdkWallUs"]

def acquisition(sample, digest, start, budget_ns, precision=1):
    # Count analyzed calls. Dropped/throttled camera callbacks are not attempts.
    # Require a single exact response. A prior deadline miss taints the strict
    # prefix, but cannot prevent a later on-time acquisition from being counted.
    first, ttfr, strict, late, exact, duplicates = None, None, False, 0, 0, 0
    for i, (_, sdk_return, f) in enumerate(sample, 1):
        responses = f["payloadSha256"]
        duplicates += len(responses) - len(set(responses))
        if sdk_ns(f) > budget_ns:
            late += 1
        elif digest is not None and responses == [digest]:
            exact += 1
            if first is None:
                first, ttfr, strict = i, round(sdk_return-start, precision), late == 0
    return dict(onTimeExactFrames=exact, lateSdkCalls=late, duplicateOutputs=duplicates,
                firstOnTimeCall=first, strictPrefix=first is not None and strict,
                firstOnTimeMs=ttfr)

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path, help="frames.jsonl, session.json, clock-{before,after}.json and scene-intervals.jsonl")
args = parser.parse_args()
root = args.directory
session = json.loads((root/"session.json").read_text())
budget_ms = session.get("budgetMs", 42)
budget_ns = budget_ms * 1_000_000
before, after = [json.loads((root / ("clock-"+s+".json")).read_text())["best"] for s in ["before","after"]]
def offset(host_ms):
    span = after["hostMs"] - before["hostMs"]
    t = min(1, max(0, (host_ms - before["hostMs"]) / span)) if span else 0
    return before["offsetMs"] * (1-t) + after["offsetMs"] * t

def host(phone_ms):
    return phone_ms - offset(phone_ms - before["offsetMs"])

frames = lines(root / "frames.jsonl")
if len(frames) != session.get("writtenFrames", len(frames)):
    raise ValueError("incomplete frame export")
observations = []
fallback = 0
for f in frames:
    perf = f["frame"]
    # Sensor-to-system elapsedRealtime offset is only used for devices declaring REALTIME.
    capture_age = perf.get("captureToAnalyzerUs")
    if capture_age is None:
        fallback += 1
    exposure = host(f["atMs"] - (capture_age or 0) / 1000.)
    sdk_return = host(f["atMs"] + sdk_ns(f) / 1e6)
    observations.append((exposure, sdk_return, f))
guards = 250
first_read_guard = 75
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
    d.update(acquisition(sample, digest, start, budget_ns))
    # The published first-read measure has its own symmetric exposure window.
    # Keep the display onset as the time origin, including the excluded lead-in.
    window = [(exp, result, f) for exp, result, f in observations
              if start+first_read_guard <= exp < end-first_read_guard]
    first = acquisition(window, digest, start, budget_ns, precision=3)
    n = first["firstOnTimeCall"]
    d.update(frames75=len(window), firstOnTime75Ms=first["firstOnTimeMs"],
             firstOnTime75Call=n, strictPrefix75=first["strictPrefix"],
             initialExposure75Ms=round(window[0][0]-start, 3) if window else None,
             untilWinningExposure75Ms=round(window[n-1][0]-window[0][0], 3) if n else None,
             winningExposureToReturn75Ms=round(window[n-1][1]-window[n-1][0], 3) if n else None)
    # Separate from the guarded score. Transitional frames can contain the
    # previous display. Only use them for the alternative time-to-first result.
    early_sample = [(exp, result, f) for exp, result, f in observations
                    if start+50 <= exp < end-guards]
    d["firstOnTimeAfter50ms"] = acquisition(early_sample, digest, start, budget_ns)["firstOnTimeMs"]
    groups[case["group"]].append(d); records.append(d)

def summarize(ds):
    positives = [x for x in ds if x["expectQr"]]
    return dict(cases=len(set(x["id"] for x in ds)),presentations=len(ds),frames=sum(x["frames"] for x in ds),
                withCoverage=sum(x["frames"]>0 for x in ds),presentationsExact=sum(x["exact"]>0 for x in positives),
                uniqueCasesExact=len(set(x["id"] for x in positives if x["exact"])),positiveFrames=sum(x["frames"] for x in positives),
                exactFrames=sum(x["exact"] for x in ds),wrongFrames=sum(x["wrong"] for x in ds),
                noDecodeFrames=sum(x["noDecode"] for x in ds),
                positivePresentations=len(positives),
                onTimePresentations=sum(x["firstOnTimeCall"] is not None for x in positives),
                strictPrefixPresentations=sum(x["strictPrefix"] for x in positives),
                acquiredByCall={str(k):sum(x["firstOnTimeCall"] is not None
                                          and x["firstOnTimeCall"] <= k for x in positives)
                                for k in (1, 2, 3, 4, 8)},
                onTimeExactFrames=sum(x["onTimeExactFrames"] for x in ds),
                lateSdkCalls=sum(x["lateSdkCalls"] for x in ds),
                duplicateOutputs=sum(x["duplicateOutputs"] for x in ds),
                firstOnTimeMs=distribution([x["firstOnTimeMs"] for x in positives]),
                firstOnTime75Ms=distribution([x["firstOnTime75Ms"] for x in positives]),
                strictPrefix75Presentations=sum(x["strictPrefix75"] for x in positives),
                acquiredByCall75={str(k):sum(x["firstOnTime75Call"] is not None
                                            and x["firstOnTime75Call"] <= k for x in positives)
                                  for k in (1, 2, 3, 4, 8)},
                firstOnTimeAfter50ms=distribution([x["firstOnTimeAfter50ms"] for x in positives]))
with (root/"per-presentation.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader();writer.writerows(records)
perfs = [f["frame"] for f in relevant]
devices = {f["device"]["elapsedMs"]:f["device"] for f in relevant if f.get("device")}
def field(ds,key): return distribution([f.get(key) for f in ds])
metrics = {
    "eligibleFrames":len(relevant),"guardMs":guards,"firstReadGuardMs":first_read_guard,
    "sensorClockFallbackSessionFrames":fallback,
    "clock":{"before":before,"after":after},
    "sdkStagePositiveMs":{kind:{key:distribution([f["sdkUs"][key]/1000 for f in relevant
        if bool(f["payloadSha256"]) == hits and f["sdkUs"].get(key,0)>0]) for key in ["condition","finder","manifold","warp","sample","decode"]}
        for kind,hits in [("hit",True),("miss",False)]},
    "overBudgetFrames":sum(f["sdkUs"]["total"] > budget_ms*1000 for f in relevant),
    "sdkWallBudgetMs":budget_ms,
    "sessionSdkWallLate":sum(sdk_ns(f) > budget_ns for f in frames),
    "sessionSdkWallMs":distribution([sdk_ns(f)/1e6 for f in frames]),
    "strictPrefixCoverageComplete":bool(session.get("queueDrops") == 0 and not fallback
                                         and session.get("completedAnalyses") == len(frames)
                                         and session.get("status") == "stopped"),
    "sdkTotalMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant]),
    "sdkHitMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant if f["payloadSha256"]]),
    "sdkMissMs":distribution([f["sdkUs"]["total"]/1000 for f in relevant if not f["payloadSha256"]]),
    "frameUs":{k:field(perfs,k) for k in ["sdkWallUs","sdkThreadCpuUs","copyUs","readWallUs","captureToAnalyzerUs","analyzedSensorIntervalUs"]},
    "camera":{k:field([p.get("capture",{}) for p in perfs],k) for k in ["exposureNs","iso","frameDurationNs","focusDiopters"]},
    "device":{k:field(devices.values(),k) for k in ["appPssKiB","processCpuPctOneCore","thermalStatus","batteryTempC","batteryPct",
        "batteryVoltageMv","deviceBatteryCurrentUa","javaHeapUsedBytes","nativeHeapBytes","memoryAvailableBytes"]},
    "deviceSnapshots":len(devices),"pluggedValues":sorted(set(d.get("plugged") for d in devices.values())),
    "aggregate":summarize(records),"groups":{g:summarize(ds) for g,ds in groups.items()},
    "session":session,
}
(root/"optical-summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
print(json.dumps(metrics["groups"],ensure_ascii=False))
