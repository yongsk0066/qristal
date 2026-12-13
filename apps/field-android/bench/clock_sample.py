"""Estimate phone wall clock minus presentation-host wall clock using the lowest USB ADB RTT."""
import json
import subprocess
import sys
import time
from pathlib import Path

samples = []
for _ in range(13):
    before_ms = time.time_ns() / 1e6
    phone_ms = int(subprocess.check_output(["adb", "-d", "exec-out", "date", "+%s%3N"]))
    after_ms = time.time_ns() / 1e6
    host_ms = (before_ms + after_ms) / 2
    samples.append(dict(hostMs=host_ms, phoneMs=phone_ms, offsetMs=phone_ms-host_ms, halfRttMs=(after_ms-before_ms)/2))
best = min(samples, key=lambda row: row["halfRttMs"])
Path(sys.argv[1]).write_text(json.dumps(dict(best=best, samples=samples), indent=2))
