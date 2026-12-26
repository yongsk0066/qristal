"""Estimate phone wall clock minus presentation-host wall clock over USB."""
import argparse
import json
import subprocess
import time
from pathlib import Path


def sample(read):
    before = time.time_ns()
    reply = read().strip()
    after = time.time_ns()
    if after < before or len(reply) != 13 or not reply.isdigit():
        raise ValueError("unusable wall-clock sample")
    host_ms = (before + after) / 2_000_000
    phone_ms = int(reply)
    return dict(hostMs=host_ms, phoneMs=phone_ms, offsetMs=phone_ms-host_ms,
                halfRttMs=(after-before)/2e6)


def stream_samples():
    import select

    # One request in flight. Keep the USB shell open so a host process launch
    # and an ADB handshake are not charged to each clock sample.
    command = ["adb", "-d", "shell", "-T", "while read token; do date +%s%3N; done"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as shell:
        def read():
            shell.stdin.write(b"time\n")
            shell.stdin.flush()
            if not select.select([shell.stdout], [], [], 5)[0]:
                raise TimeoutError("no reply from phone clock")
            return shell.stdout.readline()

        try:
            samples = [sample(read) for _ in range(13)]
            shell.stdin.close()
            if shell.wait(timeout=5) != 0:
                raise ValueError("phone clock session failed")
            return samples
        finally:
            if shell.poll() is None:
                shell.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stream", action="store_true", help="reuse one USB shell on a POSIX host")
    args = parser.parse_args()
    if args.stream:
        samples = stream_samples()
    else:
        cmd = ["adb", "-d", "exec-out", "date", "+%s%3N"]
        samples = [sample(lambda: subprocess.check_output(cmd, timeout=5)) for _ in range(13)]
    best = min(samples, key=lambda row: row["halfRttMs"])
    args.output.write_text(json.dumps(dict(best=best, samples=samples,
                                          method="stream" if args.stream else "separate"), indent=2))
