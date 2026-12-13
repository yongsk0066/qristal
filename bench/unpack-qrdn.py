"""Build the QR-DN test shard by matching each aligned target to independent labels."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

directory = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text())
lock = json.loads(sys.argv[3])
targets = {t["targetSha256"]: (i, t) for i, t in enumerate(manifest["targets"])}
if manifest["revision"] != lock["revision"] or len(targets) != lock["testBaseQrClusters"]:
    raise ValueError("QR-DN manifest identity mismatch")

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

clean = pq.read_table(directory / "source_test.parquet").to_pylist()
if {(digest(x["image"]["bytes"]), x["stem"]) for x in clean} != {
    (h, t["stem"]) for h, (_, t) in targets.items()
} or len(clean) != len(targets):
    raise ValueError("Clean source images differ from locked targets")

entries = []
samples = set()
shard = directory / "qrdn10-test.qrs3"
partial = shard.with_suffix(".qrs3.partial")
try:
    with partial.open("wb") as output:
        for filename in ("aligned_0.parquet", "aligned_1.parquet"):
            for batch in pq.ParquetFile(directory / filename).iter_batches(batch_size=16):
                for row in batch.to_pylist():
                    sid = row["sample_id"]
                    if sid in samples:
                        raise ValueError(f"Duplicate sample {sid}")
                    samples.add(sid)
                    i, target = targets[digest(row["target"]["bytes"])]
                    for view in lock["evaluatedViews"]:
                        image = row[view]["bytes"]
                        entries.append(dict(id=f"qrdn10:{view}:{sid}", suite="qr-dn1.0",
                            category=view, clusterId=f"qrdn10:{i}:{target['stem']}", kind="exact_payloads",
                            expectedPayloads=[target["payload"]], offset=output.tell(),
                            length=len(image), sha256=digest(image)))
                        output.write(image)
        if len(samples) != lock["testAlignedRows"]:
            raise ValueError("Unexpected number of aligned test samples")
        metadata = dict(totalBytes=output.tell(), entries=entries)
    partial.replace(shard)
    (directory / "qrdn10-raw.json").write_text(json.dumps(metadata))
finally:
    partial.unlink(missing_ok=True)
