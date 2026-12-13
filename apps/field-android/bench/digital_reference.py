"""Decode the original files on the host with the same QR kernel. Requires ImageMagick."""
import json
import struct
import subprocess
import sys
from pathlib import Path
plan, cli, output = map(Path,sys.argv[1:])
scenes = {s["id"]:s for s in json.loads(plan.read_text()) if s["kind"] == "image"}
packet = bytearray(b"QRB3")
for name, case in scenes.items():
    source = case["file"]
    w, h = (int(v) for v in subprocess.check_output(["magick","identify","-format","%w %h",source]).split())
    raw = subprocess.check_output(["magick",source,"-colorspace","Gray","-depth","8","gray:-"])
    assert len(raw)==w*h
    key=name.encode()
    packet += bytes([1])+struct.pack("<I",len(key))+key+struct.pack("<III",w,h,1)+bytes([0,0])+struct.pack("<I",len(raw))+raw
packet.append(0)
results = []
for deadline in [42,0]:
    run = subprocess.run([str(cli.resolve()),"stream-qrb3","--deadline-ms",str(deadline),"--threads","1"],
                         input=packet,capture_output=True,check=True)
    for line in run.stdout.splitlines():
        d=json.loads(line)
        c=scenes[d["id"]]
        outputs=[x["text"] for x in d["symbols"]]
        results.append(dict(id=c["id"],group=c["group"],deadlineMs=deadline,expected=c["expected"],outputs=outputs,
                            exact=c["expected"] in outputs))
output.write_text(json.dumps(results,indent=2))
