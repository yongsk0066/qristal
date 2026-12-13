"""Check the release's optional training archives or restore them by digest."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def manifest():
    result = {}
    for line in (HERE / "trials.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if (len(digest) != 64 or len(bytes.fromhex(digest)) != 32 or
                Path(name).name != name or not name.endswith("_trials.json.gz") or name in result):
            raise ValueError("Invalid trial manifest entry")
        result[name] = digest
    if len(result) != 3:
        raise ValueError("Incomplete trial manifest")
    return result


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def restore(source=None, directory=HERE):
    # Check the entire set before installing any file. Keep existing files,
    # including any local observations that fail the digest check.
    with TemporaryDirectory(dir=directory) as tmp:
        pending = []
        for name, expected in manifest().items():
            target = directory / name
            if target.exists() or source is None:
                verify(target, expected)
                continue
            staged = Path(tmp) / name
            if source.startswith("https://"):
                with urlopen(source.rstrip("/") + "/" + name, timeout=60) as req, staged.open("xb") as out:
                    shutil.copyfileobj(req, out)
            else:
                shutil.copyfile(Path(source) / name, staged)
            verify(staged, expected)
            pending.append((target, staged))
        for target, staged in pending:
            target.hardlink_to(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="directory or HTTPS base URL for missing archives")
    try:
        restore(parser.parse_args().source)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("Verified all three training archives.")
