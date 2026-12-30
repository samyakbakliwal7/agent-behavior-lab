"""Check the frozen local OSF packet without reading credentials or starting a study."""
import csv
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from agent_behavior_lab.catalog import build_catalog
from research.schedule import schedule

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/osf-materials.zip"
ARCHIVE_SHA256 = "3020985b5f01f3742fc7262c9938073c453626019659d2de61eec456dd80c19d"


def verify(path=ARCHIVE):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the reviewed OSF draft")
    with ZipFile(io.BytesIO(data)) as archive:
        manifest = dict()
        for line in archive.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            if name in manifest:
                raise ValueError(f"Duplicate manifest entry {name}")
            manifest[name] = digest
        if sorted(archive.namelist()) != sorted([*manifest, "SHA256SUMS"]):
            raise ValueError("Archive contents differ from manifest")
        for name, digest in manifest.items():
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Invalid checksum for {name}")
            if name == "research/schedule.csv":
                rows = csv.DictReader(io.StringIO(raw.decode()))
                jobs = [(int(row["seed"]), row["model"]) for row in rows]
                if jobs != list(schedule()) or len(set(jobs)) != 1500:
                    raise ValueError("Study schedule differs")
            elif name == "research/catalog.json":
                catalog = [asdict(video) for video in build_catalog("v1")]
                if len(catalog) != 216 or json.loads(raw) != json.loads(json.dumps(catalog)):
                    raise ValueError("Video catalog differs")
            elif name != "README.md" and (not (ROOT / name).is_file() or (ROOT / name).read_bytes() != raw):
                raise ValueError(f"Local copy differs from archive for {name}. Use the frozen checkout at ab16c54.")
    return len(manifest)


if __name__ == "__main__":
    print(f"Verified {verify()} files plus the checksum manifest in the local OSF archive.")
