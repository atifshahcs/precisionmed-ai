python - <<'PY'
import csv
import hashlib
from pathlib import Path

manifest = Path("data/raw/tcga_prad/gdc_manifest.2026-11-17.101040.txt")
root = Path("data/raw/tcga_prad/expression")

verified = 0
missing = []
corrupted = []

with manifest.open(newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        path = root / row["id"] / row["filename"]

        if not path.is_file():
            missing.append(str(path))
            continue

        digest = hashlib.md5()
        with path.open("rb") as data:
            for chunk in iter(lambda: data.read(1024 * 1024), b""):
                digest.update(chunk)

        if digest.hexdigest().lower() == row["md5"].lower():
            verified += 1
        else:
            corrupted.append(str(path))

print(f"Verified:  {verified}")
print(f"Missing:   {len(missing)}")
print(f"Corrupted: {len(corrupted)}")

for path in missing:
    print("MISSING:", path)

for path in corrupted:
    print("CORRUPTED:", path)
PY
