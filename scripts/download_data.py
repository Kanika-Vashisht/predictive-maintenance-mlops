"""Download NASA C-MAPSS and unpack it into data/raw/FD00X/.

    uv run python scripts/download_data.py

The archive from the PHM Society mirror contains another zip (CMAPSSData.zip)
with all the txt files in one folder, so we unpack twice and sort the files
into one folder per subset.
"""

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def extract(archive: bytes, out_dir: Path) -> list[Path]:
    """Unpack (possibly nested) zips and place files by subset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            data = zf.read(info)
            if name.lower().endswith(".zip"):
                written += extract(data, out_dir)
                continue
            subset = next(
                (s for s in ("FD001", "FD002", "FD003", "FD004") if s in name), None
            )
            target = out_dir / subset / name if subset else out_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            written.append(target)
    return written


def main() -> None:
    if (RAW_DIR / "FD001" / "train_FD001.txt").exists() and "--force" not in sys.argv:
        print(f"Data already in {RAW_DIR} (use --force to download again)")
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        archive = resp.read()
    if RAW_DIR.exists() and "--force" in sys.argv:
        shutil.rmtree(RAW_DIR)
    files = extract(archive, RAW_DIR)
    print(f"Wrote {len(files)} files to {RAW_DIR}")


if __name__ == "__main__":
    main()
