"""Download NASA C-MAPSS and unpack it into data/raw/FD00X/.

    uv run python scripts/download_data.py

The archive has all files in one folder, so they are sorted into one folder per
subset. Zips inside the zip are unpacked too, because some mirrors wrap it twice.
"""

import io
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
PAGE = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(attempts: int = 5, pause: float = 5.0) -> bytes:
    """Fetch the archive. NASA's server drops connections now and then, so a
    failed attempt is repeated before giving up."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(URL, timeout=30) as resp:
                return resp.read()
        except OSError as err:  # includes URLError, HTTPError and timeouts
            print(f"Attempt {attempt} of {attempts} failed: {err}")
            if attempt < attempts:
                time.sleep(pause)
    raise SystemExit(
        f"Could not download the data. Try again later, or get CMAPSSData.zip from\n"
        f"{PAGE}\nand unpack it into {RAW_DIR}, with one folder per subset "
        "(FD001 to FD004)."
    )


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
    archive = download()
    if RAW_DIR.exists() and "--force" in sys.argv:
        shutil.rmtree(RAW_DIR)
    files = extract(archive, RAW_DIR)
    print(f"Wrote {len(files)} files to {RAW_DIR}")


if __name__ == "__main__":
    main()
