import importlib.util
import io
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_nested_zip_is_sorted_by_subset(tmp_path):
    inner = _zip(
        {
            "CMAPSSData/train_FD001.txt": b"1 1",
            "CMAPSSData/RUL_FD003.txt": b"12",
            "CMAPSSData/readme.txt": b"hi",
        }
    )
    outer = _zip({"6. Turbofan/CMAPSSData.zip": inner})

    download_data.extract(outer, tmp_path)

    assert (tmp_path / "FD001" / "train_FD001.txt").read_bytes() == b"1 1"
    assert (tmp_path / "FD003" / "RUL_FD003.txt").exists()
    assert (tmp_path / "readme.txt").exists()
