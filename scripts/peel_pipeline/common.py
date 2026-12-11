import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def name(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value
    ):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


def identity(cfg):
    fruit = cfg["fruit"]
    if fruit not in ("cucumber", "avocado"):
        raise ValueError(f"Unsupported fruit {fruit}")
    return fruit + "/" + name(cfg.get("fruit_id") or cfg["cucumber_id"])
