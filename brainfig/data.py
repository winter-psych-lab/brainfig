"""Download-on-first-use data: atlases, surfaces and the MNI template.

Every file is listed in ``data/registry.json`` with its URL and SHA-256
checksum. Files are downloaded once into the cache folder
(``~/.cache/brainfig``, or ``$BRAINFIG_DATA``) and verified; a file whose
checksum does not match is deleted and an error raised.
"""

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

REGISTRY_FILE = Path(__file__).parent / "data" / "registry.json"
USER_AGENT = "brainfig (https://github.com/winter-psych-lab/brainfig)"


def cache_dir():
    root = os.environ.get("BRAINFIG_DATA") or Path.home() / ".cache" / "brainfig"
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def registry():
    with open(REGISTRY_FILE) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    """Download ``url`` to ``dest`` atomically (temp file, then rename)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as r, os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def fetch(key):
    """Local path of registry file ``key``, downloading and verifying it if needed."""
    reg = registry()
    if key not in reg:
        raise KeyError(f"Unknown data file '{key}'.")
    entry = reg[key]
    path = cache_dir() / key
    if path.exists() and sha256(path) == entry["sha256"]:
        return path
    print(f"brainfig: downloading {key} ...", flush=True)
    download(entry["url"], path)
    got = sha256(path)
    if got != entry["sha256"]:
        path.unlink()
        raise OSError(f"Checksum mismatch for {key} from {entry['url']}: the file may have changed upstream.")
    return path
