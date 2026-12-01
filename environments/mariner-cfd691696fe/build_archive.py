#!/usr/bin/env python3
"""Build a deterministic offline tar from the public, checksum-pinned packages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from urllib.request import Request, urlopen

from install_offline import ROOT, locked_packages, sha256


def obtain(entry, cache, downloads):
    name, url, _, expected = entry
    cached = cache / name if cache else None
    if cached and cached.is_file():
        if sha256(cached) != expected:
            raise ValueError(f"Checksum mismatch in the local cache: {name}")
        return cached
    target = downloads / name
    request = Request(url, headers={"User-Agent": "mariner-moose-conda-archive/1.0"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=120) as response, target.open("wb") as dest:
                shutil.copyfileobj(response, dest)
            if sha256(target) != expected:
                raise ValueError(f"Downloaded file does not match the lock: {name}")
            return target
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not archive {url}: {error}") from error
            time.sleep(2 ** attempt)


def add_file(tar, name, path):
    info = tarfile.TarInfo(name)
    info.size = path.stat().st_size
    info.mode = 0o644
    with path.open("rb") as data:
        tar.addfile(info, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--package-cache", type=Path, help="Optional directory of original Conda archives")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    entries = locked_packages()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        downloads = Path(tmp)
        with ThreadPoolExecutor(max_workers=8) as workers:
            archives = list(workers.map(lambda entry: obtain(entry, args.package_cache, downloads), entries))
        partial = downloads / "output.tar"
        with tarfile.open(partial, "w", format=tarfile.GNU_FORMAT) as tar:
            for name in ("README.md", "solver-linux-64.explicit.txt", "manifests/solver-packages.sha256",
                         "install_offline.py", "build_archive.py", "validation.json"):
                add_file(tar, name, ROOT / name)
            for (name, _, _, _), path in zip(entries, archives):
                add_file(tar, "packages/" + name, path)
        partial.replace(args.output)
    print(f"{sha256(args.output)}  {args.output.name}")


if __name__ == "__main__":
    main()
