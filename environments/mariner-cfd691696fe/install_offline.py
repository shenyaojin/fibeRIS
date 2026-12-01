#!/usr/bin/env python3
"""Install the archived MOOSE solver toolchain into a fresh Conda prefix."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locked_packages():
    manifest = {}
    for line in (ROOT / "manifests/solver-packages.sha256").read_text().splitlines():
        digest, filename = line.split()
        if filename in manifest or len(digest) != 64:
            raise ValueError(f"Invalid digest entry for {filename}")
        manifest[filename] = digest
    packages = []
    for line in (ROOT / "solver-linux-64.explicit.txt").read_text().splitlines():
        if not line or line.startswith("#") or line == "@EXPLICIT":
            continue
        url, md5 = line.rsplit("#", 1)
        parts = urlsplit(url)
        name = parts.path.rsplit("/", 1)[-1]
        if parts.scheme != "https" or parts.netloc not in {
            "conda.anaconda.org", "conda.software.inl.gov"
        } or not name.endswith((".conda", ".tar.bz2")) or len(md5) != 32:
            raise ValueError(f"Invalid package URL: {url}")
        packages.append((name, url, md5, manifest.pop(name)))
    if manifest or not packages:
        raise ValueError("The lock and the checksum manifest disagree")
    return packages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="New environment path on Linux x86-64")
    args = parser.parse_args()
    target = args.prefix.expanduser().absolute()
    if target.exists():
        parser.error(f"The target already exists: {target}")
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        parser.error("A Conda executable is required")
    with tempfile.NamedTemporaryFile(mode="w", prefix="mariner-", suffix=".txt") as lock:
        lock.write("# platform: linux-64\n@EXPLICIT\n")
        for name, _, md5, expected in locked_packages():
            path = ROOT / "packages" / name
            if sha256(path) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            lock.write(f"{path.as_uri()}#{md5}\n")
        lock.flush()
        subprocess.run([conda, "create", "--yes", "--offline", "--no-default-packages",
                        "--prefix", str(target), "--file", lock.name], check=True)


if __name__ == "__main__":
    main()
