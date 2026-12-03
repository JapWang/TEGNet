"""Fetch named mHSC files from the official expression archive via HTTP Range."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

import requests

URL = "https://zenodo.org/records/3466110/files/BEELINE-data.zip?download=1"
OUT = Path(__file__).resolve().parent.parent / "source_data"
LINEAGES = ("mHSC-E", "mHSC-GM", "mHSC-L")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.position = 0
        self.size = 0
        self.cache = {}
        self.block = 2**20
        with self.session.get(url, headers={"Range": "bytes=-1"}, timeout=40) as response:
            if response.status_code != 206:
                raise OSError(f"Expected an HTTP range response, got {response.status_code}")
            self.size = int(response.headers["Content-Range"].split("/")[-1])

    def close(self):
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        if self.position < 0:
            raise OSError("Negative archive offset")
        return self.position

    def get_block(self, number):
        if number in self.cache:
            return self.cache[number]
        first = number * self.block
        last = min(self.size, first + self.block) - 1
        header = f"bytes {first}-{last}/{self.size}"
        for attempt in range(3):
            try:
                with self.session.get(self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=30) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != header:
                        raise OSError(f"Unexpected Content-Range for block {number}")
                    data = response.content
                if len(data) == last - first + 1:
                    self.cache[number] = data
                    if len(self.cache) > 16:
                        self.cache.pop(next(iter(self.cache)))
                    return data
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
        raise OSError(f"Incomplete byte range {header}")

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.position + length, self.size)
        parts = []
        while self.position < end:
            block, offset = divmod(self.position, self.block)
            count = min(end - self.position, self.block - offset)
            parts.append(self.get_block(block)[offset : offset + count])
            self.position += count
        return b"".join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    with HTTPRangeFile(URL) as raw, ZipFile(raw) as archive:
        for lineage in LINEAGES:
            members = [name for name in archive.namelist() if re.search(r"/" + lineage + r"/ExpressionData\.csv$", name)]
            if len(members) != 1:
                raise ValueError(f"Unexpected matches for {lineage}: {members}")
            path = OUT / f"{lineage}_ExpressionData.csv"
            info = archive.getinfo(members[0])
            print("Downloading", lineage, info.compress_size, "compressed bytes", flush=True)
            with archive.open(info) as file, path.with_suffix(".part").open("wb") as dest:
                shutil.copyfileobj(file, dest)
            path.with_suffix(".part").replace(path)
            records.append({"lineage": lineage, "archive_url": URL, "member": info.filename,
                            "crc32": f"{info.CRC:08x}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (OUT / "real_expression_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
