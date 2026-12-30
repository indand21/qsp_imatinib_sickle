"""Verify an extracted review package, without third-party dependencies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


def safe(name):
    p=PurePosixPath(name)
    if (not p.parts or p.is_absolute() or str(p)!=name or ".." in p.parts
            or ":" in name or "\\" in name or "\0" in name):
        raise ValueError("Unsafe or noncanonical archive path")
    return name


def manifest(data):
    records={}
    for line in data.decode("utf-8").splitlines():
        m=re.fullmatch(r"([0-9a-f]{64})  (.+)",line)
        if not m or m[2].casefold() in {k.casefold() for k in records}:
            raise ValueError("Malformed or repeated manifest entry")
        records[safe(m[2])]=m[1]
    if not records:
        raise ValueError("Empty manifest")
    return records


def check(files):
    lock=json.loads(files["publication/results/lock.json"])
    for name,digest in lock["hashes"].items():
        if sha256(files[safe(name)]).hexdigest()!=digest:
            raise ValueError("Frozen input changed: "+name)
    count=0
    for name,content in files.items():
        if not name.endswith(".md"):
            continue
        for target in re.findall(r"\]\(([^)]+)\)",content.decode("utf-8-sig")):
            url=urlsplit(target)
            if url.scheme in {"https","http"} or not url.path:
                continue
            loc=posixpath.normpath(posixpath.join(posixpath.dirname(name),unquote(url.path)))
            if loc not in files and not any(k.startswith(loc+"/") for k in files):
                raise ValueError(f"Broken internal link from {name} to {target}")
            count+=1
    return count,len(lock["hashes"])


def verify(source):
    source=Path(source).resolve()
    if source.is_file():
        with ZipFile(source) as z:
            paths=[safe(i.filename) for i in z.infolist()]
            if len(paths)!=len(set(paths)):
                raise ValueError("Duplicate archive paths")
            expected=manifest(z.read("SHA256SUMS"))
            if set(paths)!=set(expected)|{"SHA256SUMS"}:
                raise ValueError("Archive contents differ from the manifest")
            files={name:z.read(name) for name in expected}
    else:
        expected=manifest((source/"SHA256SUMS").read_bytes())
        files={}
        for name in expected:
            p=(source/name).resolve(strict=True)
            if not p.is_relative_to(source):
                raise ValueError("Link outside the package")
            files[name]=p.read_bytes()
    wrong=[name for name,d in expected.items() if sha256(files[name]).hexdigest()!=d]
    if wrong:
        raise ValueError("Changed files: "+", ".join(wrong))
    links,inputs=check(files)
    print(f"Verified {len(expected)} files, {links} internal links and {inputs} locked inputs.")
    return len(expected)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",nargs="?",type=Path,default=Path(__file__).resolve().parent)
    verify(parser.parse_args().source)
