"""Retrieve the publisher's three original releases and verify fixed SHA-256 digests."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",choices=["mnist","uci","all"],default="all")
    args=parser.parse_args()
    releases=json.loads((ROOT/"data/sources.json").read_text(encoding="utf8"))
    for item in releases:
        path=ROOT/item["path"]
        is_mnist=path.suffix==".npz"
        if args.only=="mnist" and not is_mnist or args.only=="uci" and is_mnist: continue
        if path.exists():
            if sha(path)!=item["sha256"]: raise ValueError("Existing file differs: "+str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                tmp=Path(f.name)
            try:
                with urlopen(item["source"],timeout=120) as source,tmp.open("wb") as out:
                    while chunk:=source.read(1<<20): out.write(chunk)
                if sha(tmp)!=item["sha256"]: raise ValueError("Publisher file digest differs: "+item["source"])
                os.replace(tmp,path)
            finally: tmp.unlink(missing_ok=True)
        print("Verified",item["path"],item["sha256"])

if __name__=="__main__": main()

