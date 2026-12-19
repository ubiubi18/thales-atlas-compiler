"""Cross-check every destination against the original adapters using the upstream file layout."""
from pathlib import Path
import struct
import hashlib
import sys
import csv
sources = {
    "sql_json": "779c2139d6c2c10f3e240ba9c8c4ccb21448e62a50f60cb62cd0436e8aa76741",
    "style_math": "0a234f675ff69eeb90d9221824c4f630e03d83d48c566165485362b8c5a4f79f",
}
def mapping(raw):
    pages=list(range(196608))
    for a,b in struct.iter_unpack("<II",raw[32:]):
        pages[a],pages[b]=pages[b],pages[a]
    return pages
inputs=Path(sys.argv[1])
outputs=Path(sys.argv[2])
w=csv.writer(sys.stdout)
w.writerow(["task","swaps","checked_pages","changed_pages_vs_base","mismatches","canonical_sha256"])
for task,checksum in sources.items():
    raw=(inputs/f"adapter_{task}.pte").read_bytes()
    restored=(outputs/f"{task}.pte").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=checksum or raw[:32]!=restored[:32]:
        raise ValueError("input or header mismatch")
    ref=mapping(raw)
    actual=mapping(restored)
    if ref!=actual:
        raise ValueError("page mapping changed")
    w.writerow([task,(len(raw)-32)//8,len(ref),sum(i!=x for i,x in enumerate(ref)),0,hashlib.sha256(restored).hexdigest()])
