"""Download the original sample or the separate validation tensors."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import urllib.request


def extract(item):
    url = item["url"]
    def read(start, end):
        span = f"{start}-{end-1}"
        request = urllib.request.Request(url, headers={"Range": "bytes=" + span})
        with urllib.request.urlopen(request, timeout=90) as f:
            if f.status != 206 or not f.getheader("Content-Range", "").startswith(f"bytes {span}/"):
                raise ValueError("The server did not return the requested range")
            data = f.read(end-start)
            if len(data) != end-start:
                raise ValueError("Partial range response")
            return data

    prefix = read(0, 524288)
    base = int.from_bytes(prefix[:8], "little") + 8
    hdr = json.loads(prefix[8:base])
    layer = next(iter(item["sha256"])).split(".")[1]
    info, raw = {}, bytearray()
    for kind in (".scale", ".weight"):
        keys = sorted(k for k in item["sha256"] if k.endswith(kind))
        start = hdr[keys[0]]["data_offsets"][0]
        end = hdr[keys[-1]]["data_offsets"][1]
        if not (0 < end-start <= 3 * 5898240):
            raise ValueError("Unexpected tensor layout")
        blob = read(base+start, base+end)
        for k in keys:
            a, b = hdr[k]["data_offsets"]
            part = blob[a-start:b-start]
            if hashlib.sha256(part).hexdigest() != item["sha256"][k]:
                raise ValueError(f"SHA256 mismatch for {k}")
            info[k] = dict(hdr[k], data_offsets=[len(raw),len(raw)+len(part)])
            raw.extend(part)
    header = json.dumps(info, separators=(",",":")).encode()
    header += b" " * (-len(header) % 8)
    path = target / f"layer{layer}.safetensors"
    with path.open("xb") as f:
        f.write(len(header).to_bytes(8, "little"))
        f.write(header)
        f.write(raw)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--validation", action="store_true", help="Fetch only validation layers")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("validation.json" if args.validation else "source.json")
    target = args.target
    target.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(extract,json.loads(manifest.read_text())))
