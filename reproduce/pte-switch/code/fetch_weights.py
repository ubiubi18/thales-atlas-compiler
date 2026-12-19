"""Read only eight gate projections used by the upstream backing file."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json, re, struct, subprocess

BASE = "https://huggingface.co/Qwen/Qwen3-8B/resolve/b968826d9c46dd6066d109eabc6255188de91218/"
FOLDER = Path("inputs")
FOLDER.mkdir(exist_ok=True)
LAYERS = (12, 15, 18, 21, 24, 27, 30, 33)
SIZE = 96 * 1024**2
EXPECTED = "b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e"

def part(file, start, size, dest):
    if dest.exists() and dest.stat().st_size==size:
        return
    temp = dest.with_suffix(".part")
    stop = start+size-1
    header = subprocess.check_output(["curl","-fsSL","--retry","2","--connect-timeout","20",
        "--max-time","480","--max-filesize",str(size),"--range",f"{start}-{stop}",
        "-D","-","-o",str(temp),BASE+file])
    found = re.findall(rb"(?i)content-range:\s*bytes\s+(\d+)-(\d+)/",header)
    if not found or tuple(map(int,found[-1]))!=(start,stop) or temp.stat().st_size!=size:
        raise ValueError(f"Incorrect range for {file}")
    temp.replace(dest)

def fetch(i):
    key = f"model.layers.{i}.mlp.gate_proj.weight"
    file = index[key]
    if not re.fullmatch(r"model-\d+-of-\d+\.safetensors",file):
        raise ValueError(file)
    prefix = FOLDER / f"prefix_{i}.bin"
    part(file,0,131072,prefix)
    data = prefix.read_bytes()
    length, = struct.unpack_from("<Q",data)
    info = json.loads(data[8:8+length])[key]
    a,b = info["data_offsets"]
    if info["dtype"]!="BF16" or info["shape"]!=[12288,4096] or b-a!=SIZE:
        raise ValueError(key)
    target=FOLDER / f"gate_{i}.bin"
    part(file,8+length+a,SIZE,target)
    print(i, sha256(target.read_bytes()).hexdigest(),flush=True)
    return target

if __name__=="__main__":
    index = json.loads(subprocess.check_output(["curl","-fsSL","--max-time","60",BASE+"model.safetensors.index.json"]))["weight_map"]
    with ThreadPoolExecutor(4) as pool:
        paths=list(pool.map(fetch,LAYERS))
    check=sha256()
    for path in paths:
        check.update(path.read_bytes())
    print(check.hexdigest(),flush=True)
    if check.hexdigest()!=EXPECTED:
        raise ValueError("Backing checksum differs from upstream")
