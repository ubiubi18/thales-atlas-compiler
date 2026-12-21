"""Check standalone startup, exact scores and batch-one CPU generation with matched caches."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np

from restore import V, C, D, H, START, END, expand, unbox

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CORPUS = Path(__file__).resolve().parent / "data" / "shakespeare.txt"
NAMES = ("dense", "small", "fast", "dense-cache")
FLAGS = ["clang++", "-std=c++17", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror"]
PROMPTS, STEPS, REPS = 16, 128, 12


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def build(path):
    subprocess.run([*FLAGS, "-DDEPLOY_LIBRARY", "-dynamiclib", str(ROOT/"deploy.cpp"),
                    "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    ptr, num, size = ct.c_void_p, ct.c_int, ct.c_size_t
    lib.plan_size.argtypes = [num]
    lib.plan_size.restype = size
    lib.install.argtypes = [ptr, size, ct.c_char_p, size, num]
    lib.install.restype = ct.c_bool
    lib.evaluate_plan.argtypes = [ptr, num, ptr, num, ptr]
    lib.continue_text.argtypes = [ptr, num, ptr, num, num, ptr, ct.c_uint32]
    lib.evaluate_plan.restype = lib.continue_text.restype = None
    return lib


class Runner:
    def __init__(self, lib, path, data):
        self.lib, self.path, self.data = lib, path, data
        self.n = lib.plan_size(path)
        self.buffer = ct.create_string_buffer(self.n+15)
        self.mem = (ct.addressof(self.buffer)+15) & -16
        self.load()

    def load(self):
        if not self.lib.install(self.mem, self.n, self.data, len(self.data), self.path):
            raise ValueError(f"Bad {NAMES[self.path]} plan")

    def scores(self, test):
        result = np.empty((len(test)-C, V), np.int32)
        assert test.dtype == np.uint8 and test.flags.c_contiguous and test.max() < V
        self.lib.evaluate_plan(self.mem, self.path, test.ctypes.data, len(result), result.ctypes.data)
        return result

    def generate(self, prompts, result, seed):
        self.lib.continue_text(self.mem, self.path, prompts.ctypes.data, PROMPTS,
                               STEPS, result.ctypes.data, seed)


def paired(rng, plans, call, work=1, repeats=REPS):
    times = np.zeros((repeats,len(plans)))
    for row in times:
        order = list(range(len(plans)))
        rng.shuffle(order)
        for i in order + order[::-1]:
            start = time.perf_counter_ns()
            call(plans[i])
            row[i] += (time.perf_counter_ns()-start)/(2*work)
    return times


def stress(lib, original):
    # Saturated positive and negative sums, endpoint codes, and rounding near zero.
    tests = np.arange(512, dtype=np.int64) % V
    tokens = tests.astype("u1")
    for fill in (0, 255, 85, 170):
        blob = bytearray(original)
        extreme = np.tile(np.array([16,-16,0,1,-1],dtype="i1"),(V*D+4)//5)[:V*D]
        extreme[:D] = 16
        extreme[D:2*D] = -16
        blob[8+V:START] = extreme.tobytes()
        blob[START:END] = bytes([fill])*32768
        blob[END:END+2*H] = np.arange(-192,192,3,dtype="<i2").tobytes()
        dense = expand(blob)
        e = np.frombuffer(dense, "i1", V*D, 8+V).reshape(V,D).astype("i4")
        w = np.frombuffer(dense, "i1", H*C*D, START).reshape(H,C*D).astype("i4")
        b = np.frombuffer(blob, "<i2", H, END).astype("i4")
        v = np.frombuffer(blob, "i1", V*H, END+2*H).reshape(V,H).astype("i4")
        c = np.frombuffer(blob, "<i2", V, len(blob)-2*V).astype("i4")
        for t in (tokens, np.zeros(48,"u1"), np.ones(48,"u1")):
            x = e[np.lib.stride_tricks.sliding_window_view(t, C)[:-1]].reshape(-1,C*D)
            ref = np.clip((x@w.T+b+128)//256,0,96) @ v.T + c
            for i in range(4):
                runner = Runner(lib,i,dense if i in (0,3) else bytes(blob))
                np.testing.assert_array_equal(runner.scores(t),ref)
    for invalid in (original[:-1], b"BAD!"+original[4:], original[:8]+bytes(V)+original[8+V:],
                    original[:8+V]+bytes([17])+original[9+V:]):
        if lib.install(runner.mem,runner.n,invalid,len(invalid),2):
            raise ValueError("Invalid checkpoint was accepted")
    # These are all remainders for the sum and every possible int16 bias.
    b = np.arange(-32768,32768,dtype="i4")
    for s in range(64):
        np.testing.assert_array_equal((4*s+b+128)//256,(s+b//4+32)//64)


def check_corners(lib, file):
    # Every byte in each of the four positions, including any unused trained code.
    packet = bytearray(file.read_bytes())
    at = START+14336+(384 if packet[:4]==b"TCB1" else 0)
    axis3 = packet[:5]==b"TLY1\x06"
    ids = np.arange(256) % (216 if axis3 else 256)
    packet[at:at+8192] = np.tile(ids.astype("u1").reshape(16,1,16),(8,4,1)).tobytes()
    packet = bytes(packet)
    t = np.random.default_rng(75).integers(0,V,4096,dtype="u1")
    ref = Runner(lib,0,expand(packet)).scores(t)
    for path in (1,2):
        np.testing.assert_array_equal(Runner(lib,path,packet).scores(t),ref)
    bad = bytearray(packet)
    if axis3:
        bad[at]=216
    elif bad[:4]==b"TCB1":
        bad[START+14336]=0
    else:
        bad[4]=0
    try:
        Runner(lib,2,bytes(bad))
    except ValueError:
        return
    raise ValueError("Invalid cuboid model was accepted")


def check_overflow(lib, example=None):
    if example is None:
        example=(OUT/"outward/layer-six18-801.bin").read_bytes()
    p=bytearray(example)
    p[4]=10
    p[8+V:START]=bytes([16])*(V*D)
    p[8+V+D:8+V+2*D]=bytes(D)
    # Opposite corners give positive and negative raw values up to 50,688.
    # Both spans fit after centering. The last two columns have smaller sums.
    p[17529:25721]=(bytes([208])*16+bytes([215])*16+bytes([0])*32)*H
    tokens=np.tile(np.array([0,1,1,0,2,1,0,0],dtype="u1"),8)
    data=bytes(p)
    dense=expand(data)
    expected=Runner(lib,0,dense).scores(tokens)
    for path in (1,2,3):
        np.testing.assert_array_equal(Runner(lib,path,dense if path==3 else data).scores(tokens),expected)
    # Two opposite embeddings now span 101,376. Exact uncached execution
    # remains possible, but neither 16-bit plan can represent the difference.
    p[8+V+D:8+V+2*D]=bytes([240])*D
    data=bytes(p)
    dense=expand(data)
    np.testing.assert_array_equal(Runner(lib,1,data).scores(tokens),Runner(lib,0,dense).scores(tokens))
    for path,blob in ((2,data),(3,dense)):
        try:
            Runner(lib,path,blob)
        except ValueError:
            continue
        raise AssertionError("Cache overflow was accepted")

    # Exact inclusive limit. Sums run from -32,784 + k to 32,784.
    boundary=bytearray(dense)
    emb=np.frombuffer(boundary,"i1",V*D,8+V).reshape(V,D)
    emb[:]=0
    emb[0]=16
    emb[1]=-16
    emb[1,16]=-15
    weights=np.frombuffer(boundary,"i1",H*C*D,START).reshape(H,C,D)
    weights[:]=0
    weights[:,-1,:15]=127
    np.frombuffer(boundary,"<i2",H,START+H*C*D)[:]=128
    for k in (33,32):
        weights[:,-1,15:17]=(144-k,k)
        src=bytes(boundary)
        if k==33:
            np.testing.assert_array_equal(Runner(lib,3,src).scores(tokens),Runner(lib,0,src).scores(tokens))
        else:
            try:
                Runner(lib,3,src)
            except ValueError:
                continue
            raise AssertionError("A span of 65536 was accepted")


def compare(lib, folder, tag, row, reference, text, rng):
    name, seed = row["name"], row["seed"]
    file = folder/f"{tag}-{name}-{seed}.bin"
    source = file.read_bytes()
    archive = file.with_suffix(".tz").read_bytes()
    dense = expand(source)
    assert sha(source) == row["sha256"]
    assert sha(dense) == row["dense_sha256"]
    assert expand(archive)==dense
    chars = source[8:8+V]
    assert set(text) <= set(chars)
    test = np.frombuffer(text.translate(bytes.maketrans(chars,bytes(range(V)))), "u1")
    prompts = np.stack([test[i:i+C] for i in np.linspace(0,len(test)-C,PROMPTS,dtype=int)])
    models = [Runner(lib, i, dense if i in (0,3) else source) for i in range(4)]
    zipped = Runner(lib,2,archive)
    for model in models+[zipped]:
        logits = model.scores(test)
        assert logits.size == row["checked"] and sha(logits) == row["logits_sha256"]
    prep = paired(rng, models+[zipped], lambda m:m.load(), repeats=21)
    out = np.empty((PROMPTS,STEPS), "u1")
    modes = {}
    for rngseed in (0, 75):
        def generate(m):
            m.generate(prompts,out,rngseed)
        outputs = []
        for model in models+[zipped]:
            generate(model)
            outputs.append(sha(out))
        assert len(set(outputs)) == 1
        if not rngseed and reference is not None:
            assert outputs[0] == reference["generated_sha256"]
        times = paired(rng,models,generate,out.size)
        measures = []
        for i,model in enumerate(models):
            diff = float(np.median(times[:,0]-times[:,i]))
            extra = float(np.median(prep[:,i]-prep[:,0]))
            measures.append(dict(path=NAMES[i], bytes=model.n, load_ns=float(np.median(prep[:,i])),
                char_ns=float(np.median(times[:,i])), speedup=float(np.median(times[:,0]/times[:,i])),
                vs_dense_cache=float(np.median(times[:,3]/times[:,i])),
                break_even_chars=int(np.ceil(max(0,extra)/diff)) if diff>0 else None))
        saving = np.median(times[:,0]-times[:,2])
        extra = np.median(prep[:,4]-prep[:,0])
        repayment = int(np.ceil(max(0,extra)/saving)) if saving>0 else None
        modes["sampled" if rngseed else "greedy"] = dict(seed=rngseed, generated_sha256=outputs[0],
            archive_break_even_chars=repayment,
            paths=measures, trials=times.tolist())
    print(name,seed,*(round(modes[k]["paths"][2]["speedup"],2) for k in modes),flush=True)
    return dict(name=name, seed=seed, logits=row["checked"], sha256=sha(source),
                dense_sha256=sha(dense), setup_trials_ns=prep.tolist(), archive_sha256=sha(archive),
                archive_bytes=len(archive),archive_load_ns=float(np.median(prep[:,4])), **modes)


def training_graph(jobs):
    """Audit the original compact PyTorch forward pass against the saved dense scores."""
    import torch
    import mixed
    import cuboids
    import six
    import outward
    import language as lm
    torch.set_num_threads(2)
    count=0
    with torch.no_grad():
        for folder,tag,row,_,sample in jobs:
            packet=(folder/f"{tag}-{row['name']}-{row['seed']}.bin").read_bytes()
            scaled=folder.name=="outward"
            if scaled:
                chars,q,mode=six.params(packet)
                restored=(outward.Outward().encode(chars,q)[0] if packet[4]==8 else
                          six.Six(packet[4]).encode(chars,q))
                assert restored==packet
            else:
                chars,q,mode=mixed.decode(packet if tag=="mix" else unbox(packet))
            if tag=="cube":
                palette=cuboids.Palette(packet[4])
                palette.book=np.frombuffer(packet,"u1",384,START+14336).reshape(4,32,3)
                assert palette.encode(chars,q)[0]==packet
            elif tag!="mix" and not scaled:
                assert cuboids.Layered(packet[4]).encode(chars,q)[0]==packet
            params=[torch.tensor(t,dtype=torch.float32)/scale for t,(scale,_,_) in zip(q,lm.LAYERS)]
            ids=sample.translate(bytes.maketrans(chars,bytes(range(V))))
            windows=torch.tensor(np.frombuffer(ids,"u1"),dtype=torch.long).unfold(0,C+1,1)
            digest=hashlib.sha256()
            for batch in windows.split(2048):
                y=mixed.forward(params,batch[:,:C],mode)*2048
                assert torch.equal(y,y.round())
                digest.update(y.int().numpy().tobytes())
                count+=y.numel()
            assert digest.hexdigest()==row["logits_sha256"],(tag,row["name"],row["seed"])
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=CORPUS)
    text = parser.parse_args().corpus.read_bytes()
    rng = random.Random(127)
    jobs = []
    for folder, report, sample in [(OUT,"mixed.json",text[int(.9*len(text)):]),
            (OUT/"replication","training.json",text[:len(text)//10])]:
        training = read(folder/report)
        assert sha(text) == training["sha256"]
        prior = read(folder/"inference.json")["runs"]
        for row in training["models"]:
            if row["name"] in ("axis4","recent4"):
                reference = next(r for r in prior if r["source_sha256"] == row["sha256"])
                jobs.append((folder,"mix",row,reference,sample))
        for tag, filename in (("cube","cuboids.json"),("layer","layered.json"),("control","grid332.json")):
            trial = read(folder/filename)
            assert sha(text) == trial["sha256"] and trial["test"]==len(sample)
            for row in trial["models"]:
                jobs.append((folder,tag,row,None,sample))
    for report in ("training.json","six.json","rebalanced.json"):
        trial=read(OUT/"outward"/report)
        assert sha(text)==trial["corpus"]
        for row in trial["models"]:
            sample=text[int(.9*len(text)):] if row["split"]=="suffix" else text[:len(text)//10]
            jobs.append((OUT/"outward","layer",row,None,sample))
    assert len(jobs)==144 and len({row["sha256"] for _,_,row,_,_ in jobs})==144
    for row in read(OUT/"net3d.json")["models"]:
        if row["name"] == "sphere":
            code = (OUT/f"3d-sphere-{row['seed']}.bin").read_bytes()
            assert sha(expand(code)) == row["dense_sha256"]
    rng.shuffle(jobs)
    with tempfile.TemporaryDirectory() as work:
        lib = build(Path(work)/"deploy.dylib")
        stress(lib,(OUT/"mix-recent4-801.bin").read_bytes())
        check_overflow(lib)
        example=(OUT/"layer-radial3-801.tz").read_bytes()
        for bad in (example[:8],example[:-1],example+b"1",example[:5]+bytes([example[5]^1])+example[6:]):
            try:
                Runner(lib,2,bad)
            except ValueError:
                continue
            raise ValueError("Invalid archive was accepted")
        for folder,tag,row,_,_ in jobs:
            if tag!="mix" and row["seed"]==801:
                check_corners(lib,folder/f"{tag}-{row['name']}-801.bin")
        runs = [compare(lib,*job,rng) for job in jobs]
    checked=training_graph(jobs)
    assert checked==sum(r["logits"] for r in runs)
    record = dict(cpu=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
           training_graph_logits=checked,
           flags=FLAGS, sources={f:sha((ROOT/f).read_bytes()) for f in
           ("deploy.cpp","generate.cpp","compact.hpp","compact.py","restore.py","layers.py","check_deploy.py",
            "cuboids.py","mixed.py","language.py","outward.py","scale_code.py","six.py")},
           prompts=PROMPTS,steps=STEPS,reps=REPS,stats="paired medians",runs=runs)
    (OUT/"deployment-all.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
