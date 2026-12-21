"""Join the recorded datasets by checkpoint digest, without running training or timings."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
NAMES=("recent4","axis4","fixed","integer","free","double","triple","two-or-three",
       "radial2","radial3","axis3","grid332","outward","six","six18","linear32","power32","rebalanced")


def read(path):
    return json.loads(path.read_bytes())


def rows():
    speed=read(OUT/"deployment-all.json")
    # Keep the original digests. Two scripts changed corpus paths at
    # publication. The later grid study extended the decoders and cache tests.
    portable=read(OUT/"portable-paths.json") if OUT==ROOT/"recorded" else {}
    if portable and set(portable)!={"language.py","check_deploy.py"}:
        raise ValueError("Unexpected source path change")
    if portable:
        updates=read(ROOT/"grids"/"decoder-changes.json")
        if set(updates)!={"scale_code.py","deploy.cpp","check_deploy.py"}:
            raise ValueError("Unexpected decoder change")
        for relative,change in updates.items():
            previous=portable.get(relative)
            if previous:
                if previous["published"]!=change["recorded"]:
                    raise ValueError(f"{relative} has an inconsistent source history")
                change["recorded"]=previous["recorded"]
            portable[relative]=change
    for relative,digest in speed["sources"].items():
        if relative in portable:
            if portable[relative]["recorded"]!=digest:
                raise ValueError(f"{relative} does not match the recorded run")
            digest=portable[relative]["published"]
        if sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"{relative} has changed since the recorded run")
    runs={r["sha256"]:r for r in speed["runs"]}
    compressed={r["source_sha256"]:r for r in read(OUT/"compact.json")}
    assert set(runs)==set(compressed) and len(runs)==len(NAMES)*8
    assert sum(m["logits"] for m in runs.values())==speed["training_graph_logits"]
    for folder,split,control,extras in ((OUT,"suffix","frames.json",["mixed.json"]),
            (OUT/"replication","prefix","training.json",["training.json"])):
        baselines={m["seed"]:m for m in read(folder/control)["models"] if m["name"]=="dense"}
        trained=defaultdict(dict)
        for report in ("training.json","six.json","rebalanced.json"):
            for m in read(OUT/"outward"/report)["models"]:
                if m["split"]==split:
                    trained[m["name"]][m["seed"]]=m
        for report in extras+["cuboids.json","layered.json","grid332.json"]:
            for m in read(folder/report)["models"]:
                if m["name"] in NAMES:
                    trained[m["name"]][m["seed"]]=m
        for model in NAMES:
            assert trained[model].keys()==baselines.keys()
            for seed,m in sorted(trained[model].items()):
                r=runs[m["sha256"]]
                savings=compressed[m["sha256"]]
                assert r["dense_sha256"]==m["dense_sha256"] and r["logits"]==m["checked"]
                assert r["archive_sha256"]==savings["sha256"] and r["archive_bytes"]==savings["bytes"]
                assert r["name"]==model and r["seed"]==seed
                info=dict(split=split,model=model,seed=seed,checkpoint=savings["model"],
                          bpc=m["bpc"],accuracy=m["correct"]/m["total"],
                          delta_dense=m["bpc"]-baselines[seed]["bpc"],
                          delta_grid=m["bpc"]-trained["grid332"][seed]["bpc"],
                          delta_recent4=m["bpc"]-trained["recent4"][seed]["bpc"],
                          delta_radial2=m["bpc"]-trained["radial2"][seed]["bpc"],
                          training_s=m["training_seconds"],checked_logits=m["checked"],
                          dense_file=m["dense_bytes"],packet=m["bytes"],archive=r["archive_bytes"],
                          lzma=savings["lzma"],lzma_flat=savings["lzma_flat"],lzma_dense=savings["lzma_dense"],
                          zlib_flat=savings["zlib_flat"],encode_ms=savings["encode_ns"]/1e6,
                          archive_us=r["archive_load_ns"]/1e3)
                for mode in ("sampled","greedy"):
                    run=r[mode]
                    info[mode+"_archive_break_even"]=run["archive_break_even_chars"]
                    for path in run["paths"]:
                        kind=path["path"].replace("-","_")
                        info[kind+"_bytes"]=path["bytes"]
                        info[kind+"_us"]=path["load_ns"]/1e3
                        prefix=mode+"_"+kind
                        info[prefix+"_ns"]=path["char_ns"]
                        info[prefix+"_speedup"]=path["speedup"]
                        info[prefix+"_matched"]=path["vs_dense_cache"]
                        info[prefix+"_break_even"]=path["break_even_chars"]
                yield info


def write_csv(name,data):
    with (OUT/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,data[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def summary(cases):
    select=lambda k:[m[k] for m in cases if m[k] is not None]
    result=dict(model=cases[0]["model"],seeds=len(cases),mean_bpc=mean(select("bpc")),
        sd_bpc=stdev(select("bpc")),mean_accuracy=mean(select("accuracy")),
        logits=sum(select("checked_logits")))
    for k in ("delta_dense","delta_grid","delta_recent4","delta_radial2"):
        result[k]=mean(select(k))
        result[k+"_wins"]=sum(x<0 for x in select(k))
    for k in ("training_s","packet","archive","lzma_flat","lzma_dense","encode_ms","archive_us",
              "small_us","fast_us","dense_us","sampled_fast_speedup","greedy_fast_speedup",
              "sampled_small_speedup","greedy_small_speedup","sampled_fast_matched",
              "greedy_fast_matched","sampled_fast_break_even","sampled_archive_break_even"):
        result["median_"+k]=median(select(k)) if select(k) else None
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded",action="store_true",help="Summarize the published JSON without writing any files")
    if parser.parse_args().recorded:
        OUT=ROOT/"recorded"
    cases=list(rows())
    comparisons=[dict(split=split,**summary([r for r in cases if r["model"]==m and r["split"]==split]))
                 for split in ("suffix","prefix") for m in NAMES]
    if OUT==ROOT/"results":
        write_csv("per-seed.csv",cases)
        write_csv("comparison.csv",comparisons)
    print(len(cases),"checkpoints,",sum(r["checked_logits"] for r in cases),"scores")
    print("model suffix_bpc prefix_bpc archive_bytes sampled_speedup greedy_speedup")
    for name in NAMES:
        study=summary([r for r in cases if r["model"]==name])
        print(name, *(round(c["mean_bpc"],5) for c in comparisons if c["model"]==name),
              *(round(study["median_"+k],3) for k in ("archive","sampled_fast_speedup","greedy_fast_speedup")))
