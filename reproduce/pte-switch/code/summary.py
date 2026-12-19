"""Reconcile complete cycles. Compare totals directly rather than adding medians."""
import csv
from collections import defaultdict
from statistics import median
from pathlib import Path
base=Path("results")
timings=list(csv.DictReader((base/"timing.csv").open()))
decoded=list(csv.DictReader((base/"decode.csv").open()))
if len(timings)!=63 or len(decoded)!=15:
    raise ValueError("incomplete measurements")
print("median_decode_ms",median(float(r["decode_ms"]) for r in decoded))
rows=defaultdict(list)
for r in timings:
    vals=[float(r[k]) for k in ("switch_ms","gemv_ms","total_ms")]
    if min(vals)<0 or abs(sum(vals[:2])-vals[2])>0.00001:
        raise ValueError("invalid timestamps")
    rows[r["method"],r["transition"]].append((int(r["round"]),*vals))
with (base/"summary.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow(["method","transition","switch_ms","gemv_ms","total_ms","min_total_ms","max_total_ms"])
    for method in ("upstream","joint_remap","joint_cached"):
        cycle=[[0.0]*3 for _ in range(7)]
        for t in ("base_to_sql","sql_to_math","math_to_base","cycle"):
            if t=="cycle":
                samples=cycle
            else:
                series=rows[method,t]
                if sorted(x[0] for x in series)!=list(range(1,8)):
                    raise ValueError("missing trial")
                samples=[]
                for i,*vals in series:
                    samples.append(vals)
                    for k,v in enumerate(vals):
                        cycle[i-1][k]+=v
            columns=list(zip(*samples))
            fields=[median(v) for v in columns]+[min(columns[-1]),max(columns[-1])]
            w.writerow([method,t]+[f"{v:.6f}" for v in fields])
