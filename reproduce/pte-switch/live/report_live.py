"""Verify matched runs, then report medians across the recorded groups."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.log.read_text().splitlines()]

    def rows(kind, group=None):
        return [r for r in events if r["event"] == kind and (group is None or group == r["group"])]

    host, = rows("host")
    load, = rows("load")
    assert load["parameters"] > 8_000_000_000 and host["page"] == 4096
    end, = rows("done")
    assert end["unchanged"] and end["identical"] and end == events[-1]
    assert [r["cached"] for r in rows("setup")] == [False, True, True, False]
    assert [r["group"] for r in rows("setup")] == list(range(4))
    ids, = rows("inputs")
    assert ids["ids"]["base"] == ids["ids"]["sql"] and ids["ids"]["base_math"] == ids["ids"]["math"]
    expected = {}
    counts = {"sql":5838, "math":4606, "base":0}
    assert [r["state"] for r in rows("reference")] == ["base","base_math"]
    for row in rows("reference") + rows("request"):
        fingerprint = (row["tokens"], row["logits_sha256"], row["dtype"])
        assert expected.setdefault(row["state"], fingerprint) == fingerprint
        assert row["logits"] == host["tokens"] * 151936 and len(row["tokens"]) == host["tokens"]
    assert expected["sql"][1] != expected["base"][1]
    assert expected["math"][1] != expected["base_math"][1]
    assert len(rows("request")) == 12 * host["cycles"]
    results = []
    for cached, mode in [(False, "remap"), (True, "cached")]:
        groups = [r["group"] for r in rows("setup") if r["cached"] == cached]
        costs, teardown, switch, rss, pss, virt, maps = [], [], [], [], [], [], []
        cycles = []
        for g in groups:
            setup, = rows("setup", g)
            assert setup["prepared"] == ({"sql":5838, "math":4606} if cached else {})
            costs.append(setup["elapsed_ms"])
            leave, = rows("teardown", g)
            teardown.append(leave["elapsed_ms"])
            samples = rows("switch",g)
            assert len(samples) == 10 and all(len(r["ms"])==3 for r in samples)
            switch.extend([sum(r["ms"]) for r in samples])
            group_rows = rows("request",g)
            assert len(group_rows) == 3 * host["cycles"]
            assert len(rows("resident",g)) == host["cycles"]
            for i in range(host["cycles"]):
                block = [r for r in group_rows if r["cycle"]==i]
                assert [r["state"] for r in block] == list(counts)
                assert all(r["remaps"]==(0 if cached else counts[r["state"]]) for r in block)
                assert all(abs(r["elapsed_ms"]-r["switch_ms"]-r["generate_ms"])<1e-5 for r in block)
                cycles.append([sum(r[k] for r in block) for k in ("switch_ms","generate_ms","elapsed_ms")])
                mem, = [r["memory"] for r in rows("resident",g) if r["cycle"]==i]
                rss.append(mem["Rss"]); pss.append(mem["Pss"]); virt.append(mem["VmSize"])
                maps.append(mem["vmas"])
        results.append(dict(mode=mode, groups=len(groups), cycles=len(cycles), setup_ms=median(costs),
                            teardown_ms=median(teardown), standalone_switch_ms=median(switch),
                            in_request_switch_ms=median(c[0] for c in cycles),
                            generate_ms=median(c[1] for c in cycles), cycle_ms=median(c[2] for c in cycles),
                            min_cycle_ms=min(c[2] for c in cycles), max_cycle_ms=max(c[2] for c in cycles),
                            total_incl_setup_ms=sum(costs)+sum(teardown)+sum(c[2] for c in cycles),
                            rss_kib=median(rss), pss_kib=median(pss), virtual_kib=median(virt),
                            vmas=median(maps)))
    with args.output.open("w", newline="") as f:
        out=csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(results)
    print("Validated",len(rows("request")),"generation requests and two unbound references.")
    for key in ("standalone_switch_ms","in_request_switch_ms","cycle_ms","total_incl_setup_ms"):
        print(key, *(round(r[key],4) for r in results))


if __name__ == "__main__":
    main()
