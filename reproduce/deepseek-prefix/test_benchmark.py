"""Contract tests on small integer fixtures. No inference or hardware timing."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from benchmark import check_offload, check_snapshot, save
from measure import check_ownership, timed_batch, worker_memory
from report import HARDWARE, load_and_compare
from workload import (CASES, LENGTH, OUTPUT, WIDTH, ROOT, batch, digest, exact_limit,
                      paired, plan, validate_hits)


class Checks(unittest.TestCase):
    def test_integer_policy(self):
        for file in ("policy.py", "scheduler.py"):
            code = Path(__file__).with_name("thales_prefix").joinpath(file)
            for node in ast.walk(ast.parse(code.read_bytes())):
                self.assertNotIsInstance(node, ast.Div)
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, (float, complex))
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, ("float", "torch", "numpy"))

    def test_limits(self):
        self.assertEqual(len(CASES), 12)
        for name, match in (("identical", LENGTH - 1), ("partial", 515), ("fanout", 993),
                            ("unrelated", 0), ("salt", 0), ("shift", 0)):
            prompts = batch("warm-" + name)
            self.assertEqual([exact_limit(p, [ROOT]) for p in prompts], [match] * WIDTH)
            rows = [{"cached": match} for _ in prompts]
            validate_hits("warm-" + name, prompts, [ROOT], rows)
            rows[-1]["cached"] += 1
            with self.assertRaises(ValueError):
                validate_hits("warm-" + name, prompts, [ROOT], rows)
        with self.assertRaises(ValueError):
            validate_hits("cold-identical", [ROOT, ROOT], [], [{"cached": 1}] * 2)
        past = [[i] * OUTPUT for i in range(WIDTH)]
        turns = batch("warm-continuation", past)
        for i, t in enumerate(turns):
            self.assertEqual(t.ids[LENGTH:LENGTH + OUTPUT], tuple(past[i]))

    def test_live_tables(self):
        def page(i, refs=1, end=16):
            return Obj(is_null=False, block_id=i, block_hash=b"x",
                       block_hash_num_tokens=end, ref_cnt=refs)
        prompts = batch("warm-fanout")[:2] + batch("warm-salt")[:2]
        shared = page(42, 2)
        tables = [([shared, page(1)],), ([shared, page(2)],), ([page(3)],), ([page(4)],)]
        self.assertEqual(check_ownership(prompts, tables)["shared_blocks"], 1)
        shared.block_hash_num_tokens = LENGTH
        with self.assertRaises(ValueError):
            check_ownership(prompts, tables)
        shared.block_hash_num_tokens = 16
        tables[2][0].append(shared)
        with self.assertRaises(ValueError):
            check_ownership(prompts, tables)

    def test_stream_clock_and_truncation(self):
        def out(i, tokens, done):
            return Obj(request_id=i, outputs=[Obj(token_ids=tokens)],
                       num_cached_tokens=0, finished=done)
        def run(first):
            frames = iter([[out("a", first, False)], [out("b", [2], False)],
                           [out("a", [1, 3], True), out("b", [2, 4], True)]])
            engine = Obj(add_request=lambda *a: None, step=lambda: next(frames),
                         has_unfinished_requests=iter([True] * 3 + [False]).__next__)
            pool = Obj(num_gpu_blocks=11, get_num_free_blocks=lambda: 7)
            with patch("measure.perf_counter_ns", side_effect=[10, 11, 12, 14, 17, 24]):
                return timed_batch(engine, pool, ["a", "b"], [0, 0], Obj(max_tokens=2))
        r = run([1])
        self.assertEqual((r["batch_ns"], r["batch_first_ns"]), (14, 4))
        self.assertEqual([s["ttft_ns"] for s in r["streams"]], [3, 5])
        self.assertEqual(r["active_blocks_sampled_peak"], 3)
        self.assertEqual(r["decode_mtok_s"], 2 * 10**12 // 10)
        with self.assertRaises(RuntimeError):
            run([1, 3])

    def test_per_rank_storage(self):
        def storage(ptr):
            return Obj(nbytes=lambda: 64, data_ptr=lambda: ptr)
        def view(ptr):
            return Obj(device=0, dtype="fixture", shape=(16,), stride=lambda: (1,),
                       storage_offset=lambda: 0, untyped_storage=lambda: storage(ptr))
        props = Obj(name="NVIDIA GeForce RTX 5090", total_memory=32 * 2**30,
                    major=12, minor=0, uuid="fixture")
        cuda = Obj(synchronize=lambda d: None, get_device_properties=lambda d: props,
                   mem_get_info=lambda d: (300, 500), memory_allocated=lambda d: 170,
                   memory_reserved=lambda d: 190, max_memory_allocated=lambda d: 175,
                   max_memory_reserved=lambda d: 195)
        runner = Obj(kv_caches=[view(1), view(1), view(2)], attn_groups=[[Obj(backend=Obj)]],
                     get_model=lambda: Obj(modules=lambda: []),
                     kv_cache_config=Obj(num_blocks=8, kv_cache_tensors=[
                         Obj(size=128, host_resident=False), Obj(size=32, host_resident=True)]),
                     model_config=Obj(quantization="fixture", hf_config=Obj(architectures=["test"])))
        with patch.dict("sys.modules", {"torch": Obj(cuda=cuda)}):
            sample = worker_memory(Obj(device=0, model_runner=runner, rank=1), False)
        self.assertEqual((sample["kv_storage_count"], sample["kv_storage_bytes"]), (2, 128))
        self.assertEqual((sample["kv_planned_bytes"], sample["device_used_bytes"]), (128, 200))

    def test_pairing(self):
        jobs = plan(8, 31)
        self.assertEqual(jobs, plan(8, 31))
        self.assertEqual(sum(j["arms"][0] == "native" for j in jobs), 4)
        self.assertTrue(all(set(j["cases"]) == set(CASES) for j in jobs))
        self.assertIsNone(paired([1])["median_ci95"])
        r = paired(list(range(1, 9)))
        self.assertEqual((r["median_ci95"], r["sign_p_fraction"]), ([1, 8], [2, 256]))
        self.assertEqual(paired([0, 0])["sign_p_fraction"], [1, 1])

    def test_profile_rejection(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                check_snapshot(Path(d), "v2lite")
            with self.assertRaises(ValueError):
                check_offload("flash1214", None)
            f = Path(d) / "unsafe.json"
            save(f, {"offload_backend": "uva", "cpu_offload_gb": 1, "dtype": "override"})
            with self.assertRaises(ValueError):
                check_offload("flash1214", f)

    def test_report_and_mismatch(self):
        # Fabricated metadata is held only inside this test's temporary directory.
        jobs = plan(1, 7)
        meta = {"jobs": jobs}
        devices = [dict.fromkeys(HARDWARE, 1) | {"rank": i, "device_used_bytes": 1,
                   "torch_peak_allocated_bytes": 1, "torch_peak_reserved_bytes": 1}
                   for i in (0, 1)]
        for wrong in (False, True):
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                path = Path(tmp)
                save(path / "manifest.json", meta)
                checks = {}
                for arm in ("native", "retained"):
                    changed = wrong and arm == "retained"
                    row = dict(ids=[int(changed)] * OUTPUT, cached=0, ttft_ns=1,
                               request_ns=2, prompt_digest="a", max_eligible_tokens=0)
                    item = dict(gpu_before=devices, gpu_after=devices, history_digest="b",
                                seed_count=1, policy=dict(touches=1, rotations=1),
                                streams=[row] * WIDTH, batch_ns=3, batch_first_ns=1,
                                decode_mtok_s=1, end_to_end_mtok_s=2, active_blocks_sampled_peak=1,
                                setup_ns=1, cached_blocks_before=1, cached_blocks_after=1,
                                distinct_continuations=1)
                    cases = jobs[0]["cases"]
                    run = dict(arm=arm, manifest=digest(meta), pair=0, devices=devices, cases=cases,
                               records=[dict(item, case=n) for n in cases], startup_ns=1,
                               isolated={"a": [0] * OUTPUT})
                    filename = "00-" + arm + ".json"
                    checks[filename] = digest(run)
                    save(path / filename, run)
                save(path / "checksums.json", checks)
                if wrong:
                    with self.assertRaises(RuntimeError):
                        load_and_compare(path)
                else:
                    self.assertEqual(len(load_and_compare(path)["cases"]), 12)
                    self.assertEqual(len((path / "requests.csv").read_text().splitlines()), 97)
                    (path / "00-retained.json").write_text("{}")
                    with self.assertRaises(ValueError):
                        load_and_compare(path)


if __name__ == "__main__":
    unittest.main()
