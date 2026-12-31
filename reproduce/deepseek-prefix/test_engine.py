"""Exercise the allocator from a pinned source tree or the actual vLLM package."""
import argparse
from pathlib import Path
from random import Random
from types import SimpleNamespace as Obj
import unittest

from thales_prefix.policy import PrefixRetention


def installed():
    from thales_prefix.pins import verify_engine
    verify_engine()
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils as kv
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
    from thales_prefix.scheduler import SharedPrefixScheduler
    kv.init_none_hash(sha256)
    print("scheduler import", SharedPrefixScheduler.__name__)
    return Obj(BlockPool=BlockPool, sha256=sha256,
               generate_block_hash_extra_keys=kv.generate_block_hash_extra_keys,
               hash_block_tokens=kv.hash_block_tokens,
               _apply_cow=SingleTypeKVCacheManager._apply_cow)


def hashes(tokens, salt="A", adapter=None):
    req = Obj(mm_features=[], prompt_embeds=None, lora_request=adapter, cache_salt=salt)
    keys = []
    for pos in range(0, len(tokens) - 3, 4):
        extra, _ = api.generate_block_hash_extra_keys(req, pos, pos + 4, 0)
        keys.append(api.hash_block_tokens(api.sha256, keys[-1] if keys else None,
                                          tokens[pos:pos + 4], extra))
    return keys


def store(pool, keys, group=0, ready=True):
    blocks = pool.get_new_blocks(len(keys))
    pool.cache_full_blocks(Obj(block_hashes=keys), blocks, 0, len(keys), 4, group,
                           materialized=ready)
    return blocks


class Allocator(unittest.TestCase):
    def assert_pool(self, pool):
        free = pool.free_block_queue.get_all_free_blocks()
        ids = {b.block_id for b in free}
        self.assertEqual(len(free), pool.get_num_free_blocks())
        self.assertEqual(len(ids), len(free))
        for b in pool.blocks:
            self.assertGreaterEqual(b.ref_cnt, 0)
            self.assertEqual(b.block_id in ids, b.ref_cnt == 0 and not b.is_null)
            if b.block_hash is not None:
                self.assertTrue(pool.cached_block_hash_to_block.contain(b.block_hash, b.block_id))
        for a, b in zip(free, free[1:]):
            self.assertIs(a.next_free_block, b)
            self.assertIs(b.prev_free_block, a)

    def test_native_vs_retention(self):
        for enabled in (False, True):
            pool = api.BlockPool(9, True, 4)
            if enabled:
                policy = PrefixRetention(pool, [4])
            prefix = hashes(list(range(12)))
            pages = store(pool, prefix)
            pool.touch(pages)
            pool.free_blocks(reversed(pages))
            self.assertTrue(all(b.ref_cnt == 1 for b in pages))
            pool.free_blocks(reversed(pages))
            pool.free_blocks(store(pool, hashes(list(range(20, 40)))))
            # An unrelated allocation at capacity exercises eviction.
            pool.get_new_blocks(3)
            hits = sum(pool.get_cached_block(key, [0]) is not None for key in prefix)
            self.assertEqual(hits, 3 if enabled else 0)
            if enabled:
                self.assertEqual((policy.touches, policy.concurrent, policy.rotations), (3, 3, 3))
                self.assertFalse(policy.hot)
                pool.get_new_blocks(5)
                self.assertFalse(any(pool.get_cached_block(k, [0]) for k in prefix))
            self.assert_pool(pool)

    def test_identity_groups_and_tails(self):
        pool = api.BlockPool(18, True, 4)
        PrefixRetention(pool, [4, 4])
        tokens = list(range(12))
        keys = hashes(tokens)
        first = store(pool, keys, ready=False)
        self.assertIsNone(pool.get_cached_block(keys[0], [0, 1]))
        second = store(pool, keys, group=1)
        self.assertEqual(pool.get_cached_block(keys[0], [0, 1]), [first[0], second[0]])
        self.assertIsNone(pool.get_cached_block(keys[0], [2]))
        pool.new_step_starts()
        for other in (hashes(tokens, "B"), hashes(tokens, adapter=Obj(lora_name="x", lora_path="a")),
                      hashes([42] + tokens), hashes([101] + tokens[1:])):
            self.assertFalse(any(pool.get_cached_block(k, [0]) for k in other))
        branch = hashes(tokens[:8] + [4] * 4)
        self.assertEqual(branch[:2], keys[:2])
        self.assertIsNone(pool.get_cached_block(branch[2], [0]))
        pool.touch(first[:2])
        left, right = pool.get_new_blocks(2)
        self.assertIsNot(left, right)
        self.assertTrue(pool.is_block_writable(left) and pool.is_block_writable(right))
        self.assertFalse(pool.is_block_writable(first[0]))
        self.assert_pool(pool)

    def test_native_copy_on_write(self):
        pool = api.BlockPool(6, True, 4)
        policy = PrefixRetention(pool, [4])
        src, dst = pool.get_new_blocks(2)
        pool._insert_block_hash(hashes([1, 2, 3, 4])[0] + bytes(4), src, num_tokens=3)
        pool.touch([src, pool.null_block])
        self.assertFalse(policy.hot)
        state = Obj(block_pool=pool, req_to_blocks={"branch": [src]}, _pending_cow_copies=[])
        pool._unmaterialized_block_ids.add(src.block_id)
        with self.assertRaises(AssertionError):
            api._apply_cow(state, "branch", 0, src, dst)
        pool.new_step_starts()
        api._apply_cow(state, "branch", 0, src, dst)
        self.assertEqual(state._pending_cow_copies, [(src, dst)])
        self.assertIs(state.req_to_blocks["branch"][0], dst)
        self.assertEqual((src.ref_cnt, dst.ref_cnt), (2, 2))
        pool.free_blocks([src, dst])
        self.assertFalse(pool.is_block_writable(src))
        self.assertTrue(pool.is_block_writable(dst))
        self.assert_pool(pool)

    def test_safety_and_reset(self):
        p = api.BlockPool(5, True, 4)
        policy = PrefixRetention(p, [4])
        with self.assertRaises(ValueError):
            PrefixRetention(p, [4])
        hot = store(p, hashes(list(range(4))), ready=False)
        p.touch(hot)
        with self.assertLogs("vllm.v1.core.block_pool", level="WARNING"):
            self.assertFalse(p.reset_prefix_cache())
        self.assertTrue(policy.hot)
        p.free_blocks(hot * 2)
        p.free_blocks(store(p, hashes(list(range(4, 16)))))
        with self.assertRaises(ValueError):
            p.get_new_blocks(5)
        self.assertIs(p.get_new_blocks(1)[0], hot[0])  # unmaterialized
        self.assertFalse(policy.hot)
        p.free_blocks(hot)
        self.assertTrue(p.reset_prefix_cache())
        self.assertFalse(any(b.block_hash for b in p.blocks))
        self.assert_pool(p)

    def test_group_alignment_and_recycled_ids(self):
        p = api.BlockPool(4, True, 4)
        policy = PrefixRetention(p, [4, 8])
        a, b, c = p.get_new_blocks(3)
        key = hashes([1, 2, 3, 4])[0]
        p._insert_block_hash(key + bytes(4), a, num_tokens=4)
        p._insert_block_hash(key + (1).to_bytes(4, "big"), b, num_tokens=4)
        p._insert_block_hash(key + (1).to_bytes(4, "big"), c, num_tokens=8)
        p.touch([a, b, c])
        self.assertEqual(set(policy.hot), {a.block_id, c.block_id})
        p.free_blocks([a, b, c] * 2)
        self.assertIs(p.get_new_blocks(1)[0], b)
        self.assertFalse(b.block_hash)
        self.assertEqual(policy.rotations, 1)
        self.assert_pool(p)

    def test_priority_watchers_and_capacity(self):
        p = api.BlockPool(6, True, 4)
        policy = PrefixRetention(p, [4])
        hot, other, watcher, urgent, spare = store(p, hashes(list(range(20))))
        p.touch([hot, urgent])
        p.free_blocks([hot, hot, other, spare])
        p.free_blocks([urgent, urgent], evict_first=True)
        self.assertIs(p.get_new_blocks(1)[0], urgent)
        seen = []
        p.unpin_blocks([watcher], lambda b: seen.append(b.block_id))
        self.assertIs(p.get_new_blocks(1)[0], hot)
        self.assertEqual(policy.rotations, 0)
        p.get_new_blocks(3)
        self.assertEqual(seen, [watcher.block_id])
        self.assert_pool(p)

    def test_random_lifetimes(self):
        p = api.BlockPool(33, True, 4)
        policy = PrefixRetention(p, [4])
        rng = Random(31)
        for step in range(600):
            p.new_step_starts()
            key = hashes([rng.randrange(16), 1, 2, 3])[0]
            hit = p.get_cached_block(key, [0])
            if hit:
                p.touch(hit)
                p.free_blocks(hit)
            fresh = store(p, hashes([step + 100] * (4 * rng.randrange(1, 9))))
            for _ in range(rng.randrange(4)):
                p.touch(fresh)
                p.free_blocks(fresh)
            p.free_blocks(reversed(fresh))
            self.assertLessEqual(len(policy.hot), 32)
            self.assert_pool(p)
        self.assertGreater(policy.rotations, 0)
        self.assertTrue(p.reset_prefix_cache())
        self.assertFalse(policy.hot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="directory containing vllm/")
    args = parser.parse_args()
    if args.source:
        from source_probe import extract
        api = extract(args.source / "vllm")
        print("pinned source projection, CPU only")
    else:
        api = installed()
    unittest.main(argv=["test_engine.py"])
