"""A single second chance for full pages that native APC has actually reused."""


class PrefixRetention:
    """One local GPU pool. All content, matches and ownership remain with vLLM."""

    def __init__(self, pool, block_sizes):
        if not pool.enable_caching or getattr(pool, "_thales_retention", None):
            raise ValueError("one retention policy per APC-enabled pool")
        if not block_sizes or any(type(n) is not int or n <= 0 for n in block_sizes):
            raise ValueError("invalid KV cache group sizes")
        self.pool = pool
        self.sizes = tuple(block_sizes)
        self.hot = {}
        self.touches = self.concurrent = self.rotations = 0
        self._touch = pool.touch
        self._allocate = pool.get_new_blocks
        self._reset = pool.reset_prefix_cache
        # Instance hooks only. The coordinator and group managers hold this pool.
        pool._thales_retention = self
        pool.touch = self.touch
        pool.get_new_blocks = self.allocate
        pool.reset_prefix_cache = self.reset

    def _full(self, block):
        key = block.block_hash
        end = block.block_hash_num_tokens
        if key is None or end is None or end <= 0 or block.is_null:
            return False
        group = int.from_bytes(key[-4:], "big")
        return group < len(self.sizes) and end % self.sizes[group] == 0

    def touch(self, blocks):
        self._touch(blocks)
        for block in blocks:
            if self._full(block) and block.pool is self.pool._weak_self:
                # The native ref count has already increased, including on a
                # same-step hit. Only an idle, materialized page can rotate.
                self.touches += 1
                self.concurrent += int(block.ref_cnt > 1)
                self.hot[block.block_id] = block.block_hash

    def _protect(self, count):
        pool = self.pool
        q = pool.free_block_queue
        spare = q.num_free_blocks - count
        if (count <= 0 or spare <= 0 or not self.hot or pool._reuse_watchers
                or q._cached_head is None):
            return
        # Keep vLLM's uncached and explicit evict-first tiers ahead of LRU.
        # Examine at most 'count + 256' nodes, never wrap around the queue.
        page = q.fake_free_list_head.next_free_block
        cached = False
        ordinary = 0
        candidates = []
        for _ in range(count + min(spare, 256)):
            if page is q.fake_free_list_tail:
                break
            cached |= page is q._cached_head
            if (cached and page.ref_cnt == 0 and self._full(page)
                    and self.hot.get(page.block_id) == page.block_hash
                    and not pool.is_block_unmaterialized(page)
                    and pool.cached_block_hash_to_block.contain(
                        page.block_hash, page.block_id)):
                candidates.append(page)
            else:
                ordinary += 1
                if ordinary == count:
                    break
            page = page.next_free_block
        # If there are too few ordinary victims, leave the oldest hot pages
        # in place as well. A scan composed entirely of hot pages is a no-op.
        if not ordinary:
            return
        for block in candidates[count - ordinary:]:
            q.remove(block)
            q.append(block)
            del self.hot[block.block_id]
            self.rotations += 1

    def allocate(self, num_blocks):
        self._protect(num_blocks)
        blocks = self._allocate(num_blocks)
        for block in blocks:
            self.hot.pop(block.block_id, None)
        return blocks

    def reset(self):
        ok = self._reset()
        if ok:
            self.hot.clear()
        return ok
