"""Load only pinned CPU metadata methods for a machine without the vLLM runtime."""
import __future__
import ast
from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
import pickle
from types import SimpleNamespace
import weakref

from thales_prefix.pins import LOCK


def extract(root):
    # No model imports, tensors, device work or simulated attention.
    ns = dict(dataclass=dataclass, field=field, gc_untrack=lambda x: x,
              MEDIUM_GPU="GPU", logger=logging.getLogger("vllm.v1.core.block_pool"),
              weakref=weakref, hashlib=hashlib, pickle=pickle,
              BlockHash=bytes, BlockHashWithGroupId=bytes, NONE_HASH=bytes(32))
    wanted = {
        "utils/hashing.py": {"sha256"},
        "v1/core/kv_cache_utils.py": {
            "KVCacheBlock", "FreeKVCacheBlockQueue", "make_block_hash_with_group_id",
            "get_group_id", "hash_block_tokens", "resolve_block_hashes",
            "_gen_mm_extra_hash_keys", "_gen_lora_extra_hash_keys",
            "_gen_prompt_embeds_extra_hash_keys", "generate_block_hash_extra_keys",
        },
        "v1/core/block_pool.py": {"BlockHashToBlockMap", "BlockPool"},
        "v1/core/single_type_kv_cache_manager.py": {"_apply_cow"},
    }
    for path, names in wanted.items():
        raw = (Path(root) / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != LOCK["sha256"][path]:
            raise RuntimeError(f"unrecognized vLLM source {path}")
        tree = ast.parse(raw, path)
        nodes = tree.body
        if "_apply_cow" in names:
            nodes = next(n.body for n in nodes
                         if getattr(n, "name", "") == "SingleTypeKVCacheManager")
        tree.body = [n for n in nodes if getattr(n, "name", "") in names]
        if {n.name for n in tree.body} != names:
            raise RuntimeError(f"missing definitions in {path}")
        for node in tree.body:
            if node.name == "BlockPool":
                node.body = [n for n in node.body if getattr(n, "name", "") != "get_usage"]
        exec(compile(tree, path, "exec", flags=__future__.annotations.compiler_flag), ns)
    return SimpleNamespace(**ns)
