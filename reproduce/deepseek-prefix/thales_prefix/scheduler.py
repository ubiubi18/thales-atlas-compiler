"""Load with --scheduler-cls thales_prefix.scheduler.SharedPrefixScheduler."""
from .pins import verify_engine
from .policy import PrefixRetention

verify_engine()

from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402


class SharedPrefixScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.scheduler_config.async_scheduling:
            raise ValueError("use --no-async-scheduling in both arms")
        if self.cache_aware_window or self.kv_cache_manager.watermark_blocks:
            raise ValueError("use the default zero admission window and watermark")
        if self.cache_config.prefix_caching_hash_algo != "sha256":
            raise ValueError("require --prefix-caching-hash-algo sha256")
        if (self.connector is not None or self.ec_connector is not None
                or self.kv_cache_config.hisparse_host_num_blocks is not None):
            raise ValueError("this policy requires one local GPU block pool")
        self.retention = PrefixRetention(
            self.kv_cache_manager.block_pool,
            [group.block_size for group in self.kv_cache_config.kv_cache_groups],
        )
