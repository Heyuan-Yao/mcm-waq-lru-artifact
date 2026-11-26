import collections
import json
import os
import time


def install():
    from waq_runtime_patch import install as install_policy
    install_policy()
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    old_init = BlockPool.__init__
    old_allocate = KVCacheManager.allocate_slots

    def init(self, *args, **kwargs):
        old_init(self, *args, **kwargs)
        assert len(self.blocks) == 4608, f'Unexpected physical blocks: {len(self.blocks)}'
        assert sum(not b.is_null for b in self.blocks) == 4607
        self._waq32_failures = collections.Counter()
        self._waq32_last = 0
        self._waq32_file = open(os.environ['WAQ32_POOL_TRACE'].format(pid=os.getpid()),
                                'a', buffering=1)
        self._waq32_file.write(json.dumps(dict(event='pool_init', physical=4608,
            allocatable=4607, quotas=os.getenv('VLLM_WAQ_QUOTAS',''),
            timestamp=time.time()))+'\n')

    def allocate(self, request, *args, **kwargs):
        result = old_allocate(self, request, *args, **kwargs)
        pool = self.block_pool
        salt = getattr(request, 'cache_salt', '') or ''
        workflow = salt.split('|')[1] if salt.startswith('waq|') else 'unknown'
        if result is None:
            pool._waq32_failures[workflow] += 1
        now = time.monotonic()
        if now-pool._waq32_last > 2:
            pool._waq32_last = now
            router = getattr(pool, '_waq_router', None)
            active = collections.Counter()
            for block in pool.blocks:
                if not block.is_null and block.ref_cnt > 0:
                    active[router.owner_of(block) if router else 'pooled'] += 1
            pool._waq32_file.write(json.dumps(dict(event='allocation_snapshot',
                timestamp=time.time(), request_id=request.request_id,
                workflow=workflow, allocation_failed=result is None,
                cumulative_allocation_failures=dict(pool._waq32_failures),
                active_or_pinned_blocks=dict(active),
                free_or_evictable_blocks=({w:router.num_free_blocks_for(w)
                    for w in router.quotas} if router else {'pooled':pool.get_num_free_blocks()})))+'\n')
        return result
    BlockPool.__init__ = init
    KVCacheManager.allocate_slots = allocate
