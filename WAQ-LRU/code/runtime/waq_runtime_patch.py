"""Runtime hard-quota patch for vLLM's v1 KV block pool.

The patch is intentionally narrow: it replaces the single free/eviction queue
with one native queue per workflow and routes allocation using Request.cache_salt.
All hash lookup, ref-counting, cache insertion and model execution remain vLLM's
own implementation.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

LOG = logging.getLogger("waq_lru")
SALT_PREFIX = "waq"


def parse_workflow_quotas(value: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for raw_item in value.split(","):
        item = raw_item.strip()
        if not item:
            continue
        try:
            workflow_id, raw_quota = item.split(":", 1)
            quota = int(raw_quota)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "VLLM_WAQ_QUOTAS must look like 'w1:450,w2:1824'"
            ) from exc
        workflow_id = workflow_id.strip()
        if not workflow_id or "|" in workflow_id or workflow_id in quotas:
            raise ValueError(f"Invalid or duplicate workflow id: {workflow_id!r}")
        if quota <= 0:
            raise ValueError(f"Quota for {workflow_id!r} must be positive")
        quotas[workflow_id] = quota
    if len(quotas) < 2:
        raise ValueError("WAQ-LRU needs at least two workflow quotas")
    return quotas


def workflow_from_cache_salt(cache_salt: str | None) -> str:
    if not cache_salt:
        raise ValueError("WAQ-LRU request is missing cache_salt")
    parts = cache_salt.split("|", 2)
    if len(parts) != 3 or parts[0] != SALT_PREFIX or not parts[1] or not parts[2]:
        raise ValueError(
            "WAQ-LRU cache_salt must be 'waq|<workflow_id>|<conversation_id>'"
        )
    return parts[1]


def make_cache_salt(workflow_id: str, conversation_id: str) -> str:
    if not workflow_id or "|" in workflow_id:
        raise ValueError("workflow_id must be non-empty and cannot contain '|'")
    if not conversation_id or "|" in conversation_id:
        raise ValueError("conversation_id must be non-empty and cannot contain '|'")
    return f"{SALT_PREFIX}|{workflow_id}|{conversation_id}"


def _new_native_queue(queue_cls: type, blocks: list[Any], policy: str | None) -> Any:
    if policy is not None:
        try:
            return queue_cls(blocks, policy=policy)
        except TypeError:
            pass
    return queue_cls(blocks)


class WorkflowPartitionedFreeQueue:
    """Facade over independent native free queues with static block ownership."""

    def __init__(
        self,
        blocks: list[Any],
        quotas: dict[str, int],
        queue_cls: type,
        policy: str | None = None,
    ) -> None:
        if sum(quotas.values()) != len(blocks):
            raise ValueError(
                f"WAQ quotas sum to {sum(quotas.values())}, but the pool has "
                f"{len(blocks)} allocatable blocks"
            )
        self.blocks = blocks
        self.quotas = dict(quotas)
        self.active_workflow: str | None = None
        self._owner_by_block_id: dict[int, str] = {}
        self._queues: dict[str, Any] = {}

        cursor = 0
        for workflow_id, quota in self.quotas.items():
            owned = blocks[cursor : cursor + quota]
            cursor += quota
            for block in owned:
                block.prev_free_block = None
                block.next_free_block = None
                self._owner_by_block_id[block.block_id] = workflow_id
            self._queues[workflow_id] = _new_native_queue(
                queue_cls, owned, policy
            )

    @property
    def num_free_blocks(self) -> int:
        return sum(queue.num_free_blocks for queue in self._queues.values())

    def num_free_blocks_for(self, workflow_id: str) -> int:
        try:
            return self._queues[workflow_id].num_free_blocks
        except KeyError as exc:
            raise ValueError(f"Unknown WAQ workflow: {workflow_id!r}") from exc

    def owner_of(self, block: Any) -> str:
        try:
            return self._owner_by_block_id[block.block_id]
        except KeyError as exc:
            raise ValueError(f"Block {block.block_id} has no WAQ owner") from exc

    def _active_queue(self) -> Any:
        if self.active_workflow is None:
            raise RuntimeError("WAQ allocation attempted without an active workflow")
        try:
            return self._queues[self.active_workflow]
        except KeyError as exc:
            raise ValueError(
                f"Unknown WAQ workflow: {self.active_workflow!r}"
            ) from exc

    def popleft(self) -> Any:
        return self._active_queue().popleft()

    def popleft_n(self, n: int) -> list[Any]:
        return self._active_queue().popleft_n(n)

    def remove(self, block: Any) -> None:
        self._queues[self.owner_of(block)].remove(block)

    def append(self, block: Any) -> None:
        self._queues[self.owner_of(block)].append(block)

    def append_n(self, blocks: list[Any]) -> None:
        grouped: dict[str, list[Any]] = defaultdict(list)
        for block in blocks:
            grouped[self.owner_of(block)].append(block)
        for workflow_id, owned in grouped.items():
            self._queues[workflow_id].append_n(owned)

    def on_cache_hit(self, block: Any) -> None:
        self._queues[self.owner_of(block)].on_cache_hit(block)

    def on_cache_eviction(self, block: Any) -> None:
        self._queues[self.owner_of(block)].on_cache_eviction(block)

    def on_cache_reset(self, block: Any) -> None:
        # vLLM resets every physical block, including its reserved null block.
        # That sentinel deliberately has no workflow owner or eviction queue.
        if getattr(block, "is_null", False):
            return
        self._queues[self.owner_of(block)].on_cache_reset(block)

    def get_all_free_blocks(self) -> list[Any]:
        result: list[Any] = []
        for queue in self._queues.values():
            result.extend(queue.get_all_free_blocks())
        return result


_INSTALLED = False


def install() -> bool:
    """Install WAQ when VLLM_WAQ_QUOTAS is set; return whether it is active."""
    global _INSTALLED
    quota_spec = os.getenv("VLLM_WAQ_QUOTAS", "").strip()
    if not quota_spec:
        return False
    if _INSTALLED:
        return True

    quotas = parse_workflow_quotas(quota_spec)
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    original_pool_init = BlockPool.__init__
    original_get_num_free_blocks = BlockPool.get_num_free_blocks
    original_allocate_slots = KVCacheManager.allocate_slots

    def patched_pool_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_pool_init(self, *args, **kwargs)
        usable = [block for block in self.blocks if not block.is_null]
        policy = getattr(self, "eviction_policy", None)
        router = WorkflowPartitionedFreeQueue(
            usable, quotas, FreeKVCacheBlockQueue, policy=policy
        )
        self.free_block_queue = router
        self._waq_router = router
        LOG.warning(
            "WAQ-LRU active: allocatable_blocks=%d quotas=%s policy=%s",
            len(usable),
            quotas,
            policy or "native-near-lru",
        )

    def patched_get_num_free_blocks(self: Any) -> int:
        router = getattr(self, "_waq_router", None)
        if router is not None and router.active_workflow is not None:
            return router.num_free_blocks_for(router.active_workflow)
        return original_get_num_free_blocks(self)

    def patched_allocate_slots(
        self: Any, request: Any, *args: Any, **kwargs: Any
    ) -> Any:
        router = getattr(self.block_pool, "_waq_router", None)
        if router is None:
            return original_allocate_slots(self, request, *args, **kwargs)
        workflow_id = workflow_from_cache_salt(request.cache_salt)
        if workflow_id not in router.quotas:
            raise ValueError(
                f"Request workflow {workflow_id!r} is absent from WAQ quotas "
                f"{tuple(router.quotas)}"
            )
        if router.active_workflow is not None:
            raise RuntimeError("Nested WAQ allocation context")
        router.active_workflow = workflow_id
        try:
            return original_allocate_slots(self, request, *args, **kwargs)
        finally:
            router.active_workflow = None

    BlockPool.__init__ = patched_pool_init
    BlockPool.get_num_free_blocks = patched_get_num_free_blocks
    KVCacheManager.allocate_slots = patched_allocate_slots
    _INSTALLED = True
    return True
