from __future__ import annotations

from dataclasses import dataclass

import pytest

from waq_runtime_patch import (
    WorkflowPartitionedFreeQueue,
    make_cache_salt,
    parse_workflow_quotas,
    workflow_from_cache_salt,
)


@dataclass
class Block:
    block_id: int
    prev_free_block: object | None = None
    next_free_block: object | None = None


class TinyQueue:
    def __init__(self, blocks, policy=None):
        self.items = list(blocks)
        self.events = []

    @property
    def num_free_blocks(self):
        return len(self.items)

    def popleft(self):
        return self.items.pop(0)

    def popleft_n(self, n):
        result, self.items = self.items[:n], self.items[n:]
        return result

    def remove(self, block):
        self.items.remove(block)

    def append(self, block):
        self.items.append(block)

    def append_n(self, blocks):
        self.items.extend(blocks)

    def get_all_free_blocks(self):
        return list(self.items)

    def on_cache_hit(self, block):
        self.events.append(("hit", block.block_id))

    def on_cache_eviction(self, block):
        self.events.append(("eviction", block.block_id))

    def on_cache_reset(self, block):
        self.events.append(("reset", block.block_id))


def test_salt_round_trip():
    salt = make_cache_salt("legal", "conversation-17")
    assert salt == "waq|legal|conversation-17"
    assert workflow_from_cache_salt(salt) == "legal"


@pytest.mark.parametrize("value", ["", "w1:2", "w1:0,w2:2", "w1:x,w2:2"])
def test_bad_quotas(value):
    with pytest.raises(ValueError):
        parse_workflow_quotas(value)


def test_hard_partition_never_borrows():
    blocks = [Block(i) for i in range(5)]
    router = WorkflowPartitionedFreeQueue(
        blocks, {"w1": 2, "w2": 3}, TinyQueue
    )
    router.active_workflow = "w1"
    assert [block.block_id for block in router.popleft_n(2)] == [0, 1]
    assert router.num_free_blocks_for("w1") == 0
    assert router.num_free_blocks_for("w2") == 3
    with pytest.raises(IndexError):
        router.popleft()


def test_free_returns_to_static_owner():
    blocks = [Block(i) for i in range(4)]
    router = WorkflowPartitionedFreeQueue(
        blocks, {"w1": 2, "w2": 2}, TinyQueue
    )
    router.active_workflow = "w1"
    allocated = router.popleft_n(2)
    router.active_workflow = "w2"
    router.append_n(allocated)
    assert router.num_free_blocks_for("w1") == 2
    assert router.num_free_blocks_for("w2") == 2


def test_cache_lifecycle_events_route_to_static_owner():
    blocks = [Block(i) for i in range(4)]
    router = WorkflowPartitionedFreeQueue(
        blocks, {"w1": 2, "w2": 2}, TinyQueue
    )
    router.on_cache_hit(blocks[2])
    router.on_cache_eviction(blocks[0])
    router.on_cache_reset(blocks[3])
    assert router._queues["w1"].events == [("eviction", 0)]
    assert router._queues["w2"].events == [("hit", 2), ("reset", 3)]


def test_cache_reset_skips_reserved_null_block_only():
    blocks = [Block(i) for i in range(1, 5)]
    router = WorkflowPartitionedFreeQueue(blocks, {"w1": 2, "w2": 2}, TinyQueue)
    sentinel = Block(0)
    sentinel.is_null = True
    router.on_cache_reset(sentinel)
    for block in blocks:
        router.on_cache_reset(block)
    assert router.num_free_blocks == 4
    assert router._queues["w1"].events == [("reset", 1), ("reset", 2)]
    assert router._queues["w2"].events == [("reset", 3), ("reset", 4)]
    with pytest.raises(ValueError):
        router.on_cache_reset(Block(99))
