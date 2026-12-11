# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from vllm.distributed.kv_events import KVCacheEvent
from vllm.v1.core.block_pool import BlockPool

if TYPE_CHECKING:
    from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator


class SharedEventQueueBlockPool(BlockPool):
    """A pool that publishes into another pool's live KV event queue.

    The owner rebinds its queue on every drain, so this reads it through the
    owner rather than holding a reference.
    """

    def __init__(self, *args, event_owner: BlockPool, **kwargs) -> None:
        self._event_owner = event_owner
        super().__init__(*args, **kwargs)

    @property
    def kv_event_queue(self) -> list[KVCacheEvent]:
        return self._event_owner.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        # ``BlockPool.__init__`` seeds an empty queue and ``take_events``
        # swaps in a fresh one; both belong to the owner, which drains it.
        assert not events


class _HostWait(NamedTuple):
    order: tuple[bool, int, float]
    required: int


class LeasedHostBlockPool(SharedEventQueueBlockPool):
    """Local APC with stable, node-wide IDs and exclusive leases on Host pages."""

    def __init__(self, *args, allocator: "SharedHostBlockAllocator", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.allocator = allocator
        # Keep the dense ID -> descriptor map, including the reserved null page.
        # Only pages granted by the node allocator may enter our free queue.
        self.free_block_queue.popleft_n(self.get_num_free_blocks())
        self.num_gpu_blocks = 1  # local leased capacity, including null
        self._retired: set[int] = set()
        self._full_requirement = 0
        self._step_requirement = 0
        self._waiters: dict[str, _HostWait] = {}
        self._seen_waiters: set[str] = set()
        self._prioritize = False
        self.host_wait_owner: str | None = None
        self.last_host_waiter: str | None = None

    def begin_scheduling(self, *, prioritize: bool) -> None:
        self._prioritize = prioritize
        # A waiter skipped for a full pass (e.g. by a device or connector gate)
        # must not hold up requests that can actually use a grant.
        if self._waiters:
            expired = self._waiters.keys() - self._seen_waiters
            for request_id in expired:
                del self._waiters[request_id]
            if self.host_wait_owner in expired:
                self._publish_next_waiter()
            self._seen_waiters.clear()

    def _publish_next_waiter(self) -> None:
        owner = min(self._waiters, key=lambda r: self._waiters[r].order, default=None)
        self.host_wait_owner = owner
        if owner is None:
            self.allocator.clear_demand()
        else:
            missing = max(0, self._waiters[owner].required - self.get_num_free_blocks())
            self.allocator.publish_demand(missing)

    def record_requirement(self, required: int, *, full_sequence: bool) -> None:
        if full_sequence:
            self._full_requirement = required
        else:
            self._step_requirement = required

    def reserve_for_step(
        self,
        request_id: str,
        full_sequence_must_fit: bool,
        *,
        running: bool,
        priority: int,
        arrival_time: float,
    ) -> list[int] | None:
        """Return newly granted IDs, or None without changing any local bindings."""
        required = self._step_requirement
        if full_sequence_must_fit:
            required = max(required, self._full_requirement)
        missing = required - self.get_num_free_blocks()
        if missing <= 0:
            return []
        if required > len(self.blocks) - 1:
            self.clear_demand(request_id)
            return None
        order = (
            not running,
            priority if self._prioritize else 0,
            arrival_time if self._prioritize else 0.0,
        )
        owner = self.host_wait_owner
        if owner is not None:
            self._waiters[request_id] = _HostWait(order, required)
            self._seen_waiters.add(request_id)
            if owner != request_id and self._waiters[owner].order <= order:
                self.last_host_waiter = request_id
                return None
            self.host_wait_owner = request_id

        # Only the selected request may overwrite or clear this DP's demand.
        grant = self.allocator.acquire(missing, max(missing, 16))
        if not grant:
            if owner is None:
                self._waiters[request_id] = _HostWait(order, required)
                self._seen_waiters.add(request_id)
                self.host_wait_owner = request_id
            self.last_host_waiter = request_id
            return None
        self.free_block_queue.prepend_n([self.blocks[i] for i in grant])
        self.num_gpu_blocks += len(grant)
        return grant

    def cancel_unused_grant(self, grant: list[int]) -> None:
        """Roll back fresh pages when the device admission gate refuses the step."""
        for i in grant:
            self.free_block_queue.remove(self.blocks[i])
        self.allocator.release(grant)
        self.num_gpu_blocks -= len(grant)

    def reclamation_target(self) -> int:
        return self.allocator.reclamation_target()

    def retire_free_blocks(self, count: int, *, keep_free: int = 0) -> list[int]:
        """Remove reclaimable local bindings before fencing outstanding readers."""
        if count < 0 or keep_free < 0:
            raise ValueError("Host page counts must be non-negative")
        count = min(count, max(0, self.get_num_free_blocks() - keep_free))
        blocks = self.free_block_queue.popleft_n(count)
        if self._reuse_watchers:
            self._notify_reuse(blocks)
        for block in blocks:
            assert block.ref_cnt == 0 and not block.is_null
            if self.metrics_collector is not None or block.block_hash is not None:
                self._maybe_evict_cached_block(block)
        ids = [block.block_id for block in blocks]
        self._retired.update(ids)
        return ids

    def release_retired_blocks(self, block_ids: Sequence[int]) -> None:
        """Return retired IDs only after this replica's device work has drained."""
        if not self._retired.issuperset(block_ids):
            raise ValueError("Host page must be retired before its lease is released")
        self.allocator.release(block_ids)
        self._retired.difference_update(block_ids)
        self.num_gpu_blocks -= len(block_ids)

    def clear_demand(self, request_id: str | None = None) -> None:
        if request_id is None:
            self._waiters.clear()
            self._seen_waiters.clear()
        else:
            self._waiters.pop(request_id, None)
            self._seen_waiters.discard(request_id)
        if self.host_wait_owner is not None and (
            request_id is None or request_id == self.host_wait_owner
        ):
            self._publish_next_waiter()

    def close(self) -> None:
        self.allocator.close()
        self._waiters.clear()
        self._seen_waiters.clear()
        self.host_wait_owner = None
