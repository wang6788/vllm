# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-local ownership of HiSparse host block IDs; block zero is reserved."""

import fcntl
import mmap
import os
import struct
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator

_HEADER = struct.Struct("=8sQQ")
_MAGIC = b"HiSpDP01"
_WORD_SIZE = struct.calcsize("=Q")


class SharedHostBlockAllocator:
    """Lease batches of block IDs to DP schedulers in one private session.

    Only explicit release returns IDs. A scheduler must drain its device work
    before returning a lease. The launcher owns the lifetime of the directory.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        rank: int,
        world_size: int,
        num_blocks: int,
    ) -> None:
        rank, world_size, num_blocks = index(rank), index(world_size), index(num_blocks)
        if not 0 <= rank < world_size or num_blocks < 2:
            raise ValueError("Invalid DP rank, world size, or host block count")
        self.rank = rank
        self.num_blocks = num_blocks
        self._pid = os.getpid()
        self._mutex = threading.RLock()
        header = _HEADER.pack(_MAGIC, world_size, num_blocks)
        self._fd = os.open(
            Path(directory) / "host-blocks", os.O_RDWR | os.O_CREAT, 0o600
        )
        # Three counters, three words per DP, one owner and one free-stack slot per ID.
        size = len(header) + _WORD_SIZE * (3 + 3 * world_size + 2 * num_blocks)
        try:
            with self._locked():
                actual_size = os.fstat(self._fd).st_size
                if actual_size == 0:
                    os.ftruncate(self._fd, size)
                    os.pwrite(self._fd, header, 0)
                elif (
                    actual_size != size or os.pread(self._fd, len(header), 0) != header
                ):
                    raise ValueError("Incompatible HiSparse host pool dimensions")
                self._mapping = mmap.mmap(self._fd, size)
                words = memoryview(self._mapping)[len(header) :].cast("Q")
                demands = 3
                active = demands + world_size
                held = active + world_size
                owners = held + world_size
                if words[active + rank] or words[held + rank]:
                    words.release()
                    self._mapping.close()
                    raise RuntimeError(
                        f"DP rank {rank} is attached or still owns blocks"
                    )
                # Fresh IDs issued, returned IDs on the stack, outstanding demand.
                self._counters = words[:demands]
                self._demand = words[demands:active]
                self._attached = words[active:held]
                self._held = words[held:owners]
                self._owner = words[owners : owners + num_blocks]
                self._returned = words[owners + num_blocks :]
                self._attached[rank] = 1
        except BaseException:
            os.close(self._fd)
            raise

    @contextmanager
    def _open_handle(self) -> Iterator[None]:
        if os.getpid() != self._pid:
            raise RuntimeError("Open a new HiSparse allocator handle after fork")
        with self._mutex:
            if self._fd < 0:
                raise RuntimeError("HiSparse host block allocator is closed")
            yield

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._open_handle():
            fcntl.flock(self._fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self._fd, fcntl.LOCK_UN)

    def _free_count(self) -> int:
        return self.num_blocks - 1 - self._counters[0] + self._counters[1]

    def _set_demand(self, required: int) -> None:
        self._counters[2] += required - self._demand[self.rank]
        self._demand[self.rank] = required

    def acquire(self, required: int, preferred: int) -> list[int]:
        """Get at least required IDs, or record the unmet request and return none."""
        required, preferred = index(required), index(preferred)
        if required < 0 or preferred < required:
            raise ValueError("Expected 0 <= required <= preferred")
        with self._locked():
            if not required or required >= self.num_blocks:
                return []
            free = self._free_count()
            if free < required:
                self._set_demand(required)
                return []
            self._set_demand(0)
            # Speculative extras must not consume capacity requested by a peer.
            count = max(required, min(preferred, free - self._counters[2]))
            returned = self._counters[1]
            recycled = min(count, returned)
            ids = list(self._returned[returned - recycled : returned])
            issued = self._counters[0]
            fresh = count - recycled
            ids.extend(range(issued + 1, issued + fresh + 1))
            for block_id in ids:
                self._owner[block_id] = self.rank + 1
            self._counters[0] = issued + fresh
            self._counters[1] = returned - recycled
            self._held[self.rank] += count
            return ids

    def release(self, ids: Iterable[int]) -> None:
        """Atomically return a batch of drained blocks owned by this rank."""
        ids = list(ids)
        if len(set(ids)) != len(ids) or any(
            not isinstance(i, int) or not 0 < i < self.num_blocks for i in ids
        ):
            raise ValueError("Invalid or duplicate HiSparse host block ID")
        with self._locked():
            if any(self._owner[i] != self.rank + 1 for i in ids):
                raise ValueError(
                    "Cannot release a HiSparse host block not owned by rank"
                )
            end = self._counters[1]
            for i in ids:
                self._owner[i] = 0
                self._returned[end] = i
                end += 1
            self._counters[1] = end
            self._held[self.rank] -= len(ids)

    def reclamation_target(self) -> int:
        """How many IDs peers need. The caller must choose safe local victims."""
        # A stale zero only defers servicing a peer until the next scheduler poll.
        with self._open_handle():
            if not self._counters[2]:
                return 0
            with self._locked():
                peer_demand = self._counters[2] - self._demand[self.rank]
                return min(
                    self._held[self.rank], max(0, peer_demand - self._free_count())
                )

    def publish_demand(self, required: int) -> None:
        """Advertise the local scheduler's next waiter without taking a lease."""
        with self._locked():
            self._set_demand(required)

    def clear_demand(self) -> None:
        with self._open_handle():
            if self._demand[self.rank]:
                with self._locked():
                    self._set_demand(0)

    def close(self) -> None:
        """Detach this scheduler without reclaiming potentially in-flight IDs."""
        same_process = os.getpid() == self._pid
        if not same_process:
            # Never acquire a Python lock inherited from another thread at fork.
            self._mutex = threading.RLock()
        with self._mutex:
            if self._fd < 0:
                return
            if same_process:
                with self._locked():
                    self._set_demand(0)
                    self._attached[self.rank] = 0
            for view in (
                self._counters,
                self._demand,
                self._attached,
                self._held,
                self._owner,
                self._returned,
            ):
                view.release()
            self._mapping.close()
            os.close(self._fd)
            self._fd = -1


class HostPoolPressure:
    """Return idle host pages to waiting DP peers at a local execution fence."""

    poll_interval = 0.1

    def __init__(self, coordinator: "HiSparseCoordinator"):
        from vllm.v1.hisparse.block_pool import LeasedHostBlockPool

        self.coordinator = coordinator
        pool = coordinator.get_host_block_pool()
        assert isinstance(pool, LeasedHostBlockPool)
        self.pool = pool
        self.retired: list[int] = []
        self.next_poll = 0.0

    def needs_drain(
        self,
        has_requests: Callable[[], bool],
        in_flight: bool,
        device_fence: Callable[[], None],
    ) -> bool:
        if not self.retired:
            now = time.monotonic()
            if now < self.next_poll:
                return False
            self.next_poll = now + self.poll_interval
            if not has_requests():
                self.pool.clear_demand()
            if count := self.pool.reclamation_target():
                self.retired = self.pool.retire_free_blocks(
                    count, keep_free=self.coordinator.reserved_import_pages
                )

        if self.retired:
            if in_flight:
                return True
            # Async host mirrors and readers can outlive their scheduler output.
            device_fence()
            self.pool.release_retired_blocks(self.retired)
            self.retired = []
        return False

    @classmethod
    def engine_hooks(
        cls, core: "EngineCore"
    ) -> tuple[
        Callable[[], tuple[dict[int, "EngineCoreOutputs"] | None, bool]],
        Callable[[], None],
    ]:
        from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

        manager = core.scheduler.kv_cache_manager  # type: ignore[attr-defined]
        pressure = cls(get_hisparse_coordinator(manager))
        normal_step = core.step_fn

        def fence() -> None:
            # Fences local TP workers without adding a DP collective.
            core.model_executor.collective_rpc("fence_hisparse_host_blocks")

        def step():
            if pressure.needs_drain(
                core.scheduler.has_requests,
                bool(core.batch_queue) or core.deferred_step is not None,
                fence,
            ):
                # The MoE loop still issues its matching dummy forward when
                # a batch is drained without launching another real forward.
                return core.step_with_batch_queue(drain=True)
            return normal_step()

        def service_idle() -> None:
            # Stay outside the MoE wave while the input queue is empty.
            assert not core.batch_queue and core.deferred_step is None
            pressure.needs_drain(core.scheduler.has_requests, False, fence)

        return step, service_idle
