"""CPU-only checks for CUDA lane budgeting and device draw-table eviction."""

from types import SimpleNamespace
from unittest.mock import Mock
from weakref import WeakValueDictionary

import numpy as np
import pytest

from shoal import _cuda_pipeline as pipeline
from shoal.engine import Search


MIB = 1 << 20


def _session(free):
    driver = SimpleNamespace(cuMemGetInfo=lambda: (free, 16 * 1024 * MIB))
    return SimpleNamespace(_api=SimpleNamespace(driver=driver, _checked=lambda value: value))


def test_pool_charges_rounded_capacity_once():
    stream = pipeline._Stream.__new__(pipeline._Stream)
    stream.activate, stream.resources = Mock(), Mock()
    stream.budget, stream.free = MIB, {}
    driver = Mock()
    driver.cuMemAlloc.return_value = 1234
    stream.api = SimpleNamespace(driver=driver, _checked=lambda value: value)
    pointer, size = stream.allocate(2560 * 40 * 8)
    assert size == MIB and stream.budget == 0
    stream.free[size].append(pointer)
    assert stream.allocate(MIB) == (pointer, size)
    with pytest.raises(RuntimeError, match="memory budget exceeded"):
        stream.allocate(MIB // 2)
    driver.cuMemAlloc.assert_called_once_with(MIB)


def test_large_batch_rejects_unrounded_estimate():
    # 1,244 MiB after headroom exceeds the old 1,200 MiB estimate, but
    # coordinates, input, states and scores alone round up to 1,284 MiB.
    search = Search(starts=8192, steps=120)
    with pytest.raises(RuntimeError, match="Reduce streams or batch size"):
        pipeline._memory_budget(_session(1500 * MIB), search, 64, 1, True)


@pytest.mark.parametrize("cap,streams", [(32, 1), (32, 8), (64, 4)])
def test_large_screen_fits_16_gib(cap, streams):
    # Leave 2 GiB occupied by the context, maps and other users before preflight.
    free = 14 * 1024 * MIB
    search = Search(starts=8192, steps=120)
    budget = pipeline._memory_budget(_session(free), search, cap, streams, True)
    assert budget * streams <= free - free // 10
    assert budget >= pipeline._lane_bytes(search, cap, True)


@pytest.mark.parametrize("throughput", [False, True])
def test_lane_estimate_covers_retained_pool_classes(throughput):
    search = Search(starts=2048, steps=120)
    cap = 32
    rows = 640 if throughput else 1152
    classes = {1 << (rows * (8 + t) * 8 - 1).bit_length() for t in range(33)}
    entries, retained = pipeline._draw_limits(search.starts, throughput)
    assert retained == sum(classes)
    assert entries * max(classes) <= 64 * MIB
    # Two pose arrays, scores, positions, packet, order and conflict masks.
    slots = [cap * 2048 * n for n in (156, 156, 8, 2048)]
    slots.extend([cap * 1922 * 4, cap * 2048 * 4, cap * 432 * 12 * 8])
    rounded = sum(1 << (n - 1).bit_length() for n in slots)
    starts = sum(1 << (2048 * w * 4 - 1).bit_length() for w in range(7, 40))
    assert pipeline._lane_bytes(search, cap, throughput) >= (
        rounded + starts + (entries + cap) * sum(classes))


def test_draw_eviction_preserves_plan_and_replays_exact_bytes():
    """Evict a table already in the current plan, then regenerate it after RNG eviction."""
    lane = pipeline._Lane.__new__(pipeline._Lane)
    lane.search = Search(starts=8192, steps=120)
    lane._throughput = True
    lane.center, lane.size, lane.seed = np.zeros(3), np.full(3, 20.0), 42
    lane.draws, lane.rng_states = {}, {}
    lane._slot, lane.queue = Mock(), object()
    live = WeakValueDictionary()

    class Buffer:
        def __init__(self, data):
            self.pointer = id(self)
            self.data = data
            live[self.pointer] = self

    def launch(queue, grid, block, packet, plan, *args):
        assert all(int(pointer) in live for pointer in plan.data[:, 0])

    lane._read_buffer = Buffer
    lane.program = SimpleNamespace(seed_children=launch)

    def children(keys):
        lane._children(None, 1922, [39] * len(keys), [b for a, b in keys], [(a,) for a, b in keys])

    keys = [(1 + i // 48, 1 + i % 48) for i in range(65)]
    children(keys[:64])
    first = (32, keys[0])
    expected = lane.draws[first].data.tobytes()
    children([keys[0], keys[64]])
    assert first not in lane.draws and len(lane.draws) == 64
    lane.rng_states.clear()
    children([keys[0]])
    assert lane.draws[first].data.tobytes() == expected
    assert sum(pipeline._allocation_size(buf.data.nbytes) for buf in lane.draws.values()) <= 64 * MIB
