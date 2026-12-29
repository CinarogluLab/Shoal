"""CPU-only checks of streamed selection launches and borderline readback."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from shoal._cuda_pipeline import _Lane


def _lane(headers=(1, 0)):
    def readback(heads, source):
        heads[:] = headers
        return iter(())

    lane = _Lane.__new__(_Lane)
    lane.search = SimpleNamespace(finalists=48)
    lane._api, lane.context, lane.queue, lane.program = Mock(), Mock(), object(), Mock()
    lane.context.readback = readback
    lane.selection = (lane.program.rank_resident, lane.program.pair_resident,
                      lane.program.pick_resident, lane.program.gather_resident,
                      lane.program.parent_headers)
    lane.slots, lane.graphs = {}, {}
    lane._buffer = lambda size: SimpleNamespace(pointer=object(), capacity=size)
    return lane


@pytest.mark.parametrize("counts", [
    (48, 1), (2048, 48), (2049, 2048), (2608, 2561), (4097, 48),
    (8192, 2608, 2048, 48), (8192, 8192),
])
def test_selection_graph(counts):
    """Cover the entire largest job, including partial runs and mask words."""
    lane = _lane()
    n = len(counts)
    jobs = [(1, 0, count, 7 * offset, offset, offset)
            for count, offset in zip(counts, np.cumsum((0, *counts[:-1])), strict=True)]
    batch = (jobs, *(lane._buffer(1) for _ in range(4)))
    layout = lane._buffer(1)

    for _ in range(2):
        with pytest.raises(StopIteration):
            next(lane._survivors(batch, [], layout, 1.6))
    assert lane._api.driver.cuStreamBeginCapture.call_count == 1
    assert lane._api.driver.cuGraphLaunch.call_count == 2
    program = lane.program
    order, masks = lane.slots["order"], lane.slots["masks"]
    population = (max(counts) + 31) // 32 * 32
    assert order.capacity >= sum(counts) * 4
    assert masks.capacity >= n * (384 + 48) * 12 * 8
    if population <= 2048:
        assert order.capacity == n * 2048 * 4
        program.rank_resident.assert_called_once()
        program.rank_resident_runs.assert_not_called()
        program.merge_resident_runs.assert_not_called()
    else:
        program.rank_resident.assert_not_called()
        assert masks.capacity >= sum(counts) * 8
        runs = (max(counts) + 2047) // 2048
        rank, merge, pair = program.method_calls[:3]
        assert [rank[0], merge[0], pair[0]] == [
            "rank_resident_runs", "merge_resident_runs", "pair_resident"]
        assert rank.args[1:3] == ((runs * 256, n), (256, 1))
        assert rank.args[5] is masks
        assert merge.args[1:3] == ((population, n), (256, 1))
        assert merge.args[4:6] == (masks, order)

    end = 0
    for pair, pick in zip(program.pair_resident.call_args_list,
                          program.pick_resident.call_args_list, strict=True):
        start, width = pair.args[-2:]
        assert start == end and 0 < width <= 384 and width % 32 == 0
        assert pick.args[-2:] == (start, width)
        assert pair.args[5] is pick.args[4] is order
        end += width
    assert end == population


@pytest.mark.parametrize("bad", [0, 8193])
def test_unsupported_population_fails_before_capture(bad):
    lane = _lane()
    batch = ([(1, 0, 48), (1, 0, bad)], None, None, None, None)
    with pytest.raises(ValueError, match="poses per ligand"):
        next(lane._survivors(batch, [], None, 1.6))
    assert not lane.slots


def test_invalid_score_aborts_before_fallback():
    lane = _lane([(1, 1), (0, 2)])
    jobs = [(1, 0, 48, 0, 0, 0), (1, 0, 8192, 336, 48, 48)]
    batch = (jobs, *(lane._buffer(1) for _ in range(4)))
    with pytest.raises(RuntimeError, match="non-finite score"):
        next(lane._survivors(batch, [], lane._buffer(1), 1.6))
    lane.context.upload.assert_not_called()


def test_uncertain_ties_across_runs():
    """Exercise the real stable host sort and NumPy cutoff predicate without CUDA."""
    lane = _lane([(48, 0), (1, 1)])
    lane._gpu_seconds = None
    lane._download = np.copyto
    lane._read_buffer = np.asarray
    lane._cluster_kernel = Mock()
    n = 8192
    states, scores, positions = Mock(), Mock(), Mock()
    host = np.zeros((n, 7), np.float32)
    host[:, 0] = np.arange(n)
    energy = np.zeros((n, 2), np.float32)
    energy[[2047, 2048, 8191], 1] = -1
    xyz = np.zeros((n, 1, 4), np.float32)
    xyz[:, 0, 0] = 4 * (np.arange(n) + 1)
    xyz[[2047, 2048, 8191], 0, 0] = [0, np.nextafter(np.float32(1.25), np.float32(0)), 1.25]
    states.get_sub_region.return_value = host
    scores.get_sub_region.return_value = energy
    positions.get_sub_region.return_value = xyz
    # Simulate the first conflict tile. Only the two near-cutoff pairs
    # require NumPy. The rejected second pose cannot block the third.
    flags = np.zeros((256, 256), np.uint8)
    flags[1, 0] = flags[2, 0] = 2
    flags[2, 1] = 1
    lane._api.Buffer.return_value = flags
    jobs = [(1, 0, 48, 0, 0, 0), (1, 0, n, 336, 48, 48)]
    batch = jobs, lane._buffer(1), states, scores, positions
    with pytest.raises(StopIteration) as done:
        next(lane._survivors(batch, [None, np.array([True])], lane._buffer(1), 1.25))
    packet, stride, counts = done.value.value
    assert counts == [48, 48]
    lane.context.upload.assert_called_once()
    upload = lane.context.upload.call_args
    assert upload.args[0] is packet and upload.kwargs["offset"] == (stride + 2 + 48) * 4
    selected = upload.args[1]
    np.testing.assert_array_equal(selected[:, 0], [2047, 8191, *range(46)])
    states.get_sub_region.assert_called_once_with(336 * 4, host.nbytes)
    scores.get_sub_region.assert_called_once_with(48 * 8, energy.nbytes)
    positions.get_sub_region.assert_called_once_with(48 * 16, xyz.nbytes)
