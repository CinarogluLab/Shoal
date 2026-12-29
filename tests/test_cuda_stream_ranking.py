"""Execute the streamed CUDA selection graph on synthetic packed populations."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shoal import engine
from shoal._cuda_pipeline import _Lane, _Stream, _release_all


@pytest.fixture(scope="module")
def lane():
    """Use a real stream and production kernels without preparing receptor maps."""
    pytest.importorskip("cuda.bindings")
    from shoal import _cuda_backend as cu

    devices = cu.devices()
    if not devices:
        pytest.skip("No CUDA device available")
    device = devices[0]
    session = SimpleNamespace(
        _api=cu, device=device, context=cu.Context([device]), _gpu_seconds=None,
        _source=Path(engine.__file__).with_name("docking.cl").read_text(encoding="utf-8"),
        _build_options=["-DSHOAL_FAST_PAIR", "-DSHOAL_WARP_REDUCE"], _stream_contacts=None,
    )
    with ExitStack() as resources, ExitStack() as graphs, ExitStack() as drains:
        stream = _Stream(session, 32 << 20, 5, resources, drains)
        lane = _Lane(session, stream, {}, engine.Search(starts=8192, steps=120), 42,
                     throughput=True)
        graphs.callback(_release_all, cu, cu.driver.cuGraphExecDestroy, lane.graphs.values())
        yield lane


def _select(lane, counts, scores, positions):
    """Pack one-atom poses, retaining the same slot addresses on replay."""
    jobs = []
    offset = 0
    for count in counts:
        jobs.append((1, 0, count, 7 * offset, offset, offset, 0, 0, 0, 0))
        offset += count
    states = np.zeros((offset, 7), np.float32)
    states[:, 0] = np.arange(offset)
    batch = (jobs, lane._upload("jobs", np.asarray(jobs, np.int32)),
             lane._upload("states", states), lane._upload("scores", scores),
             lane._upload("positions", positions))
    heavy = [np.array([True])] * len(counts)
    work = lane._survivors(batch, heavy, lane._layout(heavy, 1.25), 1.25)
    next(work)
    with pytest.raises(StopIteration) as done:
        next(work)
    return done.value.value


@pytest.mark.parametrize("counts", [
    (48, 2048, 2608, 4097, 8192), (48, 2049, 2608), (48, 2048),
])
def test_full_order_and_graph_replay(lane, counts):
    """Compare every local index, then shift job offsets under the same graph."""
    rng = np.random.default_rng(42)
    for sizes in (counts, counts[::-1]):
        scores = rng.integers(-4, 5, size=(sum(sizes), 2)).astype(np.float32)
        xyz = np.zeros((sum(sizes), 4), np.float32)
        expected, parents = [], []
        offset = 0
        for n in sizes:
            pairs = scores[offset:offset+n]
            # Positive zero first catches a raw sign-bit sort. Give every run
            # boundary the same best total using different component pairs.
            pairs[0], pairs[1] = (0., 0.), (-0., -0.)
            for boundary in range(2048, n, 2048):
                pairs[boundary-1], pairs[boundary] = (-10, 1), (-8, -1)
                if boundary + 1 < n:
                    pairs[boundary-2], pairs[boundary+1] = (0., 0.), (-0., -0.)
            indices = np.argsort(pairs[:, 0] + pairs[:, 1], kind="stable")
            expected.append(indices)
            # Force the greedy walk through the final partial mask window.
            xyz[offset + indices[-47:], 0] = 4 * np.arange(1, 48)
            parents.append(np.r_[indices[0], indices[-47:]])
            offset += n

        packet, stride, selected = _select(lane, sizes, scores, xyz)
        if sizes == counts:
            assert lane.graphs
            captured = dict(lane.graphs)
        else:
            assert lane.graphs == captured
        order = np.empty(sum(sizes), np.uint32)
        rows = np.empty((len(sizes), stride), np.int32)
        lane._download(order, lane.slots["order"])
        lane._download(rows, packet)
        np.testing.assert_array_equal(order, np.concatenate(expected))
        assert selected == [48] * len(sizes)
        np.testing.assert_array_equal(rows[:, 2:50], parents)
        gathered = rows[:, 50:].view(np.float32).reshape(len(sizes), 48, 7)
        offsets = np.cumsum((0, *sizes[:-1]))
        np.testing.assert_array_equal(gathered[:, :, 0], np.stack(parents) + offsets[:, None])


@pytest.mark.parametrize("population", [8192, 2048])
@pytest.mark.parametrize("bad", [(np.nan, 0), (0, -np.inf), (np.finfo(np.float32).max,) * 2])
def test_invalid_final_run_and_recovery(lane, population, bad):
    """A failure in the last run must reach the host and clear on the next replay."""
    sizes = (48, population)
    scores = np.zeros((sum(sizes), 2), np.float32)
    xyz = np.zeros((sum(sizes), 4), np.float32)
    scores[-1] = bad
    with pytest.raises(RuntimeError, match="non-finite score"):
        _select(lane, sizes, scores, xyz)
    heads = np.empty((2, 2), np.int32)
    lane._download(heads, lane.slots["headers"])
    np.testing.assert_array_equal(heads, [[1, 0], [0, 2]])
    scores[-1] = 0
    assert _select(lane, sizes, scores, xyz)[2] == [1, 1]
    order = np.empty(sum(sizes), np.uint32)
    lane._download(order, lane.slots["order"])
    np.testing.assert_array_equal(order, np.concatenate([np.arange(n) for n in sizes]))
