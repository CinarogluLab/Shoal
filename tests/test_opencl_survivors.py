"""Check OpenCL resident selection independently of docking and host preparation."""

from pathlib import Path

import numpy as np
import pytest

from shoal import engine


@pytest.fixture(scope="module")
def device():
    cl = pytest.importorskip("pyopencl")
    try:
        devices = engine.devices()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not devices or devices[0].max_work_group_size < 256:
        pytest.skip("Needs an OpenCL GPU with 256-lane groups")
    ctx = cl.Context([devices[0]])
    source = Path(engine.__file__).with_name("opencl_survivors.cl").read_text(encoding="utf-8")
    program = cl.Program(ctx, source).build(options=["-cl-std=CL1.2"])
    return cl, cl.CommandQueue(ctx), {k.function_name: k for k in program.all_kernels()}


def _select(device, scores, coords, counts):
    """Pack one atom per pose. The translation x records the global pose index."""
    cl, queue, kernels = device

    def upload(data):
        return cl.Buffer(queue.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                         hostbuf=data)

    def allocate(size):
        return cl.Buffer(queue.context, cl.mem_flags.READ_WRITE, size=size)

    def read(buffer, shape, dtype):
        data = np.empty(shape, dtype)
        cl.enqueue_copy(queue, data, buffer, is_blocking=True)
        return data

    n, target = len(counts), 48
    stride = 2 + target + target * 7
    population = (max(counts) + 31) // 32 * 32
    offsets = np.cumsum((0, *counts[:-1]))
    jobs = upload(np.array([(1, 0, m, i * 7, i, i, 0, 0, 0, 0)
                            for i, m in zip(offsets, counts, strict=True)], np.int32))
    states = np.zeros((sum(counts), 7), np.float32)
    states[:, 0] = np.arange(len(states))
    heavy = np.zeros((n, 131), np.int32)
    heavy[:, 0] = 1
    heavy[:, 1:3].view(np.float32)[:] = 1.25**2, 1e-4 * 1.25**2
    scores, coords, heavy = map(upload, (scores, coords, heavy))
    order = allocate(sum(counts) * 4)
    packet = allocate(n * stride * 4)
    headers = allocate(n * 8)
    masks = allocate(n * max((384 + target) * 12, population) * 8)
    if population <= 2048:
        kernels["rank_resident"](queue, (256 * n,), (256,), scores, jobs, order,
                                 packet, np.int32(stride))
    else:
        runs = (population + 2047) // 2048
        kernels["rank_resident_runs"](queue, (256 * runs, n), (256, 1), scores, jobs,
                                      masks, packet, np.int32(stride))
        lanes = (population + 255) // 256 * 256
        kernels["merge_resident_runs"](queue, (lanes, n), (256, 1), jobs, masks, order,
                                       packet, np.int32(stride))
    for start in (0, *range(128, population, 384)):
        width = min(128 if start == 0 else 384, population - start)
        height = (width + target + 3) // 4 * 4
        args = tuple(map(np.int32, (stride, target, start, width)))
        kernels["pair_resident"](queue, (width, height, n), (32, 4, 1), coords,
                                 jobs, order, heavy, packet, masks, *args)
        kernels["pick_resident"](queue, (n,), (1,), jobs, order, packet, masks, *args)
    kernels["gather_resident"](queue, (128 * n,), (128,), upload(states), jobs, packet,
                               np.int32(stride), np.int32(target))
    kernels["parent_headers"](queue, (128,), (128,), packet, headers, np.int32(n), np.int32(stride))
    top = allocate(n * 6 * 4)
    kernels["compact_output"](queue, (128 * n,), (128,), scores, coords, jobs, top, np.int32(6))
    rows = read(packet, (n, stride), np.int32)
    np.testing.assert_array_equal(read(headers, (n, 2), np.int32), rows[:, :2])
    return read(order, sum(counts), np.uint32), rows, read(top, (n, 6), np.float32)


@pytest.mark.parametrize("counts", [(48, 512, 2048), (2049, 48, 8192, 2608)])
def test_stable_order_partial_windows_and_gather(device, counts):
    rng = np.random.default_rng(42)
    scores = rng.integers(-4, 5, size=(sum(counts), 2)).astype(np.float32)
    coords = np.zeros((sum(counts), 4), np.float32)
    orders, parents, offsets = [], [], np.cumsum((0, *counts[:-1]))
    for offset, n in zip(offsets, counts, strict=True):
        pairs = scores[offset:offset + n]
        pairs[:2] = (0., 0.), (-0., -0.)
        for boundary in range(2048, n, 2048):
            pairs[boundary - 1:boundary + 1] = (-10., 1.), (-8., -1.)
        indices = np.argsort(pairs.sum(axis=1), kind="stable")
        orders.append(indices)
        # Force the walk through the last partial window to find the final winner.
        coords[offset + indices[-47:], 0] = 4 * np.arange(1, 48)
        parents.append(np.r_[indices[0], indices[-47:]])

    order, rows, top = _select(device, scores, coords, counts)
    np.testing.assert_array_equal(order, np.concatenate(orders))
    np.testing.assert_array_equal(rows[:, :2], [[48, 0]] * len(counts))
    np.testing.assert_array_equal(rows[:, 2:50], parents)
    states = rows[:, 50:].view(np.float32).reshape(len(counts), 48, 7)
    np.testing.assert_array_equal(states[:, :, 0], np.stack(parents) + offsets[:, None])
    winners = offsets + np.stack(parents)[:, 0]
    np.testing.assert_array_equal(top[:, :2], scores[winners])
    np.testing.assert_array_equal(top[:, 2], 0)
    np.testing.assert_array_equal(top[:, 3:], coords[winners, :3])


@pytest.mark.parametrize("bad", [(np.nan, 0.), (0., -np.inf), (np.finfo(np.float32).max,) * 2])
def test_cutoff_fallback_and_invalid_finalists(device, bad):
    counts = (3, 2, 2049)
    scores = np.zeros((sum(counts), 2), np.float32)
    coords = np.zeros((sum(counts), 4), np.float32)
    coords[1, 0] = 1.25  # Exactly at the cutoff.
    coords[4, 0] = np.nan  # A non-winning pose still invalidates the output.
    scores[-1] = bad  # Only the second run of the last ligand contains a bad score.
    _, rows, top = _select(device, scores, coords, counts)
    np.testing.assert_array_equal(rows[:, 1], [1, 1, 2])
    np.testing.assert_array_equal(top[:, 2], [0, 1, 1])
