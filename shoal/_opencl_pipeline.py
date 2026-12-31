"""In-order OpenCL queues for the rigid Vina streaming searches.

Queues share the context, receptor, maps, immutable programs and random draws.
Each queue owns its kernels, writable buffers and pending host transfers.
"""
from collections import deque
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from . import _MAX_STREAMS, _opencl as cl
from ._cuda_pipeline import (
    _STREAM_BUDGETS, _THROUGHPUT_BUDGETS, _draw_table, _geometry, _heavy_row, _offspring_counts,
)
from .engine import Pose, _SHAPES, _WIDTH, _batch_source, _random_states, _unique
from .structure import Ligand


def _validate(session, search, seed, cap, streams, throughput):
    if (session._api is not cl or session.scoring != "vina" or session._flex is not None
            or session._scoring_label is not None or not session._rank_on_gpu
            or not session.batched_select or not session.shapes or not session.sort_batches
            or session._gpu_seconds is not None or session._autogrid):
        raise ValueError("OpenCL streaming requires ranked rigid Vina with default weights, "
                         "shapes, sorted batches and profiling disabled")
    budgets = _THROUGHPUT_BUDGETS if throughput else _STREAM_BUDGETS
    if (search.staged is not False or (search.rounds, search.finalists, search.refine_steps)
            != (3, 48, 54) or (search.starts, search.steps) not in budgets):
        raise ValueError("Unsupported OpenCL stream search budget")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("OpenCL streaming requires a nonnegative integer seed")
    if not (isinstance(cap, int) and 1 <= cap <= 64 and
            isinstance(streams, int) and 1 <= streams <= _MAX_STREAMS):
        raise ValueError(f"OpenCL streaming requires a batch cap of 1-64 and 1-{_MAX_STREAMS} streams")
    # The position buffer is the largest allocation. Account for two state
    # buffers, ranking, topology and mutations as well, before scheduling work.
    poses = cap * search.starts
    if (poses * 128 * 16 > session.device.max_mem_alloc_size or
            streams * (poses * 3072 + cap * 160 * 1024) > session.device.global_mem_size * 0.75):
        raise ValueError("Insufficient OpenCL memory. Reduce streams or batch size.")


def _draw_cache(session, search, seed, throughput):
    """Replay the same NumPy draws for identical torsion counts and parent histories."""
    rows = sum(_offspring_counts(search.starts, throughput))
    size = min(512, (64 << 20) // (8 * 40 * rows))

    @lru_cache(maxsize=size)
    def draw(torsions, history):
        rng = np.random.default_rng(seed)
        if history:
            rng.bit_generator.state = draw(torsions, history[:-1])[1]
            table = _draw_table(rng, search.starts, session.center, session.size,
                                torsions, history, throughput)
        else:
            table = _random_states(rng, search.starts, session.center, session.size, torsions)
        return table, rng.bit_generator.state

    return draw


def _mutated(parents, table, mutations):
    """Apply the same random draws with NumPy on devices without cl_khr_fp64."""
    draws = table[:mutations]
    children = parents[draws[:, 0].astype(np.intp)].copy()
    children[:, :3] += draws[:, 1:4]
    v, w = draws[:, 4:7], draws[:, 7:8]
    axis, scalar = children[:, 3:6], children[:, 6:7]
    xyz = w * axis + scalar * v + np.cross(v, axis)
    scalar[:] = w * scalar - np.sum(v * axis, axis=1, keepdims=True)
    axis[:] = xyz
    children[:, 7:] += draws[:, 8:]
    return np.concatenate((parents, children, table[mutations:, 1:].astype(np.float32)))


def _rounded(n, multiple):
    return (n + multiple - 1) // multiple * multiple


class _Lane:
    """Independent state for one batch in flight."""

    def __init__(self, session, programs, program, draw, search, throughput, fp64):
        self.session = session.fork_queue()
        self.queue = self.session.queue
        self.search, self.throughput, self.fp64 = search, throughput, fp64
        self.draw = draw
        self.session._programs = programs
        if throughput:
            self.session._build_options = [*session._build_options, "-DSHOAL_CL_THROUGHPUT"]
        self.kernels = {k.function_name: k for k in program.all_kernels()}
        self.buffers = {}
        self.transfers = []

    def _slot(self, name, size):
        buf = self.buffers.get(name)
        if buf is None or buf.size < size:
            self.buffers[name] = buf = cl.Buffer(self.session.context, cl.mem_flags.READ_WRITE, max(size, 4))
        return buf

    def _upload(self, name, array):
        buf = self._slot(name, array.nbytes)
        if array.size:
            self.transfers.append(cl.enqueue_copy(self.queue, buf, array, is_blocking=False))
        return buf

    def _read(self, array, buf):
        # Retain NannyEvents until the read finishes. Letting them die on
        # submission would block the Python thread between consecutive writes.
        event = cl.enqueue_copy(self.queue, array, buf, is_blocking=False)
        self.queue.flush()
        yield
        event.wait()
        self.transfers.clear()

    def _launch(self, ligands, shape, buffers, peers, initial, counts, rate, exact=False):
        jobs = []
        atoms = bonds = pair = state = pose = coord = 0
        for i, (ligand, count) in enumerate(zip(ligands, counts, strict=True)):
            n, t = len(ligand.coords), len(ligand.axes)
            jobs.append((n, t, count, state, pose, coord, atoms, bonds, atoms + i, pair))
            atoms += n
            bonds += t
            pair += peers[i]
            state += count * (7 + t)
            pose += count
            coord += count * n
        meta = self._upload("jobs", np.asarray(jobs, np.int32))
        states = self._slot("states", state * 4)
        scores = self._slot("scores", pose * 8)
        positions = self._slot("positions", coord * 16)
        session = self.session
        if shape == _SHAPES[-1] and shape not in session._programs:
            session._programs[shape] = cl.Program(
                session.context, _batch_source(session._source)).build(options=session._build_options)
        _, kernel = session._kernels_for(shape)
        steps = self.search.refine_steps if exact else self.search.steps
        limit = (1536 if exact else 8192) // len(jobs)
        longest = max(counts)
        for start in range(0, longest, limit):
            count = min(longest - start, limit)
            kernel(self.queue, (count * _WIDTH, len(jobs)), (_WIDTH, 1),
                   initial, states, scores, positions, *buffers, session._maps, session._receptor,
                   session._tile_offsets, session._tile_atoms, session._origin, np.float32(1 / session.spacing),
                   session._dims, session._tiles, np.int32(steps), np.float32(rate), np.int32(exact),
                   np.int32(start), meta)
        return jobs, meta, states, scores, positions

    def _borderline(self, job, states, scores, positions, heavy, rmsd):
        """Use the reference predicate on rare distances close to the RMSD cutoff."""
        atoms, torsions, count, state, pose, coord = job[:6]
        xyz = np.empty((count, atoms, 4), np.float32)
        energy = np.empty((count, 2), np.float32)
        host = np.empty((count, 7 + torsions), np.float32)
        for array, buffer, offset in ((host, states, state * 4), (energy, scores, pose * 8),
                                      (xyz, positions, coord * 16)):
            cl.enqueue_copy(self.queue, array, buffer, src_offset=offset, is_blocking=True)
        return host[_unique(energy.sum(axis=1), xyz, heavy, self.search.finalists, rmsd)]

    def _survivors(self, batch, heavy, layout, rmsd, final):
        jobs, meta, states, scores, positions = batch
        n, target = len(jobs), self.search.finalists
        population = _rounded(max(j[2] for j in jobs), 32)
        stride = 2 + target + target * (7 + max(j[1] for j in jobs))
        packet = self._slot("packet", n * stride * 4)
        order = self._slot("order", n * population * 4)
        masks = self._slot("masks", n * max((384 + target) * 12, population) * 8)
        k, q = self.kernels, self.queue
        st, top = np.int32(stride), np.int32(target)
        if population <= 2048:
            k["rank_resident"](q, (n * 256,), (256,), scores, meta, order, packet, st)
        else:
            runs = (population + 2047) // 2048
            k["rank_resident_runs"](q, (runs * 256, n), (256, 1), scores, meta, masks, packet, st)
            k["merge_resident_runs"](q, (_rounded(population, 256), n), (256, 1),
                                     meta, masks, order, packet, st)
        for start in (0, *range(128, population, 384)):
            width = min(128 if start == 0 else 384, population - start)
            args = packet, masks, st, top, np.int32(start), np.int32(width)
            k["pair_resident"](q, (width, _rounded(width + target, 4), n), (32, 4, 1),
                               positions, meta, order, layout, *args)
            k["pick_resident"](q, (n,), (1,), meta, order, *args)
        k["gather_resident"](q, (128 * n,), (128,), states, meta, packet, st, top)

        # Apple GPUs use NumPy for the binary64 mutations. They need the
        # selected parents, but never the entire population, on the host.
        host = None
        if not self.fp64 and not final:
            host = np.empty((n, stride), np.float32)
            yield from self._read(host, packet)
            heads = host[:, :2].view(np.int32)
        else:
            headers = self._slot("headers", n * 8)
            k["parent_headers"](q, (128,), (128,), packet, headers, np.int32(n), st)
            heads = np.empty((n, 2), np.int32)
            yield from self._read(heads, headers)
        counts = heads[:, 0].tolist()
        for i in np.flatnonzero(heads[:, 1]):
            if heads[i, 1] != 1:
                raise RuntimeError("OpenCL search produced a non-finite score or invalid status")
            selected = self._borderline(jobs[i], states, scores, positions, heavy[i], rmsd)
            counts[i] = len(selected)
            if host is None:
                offset = (int(i) * stride + 2 + target) * 4
                self.transfers.append(cl.enqueue_copy(q, packet, selected, dst_offset=offset,
                                                      is_blocking=False))
            else:
                host[i, 2 + target:2 + target + selected.size] = selected.ravel()
        if not all(0 < m <= min(job[2], target) for m, job in zip(counts, jobs, strict=True)):
            raise RuntimeError("Invalid OpenCL survivor count")
        return packet, host, stride, counts

    def _next(self, selection, widths, histories, final):
        packet, host, stride, counts = selection
        start = 2 + self.search.finalists
        mutations, fresh = _offspring_counts(self.search.starts, self.throughput)
        sizes = counts if final else [count + mutations + fresh for count in counts]
        plan = np.empty((len(counts), 4), np.int32)
        offset = table_size = 0
        draws = {}
        parts = []
        for i, (w, count) in enumerate(zip(widths, counts, strict=True)):
            index = 0
            if not final:
                histories[i] += (count,)
                key = w - 7, histories[i]
                if key not in draws:
                    table = self.draw(*key)[0]
                    draws[key] = (table_size, table)
                    table_size += table.size
                index, table = draws[key]
                if host is not None:
                    parents = host[i, start:start + count * w].reshape(count, w)
                    parts.append(_mutated(parents, table, mutations).ravel())
            plan[i] = index, offset, count, w
            offset += sizes[i] * w
        if host is not None:
            return self._upload("input", np.concatenate(parts)), sizes

        out = self._slot("input", offset * 4)
        desc = self._upload("plan", plan)
        args = out, np.int32(stride), np.int32(start)
        if final:
            self.kernels["copy_finalists"](self.queue, (128 * len(counts),), (128,),
                                          packet, desc, *args)
        else:
            tables = self._upload("draws", np.concatenate([v.ravel() for _, v in draws.values()]))
            self.kernels["seed_children"](self.queue, (_rounded(max(sizes), 128), len(counts)),
                                           (128, 1), packet, desc, tables, *args,
                                           np.int32(mutations), np.int32(fresh))
        return out, sizes

    def run(self, group):
        started = time.perf_counter()
        ligands = [item[0] for item in group]
        if not all(isinstance(l, Ligand) for l in ligands):
            raise ValueError("OpenCL stream jobs require prepared rigid ligands")
        widths = [7 + len(l.axes) for l in ligands]
        shape = self.session._shape_for(max(len(l.coords) for l in ligands), max(widths) - 7)
        block, spans, peers = _geometry(ligands)
        # Each topology array gets its own buffer. Unlike CUDA, an OpenCL
        # sub-buffer origin can require alignment greater than 16 bytes.
        buffers = []
        offset = 0
        for j, size in enumerate(spans):
            buffers.append(self._upload(j, block[offset:offset + size]))
            offset += size
        heavy = [self.session._heavy_atoms(l) for l in ligands]
        histories = [()] * len(group)
        counts = [self.search.starts] * len(group)
        initial = self._upload("input", np.concatenate(
            [self.draw(w - 7, ())[0].ravel() for w in widths]))
        prepared = time.perf_counter()
        for round_id, rate in enumerate((0.38, 0.28, 0.22, 0.22)):
            final = round_id == 3
            if round_id == 0 or final:
                rmsd = 1.25 if final else 1.6
                layout = self._upload("heavy", np.stack([_heavy_row(h.tobytes(), rmsd) for h in heavy]))
            batch = self._launch(ligands, shape, buffers, peers, initial, counts, rate)
            selection = yield from self._survivors(batch, heavy, layout, rmsd, final)
            initial, counts = self._next(selection, widths, histories, final)

        explored = time.perf_counter()
        jobs, meta, _, scores, coords = self._launch(ligands, shape, buffers, peers,
                                                     initial, counts, 0.13, exact=True)
        stride = 3 + 3 * max(job[0] for job in jobs)
        rows = np.empty((len(group), stride), np.float32)
        tops = self._slot("tops", rows.nbytes)
        self.kernels["compact_output"](self.queue, (128 * len(group),), (128,),
                                       scores, coords, meta, tops, np.int32(stride))
        yield from self._read(rows, tops)
        if np.any(rows[:, 2]):
            raise RuntimeError("OpenCL refinement produced a non-finite coordinate or score")
        finished = time.perf_counter()
        seconds = {"ligands": prepared - started, "maps": 0.0, "search": explored - prepared,
                   "refine": finished - explored, "total": finished - started, "jobs": len(group)}
        results = []
        for ligand, row in zip(ligands, rows, strict=True):
            inter, intra = map(float, row[:2])
            xyz = row[3:3 + 3 * len(ligand.coords)].reshape(-1, 3).copy()
            affinity = self.session._affinity(ligand, inter, intra, intra)
            pose = Pose(xyz, affinity, inter, intra, 0.0, 0.0)
            results.append(self.session._result(ligand, [pose], dict(seconds)))
        return results


def stream_jobs(session, batches, search, seed, cap, streams, throughput=False):
    """Interleave in-order queues at the four survivor reads and one final read."""
    _validate(session, search, seed, cap, streams, throughput)
    session.prepare_maps()
    session.queue.finish()
    fp64 = "cl_khr_fp64" in session.device.extensions.split()
    options = ["-cl-std=CL1.2"]
    if fp64:
        options.append("-DSHOAL_FP64_DRAWS")
    source = "\n".join(Path(__file__).with_name(name).read_text(encoding="utf8")
                       for name in ("opencl_survivors.cl", "opencl_populations.cl"))
    program = cl.Program(session.context, source).build(options=options)
    programs = {} if throughput else session._programs
    draw = _draw_cache(session, search, seed, throughput)
    groups = iter(batches)
    pending = deque()

    def dispatch(lane):
        for group in groups:
            if len(group) > cap:
                raise ValueError("OpenCL stream group exceeds the batch cap")
            if group:
                work = lane.run(group)
                next(work)
                pending.append((lane, group, work))
                break

    with ExitStack() as cleanup:
        for _ in range(streams):
            lane = _Lane(session, programs, program, draw, search, throughput, fp64)
            cleanup.callback(lane.queue.finish)
            dispatch(lane)
        while pending:
            lane, group, work = pending.popleft()
            try:
                next(work)
            except StopIteration as done:
                yield group, done.value
                dispatch(lane)
            else:
                pending.append((lane, group, work))
