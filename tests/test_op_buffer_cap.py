"""The shared op buffer is capped at FLEXKV_OP_BUFFER_MAX_BLOCKS blocks per row.

An op with more blocks than a row gets no slot; its block ids travel with
the op to the worker instead. These tests pin that fallback down with a tiny
row so ordinary ops take it.
"""
import pickle
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.ring_buffer import SharedOpPool
from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer.transfer_engine import (
    TransferEngine, free_op_from_buffer, op_buffer_row_blocks,
    register_op_to_buffer)
from flexkv.transfer.worker_op import WorkerTransferOp
from flexkv.transfer.workers.runtime import TransferWorkerBase

pytestmark = pytest.mark.unit

ROW = 4


def _op(num_blocks, transfer_type=TransferType.H2DISK, graph_id=0, base=0):
    ids = np.arange(base, base + num_blocks, dtype=np.int64)
    return TransferOp(graph_id=graph_id, transfer_type=transfer_type,
                      src_block_ids=ids, dst_block_ids=ids[::-1].copy())


def _free_slots(pool):
    return pool.status()["free_slots"]


def _worker_view(op, pool):
    """What the worker reads for ``op``, after the trip through its pipe."""
    worker_op = pickle.loads(pickle.dumps(WorkerTransferOp(op)))
    worker = SimpleNamespace(op_buffer_tensor=pool.get_buffer())
    src, dst = TransferWorkerBase.get_transfer_block_ids(
        worker, worker_op, pinned=False)
    return src.numpy(), dst.numpy()


def test_row_width_is_cap_but_never_wider_than_the_pool(monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "op_buffer_max_blocks", 65536)
    assert op_buffer_row_blocks(10_000_000) == 65536
    assert op_buffer_row_blocks(1000) == 1000
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "op_buffer_max_blocks", 0)
    with pytest.raises(ValueError):
        op_buffer_row_blocks(1000)


def test_op_within_row_uses_slots():
    pool = SharedOpPool(8, ROW)
    op = _op(ROW)
    register_op_to_buffer(op, pool)
    assert op.src_slot_id >= 0 and op.dst_slot_id >= 0
    src, dst = _worker_view(op, pool)
    np.testing.assert_array_equal(src, op.src_block_ids)
    np.testing.assert_array_equal(dst, op.dst_block_ids)
    free_op_from_buffer(op, pool)
    assert _free_slots(pool) == 8


@pytest.mark.parametrize("transfer_type", [
    TransferType.D2H, TransferType.H2D, TransferType.H2DISK,
    TransferType.DISK2H, TransferType.PEERH2H, TransferType.PEERSSD2H,
    TransferType.H2PEERSSD, TransferType.REMOTE2H,
])
def test_op_over_row_passes_block_ids_inline(transfer_type):
    pool = SharedOpPool(8, ROW)
    op = _op(ROW * 3 + 1, transfer_type)
    register_op_to_buffer(op, pool)
    assert (op.src_slot_id, op.dst_slot_id) == (-1, -1)
    assert _free_slots(pool) == 8
    assert pool.num_inline_ops == 1
    src, dst = _worker_view(op, pool)
    np.testing.assert_array_equal(src, op.src_block_ids)
    np.testing.assert_array_equal(dst, op.dst_block_ids)
    free_op_from_buffer(op, pool)  # nothing to free, and no double free
    assert _free_slots(pool) == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")
def test_inline_block_ids_are_pinned_when_the_backend_needs_it():
    pool = SharedOpPool(8, ROW)
    op = _op(ROW + 1)
    register_op_to_buffer(op, pool)
    worker = SimpleNamespace(op_buffer_tensor=pool.get_buffer())
    src, dst = TransferWorkerBase.get_transfer_block_ids(
        worker, WorkerTransferOp(op), pinned=True)
    assert src.is_pinned() and dst.is_pinned()
    np.testing.assert_array_equal(src.numpy(), op.src_block_ids)


def test_inline_ops_do_not_disturb_ops_that_fit():
    pool = SharedOpPool(8, ROW)
    small = [_op(2, base=10 * i) for i in range(3)]
    large = [_op(ROW + 1 + i, base=100 * i) for i in range(3)]
    ops = [o for pair in zip(small, large) for o in pair]
    for op in ops:
        register_op_to_buffer(op, pool)
    assert _free_slots(pool) == 8 - 2 * len(small)
    for op in ops:
        src, dst = _worker_view(op, pool)
        np.testing.assert_array_equal(src, op.src_block_ids)
        np.testing.assert_array_equal(dst, op.dst_block_ids)
    for op in reversed(ops):
        free_op_from_buffer(op, pool)
    assert _free_slots(pool) == 8
    assert not pool.slot_map


def test_inline_op_logging_is_rate_limited(monkeypatch):
    pool = SharedOpPool(8, ROW)
    lines = []
    monkeypatch.setattr("flexkv.common.ring_buffer.flexkv_logger.info",
                        lambda msg, *a, **k: lines.append(msg))
    for n in range(5):
        register_op_to_buffer(_op(ROW + 1 + n), pool)
    assert pool.num_inline_ops == 5
    assert len(lines) == 1
    assert "5 blocks" in lines[0] and f"({ROW} blocks)" in lines[0]


class _Engine:
    """The completion/failure bookkeeping of TransferEngine with a real
    op buffer, no workers or processes."""

    def __init__(self, pool):
        self.op_id_to_op = {}
        self.op_id_to_nvtx_range = {}
        self._child_id_to_child = {}
        self._child_to_parent_op_id = {}
        self._failed_graph_ids = set()
        self._failed_parent_op_ids = set()
        self._workers = {}
        self.pin_buffer = pool
        self.completed_queue = Queue()
        self.scheduler = TransferScheduler()
        self.model_config = SimpleNamespace(token_size_in_bytes=64, num_layers=4)
        self.cache_config = SimpleNamespace(tokens_per_block=16)
        self._num_layers_for_local_pp_stage = 4

    _handle_failed_op = TransferEngine._handle_failed_op
    _discard_failed_op = TransferEngine._discard_failed_op
    _finalize_op = TransferEngine._finalize_op
    _emit_drained_graph_failures = TransferEngine._emit_drained_graph_failures
    _op_buffer_registered_here = TransferEngine._op_buffer_registered_here
    _worker_entry_for = TransferEngine._worker_entry_for


def _dispatch(engine, graph_ops):
    from flexkv.common.pool import PoolId
    for op in graph_ops:
        engine._workers.setdefault(PoolId.FULL_KV, {})[op.transfer_type] = object()
        op.pending_count = 1
        engine.op_id_to_op[op.op_id] = op
        register_op_to_buffer(op, engine.pin_buffer)


def test_failed_inline_op_fails_its_graph_and_leaks_no_slot():
    pool = SharedOpPool(8, ROW)
    engine = _Engine(pool)
    graph = TransferOpGraph.create_empty_graph()
    fits = _op(2, TransferType.DISK2H, graph.graph_id)
    inline = _op(ROW * 2, TransferType.DISK2H, graph.graph_id, base=50)
    for op in (fits, inline):
        graph.add_transfer_op(op)
    engine.scheduler.add_transfer_graph(graph)
    engine.scheduler.schedule([])
    _dispatch(engine, [fits, inline])
    assert _free_slots(pool) == 6

    engine._handle_failed_op(inline.op_id)
    assert graph.graph_id in engine._failed_graph_ids
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.empty()  # the sibling is still in flight

    engine._handle_failed_op(fits.op_id)
    engine._emit_drained_graph_failures()
    message = engine.completed_queue.get_nowait()
    assert message.is_graph_failed() and message.graph_id == graph.graph_id
    assert _free_slots(pool) == 8 and not engine.op_id_to_op


def test_finished_inline_op_completes_once_and_frees_nothing_twice():
    pool = SharedOpPool(8, ROW)
    engine = _Engine(pool)
    graph = TransferOpGraph.create_empty_graph()
    first = _op(ROW + 2, TransferType.DISK2H, graph.graph_id)
    second = _op(ROW + 2, TransferType.H2D, graph.graph_id, base=20)
    graph.add_transfer_op(first)
    graph.add_transfer_op(second)
    graph.add_dependency(second.op_id, first.op_id)
    engine.scheduler.add_transfer_graph(graph)
    _, ready = engine.scheduler.schedule([])
    assert [op.op_id for op in ready] == [first.op_id]
    _dispatch(engine, ready)

    finished = []
    engine._finalize_op(first, finished)
    assert finished == [first]
    done, ready = engine.scheduler.schedule(finished)
    assert [op.op_id for op in ready] == [second.op_id] and not done
    _dispatch(engine, ready)
    finished = []
    engine._finalize_op(second, finished)
    done, _ = engine.scheduler.schedule(finished)
    assert done == [graph.graph_id]
    assert _free_slots(pool) == 8 and pool.num_inline_ops == 2
