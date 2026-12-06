"""Linear-attention / Mamba state snapshots held in the FlexKV SWA pool."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from flexkv.common.config import (
    LayerGroupSpec,
    ModelConfig,
    SWAPoolConfig,
)
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType, align_host_block_bytes
from flexkv.integration.sglang.connector import FlexKVConnector, _IndexerBufferGroup
from flexkv.storage.storage_engine import StorageEngine

pytestmark = pytest.mark.unit

PAGE = 16
SLOTS = 5  # GPU state rows, including the padding row


def _state_groups():
    temporal = torch.zeros(3, SLOTS, 2, 4, 4)
    conv = torch.zeros(3, SLOTS, 3, 8, dtype=torch.bfloat16)
    return [
        {"name": "conv0", "buffers": [conv[i] for i in range(3)], "layer_ids": [0, 1, 2]},
        {"name": "temporal1", "buffers": [temporal[i] for i in range(3)], "layer_ids": [0, 1, 2]},
    ]


def _connector(tp=4, user_swa=None, enable_ssd=True):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._state_groups = _state_groups()
    connector._attention_layer_ids = [3]
    connector.page_size = PAGE
    connector.model_config = SimpleNamespace(tp_size_per_node=tp, kv_dim=1, num_kv_heads=1)
    connector.cache_config = SimpleNamespace(
        enable_ssd=enable_ssd, enable_remote=False, enable_gds=False,
        enable_chunked_prefetch=False, swa=None, enable_swa_transfer=False,
    )
    connector.flexkv_config = SimpleNamespace(user_config=SimpleNamespace(swa=user_swa))
    connector._chunked_prefetch = False
    connector._label = "test"
    return connector


def test_state_pool_config_holds_one_slice_per_rank():
    connector = _connector(tp=4, user_swa={"num_cpu_slots": 6, "num_ssd_slots": 9})
    connector._configure_state_pool()
    swa = connector.cache_config.swa

    per_rank = 3 * 3 * 8 * 2 + 3 * 2 * 4 * 4 * 4  # conv bf16 + temporal fp32
    assert swa.snapshot_bytes == 4 * per_rank
    assert swa.rank_sharded
    assert (swa.num_slots, swa.num_ssd_slots) == (6, 9)
    assert swa.window_blocks == 1 and swa.multi_group
    assert swa.num_swa_layers == 6
    # One SWA page is one state slot of every layer of the group.
    assert [g.compress_ratio for g in swa.layer_groups] == [PAGE, PAGE]
    assert [g.head_size for g in swa.layer_groups] == [24, 32]
    assert [g.dtype for g in swa.layer_groups] == [torch.bfloat16, torch.float32]
    assert connector.cache_config.enable_swa_transfer


def test_state_pool_ssd_slots_default_to_cpu_slots_only_with_ssd():
    connector = _connector(user_swa={"num_cpu_slots": 6})
    connector._configure_state_pool()
    assert connector.cache_config.swa.num_ssd_slots == 6

    connector = _connector(user_swa={"num_cpu_slots": 6, "num_ssd_slots": 9}, enable_ssd=False)
    connector._configure_state_pool()
    assert connector.cache_config.swa.num_ssd_slots == 0


def test_single_rank_state_is_not_rank_sharded():
    connector = _connector(tp=1)
    connector._configure_state_pool()
    assert not connector.cache_config.swa.rank_sharded


def test_state_pool_rejects_layerwise(monkeypatch):
    monkeypatch.setenv("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "1")
    with pytest.raises(NotImplementedError):
        _connector()._configure_state_pool()


def test_state_slot_maps_to_one_swa_page():
    connector = _connector()
    mapping = connector._build_swa_slot_mapping(torch.arange(32), state_slot=3)
    assert mapping.tolist() == list(range(3 * PAGE, 4 * PAGE))
    # Full-KV-only work carries no state.
    assert connector._build_swa_slot_mapping(torch.arange(32), state_slot=None) is None


def test_retrieve_without_a_state_slot_is_refused():
    connector = _connector()
    with pytest.raises(ValueError, match="state slot required"):
        connector.retrieve_kv("rid", torch.arange(PAGE))


def test_state_registration_uses_private_rank_slices():
    connector = _connector(tp=4)
    caches, layout, groups, layouts, handles = connector._state_registration()
    assert len(caches) == 6
    assert [lay.num_block for lay in layouts] == [SLOTS, SLOTS]
    assert all(lay.tokens_per_block == 1 and lay.num_kv_heads == 4 for lay in layouts)
    assert layouts[1].head_size == 32
    assert handles[0][2].data_ptr() == connector._state_groups[0]["buffers"][2].data_ptr()
    assert [g.layer_indices for g in groups] == [[0, 1, 2], [0, 1, 2]]


def test_hybrid_attention_groups_use_the_model_layer_ids():
    connector = _connector()
    connector._attention_layer_ids = [3, 7]
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=8)
    kv_caches = [torch.zeros(4 * PAGE, 1, 16)] * 2
    indexer = _IndexerBufferGroup(
        buffers=[torch.zeros(4, 64)] * 2, layer_indices=[0, 1], logical_layer_count=2
    )
    main, idx = connector._build_indexer_layer_group_specs(kv_caches, indexer)
    assert main.layer_indices == [3, 7]
    assert idx.layer_indices == [3, 7]
    ModelConfig(num_layers=8, layer_groups=[main, idx]).freeze()


def test_hybrid_registration_passes_state_groups():
    connector = _connector()
    connector._attention_layer_ids = [3]
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=4)
    connector.tp_client = MagicMock()
    kv_caches = [torch.zeros(4 * PAGE, 1, 16)]
    indexer = _IndexerBufferGroup(
        buffers=[torch.zeros(4, 64)], layer_indices=[0], logical_layer_count=1
    )
    connector._register_standard_to_server(kv_caches, indexer)
    kwargs = connector.tp_client.register_to_server.call_args.kwargs
    assert kwargs["kv_layout"].num_layer == 4
    assert kwargs["gpu_layouts"][0].num_layer == 1
    assert len(kwargs["swa_gpu_layouts"]) == 2
    assert len(kwargs["swa_caches"]) == 6


def test_rank_sharded_state_keeps_a_copy_per_rank():
    engine = StorageEngine.__new__(StorageEngine)
    engine._model_config = SimpleNamespace(tp_size_per_node=4, host_rank_copies=1)
    assert engine._swa_host_copies(SWAPoolConfig(rank_sharded=True)) == 4
    assert engine._swa_host_copies(SWAPoolConfig()) == 1


def test_rank_sharded_host_slot_bytes():
    groups = [
        LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=24, layer_indices=[0, 1, 2],
                       compress_ratio=PAGE, dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=3, num_kv_heads=1, head_size=32, layer_indices=[0, 1, 2],
                       compress_ratio=PAGE, dtype=torch.float32),
    ]
    one = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST, num_layer=6, num_block=2, tokens_per_block=PAGE,
        num_head=1, head_size=1, kv_dim=1, num_kv_heads=1, layer_groups=groups,
    )
    four = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST, num_layer=6, num_block=2, tokens_per_block=PAGE,
        num_head=1, head_size=1, kv_dim=1, num_kv_heads=1, layer_groups=groups, tp_size=4,
    )
    raw = 3 * 24 * 2 + 3 * 32 * 4
    assert one.get_block_stride() == align_host_block_bytes(raw)
    assert four.get_block_stride() == align_host_block_bytes(4 * raw)
