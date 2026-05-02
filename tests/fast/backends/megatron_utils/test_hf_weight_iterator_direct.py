import pytest

from tests.ci.ci_register import register_cpu_ci

from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
    _resolve_expert_broadcast_src_rank,
)
from miles.backends.megatron_utils.update_weight.update_weight_from_tensor import (
    _weight_audit_name_summary,
)

register_cpu_ci(est_time=5, suite="stage-a-fast")


def test_resolve_expert_broadcast_src_rank_uses_same_pp_peer_in_current_ep_group():
    pp_groups_by_rank = (
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )

    assert (
        _resolve_expert_broadcast_src_rank(
            src_rank=5,
            ep_group_ranks=(0, 1, 2, 3),
            pp_group_ranks_by_rank=pp_groups_by_rank,
            fallback_rank=0,
        )
        == 1
    )


def test_resolve_expert_broadcast_src_rank_keeps_local_ep_source():
    assert (
        _resolve_expert_broadcast_src_rank(
            src_rank=2,
            ep_group_ranks=(0, 1, 2, 3),
            pp_group_ranks_by_rank=((0, 4), (1, 5), (2, 6), (3, 7)),
            fallback_rank=0,
        )
        == 2
    )


def test_resolve_expert_broadcast_src_rank_uses_fallback_without_pp():
    assert (
        _resolve_expert_broadcast_src_rank(
            src_rank=5,
            ep_group_ranks=(0, 1, 2, 3),
            pp_group_ranks_by_rank=None,
            fallback_rank=0,
        )
        == 0
    )


def test_resolve_expert_broadcast_src_rank_rejects_ambiguous_topology():
    with pytest.raises(RuntimeError, match="Could not resolve expert weight broadcast source"):
        _resolve_expert_broadcast_src_rank(
            src_rank=5,
            ep_group_ranks=(0, 2, 3),
            pp_group_ranks_by_rank=((0, 4), (1, 5), (2, 6), (3, 7), (0, 4), (1, 5)),
            fallback_rank=0,
        )


def test_weight_audit_name_summary_reports_layer_coverage_and_duplicates():
    summary = _weight_audit_name_summary(
        [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.2.self_attn.q_proj.weight",
            "module.module.decoder.layers.2.mlp.router.weight",
            "lm_head.weight",
            "lm_head.weight",
        ]
    )

    assert summary["name_count"] == 5
    assert summary["unique_name_count"] == 4
    assert summary["duplicate_count"] == 1
    assert summary["layer_ids"] == [0, 2]
    assert summary["missing_layers_in_range"] == [1]
    assert summary["duplicate_names"] == {"lm_head.weight": 2}
