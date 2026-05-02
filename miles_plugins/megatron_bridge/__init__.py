"""Miles plugin package for ``megatron.bridge`` integration.

Importing this package is enough to:

* register miles' bridge subclasses (e.g.
  :class:`~miles_plugins.megatron_bridge.nemotron_h.MilesNemotronHBridge`) via
  ``@MegatronModelBridge.register_bridge`` so ``AutoBridge`` picks them up
  instead of the upstream defaults;
* install general-purpose shims that make ``megatron.bridge`` cooperate with
  miles infrastructure (e.g. ``ReloadableProcessGroup``).

Every shim / registration is wrapped in try/except so an import-time failure of
one model does not prevent other models from working.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _install_bridge_pp_group_unwrap() -> None:
    """Let ``MegatronParamMapping.broadcast_obj_from_pp_rank`` work with
    miles' :class:`~miles.utils.reloadable_process_group.ReloadableProcessGroup`.

    ``broadcast_obj_from_pp_rank`` calls ``broadcast_object_list`` on
    ``self.pp_group``, which goes through ``_world.pg_group_ranks``. Miles wraps
    every ``ProcessGroup`` in ``ReloadableProcessGroup`` for reload-safety; that
    wrapper is not in ``pg_group_ranks`` so ``get_group_rank`` raises
    ``"Group ... is not registered"``. Temporarily swap in the inner group for
    the duration of the broadcast.
    """
    from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping

    from miles.utils.reloadable_process_group import ReloadableProcessGroup

    if getattr(MegatronParamMapping, "_miles_pp_group_unwrap_installed", False):
        return

    _orig = MegatronParamMapping.broadcast_obj_from_pp_rank

    def broadcast_obj_from_pp_rank(self, obj, name=None):
        if not isinstance(self.pp_group, ReloadableProcessGroup):
            return _orig(self, obj, name)
        saved = self.pp_group
        self.pp_group = saved.group
        try:
            return _orig(self, obj, name)
        finally:
            self.pp_group = saved

    MegatronParamMapping.broadcast_obj_from_pp_rank = broadcast_obj_from_pp_rank
    MegatronParamMapping._miles_pp_group_unwrap_installed = True


try:
    _install_bridge_pp_group_unwrap()
except Exception as _e:  # best-effort
    logger.warning("miles bridge shim _install_bridge_pp_group_unwrap not applied: %s", _e)


# Model-specific bridge subclasses. Each submodule self-installs on import.
# Keep imports here so merely importing ``miles_plugins.megatron_bridge`` is
# enough to pick up every miles bridge (mirrors ``miles_plugins.mbridge``).
try:
    from . import nemotron_h  # noqa: F401
except Exception as _e:  # pragma: no cover - defensive
    logger.warning("miles nemotron_h plugin failed to load: %s", _e)


def _parallel_rank_and_size(rank_fn, size_fn) -> tuple[int, int]:
    try:
        rank = int(rank_fn())
        size = int(size_fn())
    except Exception:
        return 0, 1
    if size <= 0:
        return 0, 1
    return rank, size


def _qwen3_moe_num_experts(bridge: Any) -> int | None:
    hf_config = getattr(bridge, "hf_config", None)
    if hf_config is None:
        return None
    return getattr(hf_config, "num_experts", None) or getattr(hf_config, "num_local_experts", None)


def _local_expert_ids(num_experts: int) -> tuple[int, ...]:
    from megatron.core import parallel_state

    ep_rank, ep_size = _parallel_rank_and_size(
        parallel_state.get_expert_model_parallel_rank,
        parallel_state.get_expert_model_parallel_world_size,
    )
    if num_experts % ep_size != 0:
        raise ValueError(f"num_experts={num_experts} must be divisible by expert parallel size {ep_size}")
    experts_per_rank = num_experts // ep_size
    start = ep_rank * experts_per_rank
    return tuple(range(start, start + experts_per_rank))


def _expert_tensor_rank_and_size() -> tuple[int, int]:
    from megatron.core import parallel_state

    return _parallel_rank_and_size(
        parallel_state.get_expert_tensor_parallel_rank,
        parallel_state.get_expert_tensor_parallel_world_size,
    )


def _slice_weight1_for_expert_tp(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    etp_rank, etp_size = _expert_tensor_rank_and_size()
    if etp_size > 1:
        gate = torch.chunk(gate, etp_size, dim=0)[etp_rank]
        up = torch.chunk(up, etp_size, dim=0)[etp_rank]
    return torch.cat([gate, up], dim=0).t().contiguous()


def _slice_weight2_for_expert_tp(down: torch.Tensor) -> torch.Tensor:
    etp_rank, etp_size = _expert_tensor_rank_and_size()
    if etp_size > 1:
        down = torch.chunk(down, etp_size, dim=1)[etp_rank]
    return down.t().contiguous()


def _reshape_grouped_experts_for_target(expert_weights: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    return torch.stack(expert_weights, dim=0).contiguous().view(target.shape).to(
        device=target.device,
        dtype=target.dtype,
    )


def _register_auto_mapping_types() -> None:
    from megatron.bridge.models.conversion.param_mapping import AutoMapping

    for module_name, parallelism_type in (
        ("LinearCrossEntropyModule", "column"),
        ("SGLangColumnParallelLinear", "column"),
        ("SGLangRowParallelLinear", "row"),
        ("SGLangNorm", "replicated"),
        ("SGLangQKRMSNorm", "replicated"),
        ("SGLangFinalRMSNorm", "replicated"),
    ):
        AutoMapping.register_module_type(module_name, parallelism_type)


def _globalize_decoder_layer_name(param_name: str, layer_offset: int) -> str:
    match = re.match(r"^(.*decoder\.layers\.)(\d+)(\..*)$", param_name)
    if match is None:
        return param_name

    prefix, local_layer, suffix = match.groups()
    return f"{prefix}{int(local_layer) + int(layer_offset)}{suffix}"


def _patch_megatron_bridge_pp_global_layer_names() -> None:
    """Make Megatron Bridge load/export PP stages by global decoder layer id.

    Bridge's default helper derives the global PP layer id from
    ``layer_module.layer_number``. In this Megatron build, PP-local layers are
    constructed with local layer numbers, while the global PP offset lives in
    the TransformerConfig. Without this patch, PP stage 1 for a 48-layer/PP=2
    model is loaded as layers 0..23 instead of 24..47.
    """

    from megatron.bridge.models.conversion import model_bridge as bridge_model_bridge
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

    if getattr(bridge_model_bridge, "_miles_pp_global_layer_name_patch", False):
        return

    original = bridge_model_bridge._megatron_local_name_to_global

    def _apply_ep_global_expert_number(param_name: str, config) -> str:
        ep_group = bridge_model_bridge.parallel_state.get_expert_model_parallel_group()
        if (
            ".mlp.experts.linear_fc" not in param_name
            or bridge_model_bridge.get_pg_size(ep_group) <= 1
            or ".adapter." in param_name
        ):
            return param_name

        num_experts = config.num_moe_experts
        num_experts_per_rank = num_experts // ep_group.size()

        def _update_expert_number(param_name: str, param_type: str) -> str:
            local_expert_number = int(param_name.split(f".{param_type}")[-1])
            global_expert_number = num_experts_per_rank * ep_group.rank() + local_expert_number
            return param_name.replace(
                f".{param_type}{local_expert_number}",
                f".{param_type}{global_expert_number}",
            )

        if ".weight" in param_name:
            return _update_expert_number(param_name, "weight")
        if ".bias" in param_name:
            return _update_expert_number(param_name, "bias")
        return param_name

    def patched_megatron_local_name_to_global(models, config, param_name: str, vp_stage=None) -> str:
        pp_group = bridge_model_bridge.parallel_state.get_pipeline_model_parallel_group()
        if "decoder.layers." not in param_name or bridge_model_bridge.get_pg_size(pp_group) <= 1:
            return original(models, config, param_name, vp_stage)

        pp_rank = bridge_model_bridge.parallel_state.get_pipeline_model_parallel_rank()
        layer_offset = get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank)
        param_name = _globalize_decoder_layer_name(param_name, layer_offset)
        return _apply_ep_global_expert_number(param_name, config)

    bridge_model_bridge._megatron_local_name_to_global = patched_megatron_local_name_to_global
    bridge_model_bridge._miles_pp_global_layer_name_patch = True


def _patch_qwen3_moe_grouped_mlp_mappings() -> None:
    from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping
    from megatron.bridge.models.qwen.qwen3_moe_bridge import Qwen3MoEBridge

    class _GroupedMoEWeight1Mapping(MegatronParamMapping[dict[str, torch.Tensor]]):
        def __init__(
            self,
            megatron_param: str,
            local_expert_ids: tuple[int, ...],
            gate_params: Mapping[int, str],
            up_params: Mapping[int, str],
        ) -> None:
            self.local_expert_ids = tuple(local_expert_ids)
            self.gate_params = dict(gate_params)
            self.up_params = dict(up_params)
            hf_param = {}
            for expert_id in self.local_expert_ids:
                hf_param[f"gate_{expert_id}"] = self.gate_params[expert_id]
                hf_param[f"up_{expert_id}"] = self.up_params[expert_id]
            super().__init__(megatron_param, hf_param)

        @property
        def is_expert(self) -> bool:
            return True

        def hf_to_megatron(self, hf_weights: dict[str, torch.Tensor], megatron_module) -> torch.Tensor:
            target = megatron_module.weight1
            expert_weights = [
                _slice_weight1_for_expert_tp(
                    hf_weights[f"gate_{expert_id}"],
                    hf_weights[f"up_{expert_id}"],
                )
                for expert_id in self.local_expert_ids
            ]
            return _reshape_grouped_experts_for_target(expert_weights, target)

        def megatron_to_hf(self, megatron_weights: torch.Tensor | None, megatron_module) -> dict[str, torch.Tensor]:
            megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))
            if megatron_weights is None:
                return {}
            if self.etp_size != 1:
                logger.warning("Bridge export for grouped MoE weight1 with expert TP>1 is not implemented.")
                return {}

            num_local_experts = len(self.local_expert_ids)
            hidden_size = megatron_module.config.hidden_size if megatron_module is not None else megatron_weights.shape[1]
            experts = megatron_weights.view(num_local_experts, hidden_size, -1)
            outputs = {}
            for local_idx, expert_id in enumerate(self.local_expert_ids):
                gate, up = experts[local_idx].t().contiguous().chunk(2, dim=0)
                outputs[self.gate_params[expert_id]] = gate
                outputs[self.up_params[expert_id]] = up
            return outputs

        def resolve(self, captures: tuple[str, ...]):
            resolved_megatron_param, resolved_hf_param = self._resolve_names(captures)
            gate_params = {
                expert_id: resolved_hf_param[f"gate_{expert_id}"] for expert_id in self.local_expert_ids
            }
            up_params = {expert_id: resolved_hf_param[f"up_{expert_id}"] for expert_id in self.local_expert_ids}
            return type(self)(resolved_megatron_param, self.local_expert_ids, gate_params, up_params)

    class _GroupedMoEWeight2Mapping(MegatronParamMapping[dict[str, torch.Tensor]]):
        def __init__(
            self,
            megatron_param: str,
            local_expert_ids: tuple[int, ...],
            down_params: Mapping[int, str],
        ) -> None:
            self.local_expert_ids = tuple(local_expert_ids)
            self.down_params = dict(down_params)
            hf_param = {
                f"down_{expert_id}": self.down_params[expert_id] for expert_id in self.local_expert_ids
            }
            super().__init__(megatron_param, hf_param)

        @property
        def is_expert(self) -> bool:
            return True

        def hf_to_megatron(self, hf_weights: dict[str, torch.Tensor], megatron_module) -> torch.Tensor:
            target = megatron_module.weight2
            expert_weights = [
                _slice_weight2_for_expert_tp(hf_weights[f"down_{expert_id}"])
                for expert_id in self.local_expert_ids
            ]
            return _reshape_grouped_experts_for_target(expert_weights, target)

        def megatron_to_hf(self, megatron_weights: torch.Tensor | None, megatron_module) -> dict[str, torch.Tensor]:
            megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))
            if megatron_weights is None:
                return {}
            if self.etp_size != 1:
                logger.warning("Bridge export for grouped MoE weight2 with expert TP>1 is not implemented.")
                return {}

            num_local_experts = len(self.local_expert_ids)
            hidden_size = megatron_module.config.hidden_size if megatron_module is not None else megatron_weights.shape[-1]
            experts = megatron_weights.view(num_local_experts, -1, hidden_size)
            return {
                self.down_params[expert_id]: experts[local_idx].t().contiguous()
                for local_idx, expert_id in enumerate(self.local_expert_ids)
            }

        def resolve(self, captures: tuple[str, ...]):
            resolved_megatron_param, resolved_hf_param = self._resolve_names(captures)
            down_params = {
                expert_id: resolved_hf_param[f"down_{expert_id}"] for expert_id in self.local_expert_ids
            }
            return type(self)(resolved_megatron_param, self.local_expert_ids, down_params)

    if getattr(Qwen3MoEBridge, "_miles_true_on_policy_grouped_mlp_patch", False):
        return

    original_mapping_registry = Qwen3MoEBridge.mapping_registry

    def mapping_registry(self):
        registry = original_mapping_registry(self)
        num_experts = _qwen3_moe_num_experts(self)
        if not num_experts:
            return registry

        local_experts = _local_expert_ids(int(num_experts))
        gate_params = {
            expert_id: f"model.layers.*.mlp.experts.{expert_id}.gate_proj.weight"
            for expert_id in local_experts
        }
        up_params = {
            expert_id: f"model.layers.*.mlp.experts.{expert_id}.up_proj.weight"
            for expert_id in local_experts
        }
        down_params = {
            expert_id: f"model.layers.*.mlp.experts.{expert_id}.down_proj.weight"
            for expert_id in local_experts
        }

        mappings = registry.get_all_mappings()
        mappings.extend(
            [
                _GroupedMoEWeight1Mapping(
                    "decoder.layers.*.mlp.experts.weight1",
                    local_experts,
                    gate_params,
                    up_params,
                ),
                _GroupedMoEWeight2Mapping(
                    "decoder.layers.*.mlp.experts.weight2",
                    local_experts,
                    down_params,
                ),
            ]
        )
        return MegatronMappingRegistry(*mappings)

    Qwen3MoEBridge.mapping_registry = mapping_registry
    Qwen3MoEBridge._miles_true_on_policy_grouped_mlp_patch = True


try:
    _register_auto_mapping_types()
    _patch_megatron_bridge_pp_global_layer_names()
    _patch_qwen3_moe_grouped_mlp_mappings()
except ImportError:
    pass
