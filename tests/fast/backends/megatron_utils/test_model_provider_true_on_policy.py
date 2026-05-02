import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-fast")


def _make_args():
    return Namespace(
        custom_model_provider_path=None,
        megatron_to_hf_mode="raw",
        transformer_impl="local",
        spec=None,
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=True,
        multi_latent_attention=False,
        moe_use_legacy_grouped_gemm=False,
        normalization="RMSNorm",
        fp8_param_gather=False,
        padded_vocab_size=151936,
        max_position_embeddings=4096,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=False,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=1000000,
        use_rope_scaling=False,
        mtp_num_layers=0,
    )


def test_local_model_provider_passes_true_on_policy_spec_flags(monkeypatch):
    megatron_path = Path.cwd().parent / "Megatron-LM"
    if megatron_path.exists():
        sys.path.insert(0, str(megatron_path))

    from miles.backends.megatron_utils import model_provider as provider_module

    captured = {}

    def fake_core_transformer_config_from_args(_args):
        return SimpleNamespace(
            hidden_size=2560,
            use_kitchen=False,
            true_on_policy_contract="qwen3_dense_true_on_policy_v1",
            use_kitchen_attention=False,
            kitchen_attention_backend="sdpa",
        )

    def fake_get_gpt_layer_local_spec(**kwargs):
        captured.update(kwargs)
        return "layer-spec"

    class FakeGPTModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(
        provider_module,
        "core_transformer_config_from_args",
        fake_core_transformer_config_from_args,
    )
    monkeypatch.setattr(
        provider_module,
        "get_gpt_layer_local_spec",
        fake_get_gpt_layer_local_spec,
    )
    monkeypatch.setattr(provider_module, "GPTModel", FakeGPTModel)

    provider = provider_module.get_model_provider_func(_make_args())
    model = provider()

    assert model.kwargs["transformer_layer_spec"] == "layer-spec"
    assert captured["normalization"] == "RMSNorm"
    assert captured["use_true_on_policy_backend"] is True
    assert captured["use_kitchen"] is False
    assert captured["use_kitchen_attention"] is False
    assert captured["kitchen_attention_backend"] == "sdpa"


def test_bridge_model_provider_uses_true_on_policy_local_spec(monkeypatch):
    from miles.backends.megatron_utils import model_provider as provider_module

    captured = {}

    class FakeBridgeProvider:
        def __init__(self):
            self.tensor_model_parallel_size = 1
            self.pipeline_model_parallel_size = 1
            self.expert_model_parallel_size = 1
            self.expert_tensor_parallel_size = 1
            self.sequence_parallel = False
            self.context_parallel_size = 1
            self.attention_softmax_in_fp32 = False
            self.attention_backend = "auto"
            self.variable_seq_lengths = False
            self.moe_token_dispatcher_type = "alltoall"
            self.moe_router_bias_update_rate = 0.0
            self.moe_aux_loss_coeff = 0.0
            self.moe_permute_fusion = True
            self.batch_invariant_mode = False
            self.apply_rope_fusion = True
            self.use_cpu_initialization = False
            self.bias_activation_fusion = True
            self.transformer_impl = "transformer_engine"
            self.true_on_policy_contract = None
            self.transformer_layer_spec = "bridge-default-spec"
            self.finalized = False

        def finalize(self):
            self.finalized = True

        def provide(self, pre_process=True, post_process=True, vp_stage=None):
            layer_spec = self.transformer_layer_spec(self, vp_stage=vp_stage)
            return SimpleNamespace(
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=vp_stage,
                layer_spec=layer_spec,
            )

    fake_provider = FakeBridgeProvider()

    class FakeBridge:
        def to_megatron_provider(self, load_weights=False):
            captured["load_weights"] = load_weights
            return fake_provider

    class FakeAutoBridge:
        @staticmethod
        def from_hf_pretrained(path, trust_remote_code=False):
            captured["hf_path"] = path
            captured["trust_remote_code"] = trust_remote_code
            return FakeBridge()

    def fake_get_gpt_decoder_block_spec(config, use_transformer_engine, vp_stage=None):
        captured["config"] = config
        captured["use_transformer_engine"] = use_transformer_engine
        captured["vp_stage"] = vp_stage
        return "true-on-policy-block-spec"

    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge",
        SimpleNamespace(AutoBridge=FakeAutoBridge),
    )
    monkeypatch.setattr(
        provider_module,
        "get_gpt_decoder_block_spec",
        fake_get_gpt_decoder_block_spec,
    )

    args = Namespace(
        custom_model_provider_path=None,
        megatron_to_hf_mode="bridge",
        hf_checkpoint="/tmp/hf",
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
        context_parallel_size=1,
        attention_softmax_in_fp32=True,
        attention_backend="flash",
        variable_seq_lengths=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_bias_update_rate=None,
        moe_aux_loss_coeff=0.0,
        moe_permute_fusion=False,
        batch_invariant_mode=True,
        apply_rope_fusion=False,
        use_cpu_initialization=True,
        bias_swiglu_fusion=False,
        decoder_first_pipeline_num_layers=None,
        decoder_last_pipeline_num_layers=None,
        true_on_policy_contract="qwen3_moe_true_on_policy_v1",
    )

    provider = provider_module.get_model_provider_func(args)
    model = provider(vp_stage=1)

    assert captured["hf_path"] == "/tmp/hf"
    assert captured["trust_remote_code"] is True
    assert captured["load_weights"] is False
    assert fake_provider.finalized is True
    assert fake_provider.transformer_impl == "local"
    assert fake_provider.true_on_policy_contract == "qwen3_moe_true_on_policy_v1"
    assert fake_provider.attention_backend.name == "flash"
    assert fake_provider.moe_permute_fusion is False
    assert fake_provider.batch_invariant_mode is True
    assert fake_provider.apply_rope_fusion is False
    assert fake_provider.use_cpu_initialization is True
    assert fake_provider.bias_activation_fusion is False
    assert captured["config"] is fake_provider
    assert captured["use_transformer_engine"] is False
    assert captured["vp_stage"] == 1
    assert model.layer_spec == "true-on-policy-block-spec"


def test_bridge_plugin_globalizes_pp_decoder_layer_names():
    from miles_plugins.megatron_bridge import _globalize_decoder_layer_name

    assert (
        _globalize_decoder_layer_name(
            "decoder.layers.0.mlp.experts.weight1",
            layer_offset=24,
        )
        == "decoder.layers.24.mlp.experts.weight1"
    )
    assert (
        _globalize_decoder_layer_name(
            "module.module.decoder.layers.23.self_attention.linear_qkv.weight",
            layer_offset=24,
        )
        == "module.module.decoder.layers.47.self_attention.linear_qkv.weight"
    )
    assert (
        _globalize_decoder_layer_name(
            "embedding.word_embeddings.weight",
            layer_offset=24,
        )
        == "embedding.word_embeddings.weight"
    )
