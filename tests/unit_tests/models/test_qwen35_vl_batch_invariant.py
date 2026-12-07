# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Batch-invariance tests for Qwen3.5-VL vision encoder and multimodal forward."""

import pytest
import torch

from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLBridge
from megatron.bridge.models.qwen_vl.qwen35_vl_builder import Qwen35VLModelBuilder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    set_batch_invariant_mode,
    te_supports_batch_invariant_attention,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.core.tuning import set_deterministic_mode
from tests.unit_tests.test_utilities import Utils

try:
    from flash_attn.cute import flash_attn_varlen_func as _fa4_varlen_func  # noqa: F401

    HAVE_FA4 = True
except ImportError:
    HAVE_FA4 = False

_BIK_FA_VERSION = 4 if HAVE_FA4 else 3

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not HAVE_FLA, reason="FLA is not installed."),
    pytest.mark.skipif(
        not te_supports_batch_invariant_attention(),
        reason="Batch-invariant attention requires TransformerEngine PR #3204 or >= 2.18.",
    ),
]


@pytest.fixture(autouse=True)
def _enable_deterministic_tuning():
    set_deterministic_mode(True)
    yield
    set_deterministic_mode(None)


def _build_qwen35_vl_model(backend: str, *, vision_head_dim: int = 72):
    """Build a small Qwen3.5-VL dense model (GDN + Gated Attention + ViT) in BI mode."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    vision_heads = 2
    vision_hidden = vision_heads * vision_head_dim
    hf_config = Qwen3_5Config(
        text_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            vocab_size=256,
            full_attention_interval=4,
            dtype="bfloat16",
            rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
            rope_scaling={"mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=vision_hidden,
            intermediate_size=vision_hidden * 2,
            num_heads=vision_heads,
            out_hidden_size=128,
            patch_size=16,
            temporal_patch_size=2,
            in_channels=3,
            spatial_merge_size=2,
            num_position_embeddings=256,
        ),
        tie_word_embeddings=False,
        image_token_id=240,
        video_token_id=241,
        vision_start_token_id=242,
        vision_end_token_id=243,
    )
    model_config = Qwen35VLBridge().hf_config_to_model_config(hf_config)
    model_config.transformer.batch_invariant_mode = True
    model_config.transformer.batch_invariant_backend = backend
    model_config.transformer.attention_backend = AttnBackend.flash
    model_config.transformer.flash_attention_version = _BIK_FA_VERSION
    model_config.transformer.gdn_kernel_backend = "fla"
    model_config.transformer.gdn_pre_gated_delta_rule_fusion = False
    model_config.transformer.gdn_gated_output_norm_fusion = False
    model_config.transformer.bf16 = True
    model_config.transformer.params_dtype = torch.bfloat16
    model_config.transformer.gradient_accumulation_fusion = False
    model_config.transformer.attention_dropout = 0.0
    model_config.transformer.hidden_dropout = 0.0
    model_config.vision_cuda_graph_impl = "none"

    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model = Qwen35VLModelBuilder(model_config).build_model(
        pg_collection, pre_process=True, post_process=True
    )
    return model.cuda().eval()


def _make_vision_inputs(grids: list[tuple[int, int, int]], *, seed: int):
    """Build synthetic patch inputs and grid_thw matching Qwen3-VL vision patch layout."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    patch_dim = 3 * 2 * 16 * 16
    grid_thw = torch.tensor(grids, device="cuda", dtype=torch.long)
    total_patches = int(grid_thw.prod(dim=-1).sum().item())
    pixels = torch.randn(
        total_patches, patch_dim, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    return pixels, grid_thw


@pytest.mark.parametrize("backend", ["te_native", "triton"])
@pytest.mark.parametrize("vision_head_dim", [64, 72])
def test_qwen35_vl_vision_encoder_batch_invariance(backend, vision_head_dim):
    """Target image embeddings are bit-exact across solo and multi-image packed batches."""
    Utils.initialize_model_parallel(1, 1)
    try:
        torch.cuda.set_device(Utils.rank % torch.cuda.device_count())
        model_parallel_cuda_manual_seed(42)
        torch.manual_seed(42)
        model = _build_qwen35_vl_model(backend, vision_head_dim=vision_head_dim)
        vision = model.vision_model
        assert vision.config.batch_invariant_mode is True

        # Non-64-aligned patch totals across different image sizes.
        pix_a, grid_a = _make_vision_inputs([(1, 4, 6)], seed=101)  # 24 patches -> 6 merged
        pix_b, grid_b = _make_vision_inputs([(1, 6, 6)], seed=202)  # 36 patches -> 9 merged
        pix_c, grid_c = _make_vision_inputs([(1, 4, 4)], seed=303)  # 16 patches -> 4 merged

        with torch.no_grad(), set_batch_invariant_mode(True, backend=backend):
            solo_a, _ = vision(hidden_states=pix_a, grid_thw=grid_a)
            packed_pix = torch.cat([pix_b, pix_a, pix_c], dim=0)
            packed_grid = torch.cat([grid_b, grid_a, grid_c], dim=0)
            packed_out, _ = vision(hidden_states=packed_pix, grid_thw=packed_grid)

        offset_a = (6 * 6) // 4
        len_a = (4 * 6) // 4
        assert torch.equal(solo_a, packed_out[offset_a : offset_a + len_a])

        # Verify training backward passes through BI PatchEmbed, TE LayerNormLinear, and Merger.
        vision.train()
        pix_grad = pix_a.detach().clone().requires_grad_(True)
        with set_batch_invariant_mode(True, backend=backend):
            out, _ = vision(hidden_states=pix_grad, grid_thw=grid_a)
            out.sum().backward()
        assert torch.isfinite(pix_grad.grad).all()
        assert torch.isfinite(vision.patch_embed.proj.weight.grad).all()
        assert torch.isfinite(vision.merger.patch_norm.weight.grad).all()
        assert torch.isfinite(vision.merger.patch_norm.bias.grad).all()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("backend", ["te_native", "triton"])
def test_qwen35_vl_multimodal_forward_batch_invariance(backend):
    """Full Qwen3.5-VL (ViT + GDN + Gated Attention) logits are bit-exact across batch sizes."""
    Utils.initialize_model_parallel(1, 1)
    try:
        torch.cuda.set_device(Utils.rank % torch.cuda.device_count())
        model_parallel_cuda_manual_seed(77)
        torch.manual_seed(77)
        model = _build_qwen35_vl_model(backend, vision_head_dim=72)

        image_token_id = model.image_token_id
        vision_start_id = model.vision_start_token_id
        vision_end_id = 243

        # Keep language sequence length 64-aligned (matching te_native's RMSNorm alignment)
        # while vision patch counts (24 vs 16+24=40) stay non-64-aligned.
        pix_a, grid_a = _make_vision_inputs([(1, 4, 6)], seed=11)
        ids_a = torch.tensor(
            [
                [1, 5, vision_start_id]
                + [image_token_id] * 6
                + [vision_end_id]
                + [(10 + i) % 200 for i in range(54)]
            ],
            device="cuda",
            dtype=torch.long,
        )
        pix_b, grid_b = _make_vision_inputs([(1, 4, 4)], seed=22)
        ids_b = torch.tensor(
            [
                [2, 7, 8, vision_start_id]
                + [image_token_id] * 4
                + [vision_end_id]
                + [(30 + i) % 200 for i in range(55)]
            ],
            device="cuda",
            dtype=torch.long,
        )
        text_a = torch.tensor(
            [[(40 + i) % 200 for i in range(64)]], device="cuda", dtype=torch.long
        )
        text_b = torch.tensor(
            [[(90 + i) % 200 for i in range(64)]], device="cuda", dtype=torch.long
        )

        with torch.no_grad(), set_batch_invariant_mode(True, backend=backend):
            logits_a = model(
                input_ids=ids_a,
                position_ids=None,
                attention_mask=None,
                pixel_values=pix_a,
                image_grid_thw=grid_a,
            )
            logits_ba = model(
                input_ids=torch.cat([ids_b, ids_a], dim=0),
                position_ids=None,
                attention_mask=None,
                pixel_values=torch.cat([pix_b, pix_a], dim=0),
                image_grid_thw=torch.cat([grid_b, grid_a], dim=0),
            )
            text_logits_a = model(input_ids=text_a, position_ids=None, attention_mask=None)
            text_logits_ba = model(
                input_ids=torch.cat([text_b, text_a], dim=0), position_ids=None, attention_mask=None
            )

        assert torch.equal(logits_a[0], logits_ba[1])
        assert torch.equal(text_logits_a[0], text_logits_ba[1])
    finally:
        Utils.destroy_model_parallel()
