import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import v1_train  # noqa: E402

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the DeltaNet kernels run on a GPU")


@pytest.fixture(scope="module")
def tiny():
    if not torch.cuda.is_available():
        pytest.skip("the DeltaNet kernels run on a GPU")
    from transformers import AutoConfig
    from transformers.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    try:
        config = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    except OSError:
        pytest.skip("the Qwen3.5 config is not in the local cache")
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 128, 4
    text.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 32
    text.linear_num_value_heads, text.linear_num_key_heads, text.linear_key_head_dim, text.linear_value_head_dim = 4, 2, 16, 16
    vision.depth, vision.hidden_size, vision.intermediate_size, vision.num_heads, vision.out_hidden_size = 1, 32, 64, 2, 64
    torch.manual_seed(0)
    return Qwen3_5ForConditionalGeneration(config).cuda().to(torch.bfloat16)


def row(length, supervised_from, skip=None):
    ids = torch.randint(0, 1000, (1, length)).cuda()
    labels = ids.clone()
    labels[:, :supervised_from] = -100
    if skip:
        labels[:, skip[0]:skip[1]] = -100
    return ids, labels


@needs_gpu
def test_the_loss_equals_the_models_own_loss_over_the_supervised_tokens(tiny):
    ids, labels = row(256, 100, (150, 200))
    assert v1_train.supervised_loss(tiny, ids, labels).item() == pytest.approx(tiny(input_ids=ids, labels=labels).loss.item(), abs=1e-4)


@needs_gpu
def test_two_rows_normalised_by_the_pooled_count_equal_the_token_mean(tiny):
    first, second = row(256, 100), row(180, 60)
    count = int((first[1][0, 1:] != -100).sum() + (second[1][0, 1:] != -100).sum())

    def token_sum(ids, labels):
        logits = tiny(input_ids=ids).logits[0, :-1].float()
        target = labels[0, 1:]
        return torch.nn.functional.cross_entropy(logits[target != -100], target[target != -100], reduction="sum")

    pooled = v1_train.supervised_loss(tiny, *first, count) + v1_train.supervised_loss(tiny, *second, count)
    assert pooled.item() == pytest.approx(((token_sum(*first) + token_sum(*second)) / count).item(), abs=1e-4)


@needs_gpu
def test_gradients_reach_the_language_model_and_not_the_vision_tower(tiny):
    tiny.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tiny.train()
    for name, parameter in tiny.named_parameters():
        parameter.requires_grad = "visual" not in name
        parameter.grad = None
    v1_train.supervised_loss(tiny, *row(200, 50)).backward()
    assert all(p.grad is not None for n, p in tiny.named_parameters() if "visual" not in n)
    assert all(p.grad is None for n, p in tiny.named_parameters() if "visual" in n)


def test_the_lora_targets_match_only_language_model_projections():
    import re

    pattern = re.compile(v1_train.LORA_TARGETS)
    assert pattern.fullmatch("model.language_model.layers.3.linear_attn.in_proj_qkv")
    assert pattern.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert not pattern.fullmatch("model.language_model.layers.3.linear_attn.in_proj_a")
    assert not pattern.fullmatch("model.language_model.layers.3.linear_attn.in_proj_b")
    assert not pattern.fullmatch("model.visual.blocks.0.attn.q_proj")


def test_the_loader_puts_back_the_float32_tensors_that_bf16_loading_rounds():
    try:
        model = v1_train.load_model("4B", "bfloat16")
    except OSError:
        pytest.skip("the Qwen3.5-4B weights are not in the local cache")
    kinds = {(n.rsplit(".", 1)[-1], p.dtype) for n, p in model.named_parameters() if n.endswith("A_log") or n.endswith("dt_bias") or n.endswith("linear_attn.norm.weight")}
    assert kinds == {("A_log", torch.float32), ("weight", torch.float32), ("dt_bias", torch.bfloat16)}


def test_the_dft_objective_weights_each_token_loss_by_its_probability():
    import math
    import torch
    from types import SimpleNamespace
    import v1_train as T

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(2, 3, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 0.0], [-2.0, 0.0]]))
            self.model = lambda input_ids: SimpleNamespace(last_hidden_state=torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]))

    core = Core()
    ids = torch.tensor([[0, 0, 0]])
    labels = torch.tensor([[-100, 0, 2]])  # targets: a likely token (0) and an unlikely one (2)
    p = torch.tensor([2.0, 0.0, -2.0]).softmax(-1)
    ce = -(math.log(p[0]) + math.log(p[2])) / 2
    dft = -(p[0] * math.log(p[0]) + p[2] * math.log(p[2])) / 2
    assert abs(float(T.supervised_loss(core, ids, labels)) - ce) < 1e-5
    assert abs(float(T.supervised_loss(core, ids, labels, objective="dft")) - dft) < 1e-5

    # psft: -ratio per token; a token whose probability rose past 1+eps since the snapshot is held at 1+eps and gets no gradient
    old = torch.log(torch.stack([p[0] / 1.5, p[2]]))  # token 0 rose 1.5x (clipped), token 2 unchanged
    loss = T.supervised_loss(core, ids, labels, objective="psft", old_logp=old)
    assert abs(float(loss) - (-(1.28 + 1.0) / 2)) < 1e-5
    loss.backward()
    grad_clipped_only = core.lm_head.weight.grad.clone()
    core.lm_head.weight.grad = None
    (-torch.log_softmax(core.lm_head(torch.tensor([1.0, 0.0])), -1)[2] / 2).backward()
    assert torch.allclose(grad_clipped_only, core.lm_head.weight.grad, atol=1e-5)  # at ratio 1 the PSFT gradient is the CE gradient of that token


def test_write_like_base_keeps_the_base_dtypes_and_files(tmp_path):
    """Full fine-tuning checkpoints: trained tensors go in at the base's dtype (float32 decay and norms stay float32), the rest and the tokenizer
    files are copied, and a trained tensor the base does not name is an error rather than a stale weight."""
    from safetensors.torch import load_file, save_file

    base = tmp_path / "base"
    base.mkdir()
    save_file({"layers.0.linear_attn.A_log": torch.zeros(4, dtype=torch.float32), "layers.0.mlp.up_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
               "mtp.fc.weight": torch.ones(2, dtype=torch.bfloat16)}, base / "model.safetensors")
    for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
        (base / name).write_text(name)
    trained = {"layers.0.linear_attn.A_log": torch.full((4,), 0.123456789, dtype=torch.float32), "layers.0.mlp.up_proj.weight": torch.full((2, 2), 0.5)}
    replaced, total = v1_train.write_like_base(base, tmp_path / "out", trained)
    written = load_file(tmp_path / "out" / "model.safetensors")
    assert (replaced, total) == (2, 3)
    assert written["layers.0.linear_attn.A_log"].dtype == torch.float32 and written["layers.0.linear_attn.A_log"][0].item() == pytest.approx(0.123456789, abs=1e-7)
    assert written["layers.0.mlp.up_proj.weight"].dtype == torch.bfloat16 and written["layers.0.mlp.up_proj.weight"][0, 0].item() == 0.5
    assert torch.equal(written["mtp.fc.weight"], torch.ones(2, dtype=torch.bfloat16))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json"]
    with pytest.raises(ValueError, match="not in"):
        v1_train.write_like_base(base, tmp_path / "out2", {**trained, "lm_head.extra": torch.zeros(1)})


@needs_gpu
def test_psft_full_mode_old_policy_is_a_frozen_copy_that_refresh_0_keeps(tiny):
    """Full fine-tuning PSFT: the old log-probabilities are the model's own at the start (a bf16 copy, decay and norms float32), and with
    refresh 0 they stay those of the starting model after the weights move; the copy never takes gradients."""
    import copy
    from types import SimpleNamespace

    model = copy.deepcopy(tiny).float()
    ids, labels = row(128, 40)
    trainer = SimpleNamespace(_old=None, refresh=0, state=SimpleNamespace(global_step=0))
    old_logp = lambda: v1_train.trainer_class().old_logp_full(trainer, model, {"input_ids": ids, "labels": labels})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        first = old_logp()
        logits = model(input_ids=ids).logits[0, :-1].float()
    target = labels[0, 1:]
    own = -torch.nn.functional.cross_entropy(logits[target != -100], target[target != -100], reduction="none")
    assert torch.allclose(first, own, atol=0.05)
    copy_ = trainer._old[1]
    assert all(not p.requires_grad for p in copy_.parameters())
    assert all(p.dtype == (torch.float32 if n.endswith("A_log") or n.endswith("linear_attn.norm.weight") else torch.bfloat16) for n, p in copy_.named_parameters())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    trainer.state.global_step = 50
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(old_logp(), first)      # refresh 0: still the starting model
