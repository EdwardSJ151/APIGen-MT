"""Full fine-tuning keeps float32 master weights and must compute in bf16. 2026-12-24: the loss called the inner language model, which `bf16=True` does
not wrap; attention ran in float32, fell back from the flash kernel to the length x length table and asked for 218 GiB. CPU only."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.mark.parametrize("objective", ["ce", "dft", "psft"])
def test_the_full_fine_tuning_loss_computes_in_bf16_on_float32_weights(tmp_path, monkeypatch, objective):
    monkeypatch.setitem(sys.modules, "fla", None)      # the DeltaNet's plain torch code: the Triton kernel needs a GPU
    import v1_train
    from transformers import TrainingArguments
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    config = qwen.Qwen3_5TextConfig(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                    head_dim=16, layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_value_heads=4, linear_num_key_heads=2,
                                    linear_key_head_dim=16, linear_value_head_dim=16, use_cache=False)
    torch.manual_seed(0)
    model = qwen.Qwen3_5ForCausalLM(config).float()
    before = model.lm_head.weight.detach().clone()
    seen, attention = [], torch.nn.functional.scaled_dot_product_attention

    def recorded(q, k, v, **kw):      # the position encoding hands over float32 queries and keys; autocast casts them inside the call, so the result tells
        out = attention(q, k, v, **kw)
        seen.append(out.dtype)
        return out

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recorded)
    ids = torch.randint(0, 1000, (48,)).tolist()
    arguments = TrainingArguments(output_dir=str(tmp_path), bf16=True, use_cpu=True, per_device_train_batch_size=1, max_steps=2, learning_rate=1e-3, report_to=[],
                                  remove_unused_columns=False, save_strategy="no", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = v1_train.trainer_class()(model=model, args=arguments, train_dataset=[{"input_ids": ids, "labels": ids}] * 2, data_collator=v1_train.collate)
    trainer.objective, trainer.refresh = objective, 0
    trainer.train()
    assert seen and set(seen) == {torch.bfloat16}
    assert model.lm_head.weight.dtype == torch.float32 and not torch.equal(before, model.lm_head.weight)


def test_rows_over_the_limit_are_left_out_and_the_probe_takes_the_longest_that_fits():
    datasets = pytest.importorskip("datasets")
    import v1_train

    rows = datasets.Dataset.from_dict({"input_ids": [[0] * n for n in (5, 90, 40, 60)]})
    lengths = lambda d: [len(ids) for ids in d["input_ids"]]
    assert lengths(v1_train.rows_within(rows)) == [5, 90, 40, 60]
    assert lengths(v1_train.rows_within(rows, 60)) == [5, 40, 60]
    assert lengths(v1_train.rows_within(rows, 60, probe=True)) == [60, 60]


@pytest.mark.parametrize("loss_norm", ["token", "row_old"])
def test_accumulated_gradient_is_the_token_mean_or_the_old_row_mean(tmp_path, monkeypatch, loss_norm):
    """2026-12-25 audit: with transformers 5.17 the Trainer never passed the token count (Qwen3.5 says it takes no loss kwargs), so every row weighed
    the same. "token" must give the gradient of the mean over all supervised tokens of the accumulated batch; "row_old" keeps the old per-row mean."""
    monkeypatch.setitem(sys.modules, "fla", None)
    import v1_train
    from transformers import TrainerCallback, TrainingArguments
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    config = qwen.Qwen3_5TextConfig(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                    head_dim=16, layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_value_heads=4, linear_num_key_heads=2,
                                    linear_key_head_dim=16, linear_value_head_dim=16, use_cache=False)
    torch.manual_seed(0)
    model = qwen.Qwen3_5ForCausalLM(config).float()
    rows = []
    for length, supervised_from in ((64, 8), (40, 34)):      # 56 and 6 supervised tokens: the two norms differ a lot
        ids = torch.randint(0, 1000, (length,)).tolist()
        rows.append({"input_ids": ids, "labels": [-100] * supervised_from + ids[supervised_from:]})
    seen = {}

    class Grab(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kw):
            seen["grad"] = model.lm_head.weight.grad.detach().clone()

    arguments = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=1,
                                  learning_rate=0.0, max_grad_norm=0.0, report_to=[], remove_unused_columns=False, save_strategy="no")
    trainer = v1_train.trainer_class()(model=model, args=arguments, train_dataset=rows, data_collator=v1_train.collate, callbacks=[Grab()], loss_norm=loss_norm)
    trainer.refresh = 0
    trainer.train()

    model.zero_grad()
    tensors = [(torch.tensor([r["input_ids"]]), torch.tensor([r["labels"]])) for r in rows]
    count = sum(int((labels[0, 1:] != -100).sum()) for _, labels in tensors)
    if loss_norm == "token":
        expected = sum(v1_train.supervised_loss(model, ids, labels, count) for ids, labels in tensors)
    else:
        expected = sum(v1_train.supervised_loss(model, ids, labels) for ids, labels in tensors) / 2
    expected.backward()
    assert torch.allclose(seen["grad"], model.lm_head.weight.grad, atol=1e-6, rtol=1e-4)
