from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("decode", [False, True])
def test_expanded_kv_keeps_causal_gqa_outputs_and_gradients(decode):
    from types import SimpleNamespace

    from training.runtime import expanded_kv_attention

    torch.manual_seed(42)
    q = torch.randn(1, 4, 1 if decode else 7, 8, requires_grad=True)
    k = torch.randn(1, 2, 7, 8, requires_grad=True)
    v = torch.randn(1, 2, 7, 8, requires_grad=True)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, enable_gqa=True, is_causal=not decode
    )
    actual, _ = expanded_kv_attention(SimpleNamespace(is_causal=True), q, k, v, None)
    torch.testing.assert_close(actual.transpose(1, 2), expected)
    expected_grads = torch.autograd.grad(expected.sum(), (q, k, v), retain_graph=True)
    actual_grads = torch.autograd.grad(actual.sum(), (q, k, v))
    for a, b in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(a, b)


def test_completion_only_projection_matches_full_loss_and_gradients():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from training.runtime import completion_loss

    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
    )
    reference = deepcopy(model)
    ids = torch.tensor([[1, 4, 5, 6, 7, 8, 2]])
    labels = ids.clone()
    labels[:, :4] = -100
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
    expected = reference(**batch).loss
    actual = completion_loss(model, batch, torch)
    torch.testing.assert_close(actual, expected)
    expected.backward()
    actual.backward()
    for (_, p), (_, q) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


def test_dora_inference_caches_only_scales_and_preserves_outputs():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from training.runtime import dora_inference

    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = get_peft_model(
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
            )
        ),
        LoraConfig(task_type="CAUSAL_LM", use_dora=True, r=2, target_modules=["q_proj", "v_proj"]),
    )
    model.eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)
        ids = torch.tensor([[1, 4, 5]])
        expected = model(ids).logits
        with dora_inference(model, torch) as info:
            actual = model(ids).logits
            torch.testing.assert_close(actual, expected)
            assert info["cached_elements"] <= 64
        torch.testing.assert_close(model(ids).logits, expected)


def test_cached_dora_training_preserves_magnitude_and_direction_gradients():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from training.runtime import dora_inference

    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference = get_peft_model(
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=16,
            )
        ),
        LoraConfig(
            task_type="CAUSAL_LM",
            use_dora=True,
            r=2,
            lora_dropout=0,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)
    model = deepcopy(reference)
    ids = torch.tensor([[1, 4, 5, 6]])
    expected = reference(input_ids=ids, labels=ids).loss
    expected.backward()
    with dora_inference(model, torch, training=True):
        actual = model(input_ids=ids, labels=ids).loss
        actual.backward()
    torch.testing.assert_close(actual, expected)
    for (_, p), (_, q) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad)


def test_optimizer_resume_matches_uninterrupted_training(tmp_path):
    import random

    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from training.backend import adapter_hash, train_loaded
    from training.recovery import Recovery

    torch.set_num_threads(2)
    raw = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", unk_token="<unk>")
    tokenizer.chat_template = "{% for m in messages %}{{m.content}} {% endfor %}"
    row = {
        "prompt": [{"role": "user", "content": "a b"}],
        "completion": '{"proposals":[]}',
        "stage": "Plan",
        "symbols": [],
        "source_record_id": "test",
        "request_sha256": "test",
        "original_request": {"messages": [{}, {"content": '{"current_data":{}}'}]},
    }
    manifest = {
        "dataset_sha256": "test",
        "policy": {
            "training": {
                "max_sequence_length": 64,
                "gradient_accumulation": 1,
                "learning_rate": 0.001,
                "max_steps": 3,
                "max_new_tokens": 2,
            },
            "evaluation": {"max_generation_cases": 1},
        },
    }
    identity = {"dataset_sha256": "test", "base": "tiny", "revision": "fixed"}

    def model():
        torch.manual_seed(42)
        random.seed(42)
        value = get_peft_model(
            Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=1,
                    num_key_value_heads=1,
                    head_dim=16,
                    eos_token_id=1,
                )
            ),
            LoraConfig(
                task_type="CAUSAL_LM",
                use_dora=True,
                r=2,
                lora_dropout=0.1,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        return value

    full = tmp_path / "full"
    full.mkdir()
    train_loaded(
        full,
        manifest,
        [row] * 3,
        [row],
        model(),
        tokenizer,
        torch,
        torch.float32,
        Recovery(full, identity),
        device="cpu",
    )
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    state = Recovery(interrupted, identity)
    original_save = state.save_checkpoint

    def cut(step, write):
        original_save(step, write)
        if step == 1:
            raise RuntimeError("power interruption")

    state.save_checkpoint = cut
    with pytest.raises(RuntimeError, match="interruption"):
        train_loaded(
            interrupted,
            manifest,
            [row] * 3,
            [row],
            model(),
            tokenizer,
            torch,
            torch.float32,
            state,
            device="cpu",
        )
    result = train_loaded(
        interrupted,
        manifest,
        [row] * 3,
        [row],
        model(),
        tokenizer,
        torch,
        torch.float32,
        Recovery(interrupted, identity),
        device="cpu",
    )
    assert result["optimizer_steps"] == 3
    assert adapter_hash(full / "adapter") == adapter_hash(interrupted / "adapter")
