"""An isolated random model checks the actual GPU backend without model downloads."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
def test_full_backend_trains_and_evaluates_local_random_qwen(tmp_path, monkeypatch):
    from huggingface_hub import HfApi
    from safetensors.torch import load_file
    from test_dora_pipeline import NOW, example
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from training import pipeline
    from training.backend import adapter_hash, train

    base = tmp_path / "tiny-base"
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=4096,
        bos_token_id=3,
        eos_token_id=2,
        pad_token_id=0,
    )
    Qwen3ForCausalLM(config).save_pretrained(base)
    vocabulary = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "<bos>": 3}
    vocabulary.update({f"token{x}": x for x in range(4, 256)})
    raw = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    tokenizer.save_pretrained(base)
    policy = tmp_path / "policy.toml"
    content = pipeline.POLICY.read_text(encoding="utf-8")
    content = content.replace('base = "Qwen/Qwen3-8B"', f"base = {json.dumps(base.as_posix())}")
    content = content.replace("max_steps = 64", "max_steps = 1").replace(
        "max_new_tokens = 512", "max_new_tokens = 32"
    )
    content = content.replace(
        "long_response_max_new_tokens = 900", "long_response_max_new_tokens = 32"
    )
    policy.write_text(content, encoding="utf-8")
    monkeypatch.setattr(pipeline, "POLICY", policy)
    monkeypatch.setattr(
        HfApi, "model_info", lambda *args, **kwargs: SimpleNamespace(sha="tiny-local")
    )
    example(tmp_path, 1)
    example(tmp_path, 2)
    manifest = pipeline.prepare(tmp_path, NOW)
    folder = tmp_path / "training" / "runs" / manifest["dataset_sha256"][:20]
    result = train(folder)
    assert result["status"] == "candidate_evaluated"
    assert result["optimizer_steps"] == 1
    assert result["use_dora"] is True and result["load_in_4bit"] is True
    assert result["active_model_changed"] is False
    assert result["baseline_completion_nll"] > 0 and result["candidate_completion_nll"] > 0
    assert len(result["generated_cases"]) == 1
    assert (folder / "adapter" / "adapter_model.safetensors").is_file()
    assert train(folder) == result

    example(tmp_path, 3)
    next_manifest = pipeline.prepare(tmp_path, NOW)
    child = Path(next_manifest["run_dir"])
    parent_hash = adapter_hash(folder / "adapter")
    assert next_manifest["parent"]["adapter_sha256"] == parent_hash
    assert next_manifest["train_examples"] == next_manifest["validation_examples"] == 1
    continued = train(child)
    assert continued["parent"] == next_manifest["parent"]
    assert continued["optimizer_steps"] == 1
    assert continued["adapter_sha256"] != parent_hash
    assert adapter_hash(folder / "adapter") == parent_hash
    initial_checkpoint, = (child / "checkpoints").glob("step-000000-*.pt")
    starting_weights = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)["adapter"]
    parent_weights = load_file(folder / "adapter" / "adapter_model.safetensors")
    assert starting_weights.keys() == parent_weights.keys()
    assert all(torch.equal(tensor, parent_weights[name]) for name, tensor in starting_weights.items())
