from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.pipeline import (
    digest,
    latest_training_parent,
    validate_answer,
    verified_dataset,
    verified_parent,
)
from training.token_budget import generation_budget, sequence_ids
from us_trader.decision_memory import atomic_json, read_json


def adapter_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(folder.glob("adapter*"))
    if not paths:
        raise ValueError("학습 어댑터 파일이 없습니다.")
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def resume(run_dir: Path) -> dict[str, Any]:
    from training.recovery import Recovery

    manifest, _, _ = verified_dataset(run_dir)
    if not (run_dir / "recovery.json").is_file():
        raise ValueError("저장된 복구 기록이 없어 새 학습을 시작하지 않습니다.")
    revision = read_json(run_dir / "model-revision.json")["revision"]
    state = Recovery(
        run_dir,
        {
            "dataset_sha256": manifest["dataset_sha256"],
            "base": manifest["policy"]["model"]["base"],
            "revision": revision,
        },
    )
    return train(run_dir, evaluation_only=bool(state.state.get("training_complete")))


def tensors(row: dict[str, Any], tokenizer: Any, limit: int, torch: Any, device="cuda"):
    prefix, suffix = sequence_ids(row, tokenizer)
    if len(prefix) + len(suffix) > limit:
        raise ValueError(
            f"{row['request_sha256'][:12]}: 입력·정답 {len(prefix) + len(suffix)}토큰이 "
            f"한도 {limit}를 초과합니다. 요청 전체를 보존하며 임의로 자르지 않습니다."
        )
    return {
        "input_ids": torch.tensor([prefix + suffix], dtype=torch.long, device=device),
        "attention_mask": torch.ones(
            (1, len(prefix) + len(suffix)), dtype=torch.long, device=device
        ),
        "labels": torch.tensor([[-100] * len(prefix) + suffix], dtype=torch.long, device=device),
    }


def train(run_dir: Path, *, evaluation_only=False) -> dict[str, Any]:
    manifest, training, validation = verified_dataset(run_dir)
    if manifest["status"] != "ready":
        return {
            "status": "waiting_for_reviewed_data",
            "reason": "학습·평가 원본이 모두 필요합니다.",
        }
    parent = manifest.get("parent")
    result_path = run_dir / "evaluation.json"
    if result_path.is_file():
        result = read_json(result_path)
        if result["dataset_sha256"] != manifest["dataset_sha256"]:
            raise ValueError("완료된 평가의 자료 해시가 다릅니다.")
        if result["adapter_sha256"] != adapter_hash(run_dir / "adapter"):
            raise ValueError("완료된 어댑터의 해시가 달라졌습니다.")
        if result.get("parent") != parent:
            raise ValueError("완료된 평가의 시작 어댑터 정보가 다릅니다.")
        return result
    policy = manifest["policy"]
    recovery_path = run_dir / "recovery.json"
    explicitly_selected = parent and parent.get("selection") == "explicit"
    if not recovery_path.is_file() and not explicitly_selected:
        if latest_training_parent(run_dir.parent, policy["model"]) != parent:
            raise ValueError("이전 학습이 갱신되었습니다. 최신 어댑터로 자료를 다시 준비하세요.")
    parent_run = verified_parent(run_dir.parent, parent, policy)[0] if parent else None
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_CACHE", str(run_dir.parent.parent / "hf-cache"))
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")
    if shutil.disk_usage(run_dir).free < 40 * 1024**3:
        raise RuntimeError("원본 모델과 후보를 위한 여유 공간 40GiB가 필요합니다.")
    config = policy["training"]
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    model_id = policy["model"]["base"]
    revision_path = run_dir / "model-revision.json"
    if revision_path.is_file():
        revision = read_json(revision_path)["revision"]
    else:
        revision = (
            parent["revision"] if parent
            else policy["model"].get("revision") or HfApi().model_info(model_id).sha
        )
        atomic_json(revision_path, {"base": model_id, "revision": revision})
    if parent and revision != parent["revision"]:
        raise ValueError("이전 어댑터와 원본 모델 revision이 다릅니다.")
    from training.recovery import Recovery
    from training.runtime import configure_attention, restore_frozen_precision

    recovery = Recovery(
        run_dir,
        {"dataset_sha256": manifest["dataset_sha256"], "base": model_id, "revision": revision},
    )
    saved = recovery.state.get("training_complete", False)
    if evaluation_only and not saved:
        raise ValueError("평가만 재개하려면 저장된 학습 완료 상태가 필요합니다.")
    if (run_dir / "adapter").exists() and not saved and recovery.checkpoint() is None:
        raise ValueError(
            "기존 어댑터의 완료 근거가 없어 재학습을 막았습니다. 복구 상태를 확인하세요."
        )
    if saved:
        recovery.bind_adapter(adapter_hash(run_dir / "adapter"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    model.config.use_cache = False
    configure_attention(model, torch)
    if saved:
        model = PeftModel.from_pretrained(model, run_dir / "adapter", is_trainable=False)
    else:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # The base embeddings/head were loaded in this dtype before PEFT upcast them.
        restore_frozen_precision(model, dtype, torch)
        if parent_run:
            model = PeftModel.from_pretrained(model, parent_run / "adapter", is_trainable=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=config["rank"],
                    lora_alpha=config["alpha"],
                    lora_dropout=0.0,
                    target_modules=config["target_modules"],
                    use_dora=True,
                ),
            )
    return train_loaded(
        run_dir, manifest, training, validation, model, tokenizer, torch, dtype, recovery
    )


def train_loaded(
    run_dir, manifest, training, validation, model, tokenizer, torch, dtype, recovery, device="cuda"
):
    """Shared real training/evaluation path; CPU is used only by isolated regression tests."""
    from contextlib import nullcontext

    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    from training.runtime import completion_loss, dora_inference

    policy = manifest["policy"]
    config = policy["training"]
    saved = recovery.state.get("training_complete", False)
    limit = config["max_sequence_length"]
    # Validate every length before applying any gradient; no partial/truncated targets.
    for row in training + validation:
        batch = tensors(row, tokenizer, limit, torch, device)
        del batch

    def autocast():
        return torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext()

    def peak():
        return torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0

    def nll(name):
        model.eval()

        def one(index):
            with torch.no_grad(), autocast():
                batch = tensors(validation[index], tokenizer, limit, torch, device)
                tokens = int((batch["labels"][:, 1:] != -100).sum())
                value = float(completion_loss(model, batch, torch))
            if not math.isfinite(value):
                raise ValueError("평가 손실이 유한하지 않습니다.")
            return {"tokens": tokens, "loss": value}

        rows = recovery.collect(name, len(validation), one)
        return sum(x["loss"] * x["tokens"] for x in rows) / sum(x["tokens"] for x in rows)

    checkpoint = recovery.checkpoint() if not saved else None
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    accumulation = config["gradient_accumulation"]
    if not saved:
        if restored:
            set_peft_model_state_dict(model, restored["adapter"])
            baseline_loss = restored["baseline_loss"]
        else:
            baseline = dora_inference(model, torch) if manifest.get("parent") else model.disable_adapter()
            with baseline:
                baseline_loss = nll("baseline_cases")
        order = restored["order"] if restored else list(range(len(training)))
        if not restored:
            random.shuffle(order)
        if sorted(order) != list(range(len(training))):
            raise ValueError("복구된 학습 자료 순서가 다릅니다.")
        ordered = [training[i] for i in order]
        parameters = [value for value in model.parameters() if value.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
        scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and dtype == torch.float16)
        start = restored["optimizer_steps"] if restored else 0
        if restored:
            optimizer.load_state_dict(restored["optimizer"])
            scaler.load_state_dict(restored["scaler"])
            random.setstate(restored["python_rng"])
            torch.set_rng_state(restored["torch_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state_all(restored["cuda_rng"])
        total = min(math.ceil(len(training) / accumulation), config["max_steps"])

        def save(step):
            state = {
                "adapter": {
                    k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
                },
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "optimizer_steps": step,
                "order": order,
                "baseline_loss": baseline_loss,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            }
            recovery.save_checkpoint(step, lambda path: torch.save(state, path))
            recovery.update(peak_cuda_gib=max(recovery.state.get("peak_cuda_gib", 0), peak()))

        if not restored:
            save(0)
        recovery.update(active_collection=None)
        model.train()
        for step in range(start, total):
            group = ordered[step * accumulation : (step + 1) * accumulation]
            optimizer.zero_grad(set_to_none=True)
            with autocast(), dora_inference(model, torch, training=True):
                if device == "cuda":
                    torch.cuda.empty_cache()
                for row in group:
                    batch = tensors(row, tokenizer, limit, torch, device)
                    loss = completion_loss(model, batch, torch) / len(group)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("학습 손실이 유한하지 않습니다.")
                    scaler.scale(loss).backward()
                    del batch, loss
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            save(step + 1)
            print(f"DoRA optimizer step {step + 1}", flush=True)
        del optimizer, scaler, parameters, restored
        model.save_pretrained(run_dir / "adapter", safe_serialization=True)
        tokenizer.save_pretrained(run_dir / "tokenizer")
        recovery.bind_adapter(adapter_hash(run_dir / "adapter"))
        recovery.update(
            training_complete=True, optimizer_steps=total, baseline_completion_nll=baseline_loss
        )
    else:
        recovery.bind_adapter(adapter_hash(run_dir / "adapter"))

    model.eval()
    cases = validation[: policy["evaluation"]["max_generation_cases"]]
    with torch.no_grad(), autocast(), dora_inference(model, torch):
        if device == "cuda":
            # Release initialization/norm workspaces before growing the KV cache.
            torch.cuda.empty_cache()
        candidate_loss = recovery.state.get("candidate_completion_nll")
        if candidate_loss is None:
            candidate_loss = nll("candidate_cases")
            recovery.update(candidate_completion_nll=candidate_loss)

        def generate(index):
            row = cases[index]
            started = time.perf_counter()
            prompt = tokenizer.apply_chat_template(
                row["prompt"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=False,
            )
            if hasattr(prompt, "input_ids"):
                prompt = prompt.input_ids
            prompt = prompt.to(device)
            expected_tokens = len(
                tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
            )
            budget = generation_budget(config, prompt.shape[1], expected_tokens)
            output = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                do_sample=False,
                logits_to_keep=1,
                max_new_tokens=budget,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            response = tokenizer.decode(output[0, prompt.shape[1] :], skip_special_tokens=True)
            decision_checks = None
            try:
                if (
                    output.shape[1] - prompt.shape[1] >= budget
                    and int(output[0, -1]) != tokenizer.eos_token_id
                ):
                    raise ValueError("응답이 출력 한도에서 잘렸습니다.")
                request = row.get("evaluation_request", row["original_request"])
                answer = validate_answer(
                    row["stage"],
                    json.loads(response),
                    row["symbols"],
                    json.loads(request["messages"][1]["content"])["current_data"],
                )
                if "evaluation_request" in row:
                    from training.day_plan import checks

                    decision_checks = checks(answer, request)
                error = None
            except (ValueError, TypeError) as exc:
                error = str(exc)
            result = {
                "source_record_id": row["source_record_id"],
                "request_sha256": row["request_sha256"],
                "stage": row["stage"],
                "response": response,
                "expected": row["completion"],
                "validation_error": error,
                "output_tokens": output.shape[1] - prompt.shape[1],
                "max_new_tokens": budget,
                "elapsed_seconds": time.perf_counter() - started,
            }
            if "evaluation_request" in row:
                result["decision_checks"] = decision_checks
            del prompt, output
            if device == "cuda":
                result["cuda_allocated_gib"] = torch.cuda.memory_allocated() / 1024**3
                result["cuda_reserved_gib"] = torch.cuda.memory_reserved() / 1024**3
                torch.cuda.empty_cache()
            return result

        generated = recovery.collect("generated_cases", len(cases), generate)
    result = {
        "status": "candidate_evaluated",
        "trained_at": datetime.now(UTC).isoformat(),
        "dataset_sha256": manifest["dataset_sha256"],
        "base": recovery.identity["base"],
        "revision": recovery.identity["revision"],
        "adapter_sha256": adapter_hash(run_dir / "adapter"),
        "use_dora": True,
        "load_in_4bit": True,
        "optimizer_steps": recovery.state["optimizer_steps"],
        "baseline_completion_nll": recovery.state["baseline_completion_nll"],
        "candidate_completion_nll": candidate_loss,
        "peak_cuda_gib": max(recovery.state.get("peak_cuda_gib", 0), peak()),
        "peak_cuda_scope": recovery.state.get("peak_cuda_scope", "training_and_evaluation"),
        "runtime_version": 2,
        "generated_cases": generated,
        "active_model_changed": False,
        "interpretation": "손실·형식 검사는 매매 성능 검증이 아닙니다. 운영 모델과 별도 비교가 필요합니다.",
    }
    if manifest.get("parent"):
        result["parent"] = manifest["parent"]
    atomic_json(run_dir / "evaluation.json", result)
    return result


def import_model(run_dir: Path) -> dict[str, Any]:
    manifest, _, _ = verified_dataset(run_dir)
    evaluation = read_json(run_dir / "evaluation.json")
    if evaluation["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("평가와 학습 자료의 해시가 다릅니다.")
    if evaluation["adapter_sha256"] != adapter_hash(run_dir / "adapter"):
        raise ValueError("평가 후 어댑터가 변경되었습니다.")
    if not evaluation["generated_cases"] or any(
        row["validation_error"] for row in evaluation["generated_cases"]
    ):
        raise ValueError("생성 응답의 형식·종목·비중 검사 실패가 있어 등록을 보류합니다.")
    existing_path = run_dir / "ollama-model.json"
    if existing_path.is_file():
        return read_json(existing_path)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        evaluation["base"],
        revision=evaluation["revision"],
        dtype=torch.float16,
        device_map={"": "cpu"},
        trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(base, run_dir / "adapter").merge_and_unload()
    merged = (run_dir / "merged").resolve()
    if not merged.is_relative_to(run_dir.resolve()):
        raise ValueError("병합 경로를 확인하세요.")
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(run_dir / "tokenizer").save_pretrained(merged)
    modelfile = run_dir / "Modelfile"
    modelfile.write_text(f'FROM "{merged.as_posix()}"\n', encoding="utf-8")
    name = "us-trader-dora-" + evaluation["dataset_sha256"][:12]
    subprocess.run(["ollama", "create", name, "-f", str(modelfile), "-q", "q4_K_M"], check=True)
    subprocess.run(["ollama", "show", name], check=True, capture_output=True)
    result = {
        "status": "candidate_registered",
        "model": name,
        "previous_model": configured_model(),
        "active_model_changed": False,
        "dataset_sha256": evaluation["dataset_sha256"],
        "next_step": "원래 운영 모델과 같은 미사용 입력으로 비교한 후 메인이 적용 여부를 결정합니다.",
    }
    atomic_json(existing_path, result)
    # The exact original weights remain cached; retain small adapter and evaluation artifacts.
    if merged.is_relative_to(run_dir.resolve()) and merged.name == "merged":
        shutil.rmtree(merged)
    return result


def configured_model() -> str:
    from us_trader.config import Settings

    return Settings.load().model


def compare(run_dir: Path) -> dict[str, Any]:
    import httpx

    from us_trader.config import Settings

    manifest, _, validation = verified_dataset(run_dir)
    candidate = read_json(run_dir / "ollama-model.json")["model"]
    settings = Settings.load()
    cases = validation[: manifest["policy"]["evaluation"]["max_generation_cases"]]
    reports = {}
    with httpx.Client(base_url=settings.ollama_url, timeout=600, trust_env=False) as client:
        for name in [settings.model, candidate]:
            rows = []
            for row in cases:
                request = dict(row["original_request"])
                request.update(model=name, keep_alive=0, stream=False, think=False)
                response = client.post("/api/chat", json=request)
                response.raise_for_status()
                body = response.json()
                text = body["message"]["content"]
                try:
                    if body.get("done_reason") == "length":
                        raise ValueError("응답이 출력 한도에서 잘렸습니다.")
                    validate_answer(
                        row["stage"],
                        json.loads(text),
                        row["symbols"],
                        json.loads(row["original_request"]["messages"][1]["content"])[
                            "current_data"
                        ],
                    )
                    error = None
                except (ValueError, TypeError) as exc:
                    error = str(exc)
                rows.append(
                    {
                        "source_record_id": row["source_record_id"],
                        "request_sha256": row["request_sha256"],
                        "stage": row["stage"],
                        "response": text,
                        "expected": row["completion"],
                        "validation_error": error,
                    }
                )
            reports[name] = rows
    result = {
        "status": "comparison_ready",
        "baseline_model": settings.model,
        "candidate_model": candidate,
        "dataset_sha256": manifest["dataset_sha256"],
        "responses": reports,
        "compared_at": datetime.now(UTC).isoformat(),
        "active_model_changed": False,
    }
    atomic_json(run_dir / "comparison.json", result)
    return result


def activate(run_dir: Path) -> dict[str, Any]:
    from dotenv import set_key

    from training.pipeline import ROOT
    from us_trader.config import Settings

    manifest, _, _ = verified_dataset(run_dir)
    evaluation = read_json(run_dir / "evaluation.json")
    comparison = read_json(run_dir / "comparison.json")
    decision = read_json(run_dir / "promotion.json")
    registered = read_json(run_dir / "ollama-model.json")
    if (
        evaluation["dataset_sha256"] != manifest["dataset_sha256"]
        or registered["dataset_sha256"] != manifest["dataset_sha256"]
    ):
        raise ValueError("등록·평가의 자료 해시가 현재 실행과 다릅니다.")
    if comparison["candidate_model"] != registered["model"]:
        raise ValueError("실제 등록한 후보와 비교 모델이 다릅니다.")
    if evaluation["adapter_sha256"] != adapter_hash(run_dir / "adapter"):
        raise ValueError("평가 후 어댑터 변경을 확인했습니다.")
    if comparison["dataset_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("비교 자료가 현재 학습과 다릅니다.")
    if decision.get("promote") is not True or decision.get("comparison_sha256") != digest(
        comparison
    ):
        raise ValueError("현재 비교 결과에 연결된 메인의 채택 판정이 필요합니다.")
    from training.pipeline import aware

    if not aware(comparison["compared_at"]) <= aware(decision["reviewed_at"]) <= datetime.now(UTC):
        raise ValueError("메인 채택 판정의 시각이 잘못됐습니다.")
    roles = {"day_trader", "ai_berkshire", "tradingagents"}
    reports = decision.get("review_reports", {})
    if (
        set(reports) != roles
        or len(set(reports.values())) != 3
        or any(
            not Path(path).is_absolute() or not Path(path).is_file() for path in reports.values()
        )
    ):
        raise ValueError("세 전담의 실제 비교 보고서가 필요합니다.")
    if not str(decision.get("reason", "")).strip():
        raise ValueError("채택한 근거가 필요합니다.")
    candidate = comparison["candidate_model"]
    if not comparison["responses"][candidate] or any(
        row["validation_error"] for row in comparison["responses"][candidate]
    ):
        raise ValueError("후보 응답의 형식 검사가 실패했습니다.")
    settings = Settings.load()
    if settings.model != comparison["baseline_model"]:
        raise ValueError("비교 이후 운영 모델이 바뀌었습니다. 다시 비교해야 합니다.")
    env = ROOT / ".env"
    if not env.is_file():
        raise ValueError("기존 프로젝트 설정 파일이 없습니다.")
    subprocess.run(["ollama", "show", candidate], check=True, capture_output=True)
    set_key(str(env), "OLLAMA_MODEL", candidate, quote_mode="never")
    result = {
        "status": "selected_for_next_start",
        "previous_model": settings.model,
        "model": candidate,
        "reason": decision["reason"],
        "changed_at": datetime.now(UTC).isoformat(),
        "running_process_restarted": False,
    }
    atomic_json(run_dir / "activation.json", result)
    return result


def self_test() -> dict[str, Any]:
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Qwen3Config, Qwen3ForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")
    with tempfile.TemporaryDirectory(prefix="us-trader-dora-check-") as name:
        folder = Path(name).resolve()
        if not folder.is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise ValueError("임시 검사 경로가 잘못됐습니다.")
        config = Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        Qwen3ForCausalLM(config).save_pretrained(folder / "base")
        base = AutoModelForCausalLM.from_pretrained(
            folder / "base",
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            ),
        )
        quantized = sum(isinstance(layer, bnb.nn.Linear4bit) for layer in base.modules())
        model = get_peft_model(
            prepare_model_for_kbit_training(base),
            LoraConfig(
                task_type="CAUSAL_LM",
                use_dora=True,
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
            ),
        )
        trainable = {key: value for key, value in model.named_parameters() if value.requires_grad}
        assert any("lora_magnitude_vector" in key for key in trainable)
        before = {key: value.detach().clone() for key, value in trainable.items()}
        optimizer = torch.optim.AdamW(trainable.values(), lr=0.001)
        model.train()
        ids = torch.randint(3, 256, (1, 32), device="cuda")
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        assert all(
            value.grad is None or bool(torch.isfinite(value.grad).all())
            for value in trainable.values()
        )
        optimizer.step()
        assert quantized > 0 and any(
            not torch.equal(before[key], value) for key, value in trainable.items()
        )
        model.save_pretrained(folder / "adapter", safe_serialization=True)
        restored = AutoModelForCausalLM.from_pretrained(folder / "base")
        merged = PeftModel.from_pretrained(restored, folder / "adapter").merge_and_unload()
        assert merged(input_ids=ids.cpu()).logits.shape == (1, 32, 256)
        return {
            "status": "passed",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "quantized_layers": quantized,
            "dora_trainable_parameters": sum(p.numel() for p in trainable.values()),
            "finite_loss": float(loss.detach()),
            "adapter_updated": True,
            "merge_verified": True,
            "scope": "작은 무작위 Qwen3의 CUDA 4비트 DoRA 검사. 실제 8B 메모리·성능 검증은 아닙니다.",
        }
