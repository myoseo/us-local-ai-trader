"""Exact, offline sequence lengths; never truncate a verified trading example."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sequence_ids(row, tokenizer):
    prefix = tokenizer.apply_chat_template(
        row["prompt"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    if hasattr(prefix, "tolist"):
        prefix = prefix.tolist()
    if isinstance(prefix, dict):
        prefix = prefix["input_ids"]
    suffix = tokenizer(row["completion"] + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]
    return prefix, suffix


def token_counts(row, tokenizer):
    prefix, suffix = sequence_ids(row, tokenizer)
    return {"prompt": len(prefix), "completion": len(suffix), "total": len(prefix) + len(suffix)}


def generation_budget(config, prompt_tokens, expected_tokens):
    budget = config["max_new_tokens"]
    if "long_response_max_new_tokens" in config:
        budget = min(config["long_response_max_new_tokens"], max(budget, expected_tokens + 128))
    budget = min(budget, config["max_sequence_length"] - prompt_tokens)
    if budget <= 0:
        raise ValueError("응답을 포함한 전체 토큰 예산이 없습니다.")
    return budget


def measure_rows(rows, policy, data_dir):
    python = ROOT / ".venv-dora/Scripts/python.exe"
    if not python.is_file():
        raise ValueError("정확한 토큰 계산을 위한 .venv-dora 학습 환경이 필요합니다.")
    payload = {"rows": rows, "model": policy["model"], "cache": str(data_dir / "training/hf-cache")}
    result = subprocess.run(
        [str(python), "-X", "utf8", "-m", "training.token_budget"],
        input=json.dumps(payload, ensure_ascii=False).encode(),
        capture_output=True,
        cwd=ROOT,
        timeout=120,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
    )
    if result.returncode:
        raise ValueError(
            "로컬 토크나이저로 길이를 확인하지 못했습니다: "
            + result.stderr.decode("utf-8", errors="replace")[-800:]
        )
    counts = json.loads(result.stdout)
    if len(counts) != len(rows):
        raise ValueError("토큰 측정 결과의 개수가 다릅니다.")
    return counts


if __name__ == "__main__":
    from transformers import AutoTokenizer

    request = json.load(sys.stdin)
    model = request["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["base"],
        revision=model.get("revision"),
        cache_dir=request["cache"],
        local_files_only=True,
        trust_remote_code=False,
    )
    print(json.dumps([token_counts(row, tokenizer) for row in request["rows"]]))
