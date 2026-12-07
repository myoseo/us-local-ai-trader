"""Durable progress for one immutable training run; no model or broker operations."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

from us_trader.decision_memory import atomic_json, read_json


def file_hash(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


class Recovery:
    def __init__(self, run_dir: Path, identity: dict):
        self.run_dir = run_dir.resolve()
        self.path = self.run_dir / "recovery.json"
        self.identity = identity
        self.state = read_json(self.path) if self.path.is_file() else {"identity": identity}
        if self.state.get("identity") != identity:
            raise ValueError("Recovery identity differs from the prepared dataset/revision.")

    def update(self, **values):
        self.state.update(values)
        atomic_json(self.path, self.state)

    def bind_adapter(self, value: str):
        if self.state.get("adapter_sha256", value) != value:
            raise ValueError("Recovery adapter hash changed.")
        self.update(adapter_sha256=value)

    def collect(self, name: str, count: int, evaluate):
        rows = list(self.state.get(name, []))
        if len(rows) > count:
            raise ValueError("Recovery contains too many evaluation cases.")
        self.update(active_collection=name, collection_total=count)
        for index in range(len(rows), count):
            rows.append(evaluate(index))
            self.update(**{name: rows})
            print(f"DoRA {name} {len(rows)}/{count}", flush=True)
        return rows

    def save_checkpoint(self, step: int, write):
        folder = self.run_dir / "checkpoints"
        folder.mkdir(exist_ok=True)
        # A committed checkpoint is immutable. A crash leaves only an unreferenced temp file.
        destination = folder / f"step-{step:06d}-{uuid.uuid4().hex}.pt"
        temporary = destination.with_suffix(".tmp")
        try:
            write(temporary)
            with temporary.open("r+b") as handle:
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            self.update(
                checkpoint_file=destination.name,
                checkpoint_sha256=file_hash(destination),
                optimizer_steps=step,
            )
        finally:
            temporary.unlink(missing_ok=True)

    def checkpoint(self) -> Path | None:
        name = self.state.get("checkpoint_file")
        if not name:
            return None
        path = self.run_dir / "checkpoints" / name
        if path.parent.resolve() != self.run_dir / "checkpoints" or path.name != name:
            raise ValueError("Invalid checkpoint path.")
        if not path.is_file() or file_hash(path) != self.state.get("checkpoint_sha256"):
            raise ValueError("Recovery checkpoint is incomplete or changed.")
        return path
