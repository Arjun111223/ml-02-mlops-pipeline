"""Model registry: versioning, lineage, content hashing and stage promotion.

Mirrors the contract of MLflow / Vertex AI model registries, implemented on the
local filesystem so the whole lifecycle is inspectable.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelVersion:
    name: str
    version: int
    stage: str                       # none | staging | production | archived
    metrics: dict
    params: dict
    feature_names: list[str]
    dataset_hash: str
    artifact_hash: str
    created_at: float
    parent_version: int | None = None
    tags: dict = field(default_factory=dict)


class ModelRegistry:
    def __init__(self, root: str | Path = "registry"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index: dict[str, list[dict]] = json.loads(
            self.index_path.read_text()) if self.index_path.exists() else {}

    # ------------------------------------------------------------------ #
    @staticmethod
    def hash_bytes(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()[:16]

    @staticmethod
    def hash_dataset(X, y) -> str:
        h = hashlib.sha256()
        h.update(str(X.shape).encode())
        h.update(X.tobytes()[:200000])
        h.update(y.tobytes())
        return h.hexdigest()[:16]

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2))

    # ------------------------------------------------------------------ #
    def register(self, name: str, model, metrics: dict, params: dict,
                 feature_names: list[str], dataset_hash: str,
                 tags: dict | None = None) -> ModelVersion:
        blob = pickle.dumps(model)
        versions = self.index.setdefault(name, [])
        v = len(versions) + 1
        parent = next((mv["version"] for mv in reversed(versions)
                       if mv["stage"] == "production"), None)
        mv = ModelVersion(name, v, "none", metrics, params, feature_names,
                          dataset_hash, self.hash_bytes(blob), time.time(),
                          parent, tags or {})
        (self.root / f"{name}-v{v}.pkl").write_bytes(blob)
        versions.append(asdict(mv))
        self._save()
        return mv

    def load(self, name: str, version: int | None = None, stage: str | None = None):
        mv = self.get(name, version, stage)
        blob = (self.root / f"{name}-v{mv.version}.pkl").read_bytes()
        if self.hash_bytes(blob) != mv.artifact_hash:
            raise RuntimeError(
                f"integrity check failed for {name} v{mv.version}: artifact "
                "hash does not match the registry record")
        return pickle.loads(blob), mv

    def get(self, name: str, version: int | None = None,
            stage: str | None = None) -> ModelVersion:
        versions = self.index.get(name, [])
        if not versions:
            raise KeyError(f"no model named {name!r}")
        if version is not None:
            rec = next((v for v in versions if v["version"] == version), None)
        elif stage is not None:
            rec = next((v for v in reversed(versions) if v["stage"] == stage), None)
        else:
            rec = versions[-1]
        if rec is None:
            raise KeyError(f"{name}: no version matching version={version} stage={stage}")
        return ModelVersion(**rec)

    def transition(self, name: str, version: int, stage: str) -> None:
        assert stage in ("none", "staging", "production", "archived")
        for rec in self.index[name]:
            if stage == "production" and rec["stage"] == "production":
                rec["stage"] = "archived"            # only one production at a time
            if rec["version"] == version:
                rec["stage"] = stage
        self._save()

    def history(self, name: str) -> list[ModelVersion]:
        return [ModelVersion(**r) for r in self.index.get(name, [])]
