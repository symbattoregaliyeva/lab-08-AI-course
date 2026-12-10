"""Save and restore a training session as versioned JSON."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.training import Settings, Training

FORMAT_VERSION = 1


def _checksum(state: dict) -> str:
    encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def save_checkpoint(path: Path, training: Training) -> None:
    mask = legal_mask(training.env.params)
    settings = asdict(training.settings)
    if settings["half_life"] == float("inf"):
        settings["half_life"] = "inf"
    state = {
        "settings": settings,
        "days_trained": training.days_trained,
        "legal_q": training.q[mask].tolist(),
        "legal_visits": training.visits[mask].tolist(),
        "shop": training.env.get_state(),
        "agent_rng": training.agent_rng.bit_generator.state,
    }
    data = {"version": FORMAT_VERSION, "state": state, "sha256": _checksum(state)}

    # A sibling file can replace the old checkpoint atomically, including on resume in place.
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".shoplearn-", suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> Training:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint not found: {path}") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"damaged checkpoint: {path}") from exc

    if not isinstance(data, dict) or "version" not in data:
        raise ValueError(f"damaged checkpoint: {path}")
    version = data["version"]
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint version in {path} (expected {FORMAT_VERSION})")

    try:
        state = data["state"]
        if data["sha256"] != _checksum(state):
            raise ValueError("checksum mismatch")
        return _restore_training(state)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"damaged checkpoint: {path}") from exc


def _restore_training(state: dict) -> Training:
    settings_data = dict(state["settings"])
    if settings_data["half_life"] == "inf":
        settings_data["half_life"] = float("inf")
    settings = Settings(**settings_data)
    days = state["days_trained"]
    if type(days) is not int or days < 1:
        raise ValueError("invalid day count")

    params = ShopParams(order_fixed_cost=settings.fee)
    mask = legal_mask(params)
    legal_count = int(mask.sum())
    values = np.asarray(state["legal_q"], dtype=float)
    counts = np.asarray(state["legal_visits"], dtype=float)
    if values.shape != (legal_count,) or not np.isfinite(values).all():
        raise ValueError("invalid Q-values")
    if (counts.shape != (legal_count,) or not np.isfinite(counts).all()
            or np.any(counts < 0) or np.any(counts != np.floor(counts)) or counts.sum() != days):
        raise ValueError("invalid visit counts")
    q = np.full(mask.shape, -np.inf)
    q[mask] = values
    visits = np.zeros(mask.shape)
    visits[mask] = counts

    shop = state["shop"]
    if shop["stock"] is None or shop["rng"] is None or shop["day"] != days % params.horizon:
        raise ValueError("invalid shop state")
    env = InventoryEnv(params)
    env.set_state(shop)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state["agent_rng"]
    return Training(settings, env, agent_rng, q, visits, days)
