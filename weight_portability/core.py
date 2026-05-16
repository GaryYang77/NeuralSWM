"""Pure state_dict / pytree conversion helpers.

This module intentionally knows nothing about any project model code.
Conversion behavior is driven entirely by plain mapping data.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


COMMON_TORCH_WRAPPER_PREFIXES = (
    "module._orig_mod.",
    "_orig_mod.module.",
    "_orig_mod.",
    "module.",
)

LAYOUT_IDENTITY = "identity"
LAYOUT_CONV2D = "conv2d"
LAYOUT_CONV_TRANSPOSE2D = "conv_transpose2d"


class MappingValidationError(ValueError):
    """Raised when conversion mapping and supplied weights do not align."""


@dataclass
class ConversionReport:
    """Human-readable conversion diagnostics."""

    converted: list[str] = field(default_factory=list)
    missing_torch_keys: list[str] = field(default_factory=list)
    missing_jax_keys: list[str] = field(default_factory=list)
    unexpected_torch_keys: list[str] = field(default_factory=list)
    unexpected_jax_keys: list[str] = field(default_factory=list)
    duplicate_torch_keys: list[str] = field(default_factory=list)
    duplicate_jax_keys: list[str] = field(default_factory=list)
    shape_mismatches: list[str] = field(default_factory=list)
    ignored_torch_keys: list[str] = field(default_factory=list)
    ignored_jax_keys: list[str] = field(default_factory=list)
    synthesized_torch_keys: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return not any(
            (
                self.missing_torch_keys,
                self.missing_jax_keys,
                self.unexpected_torch_keys,
                self.unexpected_jax_keys,
                self.duplicate_torch_keys,
                self.duplicate_jax_keys,
                self.shape_mismatches,
            )
        )

    def summary(self) -> str:
        parts = []
        for name in (
            "missing_torch_keys",
            "missing_jax_keys",
            "unexpected_torch_keys",
            "unexpected_jax_keys",
            "duplicate_torch_keys",
            "duplicate_jax_keys",
            "shape_mismatches",
        ):
            values = getattr(self, name)
            if values:
                preview = ", ".join(values[:10])
                if len(values) > 10:
                    preview += f", ... (+{len(values) - 10} more)"
                parts.append(f"{name}: {preview}")
        return "\n".join(parts) if parts else f"converted: {len(self.converted)}"


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Torch is required for this operation") from exc
    return torch


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _extract_wrapped_state_dict(obj: Any) -> Mapping[str, Any]:
    if _is_mapping(obj):
        for key in ("model_state_dict", "state_dict"):
            value = obj.get(key)
            if _is_mapping(value):
                return value
        return obj
    state_dict = getattr(obj, "state_dict", None)
    if callable(state_dict):
        return state_dict()
    raise TypeError(f"Unsupported checkpoint payload type: {type(obj)!r}")


def load_torch_state_dict(path_or_obj: Any) -> dict[str, Any]:
    """Load or extract a Torch NN parameter state_dict.

    Supports raw state_dicts, {"model_state_dict": ...}, {"state_dict": ...},
    and module-like objects exposing .state_dict().
    """

    if isinstance(path_or_obj, (str, Path)):
        torch = _require_torch()
        try:
            payload = torch.load(Path(path_or_obj), map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(Path(path_or_obj), map_location="cpu")
    else:
        payload = path_or_obj
    state_dict = _extract_wrapped_state_dict(payload)
    return dict(state_dict.items())


def strip_torch_compile_prefix(state_dict: Mapping[str, Any], prefix: str = "_orig_mod.") -> dict[str, Any]:
    """Strip common wrapper prefixes produced by torch.compile/DDP wrappers."""

    prefixes = []
    for item in (prefix, *COMMON_TORCH_WRAPPER_PREFIXES):
        if item and item not in prefixes:
            prefixes.append(item)
    prefixes.sort(key=len, reverse=True)

    normalized: dict[str, Any] = {}
    for key, value in state_dict.items():
        normalized_key = str(key)
        changed = True
        while changed:
            changed = False
            for candidate in prefixes:
                if normalized_key.startswith(candidate):
                    normalized_key = normalized_key[len(candidate) :]
                    changed = True
                    break
        normalized[normalized_key] = value
    return normalized


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "is_contiguous") and callable(value.is_contiguous) and not value.is_contiguous():
        value = value.contiguous()
    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    elif hasattr(value, "__array__"):
        value = np.asarray(value)
    else:
        value = np.asarray(value)
    return np.asarray(value)


def _to_torch(value: Any):
    torch = _require_torch()
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu()
    return torch.from_numpy(np.asarray(value))


def _mapping_rules(mapping: Any) -> list[dict[str, Any]]:
    if isinstance(mapping, Mapping):
        rules = mapping.get("rules", mapping)
    else:
        rules = mapping
    if not isinstance(rules, list):
        raise TypeError("mapping must be a list of rules or a dict containing 'rules'")
    return rules


def _ignored_torch_keys(mapping: Any) -> set[str]:
    if isinstance(mapping, Mapping):
        return set(mapping.get("ignore_torch_keys", ()))
    return set()


def _ignored_jax_keys(mapping: Any) -> set[str]:
    if isinstance(mapping, Mapping):
        return set(mapping.get("ignore_jax_keys", ()))
    return set()


def _torch_only_buffers(mapping: Any) -> dict[str, Any]:
    if isinstance(mapping, Mapping):
        return dict(mapping.get("torch_only_buffers", {}))
    return {}


def _get_path(tree: Mapping[str, Any], path: str) -> Any:
    current: Any = tree
    for part in path.split("."):
        if not isinstance(current, Mapping):
            raise KeyError(path)
        if part in current:
            current = current[part]
        elif part.isdigit() and int(part) in current:
            current = current[int(part)]
        else:
            raise KeyError(path)
    return current


def _set_path(tree: MutableMapping[str, Any], path: str, value: Any) -> None:
    current: MutableMapping[str, Any] = tree
    parts = path.split(".")
    for part in parts[:-1]:
        next_value = current.get(part)
        if next_value is None:
            next_value = {}
            current[part] = next_value
        if not isinstance(next_value, MutableMapping):
            raise MappingValidationError(f"Cannot set nested path {path!r}; {part!r} is not a mapping")
        current = next_value
    current[parts[-1]] = value


def _flatten_paths(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten_paths(value, path))
        else:
            flat[path] = value
    return flat


def _torch_to_jax_layout(array: np.ndarray, layout: str) -> np.ndarray:
    if layout == LAYOUT_IDENTITY:
        return array
    if layout == LAYOUT_CONV2D:
        return np.transpose(array, (2, 3, 1, 0))
    if layout == LAYOUT_CONV_TRANSPOSE2D:
        return np.transpose(array, (2, 3, 0, 1))
    raise KeyError(f"Unsupported layout: {layout}")


def _jax_to_torch_layout(array: np.ndarray, layout: str) -> np.ndarray:
    if layout == LAYOUT_IDENTITY:
        return array
    if layout == LAYOUT_CONV2D:
        return np.transpose(array, (3, 2, 0, 1))
    if layout == LAYOUT_CONV_TRANSPOSE2D:
        return np.transpose(array, (2, 3, 0, 1))
    raise KeyError(f"Unsupported layout: {layout}")


def _expected_shape(rule: Mapping[str, Any], side: str) -> tuple[int, ...] | None:
    value = rule.get(f"{side}_shape")
    return None if value is None else tuple(int(dim) for dim in value)


def _check_shape(report: ConversionReport, label: str, actual: tuple[int, ...], expected: tuple[int, ...] | None) -> None:
    if expected is not None and actual != expected:
        report.shape_mismatches.append(f"{label}: expected {expected}, got {actual}")


def _check_duplicate_rules(rules: list[dict[str, Any]], report: ConversionReport) -> None:
    torch_seen: set[str] = set()
    jax_seen: set[str] = set()
    for rule in rules:
        torch_key = rule["torch"]
        jax_key = rule["jax"]
        if torch_key in torch_seen:
            report.duplicate_torch_keys.append(torch_key)
        if jax_key in jax_seen:
            report.duplicate_jax_keys.append(jax_key)
        torch_seen.add(torch_key)
        jax_seen.add(jax_key)


def _maybe_raise(report: ConversionReport) -> None:
    if not report.ok():
        raise MappingValidationError(report.summary())


def torch_state_dict_to_jax_tree(
    state_dict: Mapping[str, Any],
    mapping: Any,
    *,
    return_report: bool = False,
):
    """Convert a Torch state_dict to a nested NumPy pytree using mapping rules."""

    rules = _mapping_rules(mapping)
    ignored = _ignored_torch_keys(mapping)
    expected_torch = {rule["torch"] for rule in rules}
    report = ConversionReport()
    _check_duplicate_rules(rules, report)

    supplied = set(state_dict.keys())
    report.missing_torch_keys = sorted(expected_torch - supplied)
    report.unexpected_torch_keys = sorted(supplied - expected_torch - ignored)
    report.ignored_torch_keys = sorted(supplied.intersection(ignored))

    tree: dict[str, Any] = {}
    for rule in rules:
        torch_key = rule["torch"]
        if torch_key not in state_dict:
            continue
        torch_array = _to_numpy(state_dict[torch_key])
        _check_shape(report, torch_key, tuple(torch_array.shape), _expected_shape(rule, "torch"))
        jax_array = _torch_to_jax_layout(torch_array, rule.get("layout", LAYOUT_IDENTITY))
        _check_shape(report, rule["jax"], tuple(jax_array.shape), _expected_shape(rule, "jax"))
        _set_path(tree, rule["jax"], np.asarray(jax_array))
        report.converted.append(f"{torch_key} -> {rule['jax']}")

    _maybe_raise(report)
    if return_report:
        return tree, report
    return tree


def jax_tree_to_torch_state_dict(
    tree: Mapping[str, Any],
    mapping: Any,
    *,
    return_report: bool = False,
):
    """Convert a nested JAX/NumPy pytree to a Torch state_dict."""

    rules = _mapping_rules(mapping)
    ignored = _ignored_jax_keys(mapping)
    expected_jax = {rule["jax"] for rule in rules}
    flat_tree = _flatten_paths(tree)
    report = ConversionReport()
    _check_duplicate_rules(rules, report)

    supplied = set(flat_tree.keys())
    report.missing_jax_keys = sorted(expected_jax - supplied)
    report.unexpected_jax_keys = sorted(supplied - expected_jax - ignored)
    report.ignored_jax_keys = sorted(supplied.intersection(ignored))

    state_dict: dict[str, Any] = {}
    for rule in rules:
        jax_key = rule["jax"]
        try:
            value = _get_path(tree, jax_key)
        except KeyError:
            continue
        jax_array = _to_numpy(value)
        _check_shape(report, jax_key, tuple(jax_array.shape), _expected_shape(rule, "jax"))
        torch_array = _jax_to_torch_layout(jax_array, rule.get("layout", LAYOUT_IDENTITY))
        _check_shape(report, rule["torch"], tuple(torch_array.shape), _expected_shape(rule, "torch"))
        state_dict[rule["torch"]] = _to_torch(np.ascontiguousarray(torch_array))
        report.converted.append(f"{jax_key} -> {rule['torch']}")

    for key, value in _torch_only_buffers(mapping).items():
        state_dict[key] = _to_torch(np.asarray(value))
        report.synthesized_torch_keys.append(key)

    _maybe_raise(report)
    if return_report:
        return state_dict, report
    return state_dict


def save_jax_npz(tree: Mapping[str, Any], path: str | Path) -> Path:
    """Save a nested pytree as a flattened .npz archive."""

    path = Path(path)
    flat = {key: np.asarray(value) for key, value in _flatten_paths(tree).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)
    return path


def load_jax_npz(path: str | Path) -> dict[str, Any]:
    """Load a flattened .npz archive into a nested NumPy pytree."""

    tree: dict[str, Any] = {}
    with np.load(Path(path), allow_pickle=False) as data:
        for key in data.files:
            _set_path(tree, key, np.asarray(data[key]))
    return tree


def save_torch_state_dict(state_dict: Mapping[str, Any], path: str | Path) -> Path:
    """Save a Torch state_dict without introducing project-specific wrapping."""

    torch = _require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict), path)
    return path
