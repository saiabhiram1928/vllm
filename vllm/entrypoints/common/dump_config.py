# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write the `vllm serve` settings to a YAML file that `--config` can load.

Flags are matched to `VllmConfig` fields at runtime through the config class
their argument group is named after. A new flag whose resolved value depends on
the platform must be added to `_DUMP_USER_ONLY_FIELDS` by hand.
"""

import dataclasses
import enum
import functools
import os
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pydantic
import torch
import yaml

from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.logger import init_logger
from vllm.utils.argparse_utils import FlexibleArgumentParser

logger = init_logger(__name__)

# EngineArgs whose VllmConfig field has a different name.
_RENAMED_ARG_PATHS = {
    "kv_cache_dtype": "cache_config.cache_dtype",
    "limit_mm_per_prompt": "model_config.multimodal_config.limit_per_prompt",
    "scheduling_policy": "scheduler_config.policy",
    "enable_lora_embedding_modules": "lora_config.enable_embedding_modules",
    "enable_return_routed_experts": "aux_output_config.enable_return_routed_experts",
    "enable_mamba_cache_stochastic_rounding": "mamba_config.enable_stochastic_rounding",
    "mamba_cache_philox_rounds": "mamba_config.stochastic_rounding_philox_rounds",
}

# EngineArgs with no field in VllmConfig; dumped only if the user set them.
_ARGS_NOT_IN_VLLM_CONFIG = frozenset(
    {
        "device_ids",
        "data_parallel_start_rank",
        "data_parallel_address",
        "data_parallel_multi_port_external_lb",
        "disable_log_stats",
        "aggregate_engine_logging",
        "mm_processor_device",
        "enable_lora",
        "spec_method",
        "spec_model",
        "spec_tokens",
        "fail_on_environ_validation",
        "gdn_prefill_backend",
        "kda_prefill_backend",
        "kda_decode_backend",
    }
)

# Secrets; never dumped, also stripped from nested dicts.
_DUMP_SECRET_KEYS = frozenset(
    {
        "api_key",
        "hf_token",
        "watermark_config",
        "s3_access_key_id",
        "s3_secret_access_key",
    }
)

# Per-node values; reloading them on another node breaks startup.
_DUMP_EXCLUDED_FIELDS = frozenset(
    {
        "master_addr",
        "master_port",
        "node_rank",
        "mm_shm_cache_buffer_name",
        "data_parallel_rank",
        "data_parallel_size_local",
        "data_parallel_rpc_port",
        "data_parallel_start_rank",
        "data_parallel_address",
        "device_ids",
    }
)

# Dumped only if the user set them; the resolved value is never filled in.
_DUMP_USER_ONLY_FIELDS = frozenset(
    {
        # Resolved per platform.
        "dtype",
        "kv_cache_dtype",
        "block_size",
        "enforce_eager",
        "worker_cls",
        "distributed_executor_backend",
        "disable_custom_all_reduce",
        "all2all_backend",
        "async_scheduling",
        "mm_encoder_attn_backend",
        "mamba_backend",
        "mamba_prefill_backend",
        "dbo_schedule",
        "disable_nccl_for_dp_synchronization",
        "dcp_comm_backend",
        "lora_dtype",
        # Whole configs that the platform fills in, and their individual flags.
        "compilation_config",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        "attention_config",
        "attention_backend",
        "kernel_config",
        "ir_op_priority",
        "moe_backend",
        "linear_backend",
        "sparse_indexer_topk_backend",
        "enable_flashinfer_autotune",
        "monokernel",
        "profiler_config",
        # Config objects whose resolved form holds derived internals.
        "speculative_config",
        "eplb_config",
        "fault_tolerance_config",
        "pooler_config",
        "quantization_config",
        "kv_transfer_config",
        "kv_events_config",
        "ec_events_config",
        "ec_transfer_config",
        "reasoning_config",
        "engram_config",
        "diffusion_config",
        "weight_transfer_config",
        "additional_config",
        # Copies of other args.
        "model",
        "tokenizer",
        "served_model_name",
        "revision",
        "tokenizer_revision",
        "code_revision",
        # Launcher-level load balancing.
        "data_parallel_external_lb",
        "data_parallel_hybrid_lb",
        # Not filled, per issue #70265.
        "max_model_len",
    }
)

# Area prefixes dropped from a flag name before matching a field again,
# e.g. `--mamba-ssu-algorithm` -> `MambaConfig.ssu_algorithm`.
_FLAG_PREFIXES = ("mamba_", "lora_", "attention_")
_MAX_CONFIG_DEPTH = 10


@functools.cache
def _field_types(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _config_class(annotation: Any) -> type | None:
    """Return the dataclass in an annotation, unwrapping `X | None`."""
    for candidate in (annotation, *get_args(annotation)):
        if isinstance(candidate, type) and dataclasses.is_dataclass(candidate):
            return candidate
    return None


def _vllm_config_classes() -> dict[str, tuple[type, str]]:
    """Map each config class name to the class and its path in `VllmConfig`."""
    classes: dict[str, tuple[type, str]] = {}

    def walk(cls: type, prefix: str, depth: int) -> None:
        for name, annotation in _field_types(cls).items():
            if (sub := _config_class(annotation)) is None:
                continue
            classes.setdefault(sub.__name__, (sub, prefix + name))
            if depth < _MAX_CONFIG_DEPTH:
                walk(sub, f"{prefix}{name}.", depth + 1)

    walk(VllmConfig, "", 0)
    return classes


def _find_field_paths(cls: type, prefix: str, name: str, depth: int = 0) -> list[str]:
    """Return the paths of field `name` in `cls` and its nested configs."""
    types = _field_types(cls)
    paths = [prefix + name] if name in types else []
    if depth < _MAX_CONFIG_DEPTH:
        for field_name, annotation in types.items():
            if (sub := _config_class(annotation)) is not None:
                paths += _find_field_paths(
                    sub, f"{prefix}{field_name}.", name, depth + 1
                )
    return paths


@functools.cache
def engine_arg_config_paths() -> dict[str, str]:
    """Map each `EngineArgs` flag to the `VllmConfig` path it sets.

    A flag is matched by name in the config class its argument group is titled
    after, then without its area prefix, then among the top-level `VllmConfig`
    fields. `_RENAMED_ARG_PATHS` covers flags none of these find.
    """
    classes = _vllm_config_classes()
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    paths = dict(_RENAMED_ARG_PATHS)
    for group in parser._action_groups:
        cls: type | None = None
        prefix = ""
        if group.title == VllmConfig.__name__:
            cls = VllmConfig
        elif group.title in classes:
            cls, config_path = classes[group.title]
            prefix = f"{config_path}."
        for action in group._group_actions:
            name = action.dest
            if (
                not action.option_strings
                or name in paths
                or name in _ARGS_NOT_IN_VLLM_CONFIG
            ):
                continue
            found = _find_field_paths(cls, prefix, name) if cls else []
            if len(found) != 1 and cls is not None:
                short = next(
                    (
                        name.removeprefix(p)
                        for p in _FLAG_PREFIXES
                        if name.startswith(p)
                    ),
                    None,
                )
                if short is not None:
                    found = _find_field_paths(cls, prefix, short)
            if len(found) != 1 and name in _field_types(VllmConfig):
                found = [name]
            if len(found) == 1:
                paths[name] = found[0]
    return paths


@functools.cache
def _whole_config_flags() -> frozenset[str]:
    """Flags taking a whole sub-config that are filled from `VllmConfig`."""
    types = _field_types(VllmConfig)
    return frozenset(
        name
        for name, path in engine_arg_config_paths().items()
        if name == path
        and _config_class(types[name]) is not None
        and name not in _DUMP_USER_ONLY_FIELDS
        and name not in _DUMP_SECRET_KEYS
    )


def _resolve_path(config: Any, path: str) -> Any:
    for part in path.split("."):
        if config is None:
            return None
        config = getattr(config, part)
    return config


def _config_to_json(config: Any) -> dict[str, Any]:
    """Serialize a config so that its own `--x-config` flag can load it back."""
    data = pydantic.TypeAdapter(type(config)).dump_python(config, mode="json")
    init_fields = {f.name for f in dataclasses.fields(config) if f.init}
    return {key: value for key, value in data.items() if key in init_fields}


def _to_yaml_value(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return _to_yaml_value(value.value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {
            str(key): _to_yaml_value(item)
            for key, item in value.items()
            if str(key) not in _DUMP_SECRET_KEYS
        }
    if isinstance(value, list | tuple):
        return [_to_yaml_value(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted((_to_yaml_value(item) for item in value), key=str)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_yaml_value(_config_to_json(value))
    if isinstance(value, pydantic.BaseModel):
        return _to_yaml_value(value.model_dump(mode="json"))
    raise TypeError(f"cannot write {type(value).__name__}")


def _diff_from_default(value: Any, default: Any) -> Any:
    """Keep only the nested keys of `value` that differ from `default`."""
    if isinstance(value, dict) and isinstance(default, dict):
        return {
            key: _diff_from_default(item, default.get(key))
            for key, item in value.items()
            if item != default.get(key)
        }
    return value


def generate_dump_config(
    user_args: EngineArgs, vllm_config: VllmConfig, dump_config_path: str
) -> None:
    """Write the serve settings to a YAML file that `--config` can load.

    A flag is written if the user set it, or if its resolved `VllmConfig` value
    differs from the default. Secrets, per-node values and resolved values of
    `_DUMP_USER_ONLY_FIELDS` are never written.

    Args:
        user_args: Copy of the engine arguments taken before
            `create_engine_config`, which fills in unset arguments.
        vllm_config: The config `create_engine_config` returned.
        dump_config_path: The `.yaml` or `.yml` file to write.

    """
    # A new parser, so the defaults share no objects with `user_args`.
    parser = type(user_args).add_cli_args(FlexibleArgumentParser())
    defaults = type(user_args).from_cli_args(parser.parse_args([]))
    flagged = {action.dest for action in parser._actions if action.option_strings}
    paths = engine_arg_config_paths()
    whole_configs = _whole_config_flags()

    dump: dict[str, Any] = {}
    for field in dataclasses.fields(user_args):
        name = field.name
        if (
            name not in flagged
            or name in _DUMP_SECRET_KEYS
            or name in _DUMP_EXCLUDED_FIELDS
        ):
            continue
        path = paths.get(name)
        if path is not None and path != name and path.split(".")[0] in whole_configs:
            continue  # Written inside its parent config.
        try:
            if name in whole_configs:
                config = getattr(vllm_config, name)
                if config is None:
                    continue
                value = _to_yaml_value(config)
                default = _to_yaml_value(type(config)())
            else:
                value = _to_yaml_value(getattr(user_args, name))
                default = _to_yaml_value(getattr(defaults, name))
                if value == default and name != "model":
                    if path is None or name in _DUMP_USER_ONLY_FIELDS:
                        continue
                    value = _to_yaml_value(_resolve_path(vllm_config, path))
        except (TypeError, ValueError) as e:
            logger.warning("Not writing %s to %s: %s", name, dump_config_path, e)
            continue
        if value in (None, "", [], {}) or (value == default and name != "model"):
            continue
        dump[name.replace("_", "-")] = _diff_from_default(value, default)

    config_path = Path(dump_config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(dump, sort_keys=False))
    logger.info("Wrote %d settings to %s", len(dump), config_path)
