# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from argparse import Namespace
from copy import deepcopy

import pytest
import requests
import yaml
from prometheus_client.parser import text_string_to_metric_families
from transformers import Qwen3Config

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common import startup
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.common.dump_config import generate_dump_config
from vllm.entrypoints.common.startup import redact_sensitive_args
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser


class TestRedactSensitiveArgs:
    API_KEY = "sk-test-secret-12345"

    def test_redact_replaces_sensitive_values_only(self):
        args = {
            "api_key": self.API_KEY,
            "hf_token": "hf_secret",
            "watermark_config": {"algorithm": "gumbel", "key": 42},
            "other": "visible",
        }
        redacted = redact_sensitive_args(args)
        assert redacted == {
            "api_key": "***",
            "hf_token": "***",
            "watermark_config": "***",
            "other": "visible",
        }
        # original dict must not be mutated
        assert args == {
            "api_key": self.API_KEY,
            "hf_token": "hf_secret",
            "watermark_config": {"algorithm": "gumbel", "key": 42},
            "other": "visible",
        }

    def test_no_sensitive_fields_returns_original(self):
        args = {"model_tag": "org/model", "other": "visible"}
        assert redact_sensitive_args(args) is args

    def test_api_key_not_in_log(self, monkeypatch, caplog):
        non_default = {
            "model_tag": "org/model",
            "default_chat_template_kwargs": {"enable_thinking": False},
            "api_key": self.API_KEY,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "qwen3_coder",
        }
        monkeypatch.setattr(startup, "get_non_default_args", lambda args: non_default)
        with caplog.at_level("INFO", logger="vllm.entrypoints.common.startup"):
            startup.log_non_default_args(args=Namespace())
        message = caplog.text
        assert self.API_KEY not in message
        assert "'api_key': '***'" in message
        # non-sensitive args are still logged
        assert "org/model" in message
        assert "qwen3_coder" in message

    def test_hf_token_not_in_log(self, monkeypatch, caplog):
        hf_token = "hf_TESTTOKENVALUE123"
        non_default = {
            "model_tag": "org/model",
            "hf_token": hf_token,
            "tool_call_parser": "qwen3_coder",
        }
        monkeypatch.setattr(startup, "get_non_default_args", lambda args: non_default)
        with caplog.at_level("INFO", logger="vllm.entrypoints.common.startup"):
            startup.log_non_default_args(args=Namespace())
        message = caplog.text
        assert hf_token not in message
        assert "'hf_token': '***'" in message
        assert "org/model" in message


@pytest.fixture
def serve_parser():
    parser = FlexibleArgumentParser()
    make_arg_parser(parser.add_subparsers(dest="subparser").add_parser("serve"))
    return parser


@pytest.fixture
def dump_settings(serve_parser, tmp_path):
    model = tmp_path / "model"
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=512,
    ).save_pretrained(model)

    def dump(*options):
        path = tmp_path / "settings.yaml"
        args = serve_parser.parse_args(
            [
                "serve",
                str(model),
                "--enforce-eager",
                *options,
                "--dump-config",
                str(path),
            ]
        )
        args.model = args.model_tag
        engine_args = AsyncEngineArgs.from_cli_args(args)
        inputs = deepcopy(engine_args)
        original = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
        generate_dump_config(inputs, original, args.dump_config)
        return original, path

    return dump


def test_dump_config_resolved_limits_and_cli_overrides(dump_settings, serve_parser):
    original, path = dump_settings(
        "--served-model-name", "first", "second", "--compilation-config", '{"mode":0}'
    )
    saved = yaml.safe_load(path.read_text())
    assert saved["max-num-seqs"] == original.scheduler_config.max_num_seqs
    assert (
        saved["max-num-batched-tokens"]
        == original.scheduler_config.max_num_batched_tokens
    )
    assert not {"config", "dump-config"} & saved.keys()
    restored = serve_parser.parse_args(["serve", "--config", str(path)])
    assert restored.max_num_seqs == original.scheduler_config.max_num_seqs
    assert (
        restored.max_num_batched_tokens
        == original.scheduler_config.max_num_batched_tokens
    )
    assert (
        restored.enable_chunked_prefill
        == original.scheduler_config.enable_chunked_prefill
    )
    args = serve_parser.parse_args(
        ["serve", "--config", str(path), "--max-num-seqs", "2"]
    )
    assert args.served_model_name == ["first", "second"]
    assert args.max_num_seqs == 2
    assert (
        args.max_num_batched_tokens == original.scheduler_config.max_num_batched_tokens
    )
    assert args.compilation_config.mode == 0


def test_dump_config_keeps_prefix_caching_disabled(dump_settings, serve_parser):
    original, path = dump_settings("--no-enable-prefix-caching")
    assert original.cache_config.enable_prefix_caching is False
    args = serve_parser.parse_args(["serve", "--config", str(path)])
    restored = AsyncEngineArgs.from_cli_args(args).create_engine_config(
        UsageContext.OPENAI_API_SERVER
    )
    assert restored.cache_config.enable_prefix_caching is False
    override = serve_parser.parse_args(
        ["serve", "--config", str(path), "--enable-prefix-caching"]
    )
    assert override.enable_prefix_caching is True


def test_dump_config_does_not_enable_external_lb(dump_settings, serve_parser):
    """An inferred rank must not opt the reload into external load balancing."""
    original, path = dump_settings(
        "--data-parallel-size", "2", "--data-parallel-size-local", "2"
    )
    assert original.parallel_config.data_parallel_external_lb is False
    args = serve_parser.parse_args(["serve", "--config", str(path)])
    assert args.data_parallel_rank is None
    restored = AsyncEngineArgs.from_cli_args(args).create_engine_config(
        UsageContext.OPENAI_API_SERVER
    )
    assert restored.parallel_config.data_parallel_size == 2
    assert restored.parallel_config.data_parallel_external_lb is False


@pytest.mark.parametrize(
    "options",
    [
        ["--spec-method", "ngram", "--spec-tokens", "3"],
        ["--speculative-config", '{"method":"ngram","num_speculative_tokens":3}'],
    ],
    ids=["shorthand", "json"],
)
def test_dump_config_reloads_speculation(dump_settings, serve_parser, options):
    """Derived target configs must not be replayed as speculative CLI inputs."""
    original, path = dump_settings(*options)
    args = serve_parser.parse_args(["serve", "--config", str(path)])
    keys = {key.replace("-", "_") for key in (args.speculative_config or {})}
    assert not {"target_model_config", "target_parallel_config"} & keys
    restored = AsyncEngineArgs.from_cli_args(args).create_engine_config(
        UsageContext.OPENAI_API_SERVER
    )
    assert (
        restored.speculative_config.method
        == original.speculative_config.method
        == "ngram"
    )
    assert restored.speculative_config.num_speculative_tokens == 3


def test_dump_config_omits_tensorizer_credentials(dump_settings, serve_parser):
    """Filter both the original and nested Tensorizer settings."""
    loader = {
        "s3_access_key_id": "test-s3-access",
        "s3_secret_access_key": "test-s3-secret",
        "s3_endpoint": "https://storage.example.org",
    }
    _, path = dump_settings(
        "--load-format",
        "tensorizer",
        "--model-loader-extra-config",
        json.dumps({**loader, "tensorizer_config": loader}),
    )
    text = path.read_text()
    assert "test-s3-access" not in text and "test-s3-secret" not in text
    args = serve_parser.parse_args(["serve", "--config", str(path)])
    assert args.load_format == "tensorizer"
    assert args.model_loader_extra_config["s3_endpoint"] == loader["s3_endpoint"]


def _serve_from_yaml(env_dict, model, cli_args):
    """Omit the positional model so only the YAML can supply it."""
    os.execvpe("vllm", ["vllm", "serve", *cli_args], os.environ | (env_dict or {}))


def test_dump_config_server_round_trip(tmp_path):
    """Check the running engine, since a dropped false flag still allows startup."""
    from huggingface_hub import hf_hub_download

    from tests.utils import RemoteOpenAIServer, RemoteOpenAIServerCustom
    from vllm.tokenizers import get_tokenizer

    model = "facebook/opt-125m"
    path = tmp_path / "server.yaml"
    options = [
        "--tokenizer",
        model,
        "--served-model-name",
        "first",
        "second",
        "--enforce-eager",
        "--max-model-len",
        "256",
        "--gpu-memory-utilization",
        "0.4",
        "--kv-cache-memory-bytes",
        str(64 << 20),
        "--no-enable-prefix-caching",
        "--dump-config",
        str(path),
    ]

    def observe(server):
        client = server.get_client()
        assert {entry.id for entry in client.models.list().data} == {"first", "second"}
        choice = client.completions.create(
            model="second",
            prompt="One plus one equals",
            max_tokens=8,
            temperature=0,
            logprobs=3,
        ).choices[0]
        assert choice.logprobs is not None
        assert choice.logprobs.token_logprobs
        metrics = requests.get(server.url_for("metrics"), timeout=10)
        metrics.raise_for_status()
        caching = {
            sample.labels["enable_prefix_caching"]
            for family in text_string_to_metric_families(metrics.text)
            if family.name == "vllm:cache_config_info"
            for sample in family.samples
        }
        return caching, choice.text, choice.logprobs

    # The server helper caches weights. The dump also resolves the default model.
    get_tokenizer(model)
    hf_hub_download(AsyncEngineArgs.model, "config.json")
    env = {"VLLM_BATCH_INVARIANT": "1", "HF_HUB_OFFLINE": "1"}
    with RemoteOpenAIServer(model, options, env_dict=env) as server:
        caching, text, logprobs = observe(server)
        assert caching == {"False"}
    with RemoteOpenAIServerCustom(
        model, ["--config", str(path)], _serve_from_yaml, env_dict=env
    ) as server:
        restored_caching, restored_text, restored_logprobs = observe(server)
    assert restored_text == text
    assert restored_logprobs == logprobs
    saved = yaml.safe_load(path.read_text())
    assert {
        "prefix_caching": restored_caching,
        "model": saved["model"],
        "tokenizer": saved["tokenizer"],
    } == {"prefix_caching": caching, "model": model, "tokenizer": model}
