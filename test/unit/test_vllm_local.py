"""Check the in-process vLLM backend against a fake ``vllm`` module (no GPU or vLLM install needed).

Usage:
    python -m pytest test/unit/test_vllm_local.py -q
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from pydantic import BaseModel

import agentflow  # noqa: F401  (registers built-in backends)
from agentflow.models import VLLMLocalLLM
from agentflow.pipeline import Pipeline
from agentflow.typing.config import ModelConfig


class Output(BaseModel):
    text: str


@dataclass
class FakeStructuredOutputsParams:
    json: dict | None = None


class FakeSamplingParams:
    def __init__(self, max_tokens=16, **kwargs):
        self.max_tokens = max_tokens
        self.kwargs = kwargs


class FakeLLM:
    instances: list["FakeLLM"] = []
    init_delay = 0.0  # real engines take minutes to load, which is what makes the init race bite

    def __init__(self, model, **engine_args):
        time.sleep(FakeLLM.init_delay)
        self.model = model
        self.engine_args = engine_args
        self.calls = []
        self.finish_reason = "stop"
        self.echo = False  # reply with the request's own text, to check requests aren't mixed up
        self.delay = 0.0
        self.fail = False
        self.active = 0  # >1 would mean chat() was entered concurrently (vllm.LLM is not thread-safe)
        self.max_active = 0
        FakeLLM.instances.append(self)

    def chat(self, messages, sampling_params, use_tqdm=True, chat_template_kwargs=None):
        """Like vllm.LLM.chat: a list of conversations (with one SamplingParams each) -> one output each."""
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append({"messages": messages, "params": sampling_params,
                               "use_tqdm": use_tqdm, "chat_template_kwargs": chat_template_kwargs})
            time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("engine exploded")
            texts = [json.dumps({"text": m[-1]["content"][-1]["text"] if self.echo else "ok"}, separators=(",", ":"))
                     for m in messages]
            return [SimpleNamespace(outputs=[SimpleNamespace(text=t, finish_reason=self.finish_reason)]) for t in texts]
        finally:
            self.active -= 1


@pytest.fixture
def fake_vllm(monkeypatch):
    FakeLLM.instances = []
    monkeypatch.setattr(VLLMLocalLLM, "_engines", {})
    vllm = ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = FakeSamplingParams
    sampling = ModuleType("vllm.sampling_params")
    sampling.StructuredOutputsParams = FakeStructuredOutputsParams
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)
    return vllm


def test_engine_is_lazy_and_loaded_once(fake_vllm):
    model = VLLMLocalLLM("", "", "Qwen/Qwen2.5-VL-3B-Instruct", engine_args={"tensor_parallel_size": 2})
    assert FakeLLM.instances == []
    model.generate("system", None, [], "a")
    model.generate("system", None, [], "b")
    assert len(FakeLLM.instances) == 1
    engine = FakeLLM.instances[0]
    assert engine.model == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert engine.engine_args == {"tensor_parallel_size": 2}


def test_engine_shared_across_instances_with_same_engine_args(fake_vllm):
    VLLMLocalLLM("", "", "m", generation_kwargs={"temperature": 0}).generate("sys", None, [], "in")
    VLLMLocalLLM("", "", "m", generation_kwargs={"temperature": 1}).generate("sys", None, [], "in")
    assert len(FakeLLM.instances) == 1
    VLLMLocalLLM("", "", "m", engine_args={"max_model_len": 4096}).generate("sys", None, [], "in")
    VLLMLocalLLM("", "", "other").generate("sys", None, [], "in")
    assert len(FakeLLM.instances) == 3


def test_messages_match_openai_format_with_demo_images(fake_vllm, tmp_path):
    demo, query = tmp_path / "demo.png", tmp_path / "query.png"
    demo.write_bytes(b"demo")
    query.write_bytes(b"query")
    model = VLLMLocalLLM("", "", "m")
    model.generate("sys", query, [(demo, "demo in", "demo out")], "question")
    call = FakeLLM.instances[0].calls[0]
    (messages,) = call["messages"]  # one conversation in this batch
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert messages[1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert messages[-1]["content"][-1] == {"type": "text", "text": "question"}
    assert call["use_tqdm"] is False


def test_structured_output_uses_json_schema(fake_vllm):
    model = VLLMLocalLLM("", "", "m")
    assert model.generate("sys", None, [], "in", output_type=Output) == '{"text":"ok"}'
    (params,) = FakeLLM.instances[0].calls[0]["params"]
    assert params.kwargs["structured_outputs"].json == Output.model_json_schema()
    model.generate("sys", None, [], "in")
    assert "structured_outputs" not in FakeLLM.instances[0].calls[1]["params"][0].kwargs


def test_sampling_defaults_and_overrides(fake_vllm):
    model = VLLMLocalLLM("", "", "m")
    model.generate("sys", None, [], "in")
    assert FakeLLM.instances[0].calls[0]["params"][0].max_tokens == 4096  # not vLLM's default of 16

    options = {"temperature": 0, "max_tokens": 1000, "chat_template_kwargs": {"enable_thinking": False}}
    model = VLLMLocalLLM("", "", "m", generation_kwargs=options)
    model.generate("sys", None, [], "in")
    calls = FakeLLM.instances[0].calls  # same model_id/engine_args -> same shared engine
    assert calls[1]["params"][0].max_tokens == 1000
    assert calls[1]["params"][0].kwargs == {"temperature": 0}
    assert calls[1]["chat_template_kwargs"] == {"enable_thinking": False}
    model.generate("sys", None, [], "in")  # popping chat_template_kwargs must not mutate stored options
    assert calls[2]["chat_template_kwargs"] == {"enable_thinking": False}


def test_truncation_is_logged(fake_vllm, tmp_path):
    model = VLLMLocalLLM("", "", "m")
    model._lazy_init()
    FakeLLM.instances[0].finish_reason = "length"
    log = tmp_path / "run.log"
    with log.open("w") as f:
        model.generate("sys", None, [], "in", logger=f)
    assert "truncated" in log.read_text()


@pytest.mark.parametrize("key", ["structured_outputs", "guided_decoding"])
def test_pipeline_managed_sampling_fields_cannot_be_overridden(key):
    with pytest.raises(ValueError, match="pipeline-managed"):
        VLLMLocalLLM("", "", "m", generation_kwargs={key: "x"})


def test_engine_args_cannot_set_model():
    with pytest.raises(ValueError, match="model_id"):
        VLLMLocalLLM("", "", "m", engine_args={"model": "other"})


def test_missing_vllm_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(ImportError, match="same Python environment"):
        VLLMLocalLLM("", "", "m").generate("sys", None, [], "in")


def test_config_base_url_optional_except_for_openai():
    assert ModelConfig(cls="vllm_local", model_id="m").base_url == ""
    with pytest.raises(ValueError, match="requires base_url"):
        ModelConfig(cls="openai", model_id="m")


def test_pipeline_builds_vllm_local_from_yaml(tmp_path, monkeypatch, fake_vllm):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "items.json").write_text(json.dumps([{"id": "one", "data": {"image": "unused"}}]))
    cfg = {"name": "test", "loader": {"source": "items.json", "kwargs": {"image_dir": "."}},
           "models": {"qwen": {"cls": "vllm_local", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                               "engine_args": {"max_model_len": 8192},
                               "generation_kwargs": {"temperature": 0}}},
           "stages": []}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    model = Pipeline(path).get_model("qwen")
    assert isinstance(model, VLLMLocalLLM)
    assert model._engine_args == {"max_model_len": 8192}
    assert model._generation_kwargs == {"temperature": 0}
    assert FakeLLM.instances == []  # building the pipeline must not load the model


def test_engine_subprocess_uses_spawn_unless_overridden(fake_vllm, monkeypatch):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    VLLMLocalLLM("", "", "m")._lazy_init()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    VLLMLocalLLM("", "", "other")._lazy_init()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"


def _echo_model(fake_vllm, **kwargs):
    model = VLLMLocalLLM("", "", "m", **kwargs)
    model._lazy_init()
    engine = FakeLLM.instances[0]
    engine.echo = True
    return model, engine


def test_n_parallel_threads_get_their_own_results_and_are_batched(fake_vllm):
    model, engine = _echo_model(fake_vllm)
    engine.delay = 0.05  # keep one chat() in flight while the other workers queue up behind it
    n = 32
    with ThreadPoolExecutor(max_workers=n) as pool:
        outs = list(pool.map(lambda i: model.generate("sys", None, [], f"req-{i}"), range(n)))
    assert outs == [json.dumps({"text": f"req-{i}"}, separators=(",", ":")) for i in range(n)]
    assert engine.max_active == 1  # the engine is never entered from two threads at once
    assert len(engine.calls) < n  # requests were issued as batches, not one by one
    assert sum(len(c["messages"]) for c in engine.calls) == n


def test_concurrent_first_calls_load_the_engine_once(fake_vllm, monkeypatch):
    monkeypatch.setattr(FakeLLM, "init_delay", 0.1)
    model = VLLMLocalLLM("", "", "m")
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda i: model.generate("sys", None, [], f"req-{i}"), range(16)))
    assert len(FakeLLM.instances) == 1


def test_instances_sharing_an_engine_initialize_it_once_under_concurrency(fake_vllm, monkeypatch):
    monkeypatch.setattr(FakeLLM, "init_delay", 0.1)
    models = [VLLMLocalLLM("", "", "m", generation_kwargs={"temperature": i}) for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda m: m.generate("sys", None, [], "in"), models))
    assert len(FakeLLM.instances) == 1


def test_different_chat_template_kwargs_are_not_batched_together(fake_vllm):
    a, engine = _echo_model(fake_vllm, generation_kwargs={"chat_template_kwargs": {"enable_thinking": False}})
    b = VLLMLocalLLM("", "", "m", generation_kwargs={"chat_template_kwargs": {"enable_thinking": True}})
    engine.delay = 0.05
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit((a if i % 2 else b).generate, "sys", None, [], f"req-{i}") for i in range(8)]
        [f.result() for f in futures]
    for call in engine.calls:  # every chat() call carries exactly one template setting
        assert call["chat_template_kwargs"] in ({"enable_thinking": False}, {"enable_thinking": True})
    assert {json.dumps(c["chat_template_kwargs"]) for c in engine.calls} == {
        json.dumps({"enable_thinking": False}), json.dumps({"enable_thinking": True})}


def test_engine_error_reaches_the_caller_and_the_dispatcher_survives(fake_vllm):
    model, engine = _echo_model(fake_vllm)
    engine.fail = True
    with pytest.raises(RuntimeError, match="engine exploded"):
        model.generate("sys", None, [], "boom")
    engine.fail = False
    assert model.generate("sys", None, [], "after") == '{"text":"after"}'
