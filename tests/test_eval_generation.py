import httpx
import pytest

from evals.judge import parse_verdict
from evals.llms import build_eval_llm, is_local, parse_spec
from evals.metrics import aggregate_generation
from ohara.llm.openai import OpenAILLM


class TestParseVerdict:
    def test_json(self):
        assert parse_verdict('{"verdict": "partial", "reason": "missing GST"}') == {
            "verdict": "partial", "reason": "missing GST"}

    def test_json_inside_prose_and_fences(self):
        out = parse_verdict('Sure.\n```json\n{"verdict": "Correct", "reason": "ok"}\n```')
        assert out["verdict"] == "correct"

    def test_incorrect_is_not_read_as_correct(self):
        assert parse_verdict("The answer is incorrect.")["verdict"] == "incorrect"

    def test_garbage(self):
        assert parse_verdict("no idea")["verdict"] == "error"


class TestSpecs:
    def test_parse_keeps_colons_in_model(self):
        assert parse_spec("ollama:llama3.2:3b") == ("ollama", "llama3.2:3b")

    def test_bad_spec(self):
        with pytest.raises(ValueError):
            parse_spec("llama3")

    def test_local(self):
        assert is_local("ollama:x") and not is_local("openrouter:a/b")

    def test_missing_key_fails_early(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(SystemExit):
            build_eval_llm("openrouter:qwen/qwen3.5-9b")

    def test_compat(self):
        llm = build_eval_llm("compat:my-model@http://box:8000/v1")
        assert llm.model == "my-model" and llm.base_url == "http://box:8000/v1"


def test_aggregate_generation():
    rows = [
        {"gen": {"m": {"answer": "a", "answer_s": 1.0, "verdict": "correct", "needle_hit": True}}},
        {"gen": {"m": {"answer": "b", "answer_s": 3.0, "verdict": "partial", "needle_hit": False}}},
        {"gen": {"m": {"answer": "c", "answer_s": 2.0, "verdict": "no_answer"}}},
        {"gen": {"m": {"error": "Timeout", "answer_s": 9.0}}},
        {"gen": {}},
    ]
    out = aggregate_generation(rows, "m")
    assert out["n"] == 4 and out["errors"] == 1 and out["n_judged"] == 3
    assert out["judge_score"] == 0.5          # (1 + 0.5 + 0) / 3
    assert out["correct"] == round(1 / 3, 3)
    assert out["needle_accuracy"] == 0.5
    assert out["answer_s_p50"] == 2.0         # errors excluded from latency


class _FakeClient:
    calls: list = []
    responses: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, json=None, headers=None):
        _FakeClient.calls.append((url, json, headers))
        status, body = _FakeClient.responses.pop(0)
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))


@pytest.fixture
def fake_http(monkeypatch):
    _FakeClient.calls, _FakeClient.responses = [], []
    monkeypatch.setattr("ohara.llm.openai.httpx.Client", _FakeClient)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return _FakeClient


def test_openai_compatible_request(fake_http):
    fake_http.responses = [(200, {"choices": [{"message": {"content": "hi"}}], "usage": {"total_tokens": 5}})]
    llm = OpenAILLM(api_key="k", model="m", base_url="https://openrouter.ai/api/v1/")
    assert llm.generate("sys", "user") == "hi"
    url, body, headers = fake_http.calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert headers == {"Authorization": "Bearer k"}


def test_openai_retries_rate_limit_then_succeeds(fake_http):
    fake_http.responses = [(429, {}), (200, {"choices": [{"message": {"content": "ok"}}]})]
    assert OpenAILLM(model="m").generate("s", "u") == "ok"
    assert len(fake_http.calls) == 2


def test_openai_does_not_retry_bad_request(fake_http):
    fake_http.responses = [(400, {"error": "bad model"})]
    with pytest.raises(httpx.HTTPStatusError):
        OpenAILLM(model="m").generate("s", "u")
    assert len(fake_http.calls) == 1
