import httpx
import pytest

from evals.judge import parse_verdict
from evals.llms import build_eval_llm, is_local, parse_spec
from evals.metrics import aggregate_generation
from ohara.llm.base import IncompleteAnswer
from ohara.llm.openai import OpenAILLM


class TestParseVerdict:
    def test_json(self):
        assert parse_verdict('{"verdict": "partial", "reason": "missing GST"}') == {
            "verdict": "partial", "reason": "missing GST"}

    def test_json_inside_prose_and_fences(self):
        out = parse_verdict('Sure.\n```json\n{"verdict": "Correct", "reason": "ok"}\n```')
        assert out["verdict"] == "correct"

    def test_quotes_inside_the_reason_do_not_matter(self):
        out = parse_verdict('{"verdict": "incorrect", "reason": "says "5" days"}')
        assert out == {"verdict": "incorrect", "reason": 'says "5" days'}

    @pytest.mark.parametrize("reply", [
        "The answer is not correct.", "Partially correct: misses the date.", "correct", "", None,
        '{"verdict": "correct"} no wait {"verdict": "incorrect"}', '{"verdict": "mostly correct"}',
        '{"verdict": "correct|partial|incorrect|no_answer"}'])
    def test_never_guesses(self, reply):
        assert parse_verdict(reply)["verdict"] == "error"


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


def _g(verdict=None, value=None, s=1.0):
    return {"gen": {"m": {"answer": "a", "answer_s": s, **({"verdict": verdict} if verdict else {}),
                          **({"value": value} if value else {})}}}


def test_aggregate_generation():
    rows = [_g("correct", "hit", 1.0), _g("partial", "miss", 3.0), _g("no_answer", "unclear", 2.0),
            _g("incorrect", None, 5.0)]
    out = aggregate_generation(rows, "m", judged=True)
    assert (out["n"], out["complete"], out["errors"], out["judge_errors"]) == (4, True, 0, 0)
    assert out["judge_score"] == 0.375 and "judge_score_range" not in out
    assert [out[k] for k in ("correct", "partial", "incorrect", "no_answer")] == [0.25] * 4
    assert (out["n_value"], out["value_hit"], out["value_miss"], out["value_unclear"]) == (3, .333, .333, .333)
    assert out["answer_s_p50"] == 2.5 and out["answer_s_p95"] == 4.7 and out["disagreements"] == 0


@pytest.mark.parametrize("failed,errors,judge_errors", [
    ({"gen": {"m": {"error": "Timeout"}}}, 1, 0), (_g("error"), 0, 1), (_g(), 0, 1), ({"gen": {}}, 1, 0)])
def test_a_failed_call_means_no_score_not_a_better_one(failed, errors, judge_errors):
    out = aggregate_generation([_g("correct"), failed], "m", judged=True)
    assert out["complete"] is False and out["judge_score"] is None and out["correct"] is None
    assert out["judge_score_range"] == [0.5, 1.0]
    assert (out["errors"], out["judge_errors"]) == (errors, judge_errors)


def test_without_a_judge_only_failed_answers_make_it_incomplete():
    assert aggregate_generation([_g(value="hit")], "m", judged=False)["complete"] is True
    out = aggregate_generation([_g(value="hit"), {"gen": {"m": {"error": "x"}}}], "m", judged=False)
    assert out["judge_errors"] == 0
    assert out["complete"] is False and out["value_hit"] is None and "judge_score_range" not in out
    assert aggregate_generation([], "m", judged=False)["complete"] is False


def test_judge_and_value_check_disagreements_are_counted():
    rows = [_g("incorrect", "hit"), _g("no_answer", "hit"), _g("correct", "miss"),
            _g("partial", "hit"), _g("correct", "unclear"), _g("incorrect", "miss")]
    assert aggregate_generation(rows, "m", judged=True)["disagreements"] == 3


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


def _reply(content="ok", **choice):
    return 200, {"choices": [{"message": {"content": content}, **choice}]}


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_cut_off_answer_raises_only_when_strict(fake_http, reason):
    fake_http.responses = [_reply("half an ans", finish_reason=reason)] * 2
    llm = OpenAILLM(model="m")
    assert llm.generate("s", "u") == "half an ans"
    llm.strict = True
    with pytest.raises(IncompleteAnswer):
        llm.generate("s", "u")


def test_error_inside_a_200_is_retried(fake_http):
    fake_http.responses = [(200, {"error": {"code": 502}}), _reply(finish_reason="stop")]
    llm = OpenAILLM(model="m")
    llm.strict = True
    assert llm.generate("s", "u") == "ok"


def test_ollama_cut_off_and_options(monkeypatch, fake_http):
    fake_http.responses = [(200, {"message": {"content": "x"}, "done_reason": "length"}),
                           (200, {"message": {"content": "x"}, "done_reason": "stop"})]
    llm = build_eval_llm("ollama:llama3.2:3b")
    with pytest.raises(IncompleteAnswer):
        llm.generate("s", "u")
    assert llm.generate("s", "u") == "x"
    assert fake_http.calls[0][1]["options"]["temperature"] == 0


def test_eval_models_are_strict_with_temperature_zero(monkeypatch, fake_http):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    for spec in ("openrouter:a/b", "compat:m@http://box/v1"):
        fake_http.calls, fake_http.responses = [], [_reply()]
        llm = build_eval_llm(spec)
        llm.generate("s", "u")
        assert llm.strict and _FakeClient.calls[-1][1]["temperature"] == 0
