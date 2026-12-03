"""
Nyaya - regression tests :: Gemini client retry policy

WHY THIS FILE EXISTS
--------------------
The first Gemini client retried every 429 and 503 for about six seconds in total. That is
too short for a "high demand" 503, and it retried a daily-quota 429 that cannot clear for
hours, which may also spend requests against the cap. The client now:
  - fails at once on a daily-quota 429 (GeminiQuotaExhausted) and reports the reset delay,
  - waits the server's RetryInfo delay on a short 429, and backs off on a 503 (5, 10, 20,
    40, 60 s),
  - retries network errors and timeouts with the same backoff,
  - gives up after _GEMINI_ATTEMPTS tries with a clear error.

The HTTP layer and time.sleep are faked, so nothing is sent to Gemini.

HOW TO RUN (repo root)
    python tests/test_gemini_retry.py
Exits 0 on pass, 1 on failure.
"""

import io
import json
import os
import sys
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["GEMINI_API_KEY"] = "test-key-not-a-secret"  # never sent anywhere: urlopen is faked

from retrieval import stage1_expand as s1  # noqa: E402

_real_urlopen = s1.urllib.request.urlopen
_real_sleep = s1.time.sleep


def check(cond, label):
    if not cond:
        raise AssertionError(label)
    print("  ok  -", label)


class FakeResp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


SUCCESS = json.dumps({"candidates": [{"content": {"parts": [{"text": "{\"variants\": [\"a\"]}"}]}}]}).encode()


def http_error(code: int, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "x", None,
                                  io.BytesIO(json.dumps(body).encode()))


DAILY = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "46009s"}]}}

PER_MINUTE = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "20s"}]}}

HIGH_DEMAND = {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}


class Script:
    """Replays a list of outcomes: an exception instance is raised, bytes are returned."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return FakeResp(item)


def run_with(outcomes):
    sleeps = []
    script = Script(outcomes)
    s1.urllib.request.urlopen = script
    s1.time.sleep = lambda s: sleeps.append(s)
    try:
        text = s1.GeminiChat("gemini-test", timeout_s=5).invoke(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]).content
        return text, script.calls, sleeps, None
    except Exception as exc:  # the assertions below inspect the exception type
        return None, script.calls, sleeps, exc
    finally:
        s1.urllib.request.urlopen = _real_urlopen
        s1.time.sleep = _real_sleep


def test_high_demand_503_backs_off_then_succeeds():
    print("503 backs off, then succeeds")
    text, calls, sleeps, err = run_with([http_error(503, HIGH_DEMAND), http_error(503, HIGH_DEMAND), SUCCESS])
    check(err is None and "variants" in text, "the third try succeeds")
    check(calls == 3 and sleeps == [5, 10], "two waits of 5 s and 10 s, then success")


def test_daily_quota_fails_at_once():
    print("daily-quota 429 fails at once")
    text, calls, sleeps, err = run_with([http_error(429, DAILY), SUCCESS])
    check(isinstance(err, s1.GeminiQuotaExhausted), "raises GeminiQuotaExhausted")
    check(calls == 1 and sleeps == [], "no retry and no wait: a daily cap cannot clear")
    check("46009" in str(err), "the reset delay is in the message")


def test_per_minute_429_waits_the_server_delay():
    print("per-minute 429 waits the server's delay")
    text, calls, sleeps, err = run_with([http_error(429, PER_MINUTE), SUCCESS])
    check(err is None and calls == 2 and sleeps == [20.0], "waits 20 s as the server asked, then succeeds")


def test_bad_request_is_not_retried():
    print("400 is not retried")
    text, calls, sleeps, err = run_with([http_error(400, {"error": {"message": "bad"}}), SUCCESS])
    check(isinstance(err, RuntimeError) and not isinstance(err, s1.GeminiQuotaExhausted),
          "raises a plain RuntimeError")
    check(calls == 1 and sleeps == [], "one call, no wait")
    check("HTTP 400" in str(err), "the status code is in the message")


def test_network_timeout_is_retried():
    print("network timeout is retried")
    text, calls, sleeps, err = run_with([TimeoutError("timed out"), SUCCESS])
    check(err is None and calls == 2 and sleeps == [5], "one retry after a 5 s wait")


def test_persistent_503_gives_up_after_budget():
    print("persistent 503 gives up after the budget")
    outcomes = [http_error(503, HIGH_DEMAND) for _ in range(s1._GEMINI_ATTEMPTS)]
    text, calls, sleeps, err = run_with(outcomes)
    check(isinstance(err, RuntimeError) and "HTTP 503" in str(err), "raises after the last try")
    check(calls == s1._GEMINI_ATTEMPTS, "uses exactly the attempt budget")
    check(sleeps == [5, 10, 20, 40, 60], "backs off 5, 10, 20, 40, 60 s, capped at 60 s")


def test_error_info_parser():
    print("error body parsing")
    info = s1._gemini_error_info(json.dumps(DAILY))
    check(info["retry_s"] == 46009.0 and "PerDay" in info["quota"], "daily quota and delay parsed")
    check(s1._gemini_error_info("not json")["retry_s"] is None, "a non-JSON body gives no delay")


def main():
    test_high_demand_503_backs_off_then_succeeds()
    test_daily_quota_fails_at_once()
    test_per_minute_429_waits_the_server_delay()
    test_bad_request_is_not_retried()
    test_network_timeout_is_retried()
    test_persistent_503_gives_up_after_budget()
    test_error_info_parser()
    print("\nALL PASS")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAIL:", exc)
        sys.exit(1)
