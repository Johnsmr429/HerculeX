"""sampling.column_sampling.read_url retries a failed network read after each wait, then raises the last failure."""

import io
import urllib.error
import urllib.request

import pytest

from sampling import column_sampling


class Flaky:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def __call__(self, url, timeout=60):
        self.calls += 1
        if self.calls <= self.failures:
            raise urllib.error.URLError("connection reset")
        return io.BytesIO(b'{"shape": [1]}')


def test_two_failures_then_the_bytes(monkeypatch):
    flaky, slept = Flaky(2), []
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(column_sampling.time, "sleep", slept.append)
    assert column_sampling.read_url("https://example.invalid/.zarray", waits=(1, 2, 3)) == b'{"shape": [1]}'
    assert flaky.calls == 3 and slept == [1, 2]


def test_every_try_fails_raises_the_last(monkeypatch):
    flaky, slept = Flaky(10), []
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(column_sampling.time, "sleep", slept.append)
    with pytest.raises(urllib.error.URLError):
        column_sampling.read_url("https://example.invalid/.zarray", waits=(1, 2))
    assert flaky.calls == 3 and slept == [1, 2]
