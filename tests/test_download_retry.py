"""Tests for transient HTTP download failures."""

from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

import src.data.download as download


def http_error(code):
    return HTTPError(
        "https://example.com/file.csv",
        code,
        "Test HTTP error",
        {},
        BytesIO(),
    )


def test_success_without_retry(monkeypatch, tmp_path):
    payload = b"example EEG data"
    destination = tmp_path / "signal.csv"

    opener = Mock(return_value=BytesIO(payload))
    sleeper = Mock()

    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)

    download.download_file(
        "signal.csv",
        destination,
        sha256(payload).hexdigest(),
    )

    assert destination.read_bytes() == payload
    assert opener.call_count == 1
    sleeper.assert_not_called()


def test_retry_after_502(monkeypatch, tmp_path):
    payload = b"verified EEG data"
    destination = tmp_path / "signal.csv"

    opener = Mock(side_effect=[
        http_error(502),
        BytesIO(payload),
    ])

    sleeper = Mock()

    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)

    download.download_file(
        "signal.csv",
        destination,
        sha256(payload).hexdigest(),
    )

    assert destination.read_bytes() == payload
    assert opener.call_count == 2

    first_url = opener.call_args_list[0].args[0]
    second_url = opener.call_args_list[1].args[0]

    assert second_url.startswith(first_url + "?retry=")

    sleeper.assert_called_once_with(2)


def test_persistent_failure_stops_after_three_attempts(
    monkeypatch, tmp_path
):
    destination = tmp_path / "signal.csv"

    opener = Mock(side_effect=[
        http_error(502),
        http_error(502),
        http_error(502),
    ])

    sleeper = Mock()

    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)

    with pytest.raises(HTTPError) as error:
        download.download_file("signal.csv", destination)

    assert error.value.code == 502
    assert opener.call_count == 3

    assert [
        call.args[0]
        for call in sleeper.call_args_list
    ] == [2, 4]

    assert not destination.exists()
    assert not destination.with_suffix(".csv.part").exists()


def test_nonretryable_error_fails_immediately(
    monkeypatch, tmp_path
):
    destination = tmp_path / "signal.csv"

    opener = Mock(side_effect=http_error(404))
    sleeper = Mock()

    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)

    with pytest.raises(HTTPError) as error:
        download.download_file("signal.csv", destination)

    assert error.value.code == 404
    assert opener.call_count == 1
    sleeper.assert_not_called()
    assert not destination.exists()


def test_checksum_mismatch_after_retry_preserves_original(
    monkeypatch, tmp_path
):
    destination = tmp_path / "signal.csv"
    destination.write_bytes(b"existing valid data")

    opener = Mock(side_effect=[
        http_error(502),
        BytesIO(b"corrupted data"),
    ])

    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", Mock())

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download.download_file(
            "signal.csv",
            destination,
            sha256(b"expected data").hexdigest(),
        )

    assert opener.call_count == 2
    assert destination.read_bytes() == b"existing valid data"
    assert not destination.with_suffix(".csv.part").exists()


class InterruptedResponse(BytesIO):
    def read(self, size=-1):
        if self.tell():
            raise ConnectionResetError(54, "Connection reset by peer")
        return super().read(7)


def test_midstream_reset(monkeypatch, tmp_path):
    dest = tmp_path / "signal.csv"
    opener = Mock(side_effect=[InterruptedResponse(b"partial"), BytesIO(b"ok")])
    sleeper = Mock()
    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)
    download.download_file(dest.name, dest, sha256(b"ok").hexdigest())
    assert dest.read_bytes() == b"ok"
    assert opener.call_count == 2
    sleeper.assert_called_once_with(2)
    assert not (tmp_path / "signal.csv.part").exists()


def test_shared_retry_limit(monkeypatch, tmp_path):
    dest = tmp_path / "signal.csv"
    dest.write_bytes(b"old")
    opener = Mock(side_effect=[
        http_error(502), InterruptedResponse(b"partial"),
        download.URLError(TimeoutError("timeout")),
    ])
    sleeper = Mock()
    monkeypatch.setattr(download, "urlopen", opener)
    monkeypatch.setattr(download, "sleep", sleeper)
    with pytest.raises(download.URLError):
        download.download_file(dest.name, dest)
    assert opener.call_count == 3
    assert [c.args[0] for c in sleeper.call_args_list] == [2, 4]
    assert dest.read_bytes() == b"old"
    assert not (tmp_path / "signal.csv.part").exists()
