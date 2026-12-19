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
