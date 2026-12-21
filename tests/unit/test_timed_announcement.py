"""Tests of the start time of a timed announcement: parsing, expiry and the download of its files."""

import http.server
import threading
from pathlib import Path
from urllib.error import HTTPError

import pytest

from linux_voice_assistant.timed_announcement import current_start, fetch_to_files, join_files, parse_start


class TestParseStart:
    def test_decimal_epoch(self):
        assert parse_start("1766330000.123") == pytest.approx(1766330000.123)

    @pytest.mark.parametrize("text", ["", "abc", "-1", "0", "nan", "inf"])
    def test_anything_else_is_none(self, text):
        assert parse_start(text) is None

    def test_garbage_is_logged(self, caplog):
        parse_start("abc")
        assert "abc" in caplog.text

    def test_empty_is_not_logged(self, caplog):
        parse_start("")
        assert caplog.text == ""


class TestCurrentStart:
    def test_start_within_expiry(self):
        assert current_start(100.0, now=104.0, expiry_s=5.0) == 100.0

    def test_start_in_the_future(self):
        assert current_start(100.0, now=90.0, expiry_s=5.0) == 100.0

    def test_expired_start(self):
        assert current_start(100.0, now=106.0, expiry_s=5.0) is None

    def test_no_start(self):
        assert current_start(None, now=100.0, expiry_s=5.0) is None

    def test_start_too_far_ahead_is_ignored(self, caplog):
        # review 2026-12-21: milliseconds instead of seconds waited for years with the music ducked
        assert current_start(1766330000123.0, now=1766330000.0, expiry_s=5.0, max_lead_s=60.0) is None
        assert "ahead" in caplog.text

    def test_start_within_max_lead(self):
        assert current_start(150.0, now=100.0, expiry_s=5.0, max_lead_s=60.0) == 150.0


@pytest.fixture
def http_files(tmp_path):
    """Serve two files from a local HTTP server, return the base URL."""
    served = tmp_path / "served"
    served.mkdir()
    (served / "chime.flac").write_bytes(b"chime")
    (served / "tts.mp3").write_bytes(b"speech")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(served), **kwargs)

        def log_message(self, *args):  # pylint: disable=arguments-differ
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


class TestFetchToFiles:
    def test_downloads_in_order(self, http_files, tmp_path):
        target = tmp_path / "out"
        target.mkdir()
        paths = fetch_to_files([f"{http_files}/chime.flac", f"{http_files}/tts.mp3"], target, timeout_s=5.0)
        assert [Path(p).read_bytes() for p in paths] == [b"chime", b"speech"]
        assert all(Path(p).parent == target for p in paths)

    def test_missing_file_raises(self, http_files, tmp_path):
        with pytest.raises(HTTPError):
            fetch_to_files([f"{http_files}/missing.mp3"], tmp_path, timeout_s=5.0)

    def test_local_path_is_kept(self, tmp_path):
        local = tmp_path / "local.flac"
        local.write_bytes(b"x")
        assert fetch_to_files([str(local)], tmp_path, timeout_s=5.0) == [str(local)]


class TestJoinFiles:
    def test_one_file_is_kept(self):
        assert join_files(["/tmp/a/0.mp3"]) == "/tmp/a/0.mp3"

    def test_several_files_become_one_edl_timeline(self):
        assert join_files(["/tmp/a/0.flac", "/tmp/a/1.mp3"]) == "edl://%13%/tmp/a/0.flac;%12%/tmp/a/1.mp3"

    def test_lengths_are_in_bytes(self):
        # mpv counts the %len% prefix in bytes, so a non-ASCII path must not shift the next segment
        assert join_files(["/tmp/ł/0.mp3", "/tmp/b"]) == "edl://%13%/tmp/ł/0.mp3;%6%/tmp/b"
