import json
from unittest.mock import MagicMock, patch
from aidj.acquire import acquire_playlist, list_local_dir
from aidj.publish import publish_order


def test_list_local_dir_finds_audio(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.wav").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    files = list_local_dir(str(tmp_path))
    assert [f.name for f in files] == ["a.mp3", "b.wav"]


def test_acquire_invokes_spotdl_and_lists_results(tmp_path):
    def fake_run(cmd, **kw):
        (tmp_path / "song.mp3").write_bytes(b"x")
        return MagicMock(returncode=0)
    with patch("aidj.acquire.subprocess.run", side_effect=fake_run) as m:
        files = acquire_playlist("https://open.spotify.com/playlist/xyz",
                                 out_dir=str(tmp_path))
    cmd = m.call_args[0][0]
    assert "spotdl" in cmd                 # invoked as `<python> -m spotdl ...`
    assert cmd[0].endswith(("python.exe", "python", "python3"))
    assert [f.name for f in files] == ["song.mp3"]


def test_acquire_missing_spotdl_raises_runtime_error(tmp_path):
    fail = MagicMock(returncode=1)
    with patch("aidj.acquire.subprocess.run", return_value=fail):
        try:
            acquire_playlist("https://open.spotify.com/playlist/xyz",
                             out_dir=str(tmp_path))
            assert False, "expected RuntimeError"
        except RuntimeError as e:
            assert "spotdl" in str(e)


def test_publish_creates_playlist_in_order():
    sp = MagicMock()
    sp.current_user.return_value = {"id": "user1"}
    sp.user_playlist_create.return_value = {"id": "pl1"}
    publish_order(sp, name="DJ Mix · Test · 2026-06-12",
                  track_ids=["t3", "t1", "t2"])
    sp.user_playlist_create.assert_called_once()
    sp.playlist_add_items.assert_called_once_with("pl1", ["t3", "t1", "t2"])
