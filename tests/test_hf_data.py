from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from avd.data.hub import download_videos_from_hf, resolve_video_entries, upload_videos_to_hf


def _sample_cfg(tmp_path: Path) -> dict:
    vdir = tmp_path / "videos"
    return {
        "hf_repo_id": "owner/ds",
        "videos_dir": vdir.as_posix(),
        "videos": [
            {"id": "train_a", "path": (vdir / "train/a.mp4").as_posix()},
            {"id": "eval", "path": (vdir / "test/e.mp4").as_posix()},
        ],
    }


def test_resolve_video_entries_maps_relative_paths(tmp_path: Path) -> None:
    cfg = _sample_cfg(tmp_path)
    entries = resolve_video_entries(cfg)
    assert entries == [
        (tmp_path / "videos/train/a.mp4", "train/a.mp4"),
        (tmp_path / "videos/test/e.mp4", "test/e.mp4"),
    ]


def test_upload_and_download_videos_from_hf(tmp_path: Path, monkeypatch) -> None:
    cfg = _sample_cfg(tmp_path)
    store: dict[str, bytes] = {}
    calls: list[str] = []

    src_a = Path(cfg["videos"][0]["path"])
    src_e = Path(cfg["videos"][1]["path"])
    src_a.parent.mkdir(parents=True, exist_ok=True)
    src_e.parent.mkdir(parents=True, exist_ok=True)
    src_a.write_bytes(b"video_a")
    src_e.write_bytes(b"video_e")

    class FakeHfApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def create_repo(self, repo_id, repo_type, private, exist_ok) -> None:
            calls.append(f"create:{repo_id}:{repo_type}:{private}:{exist_ok}")

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type) -> None:
            store[path_in_repo] = Path(path_or_fileobj).read_bytes()
            calls.append(f"upload:{path_in_repo}")

    def fake_download(repo_id, filename, repo_type, local_dir) -> str:
        calls.append(f"download:{filename}")
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(store[filename])
        return str(out)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeHfApi, hf_hub_download=fake_download))

    uploaded = upload_videos_to_hf(cfg)
    assert uploaded == ["train/a.mp4", "test/e.mp4"]
    assert "create:owner/ds:dataset:False:True" in calls

    src_a.unlink()
    ready = download_videos_from_hf(cfg, force=False)
    assert ready == [src_a, src_e]
    assert src_a.read_bytes() == b"video_a"
    assert calls.count("download:train/a.mp4") == 1
    assert "download:test/e.mp4" not in calls

    src_e.unlink()
    with pytest.raises(FileNotFoundError):
        upload_videos_to_hf(cfg)