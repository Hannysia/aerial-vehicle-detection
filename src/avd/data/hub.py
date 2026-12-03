from pathlib import Path
import shutil
from typing import Any


def resolve_video_entries(cfg: dict[str, Any]) -> list[tuple[Path, str]]:
    videos_root = Path(cfg.get("videos_dir", "data/videos"))
    entries: list[tuple[Path, str]] = []
    for item in cfg["videos"]:
        local_path = Path(item["path"])
        try:
            repo_rel = local_path.relative_to(videos_root).as_posix()
        except ValueError:
            repo_rel = local_path.name
        entries.append((local_path, repo_rel))
    return entries


def upload_videos_to_hf(
    cfg: dict[str, Any],
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
) -> list[str]:
    from huggingface_hub import HfApi

    target_repo = repo_id or str(cfg["hf_repo_id"])
    entries = resolve_video_entries(cfg)
    for local_path, _ in entries:
        if not local_path.is_file():
            raise FileNotFoundError(f"Video file not found for upload: {local_path}")

    api = HfApi(token=token)
    api.create_repo(repo_id=target_repo, repo_type="dataset", private=private, exist_ok=True)
    uploaded: list[str] = []
    for local_path, repo_rel in entries:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_rel,
            repo_id=target_repo,
            repo_type="dataset",
        )
        uploaded.append(repo_rel)
    return uploaded


def download_videos_from_hf(
    cfg: dict[str, Any],
    repo_id: str | None = None,
    force: bool = False,
) -> list[Path]:
    from huggingface_hub import hf_hub_download

    target_repo = repo_id or str(cfg["hf_repo_id"])
    videos_root = Path(cfg.get("videos_dir", "data/videos"))
    entries = resolve_video_entries(cfg)
    downloaded: list[Path] = []
    for local_path, repo_rel in entries:
        if local_path.is_file() and local_path.stat().st_size > 0 and not force:
            downloaded.append(local_path)
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_hub_download(
                repo_id=target_repo,
                filename=repo_rel,
                repo_type="dataset",
                local_dir=str(videos_root),
            )
        )
        if cached.resolve() != local_path.resolve():
            shutil.copy2(cached, local_path)
        downloaded.append(local_path)
    return downloaded