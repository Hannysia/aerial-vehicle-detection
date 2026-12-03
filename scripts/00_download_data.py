import argparse
from avd.config import load_yaml
from avd.data.hub import download_videos_from_hf, upload_videos_to_hf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.upload:
        uploaded = upload_videos_to_hf(cfg, repo_id=args.repo_id, private=args.private)
        print(f"Uploaded {len(uploaded)} clips to {args.repo_id or cfg['hf_repo_id']}: {uploaded}")
        return

    paths = download_videos_from_hf(cfg, repo_id=args.repo_id, force=args.force)
    print(f"Ready {len(paths)} clips in {cfg.get('videos_dir', 'data/videos')}")


if __name__ == "__main__":
    main()