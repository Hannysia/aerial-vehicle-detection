import argparse
from avd.config import load_yaml
from avd.data.extract_frames import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    summary = prepare_dataset(cfg)

    for v in summary["videos"]:
        print(
            f"{v['clip_id']:10s} | {v['role']:5s} | "
            f"{v['width']}x{v['height']} | {v['native_fps']:5.2f} fps | "
            f"{v['duration_sec']:6.2f}s | extracted={v['extracted_frames']}"
        )
    counts = summary["counts"]
    print(f"Split counts -> train: {counts['train']}, val: {counts['val']}, eval: {counts['eval']}")


if __name__ == "__main__":
    main()