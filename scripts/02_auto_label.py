import argparse
from avd.config import load_yaml
from avd.labeling.auto_label import run_auto_labeling


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/labeling.yaml")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "eval"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    summary = run_auto_labeling(cfg, splits=args.splits, limit=args.limit)
    print(summary)


if __name__ == "__main__":
    main()