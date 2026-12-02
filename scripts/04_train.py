import argparse
from avd.config import load_yaml
from avd.model.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--project-dir", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    summary = run_training(
        cfg=cfg,
        project_dir_override=args.project_dir,
        name_override=args.name,
        resume_checkpoint=args.resume,
    )
    print(
        f"params={summary['param_count']} | "
        f"best_conf={summary['best_threshold']} | "
        f"val_metrics={summary['best_metrics']}"
    )


if __name__ == "__main__":
    main()