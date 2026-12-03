import argparse
from avd.config import load_yaml
from avd.eval.evaluate import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--conf", type=float, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    report = run_evaluation(cfg, conf_override=args.conf)
    print(f"params={report['param_count']} | conf={report['conf_threshold']} | frames={report['eval_frames']}")
    for row in [*report["bands"], report["overall"]]:
        tracks_str = (
            f" ({row['tracks_detected']}/{row['tracks_total']} cars)"
            if row.get("tracks_total") is not None
            else ""
        )
        print(
            f"{row['band']:<8} | gt={row['gt_count']:>3} tp={row['tp']:>3} fp={row['fp']:>3} fn={row['fn']:>3} | "
            f"DR={row['detection_rate']:.4f} P={row['precision']:.4f} F1={row['f1']:.4f} | "
            f"FA/min={row['false_alarms_per_min']:.2f} (FA/60f={row['false_alarms_per_60_frames']:.1f}) | "
            f"TTFD={row['time_to_first_detection_s']}s{tracks_str} | mAP50={row['map50']:.4f}"
        )


if __name__ == "__main__":
    main()