import argparse
from avd.data.extract_frames import trim_and_downsample_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/videos/test/16354206_1080_1920_60fps.mp4")
    parser.add_argument("--output", default="data/videos/test/eval_16354206_30fps_30s.mp4")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=30.0)
    args = parser.parse_args()

    meta = trim_and_downsample_video(
        input_path=args.input,
        output_path=args.output,
        target_fps=args.fps,
        start_sec=args.start,
        end_sec=args.end,
    )
    print(
        f"Saved {meta.path} | {meta.width}x{meta.height} | "
        f"{meta.native_fps:.2f} fps | {meta.total_frames} frames | {meta.duration_sec:.2f}s"
    )


if __name__ == "__main__":
    main()