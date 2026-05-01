import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("ultralytics_config").resolve()))

from ultralytics import YOLO


def run_inference(weights: Path, source: Path, output_dir: Path, conf: float) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    results = model.predict(source=str(source), conf=conf, save=True, project=str(output_dir), name="predictions", exist_ok=True)
    summary = {
        "weights": str(weights),
        "source": str(source),
        "output_dir": str(output_dir / "predictions"),
        "confidence_threshold": conf,
        "num_results": len(results),
        "model_type": "YOLOv8 fine-tuned detector",
    }
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Parking lot occupancy inference using YOLOv8")
    parser.add_argument("--weights", default="runs/train/parking_yolo/weights/best.pt", help="Path to trained YOLO weights")
    parser.add_argument("--source", required=True, help="Image or video source for inference")
    parser.add_argument("--output-dir", default="outputs", help="Directory for inference outputs")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    summary = run_inference(Path(args.weights), Path(args.source), Path(args.output_dir), args.conf)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
