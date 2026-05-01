import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for parking-lot occupancy")
    parser.add_argument("--data", default="data/parking.yaml", help="YOLO dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Base pretrained model")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="parking_yolo")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, project=args.project, name=args.name)


if __name__ == "__main__":
    main()
