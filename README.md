# Parking Slot Occupancy Detector

This capstone project is a **Traffic & Transportation** computer-vision system built around a **fine-tuned YOLOv8 model**.

It detects parking occupancy in fixed slots and produces:

- bounding boxes for occupied and empty slots
- occupancy statistics
- annotated output images
- a training pipeline for custom fine-tuning

## Why this project

Parking occupancy is a practical real-world CV task with a clear demo and visible output. It also gives a straightforward way to show dataset creation, model training, and inference:

- pretrained model
- custom synthetic dataset
- fine-tuning
- inference on an image or video

## What is included

- `train_yolo.py`: fine-tune YOLOv8 on the parking dataset
- `doc_inspector.py`: inference script using trained weights
- `make_dataset.py`: generate a synthetic YOLO dataset
- `generate_sample.py`: generate a demo parking image
- `data/parking.yaml`: YOLO dataset config
- `requirements.txt`: dependencies

## Classes

- `occupied_car`
- `empty_slot`

## How to run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Generate the training dataset:

```bash
python make_dataset.py --root data/parking --count 80
```

3. Fine-tune the pretrained YOLO model:

```bash
python train_yolo.py --data data/parking.yaml --model yolov8n.pt --epochs 50
```

4. Generate a sample image:

```bash
python generate_sample.py --output samples/sample_parking_lot.png
```

5. Run inference:

```bash
python doc_inspector.py --source samples/sample_parking_lot.png --weights runs/train/parking_yolo/weights/best.pt --output-dir outputs
```

## Dataset source

This version uses a **self-generated synthetic dataset** created with `make_dataset.py`.
The labels are custom-made, the pipeline is reproducible, and the model is fine-tuned on project-specific data.

## Pipeline

1. Generate synthetic parking-lot images and labels.
2. Fine-tune a pretrained YOLOv8 model on the custom dataset.
3. Run inference on a sample image or video.
4. Save annotated predictions and a summary file.

## Why this works well

This version uses a pretrained YOLOv8 model and fine-tunes it on custom parking-lot data, so it matches the assignment requirement for a working model-based CV project.
