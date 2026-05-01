import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw_car(draw, bbox, color):
    x1, y1, x2, y2 = bbox
    draw.rounded_rectangle(bbox, radius=18, fill=color, outline=(15, 15, 15), width=4)
    wheel_r = max(8, (x2 - x1) // 12)
    for cx in (x1 + 28, x2 - 28):
        draw.ellipse([cx - wheel_r, y2 - wheel_r - 4, cx + wheel_r, y2 + wheel_r - 4], fill=(30, 30, 30))


def make_image(seed: int, out_img: Path, out_label: Path):
    rng = random.Random(seed)
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (28, 36, 44))
    draw = ImageDraw.Draw(img)

    for _ in range(12000):
        x = rng.randrange(w)
        y = rng.randrange(h)
        shade = rng.randrange(34, 54)
        img.putpixel((x, y), (shade, shade, shade))

    area = (110, 110, 1490, 890)
    draw.rounded_rectangle(area, radius=30, fill=(125, 130, 136), outline=(240, 240, 220), width=6)

    rows, cols = 2, 5
    gap = 24
    x1, y1, x2, y2 = area
    sw = (x2 - x1 - gap * (cols + 1)) // cols
    sh = (y2 - y1 - gap * (rows + 1)) // rows
    slots = []
    for r in range(rows):
        for c in range(cols):
            sx1 = x1 + gap + c * (sw + gap)
            sy1 = y1 + gap + r * (sh + gap)
            slots.append((sx1, sy1, sx1 + sw, sy1 + sh))
            draw.rectangle([sx1, sy1, sx1 + sw, sy1 + sh], outline=(245, 245, 230), width=5)

    # Randomize occupancy so the model gets varied examples.
    occupied_indices = {i + 1 for i in range(len(slots)) if rng.random() < 0.5}
    colors = [(170, 30, 45), (30, 120, 180), (210, 160, 40), (120, 70, 170)]
    label_lines = []

    for idx, slot in enumerate(slots, start=1):
        sx1, sy1, sx2, sy2 = slot
        xc = (sx1 + sx2) / 2
        yc = (sy1 + sy2) / 2
        bw = sx2 - sx1
        bh = sy2 - sy1

        if idx in occupied_indices:
            car_margin_x = int(bw * 0.18)
            car_margin_y = int(bh * 0.18)
            car_box = (sx1 + car_margin_x, sy1 + car_margin_y, sx2 - car_margin_x, sy2 - car_margin_y)
            dark_color = tuple(int(v * 0.75) for v in colors[idx % len(colors)])
            draw_car(draw, car_box, dark_color)
            label_lines.append(f"0 {xc / w:.6f} {yc / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        else:
            label_lines.append(f"1 {xc / w:.6f} {yc / h:.6f} {bw / w:.6f} {bh / h:.6f}")

    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except Exception:
        font = ImageFont.load_default()
    draw.text((120, 30), "Parking Lot Occupancy Demo", fill=(240, 240, 240), font=font)

    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_label.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_img)
    out_label.write_text("\n".join(label_lines), encoding="utf-8")


def build_dataset(root: Path, count: int):
    for split, n in [("train", count), ("val", max(1, count // 5))]:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        for i in range(n):
            make_image(seed=1000 + i + (0 if split == "train" else 10000), out_img=img_dir / f"lot_{i:04d}.jpg", out_label=lbl_dir / f"lot_{i:04d}.txt")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO dataset for parking occupancy")
    parser.add_argument("--root", default="data/parking")
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()
    build_dataset(Path(args.root), args.count)


if __name__ == "__main__":
    main()
