import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def draw_car(draw, bbox, color):
    x1, y1, x2, y2 = bbox
    draw.rounded_rectangle(bbox, radius=18, fill=color, outline=(15, 15, 15), width=4)
    wheel_r = max(8, (x2 - x1) // 12)
    for cx in (x1 + 28, x2 - 28):
        draw.ellipse([cx - wheel_r, y2 - wheel_r - 4, cx + wheel_r, y2 + wheel_r - 4], fill=(30, 30, 30))


def make_sample(output: Path):
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (28, 36, 44))
    draw = ImageDraw.Draw(img)

    rng = np.random.default_rng(9)
    for _ in range(12000):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        shade = int(rng.integers(34, 54))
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

    occupied_indices = {1, 3, 6, 9}
    colors = [(170, 30, 45), (30, 120, 180), (210, 160, 40), (120, 70, 170)]
    for idx, slot in enumerate(slots, start=1):
        if idx not in occupied_indices:
            continue
        sx1, sy1, sx2, sy2 = slot
        car_margin_x = int((sx2 - sx1) * 0.18)
        car_margin_y = int((sy2 - sy1) * 0.18)
        car_box = (sx1 + car_margin_x, sy1 + car_margin_y, sx2 - car_margin_x, sy2 - car_margin_y)
        dark_color = tuple(int(v * 0.75) for v in colors[idx % len(colors)])
        draw_car(draw, car_box, dark_color)

    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except Exception:
        font = ImageFont.load_default()
    draw.text((120, 30), "Parking Lot Occupancy Demo", fill=(240, 240, 240), font=font)

    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    print(f"saved {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    make_sample(Path(args.output))


if __name__ == "__main__":
    main()
