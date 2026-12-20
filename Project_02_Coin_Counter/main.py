import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent


def deduplicate_circles(circles):
    """Keep the outermost circle when Hough detects inner coin decoration too."""
    kept = []
    for candidate in sorted(circles, key=lambda item: item[2], reverse=True):
        x, y, radius = candidate
        duplicate = False
        for kx, ky, kr in kept:
            distance = float(np.hypot(x - kx, y - ky))
            radius_ratio = min(radius, kr) / max(radius, kr)
            same_coin_region = distance < max(18.0, 0.52 * max(radius, kr))
            similar_scale = radius_ratio >= 0.34
            if same_coin_region and similar_scale:
                duplicate = True
                break
        if not duplicate:
            kept.append((int(x), int(y), int(radius)))
    return sorted(kept, key=lambda item: (item[1], item[0]))


def detect_hough(image):
    """Main detector: Gaussian blur followed by Hough Circle Transform."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2.0)

    short_side = min(gray.shape[:2])
    min_radius = max(18, int(short_side * 0.025))
    max_radius = max(min_radius + 5, int(short_side * 0.19))
    min_distance = max(24, int(short_side * 0.055))

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.15,
        minDist=min_distance,
        param1=120,
        param2=38,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    candidates = [
        (int(x), int(y), int(radius))
        for x, y, radius in np.round(circles[0]).astype(int)
    ]
    return deduplicate_circles(candidates)


def detect_contours(image):
    """
    Alternative detector for coins on a light background.
    It segments non-white/saturated foreground, closes small gaps, and filters
    external contours by area, aspect ratio, circularity, and fill ratio.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    # A white tabletop is excluded; darker or coloured coin pixels are foreground.
    foreground = ((gray < 238) | (saturation > 28)).astype(np.uint8) * 255

    short_side = min(gray.shape[:2])
    close_size = max(5, int(short_side * 0.012) | 1)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_size, close_size)
    )
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, close_kernel, iterations=2
    )
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_OPEN, open_kernel, iterations=1
    )

    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    image_area = gray.shape[0] * gray.shape[1]
    minimum_area = max(500.0, image_area * 0.001)
    maximum_area = image_area * 0.20
    detections = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not minimum_area <= area <= maximum_area:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < max(16, short_side * 0.02) or radius > short_side * 0.22:
            continue

        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if min(rw, rh) <= 0:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        fill_ratio = area / (np.pi * radius * radius)

        if circularity >= 0.48 and aspect <= 1.35 and fill_ratio >= 0.38:
            detections.append((int(round(cx)), int(round(cy)), int(round(radius))))

    return deduplicate_circles(detections)


def classify_radius(radius, classes):
    for item in classes:
        if item["min_radius_px"] <= radius <= item["max_radius_px"]:
            return item
    return {"name": "Unknown / needs calibration", "value_egp": 0.0}


def appearance_hint(image, x, y, radius):
    """Report a simple finish cue; it is not a denomination classifier."""
    h, w = image.shape[:2]
    x1, x2 = max(0, x - radius), min(w, x + radius + 1)
    y1, y2 = max(0, y - radius), min(h, y + radius + 1)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return "appearance unavailable"

    yy, xx = np.ogrid[y1:y2, x1:x2]
    circle_mask = ((xx - x) ** 2 + (yy - y) ** 2) <= max(1, radius - 3) ** 2
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pixels = hsv[circle_mask]
    if pixels.size == 0:
        return "appearance unavailable"

    median_saturation = float(np.median(pixels[:, 1]))
    median_value = float(np.median(pixels[:, 2]))
    if median_saturation > 65:
        return "more colour-saturated finish"
    if median_value > 185:
        return "bright / low-saturation metallic appearance"
    return "darker / low-saturation metallic appearance"


def main():
    parser = argparse.ArgumentParser(
        description="Coin counter using Hough circles or contour segmentation"
    )
    parser.add_argument("--image", default="images/coins_demo.jpg")
    parser.add_argument("--method", choices=["hough", "contours"], default="hough")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path

    if not image_path.exists():
        print("Demo image missing; generating a synthetic test image.")
        generate_sample(image_path)

    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    config = json.loads(
        (ROOT / "coin_config.json").read_text(encoding="utf-8")
    )
    if args.method == "hough":
        circles = detect_hough(image)
    else:
        circles = detect_contours(image)

    annotated = image.copy()
    totals = {}
    total_value = 0.0

    for index, (x, y, radius) in enumerate(circles, start=1):
        item = classify_radius(radius, config["classes"])
        name = item["name"]
        totals[name] = totals.get(name, 0) + 1
        total_value += float(item["value_egp"])

        color = (30, 180, 30) if name != "Unknown / needs calibration" else (0, 0, 220)
        cv2.circle(annotated, (x, y), radius, color, 3, cv2.LINE_AA)
        cv2.circle(annotated, (x, y), 3, (255, 0, 0), -1)
        cv2.putText(
            annotated, f"{index}: {name}", (x - radius, max(20, y - radius - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA
        )

    cv2.putText(
        annotated, f"Objects detected: {len(circles)}", (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA
    )
    cv2.putText(
        annotated, f"Illustrative total: EGP {total_value:.2f}", (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA
    )

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    target = output / f"coin_counter_{args.method}.jpg"
    mask_path = output / f"coin_mask_{args.method}.png"
    cv2.imwrite(str(target), annotated)

    if args.method == "contours":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        foreground = ((gray < 238) | (hsv[:, :, 1] > 28)).astype(np.uint8) * 255
        size = max(5, int(min(gray.shape[:2]) * 0.012) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
        cv2.imwrite(str(mask_path), foreground)

    print(f"Detection method: {args.method}")
    print(f"Detected coin candidates: {len(circles)}")
    for index, (x, y, radius) in enumerate(circles, start=1):
        item = classify_radius(radius, config["classes"])
        hint = appearance_hint(image, x, y, radius)
        print(
            f"Coin {index}: center=({x},{y}), radius={radius}px, "
            f"class={item['name']}, appearance={hint}"
        )
    for name, count in sorted(totals.items()):
        print(f"{name}: {count}")
    print(f"Illustrative total: EGP {total_value:.2f}")
    print("Saved:", target)
    if args.method == "contours":
        print("Saved foreground mask:", mask_path)
    print("Radius classes are illustrative sample settings, not verified coin specifications.")
    print("Appearance cues describe colour/brightness only; they do not prove denomination.")

    if not args.no_display:
        cv2.imshow(f"Coin Counter - {args.method}", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
