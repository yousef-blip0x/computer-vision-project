import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent

def detect_hough(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=55,
        param1=120, param2=32, minRadius=30, maxRadius=75
    )
    if circles is None:
        return []
    return [(int(x), int(y), int(r)) for x, y, r in np.round(circles[0]).astype(int)]

def detect_contours(image):
    """Alternative detector based on circular contours and circularity."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    edges = cv2.Canny(blur, 45, 130)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0 or area < 2500:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if circularity > 0.68 and 30 <= radius <= 75:
            detections.append((int(x), int(y), int(radius)))
    return detections

def remove_duplicates(circles, distance=22):
    kept = []
    for c in sorted(circles, key=lambda item: item[2], reverse=True):
        if all(np.hypot(c[0]-k[0], c[1]-k[1]) > distance for k in kept):
            kept.append(c)
    return kept

def classify_radius(radius, classes):
    for item in classes:
        if item["min_radius_px"] <= radius <= item["max_radius_px"]:
            return item
    return {"name": "Unknown", "value_egp": 0.0}

def main():
    parser = argparse.ArgumentParser(description="Egyptian Coin Counter and Sorter")
    parser.add_argument("--image", default="images/coins.jpg")
    parser.add_argument("--method", choices=["hough", "contours"], default="hough")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.exists():
        print("Sample image missing; generating a synthetic test image.")
        generate_sample(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    config = json.loads((ROOT / "coin_config.json").read_text(encoding="utf-8"))
    circles = detect_hough(image) if args.method == "hough" else detect_contours(image)
    circles = remove_duplicates(circles)

    annotated = image.copy()
    totals = {}
    total_value = 0.0
    for x, y, radius in circles:
        item = classify_radius(radius, config["classes"])
        name = item["name"]
        totals[name] = totals.get(name, 0) + 1
        total_value += item["value_egp"]
        color = (30, 180, 30) if name != "Unknown" else (0, 0, 255)
        cv2.circle(annotated, (x, y), radius, color, 3, cv2.LINE_AA)
        cv2.circle(annotated, (x, y), 3, (255, 0, 0), -1)
        cv2.putText(annotated, name, (x-radius, y-radius-8),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2, cv2.LINE_AA)

    y = 30
    cv2.putText(annotated, f"Coins detected: {len(circles)}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 20), 2)
    cv2.putText(annotated, f"Demo total: EGP {total_value:.2f}", (20, y+34),
                cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 20), 2)

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    cv2.imwrite(str(output / f"coin_counter_{args.method}.jpg"), annotated)

    print(f"Detection method: {args.method}")
    print(f"Detected circles: {len(circles)}")
    for name, count in sorted(totals.items()):
        print(f"{name}: {count}")
    print(f"Illustrative total: EGP {total_value:.2f}")
    print("Saved:", output / f"coin_counter_{args.method}.jpg")
    if "synthetic" in str(image_path).lower() or image_path.name == "coins.jpg":
        print("Reminder: radius bins are demo settings, not verified real-coin calibration.")

    if not args.no_display:
        cv2.imshow("Coin Counter", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
