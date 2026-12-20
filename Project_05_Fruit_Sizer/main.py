import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent

def hsv_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = [
        cv2.inRange(hsv, (0, 65, 45), (12, 255, 255)),
        cv2.inRange(hsv, (165, 65, 45), (180, 255, 255)),
        cv2.inRange(hsv, (13, 55, 55), (38, 255, 255)),
        cv2.inRange(hsv, (36, 45, 35), (90, 255, 255)),
    ]
    mask = masks[0]
    for item in masks[1:]:
        mask = cv2.bitwise_or(mask, item)
    return mask

def otsu_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask

def color_label(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hue = float(np.median(hsv[:,:,0]))
    if hue < 12 or hue > 170:
        return "red-toned"
    if hue < 38:
        return "yellow/orange-toned"
    if hue < 90:
        return "green-toned"
    return "other"

def main():
    parser = argparse.ArgumentParser(description="Fruit size estimation from a calibrated image")
    parser.add_argument("--image", default="images/fruit_sample.jpg")
    parser.add_argument("--pixels-per-cm", type=float, default=20.0,
                        help="Calibration scale; measure a known ruler segment in the image")
    parser.add_argument("--method", choices=["hsv","otsu"], default="hsv")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    if args.pixels_per_cm <= 0:
        raise SystemExit("--pixels-per-cm must be positive")
    path = Path(args.image)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        print("Sample missing; generating a synthetic fruit scene.")
        generate_sample(path)
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Cannot read: {path}")
    mask = hsv_mask(image) if args.method == "hsv" else otsu_mask(image)
    kernel = np.ones((7,7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = image.copy()
    results = []
    for contour in contours:
        if cv2.contourArea(contour) < 1800:
            continue
        rect = cv2.minAreaRect(contour)
        (cx, cy), (width, height), angle = rect
        major = max(width, height) / args.pixels_per_cm
        minor = min(width, height) / args.pixels_per_cm
        x, y, w, h = cv2.boundingRect(contour)
        label = color_label(image[y:y+h, x:x+w])
        results.append((major, minor, label))
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.drawContours(annotated, [box], 0, (30, 40, 230), 2)
        cv2.putText(annotated, f"{major:.1f} x {minor:.1f} cm",
                    (x, max(25,y-8)), cv2.FONT_HERSHEY_SIMPLEX, .55, (20,20,20), 2, cv2.LINE_AA)
        cv2.putText(annotated, label, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, .48, (20,20,20), 1, cv2.LINE_AA)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / f"fruit_sizing_{args.method}.jpg"), annotated)
    cv2.imwrite(str(out / f"fruit_mask_{args.method}.png"), mask)
    print(f"Objects measured: {len(results)}")
    for i, (major, minor, label) in enumerate(results, 1):
        print(f"Fruit {i}: {major:.2f} x {minor:.2f} cm; color category: {label}")
    print(f"Calibration: {args.pixels_per_cm:.2f} pixels/cm (must be measured for real photos)")
    print("Saved results to:", out)
    if not args.no_display:
        cv2.imshow("Fruit Sizer", annotated)
        cv2.imshow("Segmentation Mask", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
