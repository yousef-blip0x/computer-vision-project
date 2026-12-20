import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent

def order_points(points):
    points = np.asarray(points, dtype=np.float32)
    s = points.sum(axis=1)
    d = np.diff(points, axis=1).ravel()
    return np.array([points[np.argmin(s)], points[np.argmin(d)],
                     points[np.argmax(s)], points[np.argmax(d)]], dtype=np.float32)

def find_card(image):
    """Detect a large four-corner card using grayscale edges (not a green-only mask)."""
    ratio = min(1200 / max(image.shape[:2]), 1.0)
    small = cv2.resize(image, None, fx=ratio, fy=ratio)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.08 * small.shape[0] * small.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
        if cv2.contourArea(contour) < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32) / ratio

    # Fallback: use a rotated rectangle around the largest plausible card contour.
    plausible = [c for c in contours if cv2.contourArea(c) >= min_area]
    if plausible:
        rect = cv2.minAreaRect(max(plausible, key=cv2.contourArea))
        return cv2.boxPoints(rect).astype(np.float32) / ratio
    return None

def rectify(image, points):
    p = order_points(points)
    tl, tr, br, bl = p
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    width, height = max(width, 1), max(height, 1)
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    H = cv2.getPerspectiveTransform(p, target)
    return cv2.warpPerspective(image, H, (width, height))

def main():
    parser = argparse.ArgumentParser(description="ID and luggage-tag perspective rectifier")
    parser.add_argument("--image", default="images/sample_tag.jpg")
    parser.add_argument("--method", choices=["clahe", "histogram"], default="clahe")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    path = Path(args.image)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        print("No input supplied; generating a synthetic DEMO card with fictional data.")
        generate_sample(path)
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Cannot read: {path}")
    corners = find_card(image)
    if corners is None:
        raise SystemExit("Could not find a four-corner card. Use a clear, high-contrast background.")
    color = rectify(image, corners)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    if args.method == "clahe":
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    else:
        enhanced = cv2.equalizeHist(gray)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "rectified_color.jpg"), color)
    cv2.imwrite(str(out / f"enhanced_{args.method}.jpg"), enhanced)
    print("Rectified card saved to:", out)
    print("Contrast method:", args.method)
    print("Privacy: the bundled sample contains fictional demo data only.")
    if not args.no_display:
        cv2.imshow("Rectified Card", color)
        cv2.imshow("Enhanced Grayscale", enhanced)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
