import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent


def deduplicate_circles(circles):
    """Suppress nested/concentric circle candidates for the same coin."""
    kept = []
    for candidate in sorted(circles, key=lambda item: item[2], reverse=True):
        x, y, radius = candidate
        duplicate = False
        for kx, ky, kr in kept:
            distance = float(np.hypot(x - kx, y - ky))
            ratio = min(radius, kr) / max(radius, kr)
            same_region = distance < max(16.0, 0.48 * max(radius, kr))
            if same_region and ratio >= 0.32:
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

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.15,
        minDist=max(24, int(short_side * 0.065)),
        param1=120,
        param2=38,
        minRadius=max(16, int(short_side * 0.025)),
        maxRadius=max(30, int(short_side * 0.22)),
    )
    if circles is None:
        return []
    candidates = [
        (int(x), int(y), int(radius))
        for x, y, radius in np.round(circles[0]).astype(int)
    ]
    return deduplicate_circles(candidates)


def detect_hough_validated(image):
    """
    Hybrid mode: contour segmentation defines the outer coin candidates;
    Hough proposals are checked as supporting evidence. A loose match is
    reported as a contour fallback, not incorrectly labelled Hough-confirmed.
    """
    raw_candidates = detect_hough(image)
    contour_result = detect_contours(image)
    contour_candidates = contour_result[0]

    hybrid_candidates = []
    match_details = []
    hough_confirmed = 0
    contour_fallbacks = 0

    for cx, cy, cr in contour_candidates:
        nearby = []
        for hx, hy, hr in raw_candidates:
            distance = float(np.hypot(cx - hx, cy - hy))
            radius_ratio = min(cr, hr) / max(cr, hr)
            # Broad window: retain a possible association for diagnostics.
            distance_limit = max(52.0, 0.45 * cr)
            if distance <= distance_limit and radius_ratio >= 0.45:
                score = (distance / max(cr, 1.0)) + abs(1.0 - radius_ratio)
                nearby.append((score, hx, hy, hr, distance, radius_ratio))

        if nearby:
            best = min(nearby, key=lambda item: item[0])
            # Strict agreement is needed before calling Hough a confirmation.
            strong_distance_limit = max(24.0, 0.30 * cr)
            is_strong = (
                best[4] <= strong_distance_limit and best[5] >= 0.70
            )
            if is_strong:
                status = "Hough-confirmed outer coin"
                hough_confirmed += 1
            else:
                status = "contour fallback; Hough match is weak"
                contour_fallbacks += 1

            match_details.append({
                "contour_center": [cx, cy],
                "hough_center": [best[1], best[2]],
                "contour_radius": cr,
                "hough_radius": best[3],
                "center_distance": round(best[4], 1),
                "radius_ratio": round(best[5], 2),
                "status": status,
            })
        else:
            contour_fallbacks += 1
            match_details.append({
                "contour_center": [cx, cy],
                "contour_radius": cr,
                "status": "contour fallback; no nearby Hough proposal",
            })

        # Preserve the measured outer-boundary geometry from contours.
        hybrid_candidates.append((cx, cy, cr))

    return (
        hybrid_candidates, len(raw_candidates), hough_confirmed,
        contour_fallbacks, match_details
    )


def create_foreground_mask(image):
    """
    Estimate the background from border pixels in Lab space, then segment
    pixels that differ from that background. Opening is performed BEFORE
    closing so thin bridges between separate coins are removed.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    band = max(3, min(h, w) // 35)
    border_pixels = np.concatenate([
        lab[:band, :, :].reshape(-1, 3),
        lab[-band:, :, :].reshape(-1, 3),
        lab[:, :band, :].reshape(-1, 3),
        lab[:, -band:, :].reshape(-1, 3),
    ], axis=0)

    background_lab = np.median(border_pixels, axis=0).astype(np.float32)
    distance = np.linalg.norm(lab.astype(np.float32) - background_lab, axis=2)
    distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
    distance_u8 = cv2.GaussianBlur(distance_u8, (5, 5), 0)

    otsu_value, _ = cv2.threshold(
        distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(12, int(otsu_value))
    _, mask = cv2.threshold(distance_u8, threshold, 255, cv2.THRESH_BINARY)

    short_side = min(h, w)
    # Opening removes narrow pixel bridges between neighbouring coin regions.
    open_size = max(7, int(short_side * 0.018) | 1)
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (open_size, open_size)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return mask, threshold, background_lab


def watershed_split(image, mask):
    """Split weakly connected foreground objects using distance-transform seeds."""
    h, w = mask.shape[:2]
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_background = cv2.dilate(mask, small_kernel, iterations=2)

    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_distance = float(distance.max())
    if max_distance <= 0:
        return [], 0, 0

    seed_threshold = max(5.0, max_distance * 0.32)
    sure_foreground = (distance >= seed_threshold).astype(np.uint8) * 255

    count, seed_labels, stats, _ = cv2.connectedComponentsWithStats(
        sure_foreground, connectivity=8
    )

    # Watershed marker 1 is known background, labels 2+ are object seeds,
    # and 0 is reserved for the uncertain boundary area.
    markers = np.ones((h, w), dtype=np.int32)
    next_label = 2
    minimum_seed_area = max(25, int(h * w * 0.00008))
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= minimum_seed_area:
            markers[seed_labels == label] = next_label
            next_label += 1

    seed_count = next_label - 2
    if seed_count == 0:
        return [], seed_count, 0

    unknown = (sure_background > 0) & (sure_foreground == 0)
    markers[unknown] = 0
    markers = cv2.watershed(image.copy(), markers)

    regions = []
    for label in range(2, int(markers.max()) + 1):
        region = (markers == label).astype(np.uint8) * 255
        if cv2.countNonZero(region) > 0:
            regions.append(region)
    return regions, seed_count, len(regions)


def detect_contours(image):
    """
    Alternative detector: background segmentation, morphological bridge
    removal, connected components, and watershed fallback for merged blobs.
    """
    mask, threshold, background_lab = create_foreground_mask(image)
    h, w = image.shape[:2]
    image_area = h * w
    minimum_area = max(350.0, image_area * 0.0007)
    maximum_area = image_area * 0.16
    minimum_radius = max(14, int(min(h, w) * 0.018))
    maximum_radius = int(min(h, w) * 0.24)

    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    component_count -= 1

    # Colour-code each connected foreground component for visual debugging.
    component_debug = np.zeros((h, w, 3), dtype=np.uint8)
    for label in range(1, component_count + 1):
        colour = (
            int((label * 67) % 220 + 25),
            int((label * 113) % 220 + 25),
            int((label * 149) % 220 + 25),
        )
        component_debug[labels == label] = colour

    candidate_regions = []

    # Prefer directly separated components. Use watershed if the mask still
    # contains one or two merged regions, as seen in some reflective samples.
    if 3 <= component_count <= 12:
        for label in range(1, component_count + 1):
            region = (labels == label).astype(np.uint8) * 255
            candidate_regions.append(region)
        seed_count = component_count
        watershed_count = 0
        split_method = "opened connected components"
    else:
        candidate_regions, seed_count, watershed_count = watershed_split(image, mask)
        split_method = "distance-transform watershed"

    detections = []
    diagnostics = []
    for region_index, region in enumerate(candidate_regions, start=1):
        contours, _ = cv2.findContours(
            region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        fill_ratio = area / max(1.0, np.pi * radius * radius)
        circularity = (
            4.0 * np.pi * area / (perimeter * perimeter)
            if perimeter > 0 else 0.0
        )

        reasons = []
        if area < minimum_area:
            reasons.append("area-too-small")
        if area > maximum_area:
            reasons.append("area-too-large")
        if radius < minimum_radius:
            reasons.append("radius-too-small")
        if radius > maximum_radius:
            reasons.append("radius-too-large")
        # Coin-face decorations and partial foreground masks can lower circularity.
        # Keep plausible near-round regions; duplicate suppression merges fragments.
        if circularity < 0.20:
            reasons.append("low-circularity")
        if aspect > 1.8:
            reasons.append("non-circular-bounds")
        if fill_ratio < 0.22:
            reasons.append("low-fill")

        diagnostics.append({
            "region": region_index,
            "center": [int(round(cx)), int(round(cy))],
            "bbox_origin": [int(x), int(y)],
            "area": round(area),
            "radius": round(float(radius), 1),
            "circularity": round(float(circularity), 3),
            "aspect": round(float(aspect), 3),
            "fill": round(float(fill_ratio), 3),
            "bbox": [int(bw), int(bh)],
            "decision": "accept" if not reasons else ",".join(reasons),
        })

        if not reasons:
            detections.append(
                (int(round(cx)), int(round(cy)), int(round(radius)))
            )

    diagnostics.sort(key=lambda item: item["area"], reverse=True)
    return (
        deduplicate_circles(detections),
        mask,
        threshold,
        diagnostics[:12],
        component_count,
        seed_count,
        watershed_count,
        split_method,
        component_debug,
    )

def classify_radius(radius, classes):
    for item in classes:
        if item["min_radius_px"] <= radius <= item["max_radius_px"]:
            return item
    return {"name": "Unknown / needs calibration", "value_egp": 0.0}


def appearance_hint(image, x, y, radius):
    """Simple visual cue; this does not identify a coin denomination."""
    h, w = image.shape[:2]
    x1, x2 = max(0, x - radius), min(w, x + radius + 1)
    y1, y2 = max(0, y - radius), min(h, y + radius + 1)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return "unavailable"

    yy, xx = np.ogrid[y1:y2, x1:x2]
    circle_mask = (
        (xx - x) ** 2 + (yy - y) ** 2
    ) <= max(1, radius - 3) ** 2

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pixels = hsv[circle_mask]
    if pixels.size == 0:
        return "unavailable"

    saturation = float(np.median(pixels[:, 1]))
    value = float(np.median(pixels[:, 2]))
    if saturation > 65:
        return "colour-saturated"
    if value > 185:
        return "bright, low-saturation metal-like"
    return "darker, low-saturation metal-like"


def main():
    parser = argparse.ArgumentParser(
        description="Coin counter using Hough circles or contour segmentation"
    )
    parser.add_argument("--image", default="images/coins_demo.jpg")
    parser.add_argument(
        "--method",
        choices=["hough", "hough-raw", "contours"],
        default="hough",
        help="hough = Hough proposals validated by outer contours; hough-raw = unfiltered Hough; contours = segmentation alternative",
    )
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
    money_calculation_enabled = bool(config.get("money_calculation_enabled", False))

    diagnostics = []
    mask = None
    component_debug = None
    if args.method == "hough":
        (
            circles, raw_count, hough_confirmed, contour_fallbacks, match_details
        ) = detect_hough_validated(image)
        print(f"Raw Hough proposals: {raw_count}")
        print(f"Strong Hough confirmations: {hough_confirmed}")
        print(f"Contour fallbacks: {contour_fallbacks}")
        print(f"Final hybrid coin candidates: {len(circles)}")
        print("Hybrid matching diagnostics:", match_details)
        print("Detection pipeline: Hough proposals + contour outer-boundary measurements")
    elif args.method == "hough-raw":
        circles = detect_hough(image)
        print(f"Unfiltered raw Hough candidates: {len(circles)}")
    else:
        (
            circles, mask, threshold, diagnostics, component_count,
            seed_count, watershed_count, split_method, component_debug
        ) = detect_contours(image)
        print(f"Background-distance threshold: {threshold}")
        print(f"Foreground mask coverage: {np.count_nonzero(mask) / mask.size:.1%}")
        print(f"Connected components after opening: {component_count}")
        print(f"Watershed seeds / regions: {seed_count} / {watershed_count}")
        print(f"Segmentation method: {split_method}")
        print(f"Candidate region diagnostics (up to 12): {diagnostics}")

    annotated = image.copy()
    totals = {}
    total_value = 0.0

    for index, (x, y, radius) in enumerate(circles, start=1):
        item = classify_radius(radius, config["classes"])
        name = item["name"]
        totals[name] = totals.get(name, 0) + 1
        if money_calculation_enabled:
            total_value += float(item.get("value_egp", 0.0))

        color = (30, 180, 30) if name != "Unknown / needs calibration" else (0, 0, 220)
        cv2.circle(annotated, (x, y), radius, color, 3, cv2.LINE_AA)
        cv2.circle(annotated, (x, y), 3, (255, 0, 0), -1)
        cv2.putText(
            annotated,
            f"{index}: {name}",
            (x - radius, max(20, y - radius - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA
        )

    cv2.putText(
        annotated, f"Coin candidates: {len(circles)}", (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA
    )
    summary_text = (
        f"Illustrative total: EGP {total_value:.2f}"
        if money_calculation_enabled
        else "Visual size groups only - denomination unverified"
    )
    cv2.putText(
        annotated, summary_text, (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 2, cv2.LINE_AA
    )

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    target = output / (
        "coin_counter_hough.jpg" if args.method == "hough"
        else f"coin_counter_{args.method}.jpg"
    )
    cv2.imwrite(str(target), annotated)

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
    if money_calculation_enabled:
        print(f"Illustrative total: EGP {total_value:.2f}")
    else:
        print("Monetary total: not calculated (coin denominations are unverified).")
    print("Saved:", target)

    if mask is not None:
        mask_path = output / "coin_mask_contours.png"
        debug_path = output / "coin_components_debug.png"
        cv2.imwrite(str(mask_path), mask)
        cv2.imwrite(str(debug_path), component_debug)
        print("Saved foreground mask:", mask_path)
        print("Saved colour-coded component map:", debug_path)

    print("Radius classes are illustrative sample settings, not verified coin specifications.")
    print("Appearance cues describe colour/brightness only; they do not prove denomination.")

    if not args.no_display:
        cv2.imshow(f"Coin Counter - {args.method}", annotated)
        if mask is not None:
            cv2.imshow("Contour Foreground Mask", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
