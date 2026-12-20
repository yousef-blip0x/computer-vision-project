import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_samples

ROOT = Path(__file__).resolve().parent

def feature_detector(method):
    if method == "sift" and hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=5000), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8), cv2.NORM_HAMMING

def match_homography(base, incoming, method="sift"):
    detector, norm = feature_detector(method)
    kp1, des1 = detector.detectAndCompute(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = detector.detectAndCompute(cv2.cvtColor(incoming, cv2.COLOR_BGR2GRAY), None)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        raise RuntimeError("Not enough local features. Use images with texture and overlap.")
    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(des2, des1, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.75*n.distance]
    if len(good) < 4:
        raise RuntimeError(f"Only {len(good)} reliable matches; increase overlap or texture.")
    src = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        raise RuntimeError("RANSAC could not estimate a homography.")
    return H, int(mask.sum()), len(good)

def stitch_pair(base, incoming, method="sift"):
    H, inliers, matches = match_homography(base, incoming, method)
    h1, w1 = base.shape[:2]
    h2, w2 = incoming.shape[:2]
    corners_base = np.float32([[0,0],[w1,0],[w1,h1],[0,h1]]).reshape(-1,1,2)
    corners_new = cv2.perspectiveTransform(
        np.float32([[0,0],[w2,0],[w2,h2],[0,h2]]).reshape(-1,1,2), H)
    all_corners = np.vstack((corners_base, corners_new))
    xmin, ymin = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    xmax, ymax = np.ceil(all_corners.max(axis=0).ravel()).astype(int)
    T = np.array([[1,0,-xmin],[0,1,-ymin],[0,0,1]], dtype=np.float64)
    size = (int(xmax-xmin), int(ymax-ymin))
    if size[0] <= 0 or size[1] <= 0 or size[0]*size[1] > 80_000_000:
        raise RuntimeError("Warped panorama dimensions are invalid or too large.")
    warped_new = cv2.warpPerspective(incoming, T @ H, size)
    warped_base = cv2.warpPerspective(base, T, size)
    mask_new = cv2.warpPerspective(np.ones((h2,w2),np.uint8)*255, T @ H, size)
    mask_base = cv2.warpPerspective(np.ones((h1,w1),np.uint8)*255, T, size)
    both = (mask_new > 0) & (mask_base > 0)
    only_new = (mask_new > 0) & (mask_base == 0)
    only_base = (mask_base > 0) & (mask_new == 0)
    result = np.zeros_like(warped_base)
    result[only_new] = warped_new[only_new]
    result[only_base] = warped_base[only_base]
    result[both] = cv2.addWeighted(warped_base, .5, warped_new, .5, 0)[both]
    return result, inliers, matches

def main():
    parser = argparse.ArgumentParser(description="Multi-image panorama stitcher")
    parser.add_argument("--images", nargs="*", default=["images/view_1.jpg","images/view_2.jpg","images/view_3.jpg"])
    parser.add_argument("--method", choices=["sift","orb"], default="sift")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.images]
    if not all(p.exists() for p in paths):
        print("Sample views missing; generating a synthetic overlapping set.")
        paths = [ROOT / p for p in generate_samples(ROOT / "images")]
    images = [cv2.imread(str(p)) for p in paths]
    if any(im is None for im in images):
        raise SystemExit("One or more input images could not be read.")
    panorama = images[0]
    total_inliers = total_matches = 0
    for index, image in enumerate(images[1:], start=2):
        panorama, inliers, matches = stitch_pair(panorama, image, args.method)
        total_inliers += inliers
        total_matches += matches
        print(f"Stitched view {index}: {inliers}/{matches} RANSAC inliers")
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    target = out / f"panorama_{args.method}.jpg"
    cv2.imwrite(str(target), panorama)
    print("Saved:", target)
    print(f"Total RANSAC inliers: {total_inliers}/{total_matches}")
    if not args.no_display:
        cv2.imshow("Panorama", panorama)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
