import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_samples

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Multi-exposure HDR fusion")
    parser.add_argument("--images", nargs="*", default=[
        "images/exposure_dark.jpg","images/exposure_normal.jpg","images/exposure_bright.jpg"])
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.images]
    if not all(p.exists() for p in paths):
        print("Exposure bracket missing; generating a synthetic bracket.")
        paths = [ROOT / p for p in generate_samples(ROOT / "images")]
    images = [cv2.imread(str(p)) for p in paths]
    if any(im is None for im in images):
        raise SystemExit("Could not read every exposure image.")
    sizes = {im.shape[:2] for im in images}
    if len(sizes) != 1:
        raise SystemExit("All exposure images must have the same dimensions.")

    # Exposure Fusion (Mertens) does not require camera response calibration.
    fusion = cv2.createMergeMertens().process(images)
    fusion = np.clip(fusion * 255, 0, 255).astype(np.uint8)

    # Alternative: exposure-weighted average with a restrained tone adjustment.
    stack = np.stack([im.astype(np.float32) for im in images], axis=0)
    gray = np.mean(stack, axis=3)
    weights = np.exp(-((gray - 127.5) / 95.0) ** 2)
    weights = weights[..., None]
    average = np.sum(stack * weights, axis=0) / np.maximum(np.sum(weights, axis=0), 1e-6)
    alternative = np.clip(average, 0, 255).astype(np.uint8)

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "hdr_mertens.jpg"), fusion)
    cv2.imwrite(str(out / "hdr_weighted_average.jpg"), alternative)
    print("Saved HDR outputs:", out)
    print("Main method: Mertens exposure fusion")
    print("Alternative: per-pixel exposure-weighted average")
    if not args.no_display:
        cv2.imshow("Mertens HDR Fusion", fusion)
        cv2.imshow("Weighted Average Alternative", alternative)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
