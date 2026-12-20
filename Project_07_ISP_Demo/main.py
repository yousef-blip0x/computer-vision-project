import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent

def process_isp(raw, white_balance=True, gamma=2.2, demosaic="bilinear"):
    # Simple black-level correction
    raw16 = raw.astype(np.int16)
    corrected = np.clip(raw16 - 8, 0, 255).astype(np.uint8)
    if demosaic == "edge":
        code = cv2.COLOR_BayerRG2BGR_EA
    else:
        code = cv2.COLOR_BayerRG2BGR
    rgb = cv2.cvtColor(corrected, code)
    if white_balance:
        b,g,r = cv2.split(rgb.astype(np.float32))
        rgb = cv2.merge([b*1.12, g*1.0, r*1.25])
    rgb = np.clip(rgb,0,255).astype(np.uint8)
    # Gamma encoding stage
    normalized = rgb.astype(np.float32)/255.0
    encoded = np.power(np.clip(normalized,0,1), 1.0/max(gamma,0.1))
    return np.uint8(encoded*255)

def main():
    parser = argparse.ArgumentParser(description="Mini image signal processing pipeline")
    parser.add_argument("--image", default="images/bayer_raw.png")
    parser.add_argument("--demosaic", choices=["bilinear","edge"], default="bilinear")
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    path = Path(args.image)
    if not path.is_absolute(): path = ROOT / path
    if not path.exists():
        print("Bayer sample missing; generating a simulated RGGB mosaic.")
        generate_sample(path)
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None: raise SystemExit(f"Cannot read Bayer mosaic: {path}")
    result = process_isp(raw, gamma=args.gamma, demosaic=args.demosaic)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "bayer_mosaic.png"), raw)
    cv2.imwrite(str(out / "isp_processed.png"), result)
    print("ISP pipeline: black-level correction -> demosaic -> white balance -> gamma")
    print("Demosaic alternative:", args.demosaic, "| gamma:", args.gamma)
    print("Saved:", out)
    if not args.no_display:
        cv2.imshow("Bayer Mosaic (grayscale view)", raw)
        cv2.imshow("Processed ISP Output", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
