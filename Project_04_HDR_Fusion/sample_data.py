from pathlib import Path
import cv2
import numpy as np

def generate_samples(folder="images"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    h, w = 560, 900
    yy, xx = np.mgrid[0:h, 0:w]
    scene = np.zeros((h, w, 3), np.float32)
    scene[:] = (0.16, 0.22, 0.30)
    scene += (xx / w * 0.24)[..., None]
    # High-dynamic-range bright window and shadow detail
    cv2.rectangle(scene, (80, 90), (360, 390), (1.7, 1.5, 1.25), -1)
    cv2.line(scene, (220, 90), (220, 390), (0.08,0.08,0.08), 8)
    cv2.line(scene, (80, 240), (360, 240), (0.08,0.08,0.08), 8)
    cv2.rectangle(scene, (500, 300), (820, 490), (0.045, 0.055, 0.07), -1)
    for x in range(520, 800, 35):
        cv2.circle(scene, (x, 330 + (x%60)), 10, (0.32,0.20,0.08), -1)
    exposures = [("dark", 0.35), ("normal", 1.0), ("bright", 2.2)]
    paths = []
    for name, factor in exposures:
        shot = np.clip(scene * factor, 0, 1)
        # Apply a display gamma to mimic a saved camera exposure.
        encoded = np.power(shot, 1/2.2)
        display = np.uint8(encoded * 255)
        # OpenCV drawing text requires an 8-bit image; the HDR scene above is float32.
        cv2.putText(display, "SHADOW DETAIL", (500, 525), cv2.FONT_HERSHEY_SIMPLEX,
                    .75, (180, 180, 180), 2, cv2.LINE_AA)
        path = folder / f"exposure_{name}.jpg"
        cv2.imwrite(str(path), display)
        paths.append(str(path))
    return paths

if __name__ == "__main__":
    print("Generated:", generate_samples())
