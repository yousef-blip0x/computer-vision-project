from pathlib import Path
import cv2
import numpy as np

def generate_samples(folder="images"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(33)
    h, w = 560, 1600
    scene = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        scene[y, :, :] = (70 + y//12, 115 + y//10, 155 + y//9)
    # Deterministic textured landmarks across the whole panorama
    for i in range(95):
        x = int(rng.integers(30, w-30))
        y = int(rng.integers(35, h-35))
        color = tuple(int(v) for v in rng.integers(20, 245, 3))
        if i % 3 == 0:
            cv2.rectangle(scene, (x-12, y-10), (x+12, y+10), color, -1)
        elif i % 3 == 1:
            cv2.circle(scene, (x, y), int(rng.integers(5, 15)), color, -1)
        else:
            cv2.line(scene, (x-16, y-12), (x+17, y+13), color, 3)
    for x in range(60, w, 170):
        cv2.putText(scene, f"LANDMARK {x}", (x, 300), cv2.FONT_HERSHEY_SIMPLEX,
                    .75, (245, 245, 245), 2, cv2.LINE_AA)
    crops = [scene[:, 0:760], scene[:, 420:1180], scene[:, 840:1600]]
    for i, crop in enumerate(crops, 1):
        cv2.imwrite(str(folder / f"view_{i}.jpg"), crop)
    return [str(folder / f"view_{i}.jpg") for i in range(1, 4)]

if __name__ == "__main__":
    print("Generated:", generate_samples())
