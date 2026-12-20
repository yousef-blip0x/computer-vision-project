from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/coins_demo.jpg"):
    """Create a deterministic synthetic coin photo for repeatable testing."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = 720, 1050
    img = np.full((h, w, 3), 226, np.uint8)
    rng = np.random.default_rng(21)
    noise = rng.normal(0, 2.5, (h, w, 1))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    coins = [
        (180, 180, 38, "25", (165, 165, 160)),
        (430, 170, 51, "50", (178, 176, 165)),
        (720, 190, 64, "1 EGP", (180, 170, 130)),
        (300, 475, 51, "50", (176, 173, 165)),
        (620, 470, 38, "25", (163, 163, 158)),
        (870, 465, 64, "1 EGP", (185, 174, 132)),
    ]
    for x, y, r, label, color in coins:
        cv2.circle(img, (x + 3, y + 4), r + 2, (135, 135, 135), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r - 5, (105, 105, 100), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), int(r * .67),
                   tuple(min(255, c + 25) for c in color), 2, cv2.LINE_AA)
        cv2.putText(img, label, (x - int(r*.55), y + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48 if r < 50 else 0.58, (45, 45, 45), 2, cv2.LINE_AA)
        cv2.circle(img, (x - int(r*.32), y - int(r*.35)),
                   max(2, int(r*.09)), (220, 220, 215), -1)
    cv2.putText(img, "SYNTHETIC TEST IMAGE - NOT REAL CURRENCY", (24, 690),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (50, 50, 50), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
    return str(out)

if __name__ == "__main__":
    print("Created:", generate_sample())
