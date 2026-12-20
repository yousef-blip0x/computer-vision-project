from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/fruit_sample.jpg"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((650, 950, 3), (222, 226, 222), np.uint8)
    fruits = [
        (190, 230, 76, 58, (35, 65, 220)),   # red fruit, BGR
        (455, 225, 92, 65, (20, 185, 245)),  # orange/yellow
        (730, 240, 78, 91, (45, 175, 65)),   # green
        (310, 470, 62, 82, (25, 155, 235)),
        (625, 470, 88, 62, (30, 70, 215)),
    ]
    for x, y, rx, ry, color in fruits:
        cv2.ellipse(img, (x+3,y+4), (rx,ry), -8, 0, 360, (130,130,130), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x,y), (rx,ry), -8, 0, 360, color, -1, cv2.LINE_AA)
        cv2.ellipse(img, (x-10,y-12), (max(8,rx//4), max(7,ry//5)), -15, 0, 360,
                    tuple(min(255,c+35) for c in color), -1, cv2.LINE_AA)
        cv2.line(img, (x,y-ry+8), (x+5,y-ry-12), (35,90,35), 5, cv2.LINE_AA)
    # A 10 cm reference bar: 200 px at the sample's 20 px/cm scale.
    cv2.line(img, (80, 590), (280, 590), (20,20,20), 5)
    cv2.line(img, (80, 578), (80, 602), (20,20,20), 3)
    cv2.line(img, (280, 578), (280, 602), (20,20,20), 3)
    cv2.putText(img, "10 cm reference (synthetic)", (85, 625),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (20,20,20), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
    return str(out)

if __name__ == "__main__":
    print("Created:", generate_sample())
