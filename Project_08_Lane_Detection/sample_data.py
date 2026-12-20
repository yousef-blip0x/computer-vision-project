from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/road_sample.jpg"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = 620, 960
    img = np.zeros((h,w,3), np.uint8)
    for y in range(h):
        img[y,:,:] = (int(150-55*y/h), int(190-80*y/h), int(215-100*y/h))
    road = np.array([[300,250],[660,250],[930,620],[30,620]], np.int32)
    cv2.fillPoly(img, [road], (62,62,62))
    cv2.line(img, (480,255), (480,620), (160,160,160), 3)
    cv2.line(img, (300,250), (30,620), (235,235,235), 12, cv2.LINE_AA)
    cv2.line(img, (660,250), (930,620), (235,235,235), 12, cv2.LINE_AA)
    for y in range(350,590,85):
        cv2.line(img, (480,y), (480,y+38), (0,210,245), 7, cv2.LINE_AA)
    cv2.putText(img, "SYNTHETIC ROAD SCENE", (22,45), cv2.FONT_HERSHEY_SIMPLEX,
                .8, (20,20,20), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
    return str(out)

if __name__ == "__main__":
    print("Created:", generate_sample())
