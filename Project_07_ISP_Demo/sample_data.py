from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/bayer_raw.png"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = 480, 640
    y, x = np.mgrid[0:h, 0:w]
    b = 35 + 160*(x/w)
    g = 30 + 175*(y/h)
    r = 45 + 120*(1 - x/w) * (y/h + .35)
    scene = np.stack([b,g,r], axis=2)
    for cx, cy, color in [(150,150,(230,55,40)),(330,260,(35,220,70)),(500,160,(40,80,240))]:
        cv2.circle(scene, (cx,cy), 65, color, -1, cv2.LINE_AA)
    scene = np.clip(scene,0,255).astype(np.uint8)
    # RGGB mosaic from an RGB source converted from BGR
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    raw = np.zeros((h,w),np.uint8)
    raw[0::2,0::2] = rgb[0::2,0::2,0]
    raw[0::2,1::2] = rgb[0::2,1::2,1]
    raw[1::2,0::2] = rgb[1::2,0::2,1]
    raw[1::2,1::2] = rgb[1::2,1::2,2]
    cv2.imwrite(str(out), raw)
    cv2.imwrite(str(out.with_name("reference_scene.png")), scene)
    return str(out)

if __name__ == "__main__":
    print("Created:", generate_sample())
