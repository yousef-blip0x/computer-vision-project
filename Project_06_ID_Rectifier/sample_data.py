from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/sample_tag.jpg"):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    card = np.full((360, 560, 3), (238, 242, 246), np.uint8)
    cv2.rectangle(card, (8,8), (552,352), (30,50,70), 4)
    cv2.rectangle(card, (28,28), (150,150), (185,205,220), -1)
    cv2.putText(card, "DEMO", (42,96), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (50,60,70), 3)
    cv2.putText(card, "SAMPLE IDENTIFICATION CARD", (178,82), cv2.FONT_HERSHEY_SIMPLEX,
                .72, (25,35,55), 2, cv2.LINE_AA)
    for i, text in enumerate(["NAME: SAMPLE PERSON", "ID: 0000-0000", "TYPE: DEMONSTRATION ONLY"]):
        y = 155 + i*55
        cv2.putText(card, text, (175,y), cv2.FONT_HERSHEY_SIMPLEX, .65, (40,50,60), 2, cv2.LINE_AA)
    h, w = 650, 900
    canvas = np.full((h,w,3), (85,115,125), np.uint8)
    src = np.float32([[0,0],[559,0],[559,359],[0,359]])
    dst = np.float32([[155,105],[750,155],[695,535],[105,475]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, H, (w,h))
    mask = cv2.warpPerspective(np.ones(card.shape[:2],np.uint8)*255, H, (w,h))
    canvas[mask>0] = warped[mask>0]
    cv2.imwrite(str(out), canvas)
    return str(out)

if __name__ == "__main__":
    print("Created:", generate_sample())
