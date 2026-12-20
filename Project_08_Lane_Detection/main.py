import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT = Path(__file__).resolve().parent

def make_edges(image, method="canny"):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    if method == "sobel":
        sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sx, sy)
        return cv2.convertScaleAbs(magnitude)
    return cv2.Canny(blur, 55, 150)

def average_lane(lines, side, width, height):
    points = []
    if lines is None: return None
    for line in lines:
        # OpenCV builds may return Hough lines as (N,1,4) or (N,4).
        coordinates = np.asarray(line).reshape(-1)
        if coordinates.size != 4:
            continue
        x1, y1, x2, y2 = coordinates.tolist()
        if x2 == x1: continue
        slope = (y2-y1)/(x2-x1)
        if (side == "left" and slope < -0.35) or (side == "right" and slope > 0.35):
            points.extend([(x1,y1),(x2,y2)])
    if len(points) < 2: return None
    xs = np.array([p[0] for p in points], dtype=np.float32)
    ys = np.array([p[1] for p in points], dtype=np.float32)
    slope, intercept = np.polyfit(xs, ys, 1)
    y_bottom, y_top = height, int(height*.58)
    x_bottom = int((y_bottom-intercept)/slope)
    x_top = int((y_top-intercept)/slope)
    return (x_bottom,y_bottom,x_top,y_top)

def main():
    parser = argparse.ArgumentParser(description="Classical lane detector")
    parser.add_argument("--image", default="images/road_sample.jpg")
    parser.add_argument("--edge", choices=["canny","sobel"], default="canny")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    path = Path(args.image)
    if not path.is_absolute(): path = ROOT / path
    if not path.exists():
        print("Road sample missing; generating a synthetic road frame.")
        generate_sample(path)
    image = cv2.imread(str(path))
    if image is None: raise SystemExit(f"Cannot read: {path}")
    h,w = image.shape[:2]
    edges = make_edges(image,args.edge)
    roi = np.zeros_like(edges)
    polygon = np.array([[(int(.02*w),h),(int(.25*w),int(.40*h)),
                         (int(.75*w),int(.40*h)),(int(.98*w),h)]], dtype=np.int32)
    cv2.fillPoly(roi,polygon,255)
    masked = cv2.bitwise_and(edges,roi)
    lines = cv2.HoughLinesP(masked,1,np.pi/180,threshold=35,
                            minLineLength=max(25,int(h*.12)),maxLineGap=55)
    left = average_lane(lines,"left",w,h)
    right = average_lane(lines,"right",w,h)
    result = image.copy()
    for lane,color in [(left,(255,80,0)),(right,(0,220,255))]:
        if lane:
            x1,y1,x2,y2 = lane
            cv2.line(result,(x1,y1),(x2,y2),color,10,cv2.LINE_AA)
    if left and right:
        lane_center = (left[0]+right[0])/2
        offset = w/2 - lane_center
        lane_width = max(1, right[0]-left[0])
        normalized = offset/lane_width
        warning = "LANE DEPARTURE WARNING" if abs(normalized) > .12 else "LANE POSITION: OK"
        cv2.putText(result,warning,(20,35),cv2.FONT_HERSHEY_SIMPLEX,.85,
                    (0,0,255) if abs(normalized)>.12 else (0,170,0),2,cv2.LINE_AA)
        cv2.putText(result,f"Normalized center offset: {normalized:+.3f}",(20,70),
                    cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2,cv2.LINE_AA)
        print(warning, "| normalized offset:", round(float(normalized),3))
    else:
        print("Could not reliably detect both lane boundaries.")
    out=ROOT/"output"; out.mkdir(exist_ok=True)
    cv2.imwrite(str(out/f"lane_detection_{args.edge}.jpg"),result)
    cv2.imwrite(str(out/"edges_roi.png"),masked)
    print("Edge method:",args.edge,"| Hough segments:",0 if lines is None else len(lines))
    print("Saved:",out)
    if not args.no_display:
        cv2.imshow("Lane Detection",result)
        cv2.imshow("ROI Edges",masked)
        cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
