import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample

ROOT=Path(__file__).resolve().parent

def order_points(points):
    p=np.asarray(points,dtype=np.float32); s=p.sum(axis=1); d=np.diff(p,axis=1).ravel()
    return np.array([p[np.argmin(s)],p[np.argmin(d)],p[np.argmax(s)],p[np.argmax(d)]],np.float32)

def find_court(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([35,35,25]),np.array([95,255,255]))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None,mask
    contour=max(contours,key=cv2.contourArea)
    perimeter=cv2.arcLength(contour,True)
    approx=cv2.approxPolyDP(contour,.025*perimeter,True)
    if len(approx)==4: corners=approx.reshape(4,2)
    else:
        rect=cv2.minAreaRect(contour); corners=cv2.boxPoints(rect)
    return order_points(corners),mask

def main():
    parser=argparse.ArgumentParser(description="Sports court rectification and tactical view")
    parser.add_argument("--image",default="images/court_sample.jpg")
    parser.add_argument("--player",nargs=2,type=float,metavar=("X","Y"),
                        help="Optional player point in normalized image coordinates (0..1)")
    parser.add_argument("--no-display",action="store_true")
    args=parser.parse_args()
    path=Path(args.image)
    if not path.is_absolute(): path=ROOT/path
    if not path.exists():
        print("Court image missing; generating a synthetic perspective court.")
        generate_sample(path)
    image=cv2.imread(str(path))
    if image is None: raise SystemExit(f"Cannot read: {path}")
    corners,mask=find_court(image)
    if corners is None: raise SystemExit("Could not segment court. Use a visible green court with clear boundaries.")
    width,height=820,520
    dst=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    H=cv2.getPerspectiveTransform(corners,dst)
    topdown=cv2.warpPerspective(image,H,(width,height))
    gray=cv2.cvtColor(topdown,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,45,140)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=45,minLineLength=55,maxLineGap=15)
    overlay=topdown.copy()
    if args.player:
        x,y=args.player
        if not (0<=x<=1 and 0<=y<=1): raise SystemExit("Player coordinates must be between 0 and 1.")
        original=(int(x*(image.shape[1]-1)),int(y*(image.shape[0]-1)))
        projected=cv2.perspectiveTransform(np.float32([[original]]),H)[0,0].astype(int)
        cv2.circle(image,tuple(original),9,(0,0,255),-1)
        cv2.circle(overlay,tuple(projected),10,(0,0,255),-1)
        cv2.putText(overlay,"PLAYER",(projected[0]+12,projected[1]),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
    out=ROOT/"output"; out.mkdir(exist_ok=True)
    cv2.imwrite(str(out/"court_top_down.jpg"),topdown)
    cv2.imwrite(str(out/"court_line_edges.png"),edges)
    cv2.imwrite(str(out/"court_player_projection.jpg"),overlay)
    print("Court boundary corners:",corners.astype(int).tolist())
    print("Hough line segments in top-down view:",0 if lines is None else len(lines))
    print("Saved top-down tactical view:",out)
    if not args.no_display:
        cv2.imshow("Original Court",image)
        cv2.imshow("Top-Down Court",overlay)
        cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
