from pathlib import Path
import cv2
import numpy as np

def generate_sample(path="images/court_sample.jpg"):
    out=Path(path); out.parent.mkdir(parents=True,exist_ok=True)
    court=np.full((520,820,3),(55,125,65),np.uint8)
    cv2.rectangle(court,(20,20),(800,500),(245,245,245),6)
    cv2.line(court,(410,20),(410,500),(245,245,245),5)
    cv2.rectangle(court,(180,100),(640,420),(245,245,245),5)
    cv2.circle(court,(410,260),72,(245,245,245),5)
    cv2.circle(court,(410,260),5,(245,245,245),-1)
    cv2.rectangle(court,(20,165),(115,355),(245,245,245),5)
    cv2.rectangle(court,(705,165),(800,355),(245,245,245),5)
    canvas=np.full((680,1000,3),(65,70,75),np.uint8)
    src=np.float32([[0,0],[819,0],[819,519],[0,519]])
    dst=np.float32([[185,90],[820,160],[900,585],[95,545]])
    H=cv2.getPerspectiveTransform(src,dst)
    warped=cv2.warpPerspective(court,H,(1000,680))
    mask=cv2.warpPerspective(np.ones(court.shape[:2],np.uint8)*255,H,(1000,680))
    canvas[mask>0]=warped[mask>0]
    cv2.putText(canvas,"SYNTHETIC COURT VIEW",(20,40),cv2.FONT_HERSHEY_SIMPLEX,
                .8,(245,245,245),2,cv2.LINE_AA)
    cv2.imwrite(str(out),canvas)
    return str(out)

if __name__=="__main__":
    print("Created:",generate_sample())
