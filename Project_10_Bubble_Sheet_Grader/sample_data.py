from pathlib import Path
import cv2
import numpy as np

ANSWERS=["A","C","B","D","A"]
def generate_sample(path="images/bubble_sheet.jpg"):
    out=Path(path); out.parent.mkdir(parents=True,exist_ok=True)
    sheet=np.full((900,700,3),255,np.uint8)
    cv2.rectangle(sheet,(18,18),(682,882),(0,0,0),5)
    cv2.putText(sheet,"CSE381 - SAMPLE ANSWER SHEET",(90,75),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(sheet,"Synthetic OMR demo - fictional student",(90,115),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),1,cv2.LINE_AA)
    options=["A","B","C","D"]
    xs=[190,300,410,520]
    for j,opt in enumerate(options):
        cv2.putText(sheet,opt,(xs[j]-10,180),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2)
    marks=[("A",),("C",),("B",),("A","C"),()]
    for i in range(5):
        y=250+i*115
        cv2.putText(sheet,f"Q{i+1}",(75,y+8),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
        for j,x in enumerate(xs):
            cv2.circle(sheet,(x,y),27,(0,0,0),3,cv2.LINE_AA)
            if options[j] in marks[i]:
                cv2.circle(sheet,(x,y),17,(15,15,15),-1,cv2.LINE_AA)
    cv2.putText(sheet,"Demo key: A C B D A",(90,840),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
    canvas=np.full((1050,900,3),(100,105,110),np.uint8)
    src=np.float32([[0,0],[699,0],[699,899],[0,899]])
    dst=np.float32([[115,70],[795,105],[765,975],[135,940]])
    H=cv2.getPerspectiveTransform(src,dst)
    warped=cv2.warpPerspective(sheet,H,(900,1050))
    mask=cv2.warpPerspective(np.ones(sheet.shape[:2],np.uint8)*255,H,(900,1050))
    canvas[mask>0]=warped[mask>0]
    cv2.imwrite(str(out),canvas)
    return str(out)

if __name__=="__main__":
    print("Created:",generate_sample())
