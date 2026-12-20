import argparse
from pathlib import Path
import cv2
import numpy as np
from sample_data import generate_sample, ANSWERS

ROOT=Path(__file__).resolve().parent
OPTIONS=["A","B","C","D"]
X_CENTERS=[190,300,410,520]
Y_START=250
Y_STEP=115

def find_sheet(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,40,130)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:10]:
        peri=cv2.arcLength(c,True)
        approx=cv2.approxPolyDP(c,.02*peri,True)
        if len(approx)==4 and cv2.contourArea(c)>.25*image.shape[0]*image.shape[1]:
            p=approx.reshape(4,2).astype(np.float32)
            s=p.sum(axis=1); d=np.diff(p,axis=1).ravel()
            return np.array([p[np.argmin(s)],p[np.argmin(d)],p[np.argmax(s)],p[np.argmax(d)]],np.float32)
    return None

def rectify(image):
    corners=find_sheet(image)
    if corners is None:
        # The provided sample may already be a flat page; keep it only if dimensions are plausible.
        if image.shape[1] > 1.2*image.shape[0]:
            return cv2.resize(image,(700,900))
        return cv2.resize(image,(700,900))
    target=np.float32([[0,0],[699,0],[699,899],[0,899]])
    H=cv2.getPerspectiveTransform(corners,target)
    return cv2.warpPerspective(image,H,(700,900))

def main():
    parser=argparse.ArgumentParser(description="Bubble sheet OMR grader")
    parser.add_argument("--image",default="images/bubble_sheet.jpg")
    parser.add_argument("--threshold",choices=["adaptive","otsu"],default="adaptive")
    parser.add_argument("--no-display",action="store_true")
    args=parser.parse_args()
    path=Path(args.image)
    if not path.is_absolute(): path=ROOT/path
    if not path.exists():
        print("Sheet missing; generating a synthetic OMR sample.")
        generate_sample(path)
    image=cv2.imread(str(path))
    if image is None: raise SystemExit(f"Cannot read: {path}")
    sheet=rectify(image)
    gray=cv2.cvtColor(sheet,cv2.COLOR_BGR2GRAY)
    if args.threshold=="adaptive":
        binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV,31,10)
    else:
        _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    annotated=sheet.copy()
    key=ANSWERS
    score=0; ambiguous=[]; blanks=[]; per_question=[]
    for q in range(len(key)):
        cy=Y_START+q*Y_STEP
        ratios=[]
        for j,cx in enumerate(X_CENTERS):
            radius=13
            roi=binary[cy-radius:cy+radius+1,cx-radius:cx+radius+1]
            ratios.append(float(np.count_nonzero(roi))/(roi.size or 1))
        selected=[OPTIONS[i] for i,r in enumerate(ratios) if r>.30]
        if len(selected)>1:
            status="AMBIGUOUS"; ambiguous.append(q+1); color=(0,165,255)
        elif not selected:
            status="BLANK"; blanks.append(q+1); color=(130,130,130)
        elif selected[0]==key[q]:
            status="CORRECT"; score+=1; color=(0,180,0)
        else:
            status="INCORRECT"; color=(0,0,220)
        per_question.append({"question":q+1,"selected":selected,"key":key[q],
                             "status":status,"fill_ratios":[round(x,3) for x in ratios]})
        cv2.putText(annotated,f"Q{q+1}: {','.join(selected) if selected else 'BLANK'} / {status}",
                    (35,cy+48),cv2.FONT_HERSHEY_SIMPLEX,.47,color,1,cv2.LINE_AA)
        for j,cx in enumerate(X_CENTERS):
            cv2.circle(annotated,(cx,cy),30,(color if OPTIONS[j] in selected else (110,110,110)),2)
    cv2.putText(annotated,f"SCORE: {score}/{len(key)}",(40,155),
                cv2.FONT_HERSHEY_SIMPLEX,.85,(20,20,20),2,cv2.LINE_AA)
    out=ROOT/"output"; out.mkdir(exist_ok=True)
    cv2.imwrite(str(out/"graded_sheet.jpg"),annotated)
    cv2.imwrite(str(out/"omr_binary.png"),binary)
    print(f"Score: {score}/{len(key)}")
    print("Ambiguous multiple marks:",ambiguous or "none")
    print("Blank questions:",blanks or "none")
    for row in per_question:
        print(f"Q{row['question']}: selected={row['selected']} key={row['key']} status={row['status']} ratios={row['fill_ratios']}")
    print("Saved:",out)
    if not args.no_display:
        cv2.imshow("Graded Bubble Sheet",annotated)
        cv2.imshow("OMR Threshold",binary)
        cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
