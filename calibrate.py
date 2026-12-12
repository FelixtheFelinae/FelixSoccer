"""Click corresponding pitch landmarks in the order given in a template."""
import json, sys
from pathlib import Path
import cv2 as cv

video, template, output = sys.argv[1:]
cfg = json.loads(Path(template).read_text())
capture = cv.VideoCapture(video)
ok, frame = capture.read()
capture.release()
if not ok:
    raise ValueError(video)
scale = min(1350/frame.shape[1],800/frame.shape[0],1)
frame = cv.resize(frame,None,fx=scale,fy=scale)
pts = []
def click(event,x,y,flags,param):
    if event == cv.EVENT_LBUTTONDOWN and len(pts)<len(cfg['ground']):
        pts.append([x/scale,y/scale])
cv.namedWindow('Field')
cv.setMouseCallback('Field',click)
while True:
    img = frame.copy()
    for x,y in pts:
        cv.circle(img,(round(x*scale),round(y*scale)),5,(0,0,255),-1)
    done = len(pts)==len(cfg['ground'])
    label = 'Enter: save' if done else f"Click {cfg['ground'][len(pts)]} m"
    cv.putText(img,label+'    U: undo    Esc: quit',(15,35),0,.8,(0,220,255),2)
    cv.imshow('Field',img)
    k = cv.waitKey(30)&255
    if k==27:
        break
    if k==ord('u') and pts:
        pts.pop()
    if done and k in (10,13):
        cfg['pixels']=pts
        with open(output,'x') as f:
            json.dump(cfg,f,indent=2)
        break
cv.destroyAllWindows()
