import csv, json, subprocess, sys, tempfile
from pathlib import Path
import cv2 as cv
import numpy as np

Path("runs").mkdir(exist_ok=True)
root = Path(tempfile.mkdtemp(dir=Path('runs').resolve()))
print(root)
field = dict(metres=[100,60],pixels=[[0,0],[500,0],[500,300],[0,300]],ground=[[0,0],[100,0],[100,60],[0,60]])
(root/'field.json').write_text(json.dumps(field))
video = cv.VideoWriter(str(root/'test.mp4'),cv.VideoWriter_fourcc(*'mp4v'),10,(500,300))
with (root/'boxes.jsonl').open('w') as stream:
    for i in range(40):
        xs = [100+2*i,160-2*i] if i<15 else [] if i<20 else [130]
        img = np.zeros((300,500,3),np.uint8)
        for x in xs:
            cv.rectangle(img,(x-3,120),(x+3,150),(255,255,255),-1)
        video.write(img)
        print(json.dumps([[x-3,120,x+3,150,.95] for x in xs]),file=stream)
video.release()
out=root/'result'
subprocess.run([sys.executable,'match.py',root/'test.mp4',root/'field.json',out,'--boxes',root/'boxes.jsonl'],check=True)
rows=list(csv.DictReader((out/'observations.csv').open()))
assert any(r['state']=='ambiguous' and not r['segment'] for r in rows)
assert all(r['segment'] not in ('T1','T2') for r in rows if int(r['frame'])>=20)
assert all(r['x_m']=='' for r in rows if r['state']=='lost')
assert json.loads((out/'last_seen.json').read_text())['T1'][0]<1.5
assert cv.imread(str(out/'T1_heat.png')).shape==(480,720,3)
assert cv.VideoCapture(str(out/'review.mp4')).get(cv.CAP_PROP_FRAME_COUNT)==40
