"""Offline, fixed-camera football review. Track numbers are local segments."""
import argparse
import csv
import json
from pathlib import Path
import cv2 as cv
import numpy as np


class Tracker:
    def __init__(self):
        self.active = {}
        self.serial = 0

    def step(self, points, dt):
        # Only link mutual sole candidates. Never resurrect a missing segment.
        radius = .55 + 11 * dt
        edges = [[i for i, q in self.active.items()
                  if np.linalg.norm(p-q) <= radius] for p in points]
        flat = sum(edges, [])
        new, rows = {}, []
        for p, ids in zip(points, edges):
            if len(ids) == 1 and flat.count(ids[0]) == 1:
                key, state = ids[0], 'continued'
            elif ids:
                rows.append(('', 'ambiguous'))
                continue
            else:
                self.serial += 1
                key, state = f'T{self.serial}', 'new'
            new[key] = p
            rows.append((key, state))
        lost = self.active.keys() - new.keys()
        self.active = new
        return rows, lost


def pitch(w, h):
    board = np.full((480, 720, 3), (52, 96, 41), np.uint8)
    def xy(x, y):
        return round(30+660*x/w), round(30+420*y/h)
    white = (190, 210, 190)
    cv.rectangle(board, xy(0,0), xy(w,h), white)
    cv.line(board, xy(w/2,0), xy(w/2,h), white)
    cv.circle(board, xy(w/2,h/2), 55, white)
    for x, sign in [(0,1),(w,-1)]:
        cv.rectangle(board, xy(x,.2*h), xy(x+sign*.16*w,.8*h), white)
    return board, xy


def detector(args):
    if args.boxes:
        stream = open(args.boxes)
        return lambda frame: json.loads(stream.readline())
    from ultralytics import YOLO
    model = YOLO(args.model)
    def detect(frame):
        result = model.predict(frame, classes=[0], imgsz=args.size,
                               conf=.45, verbose=False)[0]
        return result.boxes.data.cpu().tolist()
    return detect


def run(args):
    config = json.loads(Path(args.field).read_text())
    w,h = config['metres']
    matrix, _ = cv.findHomography(np.float64(config['pixels']), np.float64(config['ground']))
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError('Invalid field calibration')
    cap = cv.VideoCapture(args.video)
    fps = cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError('Cannot read video or frame rate')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    base, xy = pitch(w,h)
    writer = cv.VideoWriter(str(out/'review.mp4'), cv.VideoWriter_fourcc(*'mp4v'), fps,(1440,480))
    if not writer.isOpened():
        raise RuntimeError('Cannot open video encoder')
    tracks, last, counts = Tracker(), {}, {}
    engine = detector(args)
    recent = {}
    n = 0
    with (out/'observations.csv').open('w') as data, (out/'boxes.jsonl').open('w') as cache:
        log = csv.writer(data)
        log.writerow(['frame','seconds','segment','state','x_m','y_m','person_score'])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            boxes = engine(frame)
            print(json.dumps(boxes), file=cache)
            board = base.copy()
            points, crops = [], []
            for x1,y1,x2,y2,score,*_ in boxes:
                p = cv.perspectiveTransform(np.float64([[[(x1+x2)/2,y2]]]),matrix)[0,0]
                if 0 <= p[0] <= w and 0 <= p[1] <= h:
                    points.append(p)
                    crops.append((int(x1),int(y1),int(x2),int(y2),score))
            rows, lost = tracks.step(points,1/fps)
            for key in sorted(lost):
                recent[key] = last[key]
                log.writerow([n,n/fps,key,'lost','','',''])
            for (key,state),p,(a,b,c,d,score) in zip(rows,points,crops):
                log.writerow([n,n/fps,key,state,*p,score])
                if key:
                    last[key] = (n/fps,*p)
                    counts[key] = counts.get(key,0)+1
                color = (0,190,255) if state!='continued' else (255,220,100)
                cv.rectangle(frame,(a,b),(c,d),color,2)
                cv.putText(frame,key or '?',(a,b),0,.65,color,2)
                cv.circle(board,xy(*p),6,color,-1)
                cv.putText(board,key or '?',xy(*p),0,.5,color,1)
            for key,(t,x,y) in list(recent.items()):
                age = n/fps-t
                if age > 5:
                    del recent[key]
                else:
                    pos = xy(x,y)
                    cv.circle(board,pos,7,(175,175,175),1)
                    cv.putText(board,f'{key} -{age:.1f}s',pos,0,.4,(200,200,200))
            cv.putText(board,'Local tracks only | ? uncertain | rings: last seen',(15,20),0,.55,(255,255,255))
            writer.write(np.hstack([cv.resize(frame,(720,480)),board]))
            n += 1
    writer.release()
    cap.release()
    if not n:
        raise ValueError('No decoded frames')
    (out/'last_seen.json').write_text(json.dumps(last,indent=2))
    export_maps(out, base, xy, counts, fps)
    print(n,'frames,',len(last),'local segments')


def export_maps(out, base, xy, counts, fps):
    # Keep only active accumulators, write one image pair when a segment ends.
    active = {}
    def finish(key):
        trail, heat, _ = active.pop(key)
        smooth = cv.GaussianBlur(heat,(0,0),2)
        level = cv.resize(smooth/smooth.max(),(720,480)).clip(0,1)
        colors = cv.applyColorMap(np.uint8(level*255),cv.COLORMAP_TURBO)
        mix = level[:,:,None]**.5
        cv.imwrite(str(out/f'{key}_heat.png'),np.uint8(colors*mix+base*(1-mix)))
        cv.imwrite(str(out/f'{key}_path.png'),trail)
    with (out/'observations.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = row['segment']
            if not key or counts[key] < fps:
                continue
            if row['state']=='lost':
                finish(key)
                continue
            pos = xy(float(row['x_m']),float(row['y_m']))
            if key not in active:
                active[key] = base.copy(), np.zeros((120,180),np.float32),pos
            trail, heat, prev = active[key]
            cv.line(trail,prev,pos,(0,220,255),3)
            heat[pos[1]//4,pos[0]//4] += 1/fps
            active[key] = trail,heat,pos
    for key in list(active):
        finish(key)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for arg in ['video','field','out']:
        cli.add_argument(arg)
    cli.add_argument('--boxes')
    cli.add_argument('--model',default='models/yolo11n.pt')
    cli.add_argument('--size',type=int,default=1280)
    run(cli.parse_args())
