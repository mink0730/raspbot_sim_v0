"""Camera-only baseline lane adapter. Replace LaneVision to integrate team vision."""
import argparse
import base64
import json
import math
import socket
import time
from pathlib import Path

import cv2
import numpy as np

from control_link import ControlLink

# Fixed camera calibration in chassis coordinates. No runtime pose/velocity input.
CAMERA_HEIGHT = 0.128286364  # above track surface, m, nominal settled suspension
CAMERA_FORWARD = .105
CAMERA_PITCH_DEG = 10.0
CAMERA_FOV_Y_DEG = 65


class LaneVision:
    def __init__(self):
        self.x = np.arange(.24, .91, .015)
        self.y = np.arange(.70, -.705, -.005)
        self.map_shape = None

    def project(self, x, y, shape):
        height, width = shape[:2]
        focal = height/(2*math.tan(math.radians(CAMERA_FOV_Y_DEG/2)))
        pitch = math.radians(CAMERA_PITCH_DEG)
        forward = x-CAMERA_FORWARD
        depth = math.cos(pitch)*forward+math.sin(pitch)*CAMERA_HEIGHT
        u = width/2-focal*y/depth
        v = height/2-focal*(math.sin(pitch)*forward-math.cos(pitch)*CAMERA_HEIGHT)/depth
        return u, v

    @staticmethod
    def runs(mask, coordinates):
        indices = np.flatnonzero(mask)
        groups = np.split(indices, np.flatnonzero(np.diff(indices)>1)+1)
        return [float(np.mean(coordinates[g])) for g in groups
                if 1 <= len(g) <= 8]  # reject broad transverse stripes/checker blocks

    def detect(self, bgr):
        if self.map_shape != bgr.shape:
            xx, yy = np.meshgrid(self.x, self.y, indexing='ij')
            u, v = self.project(xx, yy, bgr.shape)
            self.map_u, self.map_v = u.astype('float32'), v.astype('float32')
            self.map_shape = bgr.shape
        bird = cv2.remap(bgr, self.map_u, self.map_v, cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (18,90,70), (42,255,255))
        white = cv2.inRange(hsv, (0,0,110), (179,75,255))
        left, right, points = [], [], []
        previous_yellow, previous_white = None, None
        for row, x in enumerate(self.x):
            ys = self.runs(yellow[row]>0, self.y)
            if not ys:
                continue
            anchor = .135 if previous_yellow is None else previous_yellow
            yl = min(ys, key=lambda y: abs(y-anchor))
            if previous_yellow is not None and abs(yl-previous_yellow) > .08:
                break
            candidates = [y for y in self.runs(white[row]>0, self.y) if .14 < yl-y < .48]
            if not candidates:
                continue
            anchor = yl-.27 if previous_white is None else previous_white
            yr = min(candidates, key=lambda y: abs(y-anchor))
            if previous_white is not None and abs(yr-previous_white) > .08:
                break
            left.append([float(x), yl])
            right.append([float(x), yr])
            points.append([float(x), (yl+yr)/2])
            previous_yellow, previous_white = yl, yr
        valid = len(points)>=4 and points[0][0] <= .40
        result = dict(points=points if valid else [], left=left, right=right,
                      valid=valid, confidence=min(1.0,len(points)/15) if valid else 0.0,
                      point_count=len(points) if valid else 0, frame='vehicle_ground_m')
        overlay = bgr.copy()
        for line, color in [(left,(0,255,255)),(right,(255,180,0)),(points,(0,255,0))]:
            for x,y in line:
                u,v = self.project(x,y,bgr.shape)
                cv2.circle(overlay,(round(u),round(v)),3,color,-1)
        cv2.putText(overlay, f"vision {'VALID' if valid else 'STOP / NO PAIR'}  points={result['point_count']}",
                    (12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0) if valid else (0,0,255),2)
        return result, overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sim-port',type=int,default=8766)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--image',help='Process a saved image once')
    parser.add_argument('--output',default='results/vision_overlay.png')
    args = parser.parse_args()
    detector = LaneVision()
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            parser.error('Cannot read image')
        result, overlay = detector.detect(image)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        cv2.imwrite(args.output,overlay)
        print(json.dumps(result))
        return
    link = ControlLink(args.port)
    address = ('127.0.0.1',args.sim_port)
    print('Vision waiting for camera. Controller port',args.port,flush=True)
    last_sequence = -1
    last_report = 0.0
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as connection:
        connection.settimeout(.1)
        try:
            while True:
                connection.sendto(b'{"type":"hello"}',address)
                try:
                    payload,sender = connection.recvfrom(65535)
                except socket.timeout:
                    # Let downstream command freshness expire without republishing observations.
                    continue
                if sender != address:
                    continue
                packet = json.loads(payload)
                if packet.get('type') != 'camera' or packet['sequence'] <= last_sequence:
                    continue
                last_sequence = packet['sequence']
                if time.monotonic()-packet['timestamp'] > .25:
                    continue
                jpeg = np.frombuffer(base64.b64decode(packet['image_jpeg']),dtype=np.uint8)
                image = cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
                if image is None:
                    continue
                result, overlay = detector.detect(image)
                result['timestamp'] = packet['timestamp']
                result['source_sequence'] = packet['sequence']
                left,right = link.update(result['points'],packet['settings'],extra=result,
                                         timestamp=packet['timestamp'])
                connection.sendto(json.dumps(dict(type='pwm',sequence=packet['sequence'],
                                                 left=left,right=right)).encode(),address)
                if time.monotonic()-last_report > 2:
                    print('Vision valid:',result['valid'],'points:',result['point_count'],flush=True)
                    last_report = time.monotonic()
                if not args.headless:
                    cv2.imshow('Lane vision - green center targets',overlay)
                    if cv2.waitKey(1)&0xff in (27,ord('q')):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            connection.sendto(b'{"type":"stop"}',address)
            link.close()
            if not args.headless:
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
