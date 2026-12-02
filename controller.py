"""Controller receives local ground-plane points ONLY. x forward, y left."""
import math

def clip(x,lo,hi): return max(lo,min(hi,x))

def mix(f,r):
    # forward-only for this initial track; preserve ratio under saturation
    r=clip(r,-f,f)
    l,rr=f-r,f+r
    scale=max(1.,l,rr)
    return l/scale,rr/scale

def pure_pursuit(points, base=.30, lookahead=.30, gain=1., track=.15):
    if not points: return (0.,0.)
    # Points are ordered forward along path; use first beyond radius.
    x,y=next((p for p in points if math.hypot(*p)>=lookahead),points[-1])
    d2=x*x+y*y
    if d2<1e-6: return (0.,0.)
    kappa=2*y/d2
    # Geometric heuristic, NOT a calibrated PWM-speed inverse.
    return mix(base,base*gain*track*.5*kappa)

def heading_feedback(points, base=.30, ky=1.3, kh=.30):
    if len(points)<2: return (0.,0.)
    x,y=points[0]
    a,b=points[min(5,len(points)-1)]
    heading=math.atan2(b-y,a-x)
    # Approximate lateral reference near vehicle x=0, from local tangent.
    ey=y-x*math.tan(clip(heading,-1.0,1.0))
    return mix(base,ky*ey+kh*heading)


def main():
    """Run path tracking in a separate process until Ctrl+C."""
    import argparse
    import json
    import socket

    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    address = ('127.0.0.1', args.port)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
        connection.settimeout(.2)
        print('Controller running. Waiting for vision.py. Ctrl+C to stop.', flush=True)
        try:
            while True:
                connection.sendto(b'{"type":"hello"}', address)
                try:
                    payload, sender = connection.recvfrom(65535)
                except socket.timeout:
                    continue
                if sender != address:
                    continue
                packet = json.loads(payload)
                settings = packet['settings']
                if settings['controller'] == 'pp':
                    left, right = pure_pursuit(packet['points'], base=settings['base'],
                                              lookahead=settings['lookahead'], gain=5.0)
                else:
                    left, right = heading_feedback(packet['points'], base=settings['base'])
                command = dict(type='pwm', sequence=packet['sequence'], left=left, right=right)
                connection.sendto(json.dumps(command).encode(), address)
        except KeyboardInterrupt:
            print('\nController stopped.')
        finally:
            connection.sendto(b'{"type":"stop"}', address)


if __name__ == '__main__':
    main()
