"""Raspbot-like skid-steer testbed. All physics parameters provisional."""
import argparse, base64, csv, math, time
import cv2
from pathlib import Path
import numpy as np
import mujoco
from controller import pure_pursuit, heading_feedback
from camera_effects import CameraEffects

DT=.002; CONTROL_DT=.04; TRACK=.15; WHEELBASE=.14; RADIUS=.033
CAMERA_WIDTH=960; CAMERA_HEIGHT=540

# Manual fit of the yellow loop in the 1448 x 1086 supplied diagram.
OUTER_SIZE = np.array([2.83, 1.74])  # white line center-to-center extents, m
WHITE_TO_YELLOW = .27
LANE_WIDTH = 2*WHITE_TO_YELLOW  # symmetric evaluation corridor around yellow
OUTER_CENTER_PX = np.array([(44+1402)/2, (47+930)/2])
ART_SCALE = OUTER_SIZE / np.array([1402-44, 930-47])
YELLOW_SCALE = (OUTER_SIZE-2*WHITE_TO_YELLOW) / np.array([1275-171, 796-183])

# Lower white transverse stripe is at approximately image x=566 px.
# Leave 3 cm ahead of the front of the chassis before the stripe's near edge.
START_X = (555-OUTER_CENTER_PX[0])*ART_SCALE[0] - .09 - .03
START_Y = -OUTER_SIZE[1]/2 + WHITE_TO_YELLOW/2

def track_points():
    pts = []
    corners = [(1095,616,90),(1095,363,0),(351,363,-90),(351,616,-180)]
    for i,(x,y,start) in enumerate(corners):
        angles=np.radians(np.linspace(start,start-90,115))
        arc=np.column_stack((x+180*np.cos(angles),y+180*np.sin(angles)))
        pts.extend(arc[:-1])
        next_center=np.array(corners[(i+1)%4][:2])
        line=next_center-[x,y]
        pts.extend(arc[-1]+t*line for t in np.linspace(0,1,math.ceil(np.linalg.norm(line)/2.5),endpoint=False))
    pts=(np.asarray(pts)-[723,489.5])*(YELLOW_SCALE*[1,-1])
    return np.roll(pts,-np.argmin(np.linalg.norm(pts-[0,-306.5*YELLOW_SCALE[1]],axis=1)),axis=0)

def scene(path,friction,torque,damping):
    width,height=np.array([1448,1086])*ART_SCALE
    texture=Path(__file__).resolve().parent/'assets/course.png'
    # Explicit UV coordinates align pixel top with world +y.
    art=f'''<asset><texture name="bright_background" type="skybox" builtin="gradient" rgb1=".82 .85 .90" rgb2=".94 .94 .92" width="256" height="1536"/><texture name="art" type="2d" file="{texture}"/>
      <material name="ink" texture="art" specular="0" emission=".65"/>
      <mesh name="sheet" vertex="0 0 0 {width} 0 0 {width} {height} 0 0 {height} 0"
        texcoord="0 1 1 1 1 0 0 0" face="0 1 2 0 2 3" inertia="shell"/></asset>'''
    marks=[f'<geom type="mesh" mesh="sheet" material="ink" pos="{-OUTER_CENTER_PX[0]*ART_SCALE[0]} {(OUTER_CENTER_PX[1]-1086)*ART_SCALE[1]} .0005" contype="0" conaffinity="0"/>']
    wheels=[]; motors=[]
    for name,x,y in [('fl',WHEELBASE/2,TRACK/2),('fr',WHEELBASE/2,-TRACK/2),('rl',-WHEELBASE/2,TRACK/2),('rr',-WHEELBASE/2,-TRACK/2)]:
        wheels.append(f'<body name="{name}" pos="{x} {y} 0"><joint name="j_{name}" type="hinge" axis="0 1 0" damping="{damping}" armature=".00005"/><geom type="cylinder" size="{RADIUS} .012" euler="90 0 0" mass=".045" friction="{friction} .005 .0001" rgba=".12 .12 .12 1"/></body>')
        motors.append(f'<motor name="m_{name}" joint="j_{name}" gear="{torque}" ctrlrange="-1 1" ctrllimited="true"/>')
    return f'''<mujoco model="raspbot_proxy"><compiler angle="degree"/><option timestep="{DT}" integrator="implicitfast"/><visual><global offwidth="1280" offheight="720"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>{art}<worldbody><light pos="2 0 4"/><geom type="plane" size="8 5 .1" rgba=".72 .72 .70 1" friction="{friction} .005 .0001"/>{''.join(marks)}<body name="car" pos="{START_X} {START_Y} {RADIUS+.001}"><freejoint/><camera name="front" pos=".105 0 0.095806066" xyaxes="0 -1 0 .173648178 0 .984807753" fovy="65"/><geom type="box" pos="0 0 .025" size=".09 .06 .02" mass=".55" rgba=".85 .63 .12 1"/><geom type="box" pos=".09 0 0.075806066" size=".012 .022 .015" mass=".03" rgba=".2 .3 .4 1"/>{''.join(wheels)}</body></worldbody><actuator>{''.join(motors)}</actuator></mujoco>'''

def main():
    p=argparse.ArgumentParser(); p.add_argument('--controller',choices=['pp','heading'],default='pp'); p.add_argument('--headless',action='store_true'); p.add_argument('--seconds',type=float,default=100); p.add_argument('--friction',type=float,default=.45); p.add_argument('--torque',type=float,default=.24); p.add_argument('--damping',type=float,default=.006); p.add_argument('--lag',type=float,default=.06); p.add_argument('--left-scale',type=float,default=1); p.add_argument('--right-scale',type=float,default=1); p.add_argument('--base',type=float,default=.30); p.add_argument('--lookahead',type=float,default=.30); p.add_argument('--output',default='run.csv'); p.add_argument('--camera',action='store_true',help='Show front camera in a separate window');
    p.add_argument('--camera-image',help='Save final front camera frame as PNG (also works headless)');
    p.add_argument('--autostart',action='store_true',help='Run the controller inside the simulator');
    p.add_argument('--port',type=int,default=8766,help='Local vision/camera UDP port');
    p.add_argument('--camera-effects',choices=['on','off'],default='on',help='Illumination-dependent red/blue camera cast');
    p.add_argument('--color-strength',type=float,default=1.2,help='Color/exposure disturbance strength, 0 to 2');
    p.add_argument('--light-period',type=float,default=12.,help='Virtual illumination cycle in simulation seconds');
    p.add_argument('--light-level',type=float,help='Fixed virtual illumination from 0 (cool/dark) to 1 (warm/bright)');
    args=p.parse_args()
    try:
        camera_effects = CameraEffects(args.camera_effects == 'on', args.color_strength,
                                       args.light_period, args.light_level)
    except ValueError as error:
        p.error(str(error))
    if args.camera and args.headless:
        p.error('--camera requires GUI mode; use --camera-image with --headless')
    path=track_points(); model=mujoco.MjModel.from_xml_string(scene(path,args.friction,args.torque,args.damping)); data=mujoco.MjData(model); car=model.body('car').id
    control=pure_pursuit if args.controller=='pp' else heading_feedback
    target=np.zeros(4); activation=np.zeros(4); rows=[]; next_control=0.; done=False
    segments=np.diff(path,axis=0,append=path[:1]); lengths=np.linalg.norm(segments,axis=1)
    stations=np.r_[0,np.cumsum(lengths)]; lap=stations[-1]; progress=0.; outcome="timeout"
    initial_xy=np.array([START_X,START_Y])
    initial_fraction=np.clip(np.sum((initial_xy-path)*segments,axis=1)/lengths**2,0,1)
    initial_index=int(np.argmin(np.linalg.norm(initial_xy-path-initial_fraction[:,None]*segments,axis=1)))
    previous=stations[initial_index]+initial_fraction[initial_index]*lengths[initial_index]
    from control_link import ControlLink
    link = None if args.autostart else ControlLink(args.port)
    settings = dict(controller=args.controller, base=args.base, lookahead=args.lookahead)
    if link is not None:
        print('Waiting for python vision.py on localhost port', args.port, flush=True)
    from vision import LaneVision
    detector = LaneVision() if args.autostart else None
    camera_frame = None
    def step():
        nonlocal next_control,target,activation,done,progress,previous,outcome,camera_frame
        if data.time+1e-8>=next_control:
            xy=data.xpos[car,:2].copy(); rot=data.xmat[car].reshape(3,3)
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera='front')
            camera_frame=camera_effects.apply(renderer.render(),data.time)
            captured=time.monotonic()
            bgr=camera_frame[:,:,::-1]
            pts=[]
            kwargs={'base':args.base};
            if args.controller=='pp': kwargs.update(lookahead=args.lookahead,gain=5.0)
            if link is None:
                observation,_=detector.detect(bgr)
                pts=observation['points']
                l,r=control(pts,**kwargs)
            else:
                ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,65])
                if not ok:
                    raise RuntimeError('Could not encode camera frame')
                l,r=link.update([],settings,extra=dict(type='camera',timestamp=captured,
                    image_jpeg=base64.b64encode(jpeg).decode('ascii')))
            target=np.array([l*args.left_scale,r*args.right_scale,l*args.left_scale,r*args.right_scale]).clip(-1,1)
            # Ground truth ONLY for evaluation / end-of-test, not controller.
            fraction=np.clip(np.sum((xy-path)*segments,axis=1)/lengths**2,0,1)
            distances=np.linalg.norm(xy-path-fraction[:,None]*segments,axis=1)
            idx=int(np.argmin(distances)); error=distances[idx]
            station=stations[idx]+fraction[idx]*lengths[idx]
            progress+=(station-previous+lap/2)%lap-lap/2; previous=station
            rows.append([data.time,*xy,error,l,r,len(pts) if link is None else -1])
            next_control+=CONTROL_DT
            if progress>=lap or error>LANE_WIDTH/2:
                done=True; outcome="completed" if progress>=lap else "departure"
        alpha=1. if args.lag<=0 else 1-math.exp(-DT/args.lag)
        activation+=alpha*(target-activation); data.ctrl[:]=activation
        mujoco.mj_step(model,data)
    mujoco.mj_forward(model,data)
    drive_start = 0.0 if args.autostart else None
    renderer = mujoco.Renderer(model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
    try:
        if args.headless:
            while data.time<args.seconds and not done:
                step()
                if link is not None:
                    time.sleep(DT)
        else:
            import mujoco.viewer as viewer
            if args.camera:
                # The same front camera is also delivered to vision.py.
                cv2.namedWindow('Raspbot front camera', cv2.WINDOW_NORMAL)
            with viewer.launch_passive(model,data) as v:
                v.cam.lookat[:]=[0,0,0]; v.cam.distance=3.6; v.cam.elevation=-90; v.cam.azimuth=90
                next_camera = 0.0
                while v.is_running() and (drive_start is None or data.time-drive_start<args.seconds) and not done:
                    t=time.monotonic()
                    for _ in range(10):
                        if done:
                            break
                        step()
                    if drive_start is None and np.any(target):
                        drive_start = data.time
                    v.sync()
                    if args.camera and data.time >= next_camera:
                        cv2.imshow('Raspbot front camera', camera_frame[:, :, ::-1])
                        key = cv2.waitKey(1) & 0xff
                        if key in (27, ord('q')) or cv2.getWindowProperty('Raspbot front camera', cv2.WND_PROP_VISIBLE) < 1:
                            break
                        next_camera = data.time + CONTROL_DT
                    time.sleep(max(0.,10*DT-(time.monotonic()-t)))
        if args.camera_image:
            from PIL import Image
            image_path = Path(args.camera_image)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if camera_frame is None:
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera='front')
                camera_frame=camera_effects.apply(renderer.render(),data.time)
            Image.fromarray(camera_frame).save(image_path)
    finally:
        if link is not None:
            link.close()
        if renderer is not None:
            renderer.close()
        if args.camera:
            cv2.destroyAllWindows()
    with open(args.output,'w',newline='') as f:
        w=csv.writer(f); w.writerow(['sim_time_s','x_gt_m','y_gt_m','cte_gt_m','left_cmd','right_cmd','visible_count']); w.writerows(rows)
    if rows:
        print(outcome, 'progress [m]:', progress, 'samples:',len(rows),'RMSE [m]:',float(np.sqrt(np.mean(np.array(rows)[:,3]**2))),'last x:',rows[-1][1], 'log:',args.output)
if __name__=='__main__': main()
