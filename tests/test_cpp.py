"""Run after building: python -m unittest discover -s tests -v."""
import csv
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controller import pure_pursuit, heading_feedback


class CppPrograms(unittest.TestCase):
    def command(self, packet, *args):
        packet = dict(packet, timestamp=packet.get('timestamp', time.monotonic()))
        return json.loads(subprocess.check_output(
            [str(ROOT/'build/controller'), '--once', *args],
            input=json.dumps(packet).encode()))

    def test_pwm_matches_baseline(self):
        rng = random.Random(7)
        for mode in ('pp', 'heading'):
            for i in range(30):
                points = [] if i == 0 else [[.24+j*.03, rng.uniform(-.4,.4)] for j in range(10)]
                base_pwm = rng.randrange(256)
                base = base_pwm/255.0
                packet = dict(sequence=i+1, frame='vehicle_ground_m', valid=True, points=points,
                              settings=dict(base_pwm=base*255, lookahead=.3, controller=mode))
                result = self.command(packet,'--base-pwm',str(base_pwm))
                expected = (pure_pursuit(points,base=base,gain=5) if mode == 'pp'
                            else heading_feedback(points,base=base))
                for key, value in zip(('left','right'),expected):
                    self.assertIsInstance(result[key],int)
                    self.assertTrue(0 <= result[key] <= 255)
                    self.assertAlmostEqual(result[key],value*255,delta=.501)

    def test_invalid_and_stale_stop(self):
        packet = dict(sequence=1, frame='vehicle_ground_m', valid=True, points=[[.3,0]],
                      settings=dict(base_pwm=76.5,lookahead=.3,controller='pp'))
        for changes in (dict(timestamp=time.monotonic()-1), dict(valid=False),
                        dict(frame='pixels'), dict(points=[[.3,'bad']])):
            result = self.command(dict(packet,**changes))
            self.assertEqual((result['left'],result['right']),(0,0))
        self.assertEqual(self.command(packet)['left'],70)
        self.assertEqual(self.command(packet)['right'],70)
        self.assertEqual(self.command(packet,'--base-pwm','255')['left'],255)
        self.assertEqual(self.command(packet,'--base-pwm','0')['left'],0)

    def test_vision_image_parity(self):
        import cv2
        from vision import LaneVision
        with tempfile.TemporaryDirectory() as folder:
            for filename in ('camera_warm.png','camera_warm_80.png','camera_cool.png','camera_clean.png'):
                path = ROOT/'results'/filename
                if not path.exists():
                    self.skipTest('Reference images are not installed')
                baseline,_ = LaneVision().detect(cv2.imread(str(path)))
                result = json.loads(subprocess.check_output([
                    str(ROOT/'build/vision'),'--image',str(path),
                    '--output',str(Path(folder)/'overlay.png')]))
                self.assertEqual(result['valid'],baseline['valid'])
                self.assertEqual(result['point_count'],baseline['point_count'])

    def test_real_simulator_connection_and_watchdogs(self):
        def free_port():
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                sock.bind(('127.0.0.1',0))
                return sock.getsockname()[1]
        sim_port, control_port = free_port(), free_port()
        while control_port == sim_port:
            control_port = free_port()
        processes = []
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'run.csv'
            log = open(Path(folder)/'processes.log','w+')
            def launch(args, **kwargs):
                process = subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log,**kwargs)
                processes.append(process)
                return process
            try:
                simulator = launch([sys.executable,'sim.py','--headless','--seconds','7',
                    '--port',str(sim_port),'--light-level','.9','--output',str(output)],
                    env=dict(os.environ,MUJOCO_GL='egl'))
                vision = launch([str(ROOT/'build/vision'),'--headless',
                                 '--sim-port',str(sim_port),'--port',str(control_port)])
                time.sleep(1.1)
                control = launch([str(ROOT/'build/controller'),'--port',str(control_port)])
                time.sleep(1.2)
                control.kill()
                control.wait(timeout=3)
                time.sleep(.7)
                launch([str(ROOT/'build/controller'),'--port',str(control_port)])
                time.sleep(1.0)
                vision.kill()
                vision.wait(timeout=3)
                simulator.wait(timeout=20)
                log.flush()
                self.assertEqual(simulator.returncode,0,Path(log.name).read_text())
                with output.open() as handle:
                    rows = list(csv.DictReader(handle))
                values = [(float(r['left_cmd']),float(r['right_cmd'])) for r in rows]
                self.assertTrue(all(left == right == 0 for left,right in values[:5]))
                self.assertTrue(any(left > 0 for left,right in values))
                self.assertTrue(all(left == right == 0 for left,right in values[-5:]))
                active_runs = 0
                was_active = False
                for left,right in values:
                    active = left > 0 or right > 0
                    if active and not was_active:
                        active_runs += 1
                    was_active = active
                    for value in (left,right):
                        self.assertTrue(0 <= value <= 1)
                        self.assertAlmostEqual(value*255,round(value*255),places=7)
                self.assertGreaterEqual(active_runs,2,'Expected driving, watchdog stop, then driving after controller restart')
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.send_signal(signal.SIGINT)
                for process in processes:
                    if process.poll() is None:
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                log.close()


if __name__ == '__main__':
    unittest.main()
