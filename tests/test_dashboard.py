import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import queue
import sys
import unittest
from unittest.mock import MagicMock, patch
import pygame
import dashboard
import project_python

class Launcher(unittest.TestCase):
    def test_other_interpreter_relaunches_with_project_python(self):
        with patch.object(sys, 'prefix', 'some-other-environment'), \
             patch.object(sys, 'argv', ['dashboard.py', '--example']), \
             patch.object(project_python.subprocess, 'call', return_value=7) as call:
            with self.assertRaises(SystemExit) as result:
                project_python.use_project_python(dashboard.__file__)
        self.assertEqual(result.exception.code, 7)
        self.assertIn('.venv', call.call_args.args[0][0])
        self.assertEqual(call.call_args.args[0][-1], '--example')

    def test_project_interpreter_does_not_relaunch(self):
        with patch.object(project_python.subprocess, 'call') as call:
            project_python.use_project_python(dashboard.__file__)
        call.assert_not_called()

class Controls(unittest.TestCase):
    def setUp(self):
        self.worker = MagicMock()
        self.worker.lock = __import__('threading').Lock()
        self.worker.output = None
        self.worker.error = 'Ready'
        self.pi = MagicMock(frame=None, status='Connecting to Pi...')
        self.pi.lock = __import__('threading').Lock()
        with patch.object(dashboard, 'DepthWorker', return_value=self.worker), \
             patch.object(dashboard, 'PiStream', return_value=self.pi), \
             patch.object(dashboard.list_ports, 'comports', return_value=[]):
            self.app = dashboard.Dashboard()
        self.app.link = MagicMock()
        self.app.link.ready = True
        self.app.link.commands = queue.Queue()
        self.app.link.events = queue.Queue()
        self.app.link.thread = None

    def tearDown(self):
        self.app.close()

    def test_arrow_press_release_and_repeat(self):
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.assertEqual([call.args[0] for call in self.app.link.send.call_args_list], ['SPEED 15', 'JOG 1'])
        self.app.handle_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_RIGHT))
        self.assertEqual(self.app.link.send.call_args.args, ('STOP',))
        self.app.link.send.reset_mock()
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT))
        self.assertEqual([call.args[0] for call in self.app.link.send.call_args_list], ['SPEED 15', 'JOG -1'])
        self.app.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        self.assertEqual([c.args[0] for c in self.app.link.send.call_args_list[-3:]], ['STOP', 'TILT 0', 'DRIVE 0 0'])

    def test_disconnected_no_move_and_stop_discards_pending_move(self):
        self.app.link.ready = False
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.app.link.send.assert_not_called()
        self.app.link.commands.put('JOG 1')
        self.app.link.commands.put('PING')
        self.app.stop_pan()
        self.assertEqual(self.app.link.commands.get_nowait(), 'PING')
        self.assertTrue(self.app.link.commands.empty())

    def test_pan_and_tilt_keys_work_independently(self):
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        self.assertEqual(self.app.link.send.call_args.args, ('TILT -1',))
        self.app.handle_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_UP))
        self.assertEqual(self.app.link.send.call_args.args, ('TILT 0',))
        self.assertEqual(self.app.held_pan_key, pygame.K_RIGHT)
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN))
        self.assertEqual(self.app.link.send.call_args.args, ('TILT 1',))
        self.app.handle_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_RIGHT))
        self.assertEqual(self.app.link.send.call_args.args, ('STOP',))
        self.assertEqual(self.app.held_tilt_key, pygame.K_DOWN)

    def test_drive_keys_and_deadman(self):
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE -40 -40',))
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE -40 0',))
        self.app.handle_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_w))
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE -40 40',))
        self.app.link.events.put('WARN DRIVE_TIMEOUT_RELEASE_KEYS')
        self.app.tick()
        self.assertFalse(self.app.drive_keys)
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE 0 0',))

    def test_drive_focus_loss_stops_all(self):
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s))
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE 40 40',))
        self.app.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        self.assertFalse(self.app.drive_keys)
        self.assertEqual(self.app.link.send.call_args.args, ('DRIVE 0 0',))

    def test_analysis_switch_stops_drive_and_processes_usb_motion(self):
        import numpy as np
        app = self.app
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        app.switch_tab('Analysis')
        self.assertFalse(app.drive_keys)
        rgb = np.zeros((48, 64, 3), np.uint8)
        rgb[12:28, 10:26] = 255
        for dx in (0, 3):
            app.update_motion_views((np.roll(rgb, dx, axis=1).tobytes(), (64, 48)))
        self.assertGreater(pygame.surfarray.array3d(app.events_surface).max(), 0)
        self.assertGreater(pygame.surfarray.array3d(app.flow_surface).max(), 0)
        app.draw()

    def test_flow_arrows_follow_translation_and_ignore_stationary_features(self):
        import numpy as np
        rgb = np.zeros((192, 256, 3), np.uint8)
        rgb[60:100, 80:120] = 210
        def update(image):
            self.app.update_motion_views((image.tobytes(), (256, 192)))
        update(rgb)
        with patch.object(dashboard.cv2, 'arrowedLine', wraps=dashboard.cv2.arrowedLine) as arrows:
            update(rgb)
            arrows.assert_not_called()
            update(np.roll(rgb, 8, axis=1))
            self.assertTrue(arrows.called)
            for call in arrows.call_args_list:
                tail, head = call.args[1:3]
                self.assertGreater(head[0], tail[0])
                self.assertLessEqual(abs(head[1] - tail[1]), 1)

    def test_drive_pan_and_tilt_work_together_in_every_tab(self):
        app = self.app
        controls = ((pygame.K_w, 'DRIVE -40 -40', 'DRIVE 0 0'),
                    (pygame.K_RIGHT, 'JOG 1', 'STOP'),
                    (pygame.K_UP, 'TILT -1', 'TILT 0'))
        for tab in ('Navigation', 'Analysis', 'Inspection'):
            with self.subTest(tab=tab):
                app.switch_tab(tab)
                for key, start, _ in controls:
                    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key))
                    app.link.send.assert_called_with(start)
                for key, _, stop in controls:
                    app.handle_event(pygame.event.Event(pygame.KEYUP, key=key))
                    app.link.send.assert_called_with(stop)

    def test_speed_slider_sends_on_release(self):
        pos = (self.app.slider.right - 1, self.app.slider.centery)
        self.app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        self.app.link.send.assert_not_called()
        self.app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))
        self.app.link.send.assert_called_once_with('SPEED 45')

    def test_servo_speed_slider_and_next_tilt_command(self):
        pos = (self.app.tilt_slider.right - 1, self.app.tilt_slider.centery)
        self.app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        self.app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos))
        self.app.link.send.assert_called_once_with('TSPEED 60')
        self.app.link.send.reset_mock()
        self.app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        self.assertEqual([c.args[0] for c in self.app.link.send.call_args_list], ['TSPEED 60', 'TILT -1'])

    def test_both_panels_render(self):
        self.app.video_surface = self.app.surface_for((bytes([255, 0, 0])*4, (2,2)), (540,304))
        self.app.depth_surface = self.app.surface_for((bytes([0, 255, 0])*4, (2,2)), (540,304))
        self.app.draw()
        self.assertEqual(self.app.screen.get_at(self.app.camera_rect.center)[:3], (255,0,0))
        self.assertEqual(self.app.screen.get_at(self.app.depth_rect.center)[:3], (0,255,0))

    def test_pi_updates_independently_and_clears_on_disconnect(self):
        self.app.switch_tab("Inspection")
        self.pi.frame = (bytes([12, 34, 56]) * 4, (2, 2))
        self.app.tick()
        self.app.draw()
        self.assertEqual(self.app.screen.get_at(self.app.pi_rect.center)[:3], (12, 34, 56))
        for rect in (self.app.arm_card, self.app.camera_rect):
            self.assertFalse(self.app.pi_rect.colliderect(rect))
        self.pi.frame = None
        self.app.tick()
        self.assertIsNone(self.app.pi_surface)

    def test_native_arm_and_pi_tiles_fit_tall_and_short_desktops(self):
        for size in ((1904, 992), (1520, 800), (1264, 648), (1004, 698)):
            with self.subTest(size=size), patch.object(dashboard.Dashboard, 'window_size', return_value=size), \
                 patch.object(dashboard, 'PiStream', return_value=self.pi), \
                 patch.object(dashboard, 'DepthWorker', return_value=self.worker):
                app = dashboard.Dashboard()
                try:
                    app.switch_tab("Inspection")
                    app.layout_previews((640, 480))
                    if size[1] >= 800:
                        self.assertEqual(app.arm_pad.size, (480, 360))
                    self.assertEqual(app.arm_grid.get_size(), app.arm_pad.size)
                    self.assertGreaterEqual(app.pi_rect.width, app.arm_pad.width)
                    panels = (app.arm_card, app.pi_rect, app.camera_rect)
                    for i, rect in enumerate(panels):
                        self.assertTrue(app.screen.get_rect().contains(rect))
                        self.assertEqual(rect.collidelist(panels[i + 1:]), -1)
                    x, y = app.arm_coordinates(app.arm_pixel(20, 5))
                    self.assertAlmostEqual(x, 20, delta=0.07)
                    self.assertAlmostEqual(y, 5, delta=0.07)
                finally:
                    app.close()

    def test_fixed_base_drag_and_release(self):
        app = self.app
        app.switch_tab("Inspection")
        app.link.send.reset_mock()
        app.draw()
        self.assertGreater(app.arm_card.left, app.camera_rect.right)
        self.assertLess(app.arm_card.bottom, app.slider.top)
        point = app.arm_pixel(20, 5)
        press = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)
        app.link.ready = False
        app.handle_event(press)
        self.assertIsNone(app.dragging)
        app.link.ready = True
        app.handle_event(press)
        app.tick()
        shoulder, elbow, wrist = app.arm_pose
        command = f'ARM {round(shoulder)} {round(elbow)} {round(wrist)}'
        app.link.send.assert_called_with(command)
        app.draw()
        app.link.commands.put(command)
        app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=app.arm_pixel(20, 10)))
        self.assertNotEqual(app.arm_pose.shoulder, shoulder)
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point))
        app.link.send.assert_called_with('ARMHOLD')
        self.assertTrue(app.link.commands.empty())
        self.assertIsNone(app.dragging)

    def test_arm_stops_on_exit_focus_and_off(self):
        app = self.app
        app.switch_tab("Inspection")
        for event in (pygame.event.Event(pygame.MOUSEMOTION, pos=app.camera_rect.center),
                      pygame.event.Event(pygame.MOUSEMOTION, pos=app.arm_origin),
                      pygame.event.Event(pygame.WINDOWFOCUSLOST),
                      pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)):
            app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.arm_pixel(20, 5)))
            app.link.send.reset_mock()
            app.handle_event(event)
            self.assertIn(('ARMHOLD',), [c.args for c in app.link.send.call_args_list])
            self.assertIsNone(app.dragging)
        app.emergency_off()
        self.assertIsNone(app.arm_pose)
        app.link.send.assert_called_with('OFF')

class ArmGeometry(unittest.TestCase):
    def test_round_trip_through_forward_kinematics(self):
        import math
        import arm_ik
        for x, y in ((10, 25), (0, 30), (-10, 20), (30, 0)):
            pose = arm_ik.solve(x, y)
            upper = math.radians(pose.shoulder)
            fore = upper + math.radians(pose.elbow - 180)
            self.assertAlmostEqual(20 * math.cos(upper) + 10 * math.cos(fore), x)
            self.assertAlmostEqual(20 * math.sin(upper) + 10 * math.sin(fore), y)

    def test_wrist_points_along_positive_x(self):
        import arm_ik
        for target in ((30, 0), (0, 30), (-10, 20), (10, 25)):
            pose = arm_ik.solve(*target)
            forearm_pitch = pose.shoulder + pose.elbow - 180
            tool_pitch = forearm_pitch + pose.wrist - 180
            self.assertAlmostEqual(tool_pitch, 0)

    def test_low_target_stays_reachable_at_wrist_limit(self):
        import arm_ik
        pose = arm_ik.solve(20, 0)
        self.assertEqual(pose.wrist, 180)
        self.assertTrue(pose.wrist_at_limit)

    def test_outside_workspace(self):
        import arm_ik
        for target in ((11.9, 0), (30.1, 20), (20, -15), (-25, 0)):
            self.assertIsNone(arm_ik.solve(*target))

if __name__ == '__main__': unittest.main()

