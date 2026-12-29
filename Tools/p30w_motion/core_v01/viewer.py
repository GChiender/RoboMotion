"""Local MuJoCo display."""

import time

import glfw
import mujoco as mj
import numpy as np


class Display:
    """Read-only renderer. Physics and input logging run without this module."""

    def __init__(self, visible=True):
        self.visible = visible
        self.context = None
        self.window = None
        self.paused = False
        self.grid = True
        self.cam = mj.MjvCamera()
        self.cam.distance = 2.15
        self.cam.elevation = -21
        self.cam.azimuth = 126

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("A desktop display is required for --view")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if self.visible else glfw.FALSE)
        self.window = glfw.create_window(
            1120, 700, "RoboMotion Core   /   P30W   /   MuJoCo simulation", None, None
        )
        if not self.window:
            glfw.terminate()
            raise RuntimeError("GLFW window unavailable")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1 if self.visible else 0)
        glfw.set_key_callback(self.window, self.key)
        return self

    def key(self, win, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_SPACE and action == glfw.PRESS:
            self.paused = not self.paused
        elif key == glfw.KEY_G and action == glfw.PRESS:
            self.grid = not self.grid
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.cam.azimuth += 6 if key == glfw.KEY_RIGHT else -6
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            self.cam.distance = np.clip(
                self.cam.distance + (0.15 if key == glfw.KEY_DOWN else -0.15), 1.0, 6.0
            )

    def draw(self, w, label, mode, command, index):
        m, d = w.model, w.data
        if self.context is None:
            self.scene = mj.MjvScene(m, maxgeom=240)
            self.opt = mj.MjvOption()
            self.context = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_150)
            self.deadline = time.monotonic()
        self.cam.lookat[:] = d.qpos[:3] * [1, 1, 0.68]
        while True:
            glfw.poll_events()
            if glfw.window_should_close(self.window):
                return False
            mj.mjv_updateScene(
                m, d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
            )
            if self.grid:
                x, y = np.round(d.qpos[:2] * 2) / 2
                for n in range(-10, 11):
                    for h in (0, 1):
                        g = self.scene.geoms[self.scene.ngeom]
                        mj.mjv_initGeom(
                            g,
                            mj.mjtGeom.mjGEOM_BOX,
                            np.array([5.0, 0.002, 0.001])
                            if h
                            else np.array([0.002, 5.0, 0.001]),
                            np.array([x + (1 - h) * n * 0.5, y + h * n * 0.5, 0.001]),
                            np.eye(3).ravel(),
                            np.array([0.42, 0.50, 0.55, 1.0], dtype=np.float32),
                        )
                        self.scene.ngeom += 1
            viewport = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
            mj.mjr_render(viewport, self.scene, self.context)
            status = "PAUSE" if self.paused else "SIM"
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                f" {status}    {label}    {d.time:.2f} s\n vx / vy (m/s)    wz (rad/s)\n {command[0]:+.2f}    {command[1]:+.2f}    {command[2]:+.2f}",
                "",
                self.context,
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                viewport,
                " Space  pause     Arrows  camera     G  grid     Esc  close     /     Offline only",
                "",
                self.context,
            )
            glfw.swap_buffers(self.window)
            if not self.paused:
                break
            glfw.wait_events_timeout(0.06)
            self.deadline = time.monotonic()
        if self.visible:
            self.deadline = max(self.deadline + 0.02, time.monotonic() - 0.02)
            time.sleep(max(0.0, self.deadline - time.monotonic()))
        return True

    def __exit__(self, *args):
        if self.context is not None:
            self.context.free()
        if self.window:
            glfw.destroy_window(self.window)
        glfw.terminate()
