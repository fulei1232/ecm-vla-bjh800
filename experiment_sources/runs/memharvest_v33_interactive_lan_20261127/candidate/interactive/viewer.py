"""Read-only MuJoCo free camera; rendering never uses the live MjData."""

from concurrent.futures import Future
from io import BytesIO
import math
import queue
import threading
from urllib.parse import parse_qs

import numpy as np
from PIL import Image


DEFAULT_CAMERA = dict(azimuth=20.0, elevation=-22.0, distance=2.3, x=0.0, y=-0.2, z=0.7)
LIMITS = dict(azimuth=(-3600, 3600), elevation=(-89, 89), distance=(.3, 8),
              x=(-3, 3), y=(-3, 3), z=(-.5, 4))


def camera_parameters(query):
    if len(query) > 512:
        raise ValueError('视角参数过长。')
    parsed = parse_qs(query, keep_blank_values=True, max_num_fields=8)
    if set(parsed) - (set(DEFAULT_CAMERA) | {'v'}):
        raise ValueError('未知视角参数。')
    camera = DEFAULT_CAMERA.copy()
    for key, bounds in LIMITS.items():
        if key in parsed:
            if len(parsed[key]) != 1:
                raise ValueError('重复视角参数。')
            value = float(parsed[key][0])
            if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError('视角参数超出范围。')
            camera[key] = value
    return camera


class FreeViewer:
    def __init__(self):
        self.lock = threading.Lock()
        self.snapshot = None
        self.sequence = 0
        self.requests = queue.Queue(maxsize=4)
        self.thread = threading.Thread(target=self._render_loop, daemon=True, name='mujoco-free-view')
        self.thread.start()

    def publish(self, model, data):
        import mujoco as mj
        kind = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(model, kind))
        mj.mj_getState(model, data, state, kind)
        with self.lock:
            self.sequence += 1
            self.snapshot = (model, state, self.sequence, float(data.time))

    def metadata(self):
        with self.lock:
            return dict(ready=self.snapshot is not None, frame=self.sequence,
                        time=self.snapshot[3] if self.snapshot else 0, camera=DEFAULT_CAMERA)

    def render(self, camera, timeout=8):
        future = Future()
        self.requests.put_nowait((camera, future))
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise

    def close(self):
        self.requests.put(None, timeout=10)
        self.thread.join(timeout=10)

    def _render_loop(self):
        model = renderer = data = cached_key = cached_result = None
        try:
            while (request := self.requests.get()) is not None:
                camera, future = request
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    import mujoco as mj
                    with self.lock:
                        snapshot = self.snapshot
                    if snapshot is None:
                        raise RuntimeError('正在准备三维场景。')
                    next_model, state, sequence, sim_time = snapshot
                    if next_model is not model:
                        if renderer is not None:
                            renderer.close()
                        model, data = next_model, mj.MjData(next_model)
                        renderer = mj.Renderer(model, height=480, width=640)
                    key = (sequence, tuple(camera.items()))
                    if key != cached_key:
                        mj.mj_setState(model, data, state, mj.mjtState.mjSTATE_INTEGRATION)
                        mj.mj_forward(model, data)
                        view = mj.MjvCamera()
                        view.type = mj.mjtCamera.mjCAMERA_FREE
                        view.azimuth, view.elevation, view.distance = (camera[k] for k in ('azimuth','elevation','distance'))
                        view.lookat[:] = [camera[k] for k in ('x','y','z')]
                        renderer.update_scene(data, camera=view)
                        output = BytesIO()
                        Image.fromarray(renderer.render()).save(output, format='JPEG', quality=85)
                        cached_result = (output.getvalue(), sequence, sim_time)
                        cached_key = key
                    future.set_result(cached_result)
                except Exception as error:
                    future.set_exception(error)
        finally:
            if renderer is not None:
                renderer.close()
