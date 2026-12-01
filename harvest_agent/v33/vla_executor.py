"""Closed-loop MuJoCo 3.12 executor for pi0.5 VLA and Harness integration.

Strictly separates observable sensor/proprioception streams (used by perception,
target isolation, VLA policy, and GripperReceiptTracker) from simulator truth
(confined exclusively to `judge_truth()` for external evaluation).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from harness.isolate import Camera, Slot, isolate
from pi05_policy import (
    DEFAULT_RADIUS_PADDING_MM,
    DEFAULT_STEM_EXTENSION_MM,
    OPEN_M,
    Pi05PolicyClient,
    SAMPLE_HZ,
    action_to_ctrl,
    encode_state,
    resized_environment,
)
from gripper_geometry import configure_gripper, contact_readings, pad_sides
from receipts import GripperReceiptTracker, ReceiptThresholds, nearest_anchors
from recovery import (RecoveryConfig, ProgressMonitor, DetachWitness, occupancy_consensus,
                      effective_recovery_action, png_url, filter_anchor_update)


def ensure_sim_paths(repo: Path, collection_run: Path | None = None):
    """Add MuJoCo 3.12 orchard and collection_v2 simulation helpers to sys.path."""
    repo = Path(repo)
    candidates = [
        collection_run / 'source' if collection_run else repo / 'runs/memharvest_v33_collection_v2_20261124/source',
        repo / 'harvest_agent/v33',
        repo / 'cache/memharvest_v33/simulation/mujoco_orchard',
        repo / 'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages',
    ]
    for path in reversed(candidates):
        text = str(path)
        if path.exists():
            while text in sys.path:
                sys.path.remove(text)
            sys.path.insert(0, text)


def camera_from_mujoco(model, data, camera_id: int, width: int, height: int) -> Camera:
    """Compute exact Camera intrinsics & world-to-camera matrix matching formal_collection.py."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.diag([1.0, -1.0, -1.0]) @ data.cam_xmat[camera_id].reshape(3, 3).T
    transform[:3, 3] = -transform[:3, :3] @ data.cam_xpos[camera_id]
    focal = float(height / (2.0 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2.0)))
    return Camera(
        fx=focal,
        fy=focal,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        world_to_camera=transform,
    )


def build_non_target_slots(target_id: str, layout_slots: list[dict],
                           perceived_anchors: dict[str, tuple[tuple[float, float, float], float]],
                           *, radius_padding_m: float = DEFAULT_RADIUS_PADDING_MM / 1000.0,
                           stem_extension_m: float = DEFAULT_STEM_EXTENSION_MM / 1000.0,
                           undetected_jitter_m: float = 0.025,
                           default_radius_m: float = 0.031) -> list[Slot]:
    """Build isolation Slot disks for all non-target slots (supports both slot IDs and dynamic IDs)."""
    non_targets = []
    layout_ids = {s['id'] for s in layout_slots}
    if perceived_anchors and not (set(perceived_anchors) <= layout_ids):
        # Dynamic ID mode (e.g. '1', '2', ...): isolate every perceived anchor except target_id.
        for sid, (center, radius_m) in perceived_anchors.items():
            if sid == target_id:
                continue
            center_arr = np.asarray(center, dtype=float)
            rad = float(radius_m) + radius_padding_m
            stem_tip = tuple((center_arr + np.array([0.0, 0.0, stem_extension_m])).tolist())
            non_targets.append(Slot(tuple(center_arr.tolist()), rad, stem_tip))
        return non_targets

    for slot in layout_slots:
        slot_id = slot['id']
        if slot_id == target_id:
            continue
        if slot_id in perceived_anchors:
            center, radius_m = perceived_anchors[slot_id]
            center_arr = np.asarray(center, dtype=float)
            rad = float(radius_m) + radius_padding_m
        else:
            nominal = slot.get('nominal_center_m', slot['center_m'])
            center_arr = np.asarray(nominal, dtype=float)
            rad = float(slot.get('diameter_mm', default_radius_m * 2000.0)) / 2000.0 + undetected_jitter_m
        stem_tip = tuple((center_arr + np.array([0.0, 0.0, stem_extension_m])).tolist())
        non_targets.append(Slot(tuple(center_arr.tolist()), rad, stem_tip))
    return non_targets


@dataclass
class PickTrace:
    target: str
    cycle: int
    steps: int
    home_steps: int
    vetoed: bool
    timed_out: bool
    hold_confirmed: bool
    hold_lost: bool
    released: bool
    released_in_basket: bool
    events: list[dict]


class VlaOrchardExecutor:
    """Closed-loop MuJoCo 3.12 executor driven by a pi0.5 policy (or replay policy)."""

    def __init__(self, repo: Path, collection_run: Path, setting: dict, policy, *,
                 perceptor=None,
                 thresholds: ReceiptThresholds | None = None,
                 execute_steps: int = 4,
                 smooth_alpha: float = 0.5,
                 max_pick_steps: int = 600,
                 max_home_steps: int = 150,
                 radius_padding_mm: float = DEFAULT_RADIUS_PADDING_MM,
                 stem_extension_mm: float = DEFAULT_STEM_EXTENSION_MM,
                 seed: int = 0,
                 frame_callback=None,
                 next_instruction=None,
                 anchor_override: dict[str, tuple[tuple[float, float, float], float]] | None = None,
                 evidence_dir: Path | None = None,
                 on_live_event=None,
                 scar_textures_dir: Path | None = None,
                 lighting_mode: str = 'normal',
                 interpolate_substeps: bool = True,
                 gripper_design: str = 'cradle', recovery_config=None):
        ensure_sim_paths(repo, collection_run)
        import mujoco as mj
        import demo
        from collection_pilot import MANIFEST, scene_model
        from interaction import OrchardInteraction
        from orchard_background import add_orchard, set_view
        from scan import BASKET, HALF, HEIGHT, REST

        self._mj = mj
        self._OrchardInteraction = OrchardInteraction
        self._MANIFEST = MANIFEST
        self.REST = np.asarray(REST, dtype=np.float64)
        self.BASKET = np.asarray(BASKET, dtype=np.float64)
        self.HALF = np.asarray(HALF, dtype=np.float64)
        self.HEIGHT = float(HEIGHT)

        self.repo = Path(repo)
        self.collection_run = Path(collection_run)
        self.setting = setting
        self.policy = policy
        self.gripper_design = gripper_design
        self._placement_blocked = False
        self.recovery_config = recovery_config or RecoveryConfig(
            adaptive_chunks=False, refresh=perceptor is not None,
            detach=perceptor is not None, cautious_memory=perceptor is not None)
        self.recovery_advisor = None
        self.recovery_log = []
        self.retry_allowed = True
        self.perceptor = perceptor
        self.thresholds = thresholds or ReceiptThresholds()
        self.execute_steps = int(execute_steps)
        self.smooth_alpha = float(smooth_alpha)
        self.max_pick_steps = int(max_pick_steps)
        self.max_home_steps = int(max_home_steps)
        self.radius_padding_m = float(radius_padding_mm) / 1000.0
        self.stem_extension_m = float(stem_extension_mm) / 1000.0
        self.seed = int(seed)
        self.frame_callback = frame_callback
        self.next_instruction = next_instruction
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        self.on_live_event = on_live_event

        args = SimpleNamespace(
            orchard=self.repo / 'cache/memharvest_v33/simulation/mujoco_orchard',
            eg2=self.repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf',
        )
        self._all_apples = list(MANIFEST['apples'])
        self.scar_textures_dir = Path(scar_textures_dir) if scar_textures_dir else (self.repo / 'harvest_agent/v33/assets/scar_textures')
        self.lighting_mode = str(lighting_mode)
        self.interpolate_substeps = bool(interpolate_substeps)

        def _edit_scene(spec):
            configure_gripper(spec, self.gripper_design)
            add_orchard(spec, self.collection_run / 'orchard-ground.png', self._all_apples)
            scarred_slots = [s for s in setting['slots'] if s.get('present', True) and s.get('scarred')]
            if scarred_slots and self.scar_textures_dir.is_dir():
                original = spec.material('fruit_studio')
                tex_fmt = spec.texture('fruit_studio').colorspace
                added_mats = set()
                for s in scarred_slots:
                    rip = int(s.get('ripeness_score', 1))
                    mat_name = f'maturity_scar_{rip}'
                    scar_png = self.scar_textures_dir / f'fruit-{rip}-scar.png'
                    if scar_png.is_file():
                        if mat_name not in added_mats:
                            spec.add_texture(name=mat_name, type=mj.mjtTexture.mjTEXTURE_2D,
                                             colorspace=tex_fmt, file=str(scar_png.resolve()))
                            textures = [''] * int(mj.mjtTextureRole.mjNTEXROLE)
                            textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = mat_name
                            spec.add_material(name=mat_name, textures=textures, emission=original.emission,
                                              roughness=original.roughness, shininess=original.shininess,
                                              specular=original.specular, reflectance=original.reflectance)
                            added_mats.add(mat_name)
                        spec.geom(f"visual_{s['id']}").material = mat_name

        model, active = scene_model(
            args, setting, {fruit['id']: fruit for fruit in self._all_apples},
            textures=self.collection_run / 'maturity-preview',
            wrist_housing=True,
            edit_spec=_edit_scene,
        )
        MANIFEST['apples'] = [fruit for fruit in self._all_apples if fruit['id'] in active]
        demo.JAW_OPEN = OPEN_M

        self.model = model
        self.data = mj.MjData(model)
        self.arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
        self.jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
        self.act_arm = [model.actuator(f'servo_joint_{i}').id for i in range(1, 8)]
        self.act_jaws = [model.actuator(f'jaw_{side}_motor').id for side in ('left', 'right')]
        self.tcp_site = model.site('TCP').id
        self.env_cam_id = model.camera('environment_rgbd').id
        self.wrist_cam_id = model.camera('wrist_rgb').id
        cam_cfg = json.loads((self.collection_run / 'environment-camera.json').read_text(encoding='utf-8'))
        set_view(model, self.env_cam_id, cam_cfg)

        self.data.qpos[self.arm] = self.REST
        self.data.qpos[self.jaws] = OPEN_M
        self.data.ctrl[self.act_arm] = self.REST
        self.data.ctrl[self.act_jaws] = OPEN_M
        mj.mj_forward(model, self.data)

        self.interaction = OrchardInteraction(model, self.data)
        self.interaction.pads = pad_sides(model)
        self.dt = float(model.opt.timestep)
        self.substeps_per_step = round(1.0 / (self.dt * SAMPLE_HZ))
        self.env_renderer = mj.Renderer(model, height=480, width=640)
        try:
            self.wrist_renderer = mj.Renderer(model, height=256, width=256)
        except Exception:
            self.env_renderer.close()
            raise

        self.cycle = 0
        self.traces: list[PickTrace] = []
        self._perceived_anchors: dict[str, tuple[tuple[float, float, float], float]] = {}
        if anchor_override is not None:
            self._perceived_anchors = {k: (tuple(v[0]), float(v[1])) for k, v in anchor_override.items()}
        self._initial_slots: list[dict] | None = None
        self._attached_known: set[str] = set()
        self._closed = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.wrist_renderer.close()
        self.env_renderer.close()
        self._MANIFEST['apples'] = self._all_apples

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def render_sensors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, Camera]:
        """Render registered 640x480 env RGB-D, 256x256 wrist RGB, and env camera model."""
        self._mj.mj_forward(self.model, self.data)
        self.env_renderer.update_scene(self.data, camera=self.env_cam_id)
        env_rgb = self.env_renderer.render()
        self.env_renderer.enable_depth_rendering()
        env_depth = self.env_renderer.render().astype(np.float32)
        self.env_renderer.disable_depth_rendering()
        self.wrist_renderer.update_scene(self.data, camera=self.wrist_cam_id)
        wrist_rgb = self.wrist_renderer.render()
        if self.lighting_mode == 'gray':
            for img in (env_rgb, wrist_rgb):
                lum = np.rint(0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8)
                img[..., :] = lum[..., None]
        elif self.lighting_mode == 'dim':
            env_rgb = np.rint(env_rgb.astype(np.float32) * 0.35).astype(np.uint8)
            wrist_rgb = np.rint(wrist_rgb.astype(np.float32) * 0.35).astype(np.uint8)
        cam = camera_from_mujoco(self.model, self.data, self.env_cam_id, 640, 480)
        return env_rgb, env_depth, wrist_rgb, cam

    def set_lighting(self, mode: str):
        if mode not in ('normal', 'gray', 'dim'):
            raise ValueError(f'Unknown lighting mode: {mode}')
        self.lighting_mode = mode

    def current_state_8(self) -> np.ndarray:
        arm_q = self.data.qpos[self.arm]
        jaw_m = float(self.data.qpos[self.jaws].mean())
        return encode_state(arm_q, jaw_m, open_m=OPEN_M)

    def _step_physics(self, arm_ctrl: np.ndarray, jaw_ctrl_m: float):
        if not self.interpolate_substeps:
            self.data.ctrl[self.act_arm] = arm_ctrl
            self.data.ctrl[self.act_jaws] = jaw_ctrl_m
            for _ in range(self.substeps_per_step):
                self.interaction.step()
            return
        start_arm = self.data.ctrl[self.act_arm].copy()
        start_jaw = float(self.data.ctrl[self.act_jaws].mean())
        end_arm = np.asarray(arm_ctrl, dtype=np.float64)
        n = self.substeps_per_step
        for k in range(1, n + 1):
            u = k / n
            self.data.ctrl[self.act_arm] = start_arm + (end_arm - start_arm) * u
            self.data.ctrl[self.act_jaws] = start_jaw + (jaw_ctrl_m - start_jaw) * u
            self.interaction.step()

    def _at_rest(self) -> bool:
        arm_err = float(np.max(np.abs(self.data.qpos[self.arm] - self.REST)))
        jaw_m = float(self.data.qpos[self.jaws].mean())
        return arm_err < self.thresholds.rest_error_rad and jaw_m >= self.thresholds.rest_jaw_min_m

    def initial_observation(self) -> list[dict]:
        """Run initial rest-pose perception scan (truth-free when perceptor is configured)."""
        if self._initial_slots is not None:
            return self._initial_slots
        env_rgb, env_depth, _, cam = self.render_sensors()
        if self.perceptor is not None:
            slots, anchors = self.perceptor.scan_initial(
                env_rgb, env_depth, cam, self.setting['slots'],
                evidence_dir=self.evidence_dir / 'initial' if self.evidence_dir else None,
            )
            self._perceived_anchors = anchors
            self._initial_slots = slots
            self._attached_known = {s['id'] for s in slots}
            return slots
        # Fallback mode (e.g. Gate G0 with perturbed/nominal anchor injection)
        slots = []
        for s in self.setting['slots']:
            if not s.get('present', True):
                continue
            sid = s['id']
            if sid in self._perceived_anchors:
                center, rad = self._perceived_anchors[sid]
                diam = rad * 2000.0
            else:
                center = tuple(s['center_m'])
                diam = float(s.get('diameter_mm', 62.0))
                self._perceived_anchors[sid] = (center, diam / 2000.0)
            slots.append(dict(
                id=sid,
                diameter_mm=float(diam),
                ripeness_score=s.get('ripeness_score', 1),
                height_m=float(center[2]),
                scarred=bool(s.get('scarred', False)),
                anchor_std_m=list(center),
                visible_ratio=1.0,
                checkable_now=True,
            ))
        self._initial_slots = slots
        self._attached_known = {s['id'] for s in slots}
        return slots

    def _scan_once(self) -> dict:
        """Rest-pose depth occupancy scan (truth-free via OnlinePerceptor)."""
        env_rgb, env_depth, _, cam = self.render_sensors()
        if self.perceptor is not None:
            return self.perceptor.check_occupancy(
                env_rgb, env_depth, cam, self._perceived_anchors, self.cycle,
                evidence_dir=self.evidence_dir / f'cycle-{self.cycle:03d}' if self.evidence_dir else None,
            )
        # Depth-only fallback using online_perception.check_depth_occupancy (still truth-free!)
        from online_perception import check_depth_occupancy
        return check_depth_occupancy(
            env_rgb, env_depth, cam, self._perceived_anchors, self.cycle,
            evidence_dir=self.evidence_dir / f'cycle-{self.cycle:03d}' if self.evidence_dir else None,
        )

    def _redetect(self):
        if self.perceptor is None:
            raise RuntimeError('Re-detection requires an image perceptor')
        rgb, depth, wrist, cam = self.render_sensors()
        return self.perceptor.scan_refresh(rgb, depth, cam, self._perceived_anchors)

    def refresh_target(self, target):
        """Reacquire the SAME ID, preserving semantic attributes and policy image geometry."""
        if not self.recovery_config.refresh:
            return dict(ok=True, updates={})
        try:
            if not self._at_rest() or self._placement_blocked:
                raise RuntimeError('Reacquisition requires safe open rest')
            fresh = self._redetect()
            known = {s['id'] for s in self._initial_slots}
            updates = {}
            for sid, new_id in fresh['matches'].items():
                self._perceived_anchors[sid] = filter_anchor_update(
                    self._perceived_anchors[sid], fresh['anchors'][new_id], self.recovery_config)
                if sid in known:
                    updates[sid] = dict(anchor_std_m=list(self._perceived_anchors[sid][0]),
                        visible_ratio=fresh['slots'][new_id]['visible_ratio'], checkable_now=True)
            # Newly seen fruit are masked obstacles, never substitutes for requested IDs.
            used = set(fresh['matches'].values())
            for new_id, anchor in fresh['anchors'].items():
                if new_id not in used and all(np.linalg.norm(np.asarray(anchor[0])-old[0]) > .04
                                             for old in self._perceived_anchors.values()):
                    sid = f'obstacle-{len(self._perceived_anchors)+1}'
                    self._perceived_anchors[sid] = anchor
            self._attached_known.update(self._perceived_anchors)
            result = dict(ok=target in fresh['matches'], updates=updates,
                          matched_ids=sorted(fresh['matches']), reason='reacquired' if target in fresh['matches'] else 'ambiguous_or_missing')
        except Exception as error:
            result = dict(ok=False, updates={}, reason='perception_error', error=str(error))
        self.recovery_log.append(dict(kind='refresh', target=target, cycle=self.cycle, **result))
        return result

    def scan(self) -> dict:
        if not self.recovery_config.cautious_memory:
            return self._scan_once()
        observations = [self._scan_once()]
        for _ in range(2):
            self.hold_rest(self.substeps_per_step)
            observations.append(self._scan_once())
        known = {s['id'] for s in self._initial_slots}
        needs_check = any(v != 'occupied' for o in observations
                          for k, v in o['occupancy'].items() if k in known)
        matched, segmentation_ok, error = set(), True, None
        if needs_check:
            try:
                matched = set(self._redetect()['matches'])
            except Exception as exc:
                segmentation_ok, error = False, str(exc)
        occupancy = occupancy_consensus(observations, matched_ids=matched,
                                         segmentation_ok=segmentation_ok)
        result = dict(observations[-1])
        result['occupancy'] = {k: v for k, v in occupancy.items() if k in known}
        result['confirmation'] = dict(frames=3, image_rechecked=needs_check,
                                      segmentation_ok=segmentation_ok, error=error)
        return result

    def _diagnose(self, target, phase, reason, before_images, *, contact, step, progress=None, receipts=None):
        rgb, depth, wrist, cam = self.render_sensors()
        from online_perception import project_sphere
        center, radius = self._perceived_anchors[target]
        projection = project_sphere(cam, center, radius)
        telemetry = dict(phase=phase, trigger=reason, step=step, contact=bool(contact),
            target_pixel=list(projection[:4]) if projection else None,
            tcp_to_target_m=float(np.linalg.norm(self.data.site_xpos[self.tcp_site]-center)),
            retry_available=getattr(self, '_retry_budget_remaining', False), available_skills=['S', 'R'],
            receipts=receipts or {})
        if progress is not None:
            telemetry.update(best_remaining=progress.best, steps_since_progress=step-progress.last_progress,
                             meaningful_progress_threshold=self.recovery_config.progress_m)
        fallback = dict(cause='uncertain', action='stop' if contact else 'reobserve_retry',
                        note='没有通过校验的 VLM 诊断，按当前夹持状态执行保守处理。')
        answer = fallback
        if self.recovery_config.diagnosis and self.recovery_advisor is not None:
            try:
                from online_perception import crop_slot_image
                crop, _ = crop_slot_image(rgb, cam, center, radius)
                current_images = [('current_environment', png_url(rgb)), ('current_wrist', png_url(wrist))]
                if crop:
                    current_images.append(('current_requested_target_crop', 'data:image/png;base64,'+crop))
                answer = self.recovery_advisor(target, telemetry,
                    [(label, png_url(frame) if isinstance(frame, np.ndarray) else frame)
                     for label, frame in before_images] + current_images)
            except Exception as error:
                answer = dict(fallback, error=str(error))
        action = effective_recovery_action(answer, contact=contact,
                                          retry_budget=getattr(self, '_retry_budget_remaining', False))
        record = dict(kind='diagnosis', target=target, cycle=self.cycle, telemetry=telemetry,
                      answer=answer, effective_action=action)
        self.recovery_log.append(record)
        return action, record

    def _run_home_policy(self, on_step=None) -> int:
        """Drive the arm back to rest using skill='R' (open gripper & return to rest)."""
        if getattr(self, '_placement_blocked', False):
            return 0
        if self._at_rest():
            return 0
        prev_arm = self.data.qpos[self.arm].copy()
        chunk = None
        chunk_idx = 0
        rest_streak = 0
        steps = 0
        non_targets = build_non_target_slots(
            getattr(self, '_active_target', '__none__'), self.setting['slots'], self._perceived_anchors,
            radius_padding_m=self.radius_padding_m, stem_extension_m=self.stem_extension_m,
        )
        for step in range(self.max_home_steps):
            steps = step + 1
            if chunk is None or chunk_idx >= self.execute_steps or chunk_idx >= len(chunk):
                env_rgb, env_depth, wrist_rgb, cam = self.render_sensors()
                isolated, _ = isolate(env_rgb, env_depth, cam, non_targets, depth_kind='z')
                env_256 = resized_environment(isolated)
                if self.frame_callback:
                    self.frame_callback(isolated, wrist_rgb)
                chunk = self.policy.predict(
                    env_256, wrist_rgb, self.current_state_8(),
                    skill='R', seed=self.seed * 10000 + self.cycle * 500 + step,
                )
                chunk_idx = 0
            arm_cmd, jaw_m = action_to_ctrl(chunk[chunk_idx], prev_arm, smooth_alpha=self.smooth_alpha)
            prev_arm = arm_cmd
            chunk_idx += 1
            self._step_physics(arm_cmd, jaw_m)
            if on_step is not None:
                on_step()
            if self._at_rest():
                rest_streak += 1
                if rest_streak >= (self.recovery_config.recovery_rest_streak if getattr(self, '_recovering', False) else 2):
                    return steps
            else:
                rest_streak = 0
        return steps

    def home(self):
        self._run_home_policy()

    def hold_rest(self, steps: int):
        # Settling must preserve the final policy command, including jaw opening.
        if getattr(self, '_placement_blocked', False):
            return
        for _ in range(int(steps)):
            self.interaction.step()

    def pick(self, target: str, cycle: int, close_guard=None):
        """Execute one closed-loop single-fruit pick via pi0.5 + online target isolation."""
        if self._placement_blocked:
            raise RuntimeError('Previous VLA cycle stopped while holding an object')
        self._active_target = target
        self.cycle = int(cycle)
        if not self._perceived_anchors:
            self.initial_observation()
        non_targets = build_non_target_slots(
            target, self.setting['slots'], self._perceived_anchors,
            radius_padding_m=self.radius_padding_m, stem_extension_m=self.stem_extension_m,
        )
        active_anchors = {
            sid: np.asarray(self._perceived_anchors[sid][0], dtype=float)
            for sid in self._attached_known if sid in self._perceived_anchors
        }
        tracker = GripperReceiptTracker(
            target, self.cycle, active_anchors,
            self.BASKET, self.HALF, self.HEIGHT, thresholds=self.thresholds, on_event=self.on_live_event,
        )
        _, basket_baseline, _ = contact_readings(self.model, self.data, self._mj)
        release_clearance = None
        floor = self.model.geom('basket_floor')
        floor_top = float(self.data.geom_xpos[floor.id, 2] + floor.size[2])
        radius = self._perceived_anchors.get(target, (None, .031))[1]
        cfg = self.recovery_config
        self.retry_allowed = True
        monitor = ProgressMonitor(cfg)
        witness = DetachWitness(self._perceived_anchors[target][0], radius)
        initial_rgb, _, initial_wrist, _ = self.render_sensors()
        before_images = [('last_progress_environment', initial_rgb.copy()), ('last_progress_wrist', initial_wrist.copy())]
        diagnoses = 0
        chunk_limit = self.execute_steps
        phase = 'approach'
        witness_steps = 0

        # Reset policy episode state if the policy tracks per-episode state (e.g. EXEC-REPLAY).
        if hasattr(self.policy, 'start_episode'):
            target_center = self._perceived_anchors[target][0] if target in self._perceived_anchors else None
            self.policy.start_episode(target=target, target_center_m=target_center, scene=self.setting['id'])

        prev_arm = self.data.qpos[self.arm].copy()
        chunk = None
        chunk_idx = 0
        rest_streak = 0
        timed_out = False
        steps_run = 0
        aborted = None

        for step in range(self.max_pick_steps):
            steps_run = step + 1
            if chunk is None or chunk_idx >= chunk_limit or chunk_idx >= len(chunk):
                env_rgb, env_depth, wrist_rgb, cam = self.render_sensors()
                isolated, _ = isolate(env_rgb, env_depth, cam, non_targets, depth_kind='z')
                env_256 = resized_environment(isolated)
                if self.frame_callback:
                    self.frame_callback(isolated, wrist_rgb)
                chunk = self.policy.predict(
                    env_256, wrist_rgb, self.current_state_8(),
                    skill='S', seed=self.seed * 10000 + self.cycle * 500 + step,
                )
                chunk_idx = 0
                target_distance = np.linalg.norm(self.data.site_xpos[self.tcp_site] - active_anchors[target])
                chunk_limit = (min(self.execute_steps, cfg.near_execute_steps)
                    if cfg.adaptive_chunks and (target_distance < cfg.near_target_m or
                                               tracker.hold_confirmed and not tracker.released)
                    else self.execute_steps)

            arm_cmd, jaw_m = action_to_ctrl(chunk[chunk_idx], prev_arm, smooth_alpha=self.smooth_alpha)
            # Reject the complete proposed command BEFORE it reaches physics.
            # This guard never synthesizes replacement joint trajectories.
            if cfg.preclose_guard and not tracker.close_initiated and jaw_m <= self.thresholds.close_cmd_m:
                near, d1, d2 = nearest_anchors(self.data.site_xpos[self.tcp_site], active_anchors)
                # Keep the calibrated wrong-fruit veto. A TCP-distance cutoff alone
                # is not a calibrated measure of whether the pads can reach fruit.
                accepted = close_guard is None or close_guard(target, near, d1, d2)
                if not accepted:
                    tracker.vetoed = True
                    tracker._emit('CLOSE_REJECTED_BEFORE_EXECUTION', nearest=near,
                                  nearest_m=d1 if np.isfinite(d1) else None,
                                  reason='confident_non_target')
                    aborted = 'veto'
                    break
            prev_arm = arm_cmd
            chunk_idx += 1
            self._step_physics(arm_cmd, jaw_m)

            tcp_xyz = self.data.site_xpos[self.tcp_site].copy()
            jaw_qpos_m = float(self.data.qpos[self.jaws].mean())
            pad_forces, basket_load, contact_center = contact_readings(self.model, self.data, self._mj)
            if contact_center is not None:
                release_clearance = float(contact_center[2] - radius - floor_top)
            aborted = tracker.step(tcp_xyz, jaw_qpos_m, jaw_m, close_guard=close_guard,
                                   pad_forces=pad_forces, basket_support_n=basket_load - basket_baseline,
                                   release_clearance_m=release_clearance)
            if (cfg.detach and tracker.hold_confirmed and tracker.approached_id == target
                    and not tracker.released and not witness.confirmed):
                # Initialize tactile identity immediately; visual confirmation is sampled at 2 Hz.
                origin_vacant = wrist_fruit = False
                if step % 5 == 0:
                    from online_perception import check_depth_occupancy
                    ergb, edepth, wrgb, ecam = self.render_sensors()
                    origin_vacant = check_depth_occupancy(ergb, edepth, ecam,
                        {target: (tuple(witness.origin), radius)}, cycle)['occupancy'][target] == 'vacant'
                    if origin_vacant and self.perceptor is not None and contact_center is not None:
                        try:
                            wcam = camera_from_mujoco(self.model, self.data, self.wrist_cam_id, 256, 256)
                            wrist_fruit = self.perceptor.wrist_fruit_at_contact(wrgb, wcam, contact_center)
                        except Exception as error:
                            self.recovery_log.append(dict(kind='wrist_evidence_error', error=str(error), cycle=cycle))
                    witness_steps += 1
                    confirmed = witness.update(tcp_xyz, contact_center, pad_forces,
                        origin_vacant=origin_vacant, wrist_fruit=wrist_fruit)
                else:
                    # Do not count repeated samples of the same visual observation.
                    confirmed = False
                    if witness.contact_start is None or min(pad_forces) < .25:
                        witness.update(tcp_xyz, contact_center, pad_forces,
                                       origin_vacant=False, wrist_fruit=False)
                if confirmed:
                    tracker._emit('DETACH_CONFIRMED', source='tactile_transport_wrist_and_origin_depth',
                                  visual_samples=witness_steps, step=steps_run,
                                  sensor_time_s=float(self.data.time))
            if tracker.released and not tracker.released_in_basket:
                aborted = 'release_outside_basket'
            if aborted in ('veto', 'hold_lost', 'release_outside_basket'):
                break

            if tracker.released:
                phase = 'return'
                remaining = float(np.max(np.abs(self.data.qpos[self.arm] - self.REST)))
            elif tracker.hold_confirmed:
                phase = 'transport' if witness.confirmed else 'contact_without_detach'
                remaining = float(np.linalg.norm(tcp_xyz - self.BASKET))
            else:
                phase = 'approach'
                remaining = float(np.linalg.norm(tcp_xyz - active_anchors[target]))
            stalled = monitor.update(step, phase, remaining) if cfg.progress else False
            if cfg.progress and monitor.last_progress == step:
                before_images = [('last_progress_environment', env_rgb.copy()),
                                 ('last_progress_wrist', wrist_rgb.copy())]
            if stalled:
                contact = max(pad_forces) >= .25
                if diagnoses < cfg.max_diagnoses_per_attempt:
                    action, diagnostic = self._diagnose(target, phase, 'stagnation', before_images,
                        contact=contact, step=steps_run, progress=monitor,
                        receipts=dict(hold_confirmed=tracker.hold_confirmed, detach_confirmed=witness.confirmed,
                                      hold_lost=tracker.hold_lost, released=tracker.released,
                                      released_in_basket=tracker.released_in_basket))
                    diagnoses += 1
                    tracker._emit('RECOVERY_DIAGNOSIS', diagnosis=diagnostic)
                else:
                    action = 'stop' if contact else 'reobserve_retry'
                if action == 'continue' and diagnoses >= cfg.max_diagnoses_per_attempt:
                    # A repeated request to wait cannot suppress a remaining recovery attempt.
                    action = 'reobserve_retry' if not contact and self._retry_budget_remaining else 'stop'
                tracker._emit('PROGRESS_STALLED', phase=phase, remaining=remaining, action=action)
                if action == 'continue' and diagnoses < cfg.max_diagnoses_per_attempt:
                    monitor.defer(step)
                else:
                    self.retry_allowed = action == 'reobserve_retry'
                    aborted = 'stalled'
                    break

            if tracker.released and self._at_rest():
                rest_streak += 1
                if rest_streak >= 2:
                    break
            else:
                rest_streak = 0
        else:
            timed_out = not (tracker.released and self._at_rest())

        home_steps = 0
        def observe_landing():
            _, load, _ = contact_readings(self.model, self.data, self._mj)
            tracker.observe_basket_load(load - basket_baseline)

        if not tracker.released_in_basket and not tracker.awaiting_basket_load and not diagnoses and cfg.diagnosis:
            forces, _, _ = contact_readings(self.model, self.data, self._mj)
            action, diagnostic = self._diagnose(target, phase, aborted or 'timeout', before_images,
                contact=max(forces) >= .25, step=steps_run,
                receipts=dict(hold_confirmed=tracker.hold_confirmed, detach_confirmed=witness.confirmed,
                              hold_lost=tracker.hold_lost, released=tracker.released,
                              released_in_basket=tracker.released_in_basket))
            tracker._emit('RECOVERY_DIAGNOSIS', diagnosis=diagnostic)
            # At the hard deadline a request to continue can only become a bounded new attempt.
            self.retry_allowed = action in ('reobserve_retry', 'continue')
        if aborted in ('veto', 'hold_lost', 'stalled', 'release_outside_basket') or timed_out or not self._at_rest():
            pad_forces, _, _ = contact_readings(self.model, self.data, self._mj)
            if max(pad_forces) >= .25:
                # A timeout must not request open-and-home while contact still indicates a held object.
                self._placement_blocked = True
                tracker.block_placement('vla_stopped_with_contact', {'pad_forces_n': list(pad_forces)})
            else:
                self._recovering = aborted is not None or timed_out
                try:
                    home_steps = self._run_home_policy(on_step=observe_landing)
                finally:
                    self._recovering = False

        while tracker.awaiting_basket_load:
            # Observe settling under the last VLA command; never synthesize a placement motion.
            self.hold_rest(self.substeps_per_step)
            observe_landing()
        events = tracker.finalize(timed_out=timed_out)
        if self.next_instruction is not None:
            instruction = self.next_instruction()
            if instruction:
                events.append(dict(type='INSTRUCTION_UPDATE', cycle=self.cycle,
                                   event_id=f'{self.cycle}/{len(events) + 1}', instruction=instruction))

        self.traces.append(PickTrace(
            target=target, cycle=self.cycle, steps=steps_run, home_steps=home_steps,
            vetoed=tracker.vetoed, timed_out=timed_out, hold_confirmed=tracker.hold_confirmed,
            hold_lost=tracker.hold_lost, released=tracker.released,
            released_in_basket=tracker.released_in_basket, events=events,
        ))
        yield from events

    def judge_truth(self) -> dict:
        """Referee-only simulator ground truth. NEVER called by Harness or policy."""
        present = [s['id'] for s in self.setting['slots'] if s.get('present', True)]
        attached, detached, basket = [], [], []
        for slot_id in present:
            eq_id = self.model.equality(f'stem_{slot_id}').id
            if self.data.eq_active[eq_id]:
                attached.append(slot_id)
            else:
                detached.append(slot_id)
                pos = self.data.xpos[self.model.body(slot_id).id]
                if (np.all(np.abs(pos[:2] - self.BASKET[:2]) < self.HALF)
                        and self.BASKET[2] < pos[2] < self.BASKET[2] + self.HEIGHT):
                    basket.append(slot_id)
        return dict(
            attached=sorted(attached),
            detached=sorted(detached),
            basket=sorted(basket),
            dropped_or_lost=sorted(set(detached) - set(basket)),
            rest_error_rad=float(np.max(np.abs(self.data.qpos[self.arm] - self.REST))),
        )
