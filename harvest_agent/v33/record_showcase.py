"""Record a 10-episode MemHarvest v3.3 Step-8 closed-loop showcase (v2) with HUD overlay.

Features:
  - Dynamic left-to-right spatial IDs ('1', '2', ...) — zero prior Apple_001 names!
  - Set-of-Mark numbered circles overlaid on the human-facing Environment RGB viewport
    (NEVER on the isolated RGB fed to pi0.5!).
  - Real N-7 scarred apples rendered in MuJoCo so Qwen3-VL visually detects & skips them.
  - Fixed basket-release receipts + 50-substep linear interpolation + calibrated ripeness.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harness.compiler import Compiler, QwenBackend
from harness.isolate import isolate
from harness.memory import Journal, Memory
from harness.runtime import Harness
from online_perception import OnlinePerceptor, Sam3Client, project_sphere
from pi05_policy import (
    DEFAULT_RADIUS_PADDING_MM,
    DEFAULT_STEM_EXTENSION_MM,
    OPEN_M,
    Pi05PolicyClient,
)
from receipts import ReceiptThresholds
from vla_executor import VlaOrchardExecutor, build_non_target_slots


W, H = 1280, 720
RIPENESS_CN = {0: '青', 1: '半熟', 2: '熟红'}
STATUS_CN = {
    'attached': ('挂果', (148, 163, 184)),
    'delivered': ('已入篮', (34, 197, 94)),
    'dropped': ('掉果', (239, 68, 68)),
    'lost': ('碰落', (249, 115, 22)),
    'unverified': ('未核验', (234, 179, 8)),
    'exhausted': ('重试耗尽', (239, 68, 68)),
}

# (slug, scene_id, family, instruction, scarred_physical_slots, seed)
DEFAULT_SHOWCASE_CASES = [
    ('ep01_L1A_som_named',    'L1-A', 'T3 画面标号点名',   '摘 6 号。',                   (),             5200000),
    ('ep02_L1A_scar_largest', 'L1-A', 'T4+T2 真疤剔除',    '挑一个最大的，有疤的别摘。',  ('Apple_007',), 5200001),
    ('ep03_L1A_reddest',      'L1-A', 'T4 相对最红',       '摘一个最红的。',              (),             5200002),
    ('ep04_L1A_smallest',     'L1-A', 'T4 相对最小',       '摘一个最小的。',              (),             5200003),
    ('ep05_L1B_scar_ripe',    'L1-B', 'T2 熟果+真疤剔除',  '摘一个熟的，有疤的别摘。',    ('Apple_007',), 5200004),
    ('ep06_L1C_two_scar',     'L1-C', 'T1+T2 多果+真疤',   '摘两个，有疤的别摘。',        ('Apple_007',), 5200005),
    ('ep07_L2A_smallest',     'L2-A', 'T4 跨布局 L2 最小', '摘一个最小的。',              (),             5200006),
    ('ep08_L2A_two',          'L2-A', 'T1 跨布局 L2 多果', '摘两个。',                    (),             5200007),
    ('ep09_L3A_lowest',       'L3-A', 'T3 空间次序 L3',    '从下往上摘一个。',            (),             5200008),
    ('ep10_L4A_scar_largest', 'L4-A', 'T4+T2 跨布局真疤',  '摘一个最大的，有疤的别摘。',  ('Apple_008',), 5200009),
]


def load_font(font_path: Path, size: int):
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except Exception:
        return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines = []
    for para in text.splitlines() or ['']:
        cur = ''
        for ch in para:
            cand = cur + ch
            if draw.textlength(cand, font=font) <= max_width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def summarize_spec_cn(spec: dict) -> str:
    parts = []
    for idx, g in enumerate(spec.get('groups', []), 1):
        cnt = '全部' if g['count'] == 'all' else f"{g['count']}个"
        mode = '至多' if g['mode'] == 'at_most' else ''
        desc = []
        if g.get('ids'):
            desc.append(f"指定{','.join(i + '号' for i in g['ids'])}")
        for w in g.get('where', []):
            desc.append(f"{w['field']} {w['op']} {w['value']}")
        for r in g.get('rank', []):
            arrow = '降序' if r['direction'] == 'desc' else '升序'
            desc.append(f"按{r['field']}{arrow}")
        parts.append(f"G{idx}:{mode}{cnt}" + (f"({'; '.join(desc)})" if desc else ''))
    if spec.get('exclude_ids'):
        parts.append(f"排除:{','.join(i + '号' for i in spec['exclude_ids'])}")
    return ' | '.join(parts)


def draw_som_overlay(rgb: np.ndarray, camera, anchors: dict, memory_nodes: dict,
                     current_target: str | None, font_badge) -> np.ndarray:
    """Draw crisp Set-of-Mark numbered badges (1, 2, 3...) on human-facing main view."""
    if camera is None or not anchors:
        return rgb
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    for sid, (center_m, radius_m) in anchors.items():
        proj = project_sphere(camera, center_m, radius_m)
        if proj is None:
            continue
        u, v, rx, ry, _ = proj
        node = memory_nodes.get(sid, {})
        st = node.get('status', 'attached')
        scarred = node.get('scarred')
        if scarred is None and isinstance(node.get('defects'), dict):
            scarred = node['defects'].get('scarred')

        if sid == current_target and st == 'attached':
            ring_col = (56, 189, 248)
            fill_col = (14, 165, 233)
            txt_col = (15, 23, 42)
            width = 3
        elif st == 'delivered':
            ring_col = (34, 197, 94)
            fill_col = (22, 163, 74)
            txt_col = (255, 255, 255)
            width = 2
        elif scarred is True:
            ring_col = (239, 68, 68)
            fill_col = (220, 38, 38)
            txt_col = (255, 255, 255)
            width = 3
        elif st in ('dropped', 'lost'):
            ring_col = (148, 163, 184)
            fill_col = (71, 85, 105)
            txt_col = (226, 232, 240)
            width = 1
        else:
            ring_col = (253, 224, 71)
            fill_col = (15, 23, 42)
            txt_col = (253, 224, 71)
            width = 2

        r = max(14, int(max(rx, ry) * 1.05))
        draw.ellipse([u - r, v - r, u + r, v + r], outline=ring_col, width=width)
        label = f"{sid}疤" if scarred is True else (f"{sid}✓" if st == 'delivered' else f"{sid}")
        tw = int(draw.textlength(label, font=font_badge))
        bx0 = int(np.clip(u - tw / 2 - 5, 2, rgb.shape[1] - tw - 12))
        by0 = int(np.clip(v - r - 20, 2, rgb.shape[0] - 22))
        draw.rounded_rectangle([bx0, by0, bx0 + tw + 10, by0 + 19], radius=5, fill=fill_col, outline=ring_col, width=1)
        draw.text((bx0 + 5, by0 + 2), label, fill=txt_col, font=font_badge)
    return np.asarray(im)


def map_truth_to_dynamic(truth: dict, perceived_anchors: dict, setting: dict) -> dict:
    """Map physical simulator body names back to dynamic IDs for referee comparison."""
    phys_centers = {s['id']: np.asarray(s['center_m'], dtype=float) for s in setting['slots'] if s.get('present', True)}
    phys_to_dyn = {}
    for phys_id, p_center in phys_centers.items():
        if perceived_anchors:
            best_dyn, best_d = min(
                ((dyn_id, float(np.linalg.norm(np.asarray(c, dtype=float) - p_center)))
                 for dyn_id, (c, _) in perceived_anchors.items()),
                key=lambda item: item[1],
            )
            phys_to_dyn[phys_id] = best_dyn if best_d < 0.06 else phys_id
        else:
            phys_to_dyn[phys_id] = phys_id
    return dict(
        attached=sorted(phys_to_dyn.get(x, x) for x in truth['attached']),
        detached=sorted(phys_to_dyn.get(x, x) for x in truth['detached']),
        basket=sorted(phys_to_dyn.get(x, x) for x in truth['basket']),
        dropped_or_lost=sorted(phys_to_dyn.get(x, x) for x in truth['dropped_or_lost']),
        rest_error_rad=truth['rest_error_rad'],
        physical_truth=truth,
    )


class FfmpegWriter:
    def __init__(self, out_path: Path, fps: int = 15):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.frames = 0
        self.proc = subprocess.Popen(
            [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-f', 'rawvideo', '-vcodec', 'rawvideo',
                '-s', f'{W}x{H}', '-pix_fmt', 'rgb24', '-r', str(self.fps),
                '-i', '-',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '22',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                str(self.out_path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, img: Image.Image, repeat: int = 1):
        raw = img.tobytes()
        for _ in range(max(1, int(repeat))):
            self.proc.stdin.write(raw)
            self.frames += 1

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f'ffmpeg failed with code {ret} for {self.out_path}')


class ShowcaseHUD:
    def __init__(self, ep_index: int, ep_total: int, scene_id: str, family: str,
                 instruction: str, font_path: Path):
        self.ep_index = ep_index
        self.ep_total = ep_total
        self.scene_id = scene_id
        self.family = family
        self.instruction = instruction
        self.phase = '初始化'
        self.phase_color = (56, 189, 248)
        self.current_target: str | None = None
        self.active_cycle = 0
        self.step_count = 0
        self.jaw_qpos_m = OPEN_M
        self.jaw_ctrl_m = OPEN_M
        self.receipts_now: list[str] = []
        self._seen_live_ids: set[str] = set()
        self.memory_nodes: dict[str, dict] = {}
        self.thoughts: list[tuple[str, str, tuple[int, int, int]]] = []
        self.final_report: dict | None = None
        self.final_judge: dict | None = None

        self.f_title = load_font(font_path, 23)
        self.f_sub = load_font(font_path, 16)
        self.f_head = load_font(font_path, 15)
        self.f_body = load_font(font_path, 14)
        self.f_small = load_font(font_path, 13)
        self.f_badge = load_font(font_path, 14)

    def add_thought(self, tag: str, text: str, color=(226, 232, 240)):
        self.thoughts.append((tag, text, color))

    def on_journal_event(self, kind: str, data: dict):
        if kind == 'MEMORY_INITIALIZED':
            self.memory_nodes = deepcopy(data['nodes'])
            self.phase = '1. SAM3 动态编号初扫'
            self.phase_color = (56, 189, 248)
            items = [f"{k}号({v['diameter_mm']:.0f}mm,{RIPENESS_CN.get(v['ripeness_score'], '?')})"
                     for k, v in sorted(self.memory_nodes.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 99)]
            self.add_thought('[感知初扫]', f"SAM3+3D球拟合从左到右动态编号 {len(items)} 颗果：{', '.join(items)}（零真值、无预设名）。", (125, 211, 252))
        elif kind == 'DEFECT_INSPECTION':
            self.phase = '2. VLM 多图疤痕品控'
            self.phase_color = (168, 85, 247)
            res = data['results']
            scarred = [f"{k}号({v.get('note', '')[:16]})" for k, v in sorted(res.items()) if v.get('scarred')]
            msg = f"一次多图查询 {len(res)} 张高清裁剪图：检出带疤={'; '.join(scarred) if scarred else '无'}，写入 vlm.defects。"
            self.add_thought('[VLM 品控]', msg, (248, 113, 113) if scarred else (216, 180, 254))
        elif kind == 'COMPILING':
            self.phase = '3. VLM 规约编译'
            self.phase_color = (99, 102, 241)
            self.add_thought('[规约编译]', f"将口语指令「{data['instruction']}」编译为声明式 JSON 规约并校验…", (165, 180, 252))
        elif kind == 'SPEC_ACCEPTED':
            self.add_thought('[规约通过]', summarize_spec_cn(data['spec']), (134, 239, 172))
        elif kind == 'COMPILATION_REJECTED':
            self.phase = '编译拒动'
            self.phase_color = (239, 68, 68)
            self.add_thought('[编译拒动]', f"安全拒绝执行：{data.get('error', '')}", (252, 165, 165))
        elif kind == 'PICK_DISPATCHED':
            self.active_cycle = data['cycle']
            self.current_target = data['target']
            self.receipts_now = []
            self.phase = f"4. π0.5 采摘 {self.current_target}号"
            self.phase_color = (245, 158, 11)
            self.add_thought(f"[派发 #{self.active_cycle}]", f"求解器选定 {self.current_target}号果。目标隔离抹除其余非目标果 → 派发单果 π0.5 闭环 pick。", (253, 224, 71))
        elif kind == 'CLOSE_VETO':
            self.add_thought('[合爪否决]', f"接近 {data['approached']}号 != 目标 {data['target']}号 (d1={data['nearest_m']*100:.1f}cm)，立即否决张爪！", (248, 113, 113))
        elif kind == 'EXECUTOR_EVENT':
            if data['event']['event_id'] in self._seen_live_ids:
                return
            self._seen_live_ids.add(data['event']['event_id'])
            ev = data['event']
            ek = ev['type']
            self.receipts_now.append(ek)
            if ek == 'APPROACH_ID':
                self.add_thought('[物理收据]', f"APPROACH_ID={ev['id']}号 (d1={ev['nearest_m']*100:.1f}cm, d2={ev['second_m']*100:.1f}cm)", (148, 163, 184))
            elif ek == 'HOLD_CONFIRMED':
                self.add_thought('[物理收据]', f"HOLD_CONFIRMED 夹持确认 (指距={ev.get('jaw_qpos_m', 0)*2000:.1f}mm)", (74, 222, 128))
            elif ek == 'HOLD_LOST':
                self.phase = '途中掉果回位'
                self.phase_color = (239, 68, 68)
                self.add_thought('[掉果告警]', f"HOLD_LOST 途中失夹 (指距={ev.get('jaw_qpos_m', 0)*2000:.1f}mm) → 中止并调用 home 回休息位！", (248, 113, 113))
            elif ek == 'HOLD_FAILED':
                self.add_thought('[抓空告警]', "HOLD_FAILED 未检测到夹持阻力 → 回休息位复扫。", (251, 146, 60))
            elif ek == 'RELEASE':
                where = '篮内释放' if ev.get('in_basket') else '篮外释放'
                self.add_thought('[物理收据]', f"RELEASE ({where})，准备回休息位复扫。", (74, 222, 128) if ev.get('in_basket') else (251, 146, 60))
            elif ek == 'SKILL_TIMEOUT':
                self.add_thought('[技能超时]', "SKILL_TIMEOUT 达到步数上限，执行 home 回位。", (251, 146, 60))
        elif kind == 'SCAN':
            self.phase = '5. 深度占位复扫'
            self.phase_color = (14, 165, 233)
            occ = data['observation']['occupancy']
            vac = [f"{k}号" for k, v in sorted(occ.items()) if v == 'vacant']
            unc = [f"{k}号" for k, v in sorted(occ.items()) if v == 'uncertain']
            self.add_thought('[深度复扫]', f"纯深度占位检测：空缺={vac if vac else '无'}，不确定={unc if unc else '无'}。", (125, 211, 252))
        elif kind == 'ARBITRATION':
            self.add_thought('[VLM 仲裁]', f"对不确定果位 {data['target']}号 发图仲裁 → vacant={data['answer']}", (216, 180, 254))
        elif kind == 'VERDICT':
            v = data['verdict']
            st = v['status']
            col = (74, 222, 128) if st == 'delivered' else (248, 113, 113)
            deliv = f"{v['delivered']}号" if v['delivered'] else '无'
            self.add_thought('[两源核验]', f"结论={st} (置信={v['confidence']}, 交付={deliv}, 缺失={v['missing']})", col)
        elif kind == 'MEMORY_PATCH':
            sid = data['id']
            if sid in self.memory_nodes:
                self.memory_nodes[sid].update(deepcopy(data['values']))
        elif kind == 'SETTLEMENT':
            rep = data['report']
            self.final_report = rep
            ok = rep['success']
            self.phase = '6. 任务成功' if ok else '6. 未满足(如实上报)'
            self.phase_color = (34, 197, 94) if ok else (239, 68, 68)
            delivs = [f"{x}号" for x in rep['delivered']]
            self.add_thought(
                '[最终结算]',
                f"success={ok} | 已交付={delivs} | 尝试={rep['attempts']}次 | 重试={rep['retries']}次 | 错摘={rep['wrong_fruit']}",
                (74, 222, 128) if ok else (252, 165, 165),
            )

    def render(self, annotated_env: np.ndarray, isolated_env: np.ndarray, wrist_rgb: np.ndarray) -> Image.Image:
        canvas = Image.new('RGB', (W, H), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W, 74], fill=(22, 33, 56))
        draw.line([0, 74, W, 74], fill=(51, 65, 85), width=2)
        tag = f"EP {self.ep_index:02d}/{self.ep_total:02d}  |  {self.scene_id}  |  {self.family}  |  动态编号(Set-of-Mark)"
        draw.text((16, 8), tag, fill=(148, 163, 184), font=self.f_small)
        draw.text((16, 30), f"指令：「{self.instruction}」", fill=(248, 250, 252), font=self.f_title)

        pill_text = f" {self.phase}  ·  step {self.step_count:03d} ({self.step_count/10:.1f}s) "
        pw = int(draw.textlength(pill_text, font=self.f_sub)) + 20
        px0 = W - pw - 16
        draw.rounded_rectangle([px0, 20, W - 16, 54], radius=10, fill=self.phase_color)
        draw.text((px0 + 10, 27), pill_text, fill=(15, 23, 42), font=self.f_sub)

        draw.rounded_rectangle([12, 84, 540, 498], radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
        draw.text((22, 90), "环境相机主画面 + 动态编号标注 (1-N 从左到右，给人看)", fill=(253, 224, 71), font=self.f_small)
        env_im = Image.fromarray(annotated_env).resize((516, 387), Image.Resampling.BILINEAR)
        canvas.paste(env_im, (18, 108))

        draw.rounded_rectangle([548, 84, 756, 286], radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
        iso_label = f"VLA 隔离输入 ({self.current_target + '号' if self.current_target else '待派发'})"
        draw.text((556, 90), iso_label, fill=(56, 189, 248), font=self.f_small)
        iso_im = Image.fromarray(isolated_env).resize((196, 147), Image.Resampling.BILINEAR)
        canvas.paste(iso_im, (554, 114))
        draw.text((556, 265), "无标号·非目标抹除 → π0.5", fill=(148, 163, 184), font=self.f_small)

        draw.rounded_rectangle([548, 294, 756, 498], radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
        draw.text((556, 300), "腕部相机 (Wrist RGB)", fill=(203, 213, 225), font=self.f_small)
        wrist_im = Image.fromarray(wrist_rgb).resize((172, 172), Image.Resampling.BILINEAR)
        canvas.paste(wrist_im, (566, 321))

        draw.rounded_rectangle([12, 506, 756, 710], radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
        draw.text((22, 512), "三维实例记忆表 (动态编号·零真值)  &  物理收据状态", fill=(56, 189, 248), font=self.f_head)

        y = 536
        ordered_nodes = sorted(self.memory_nodes.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 99)
        for sid, node in ordered_nodes[:6]:
            st_key = node.get('status', 'attached')
            st_cn, st_col = STATUS_CN.get(st_key, (st_key, (203, 213, 225)))
            rip = RIPENESS_CN.get(node.get('ripeness_score'), '?')
            scar_val = node.get('scarred')
            if scar_val is None and isinstance(node.get('defects'), dict):
                scar_val = node['defects'].get('scarred')
            scar_str = '无疤' if scar_val is False else ('有疤!' if scar_val is True else '待检')
            scar_col = (248, 113, 113) if scar_val is True else (148, 163, 184)
            mark = '▶ ' if sid == self.current_target else '  '
            head = f"{mark}{sid}号  {node.get('diameter_mm', 0):4.1f}mm  {rip:<2}  "
            draw.text((20, y), head, fill=(241, 245, 249) if sid == self.current_target else (203, 213, 225), font=self.f_small)
            x1 = 20 + int(draw.textlength(head, font=self.f_small))
            draw.text((x1, y), f"{scar_str:<4} ", fill=scar_col, font=self.f_small)
            x2 = x1 + int(draw.textlength(f"{scar_str:<4} ", font=self.f_small))
            draw.text((x2, y), f"[{st_cn}]", fill=st_col, font=self.f_small)
            y += 23

        rx = 415
        draw.line([rx - 12, 534, rx - 12, 702], fill=(51, 65, 85), width=1)
        draw.text((rx, 536), f"夹爪指距: 实测 {self.jaw_qpos_m*2000:4.1f}mm / 指令 {self.jaw_ctrl_m*2000:4.1f}mm", fill=(226, 232, 240), font=self.f_small)
        bar_w = 320
        draw.rounded_rectangle([rx, 556, rx + bar_w, 570], radius=4, fill=(15, 23, 42))
        fill_w = int(np.clip(self.jaw_qpos_m / OPEN_M, 0, 1) * bar_w)
        bar_col = (34, 197, 94) if (self.jaw_qpos_m - self.jaw_ctrl_m) >= 0.0025 else (56, 189, 248)
        draw.rounded_rectangle([rx, 556, rx + max(4, fill_w), 570], radius=4, fill=bar_col)

        rec_str = ' → '.join(self.receipts_now[-4:]) if self.receipts_now else '等待派发…'
        draw.text((rx, 580), "本轮收据流:", fill=(148, 163, 184), font=self.f_small)
        for i, ln in enumerate(wrap_text(draw, rec_str, self.f_small, 325)[:2]):
            draw.text((rx, 598 + i * 18), ln, fill=(253, 224, 71), font=self.f_small)

        if self.final_judge is not None and self.final_report is not None:
            claimed = self.final_report['success']
            basket = self.final_judge['basket']
            dropped = self.final_judge['dropped_or_lost']
            false_claim = claimed and (len(basket) == 0 or set(self.final_report['delivered']) != set(basket))
            box_col = (20, 83, 45) if claimed and not false_claim else (69, 26, 3)
            draw.rounded_rectangle([rx - 4, 638, 748, 702], radius=6, fill=box_col, outline=(71, 85, 105))
            b_str = [f"{x}号" for x in basket]
            d_str = [f"{x}号" for x in dropped]
            draw.text((rx + 4, 643), f"外部裁判真值: 入篮={b_str} 掉落={d_str}", fill=(248, 250, 252), font=self.f_small)
            audit_txt = "虚报审计: 0 虚报 (与物理真值一致)" if not false_claim else "虚报审计: 检测到虚报!"
            draw.text((rx + 4, 663), audit_txt, fill=(134, 239, 172) if not false_claim else (248, 113, 113), font=self.f_small)
            draw.text((rx + 4, 682), f"回位误差: {self.final_judge['rest_error_rad']:.4f} rad", fill=(203, 213, 225), font=self.f_small)

        draw.rounded_rectangle([766, 84, 1268, 710], radius=8, fill=(22, 33, 56), outline=(56, 189, 248), width=2)
        draw.text((780, 92), "Harness 实时思考与核验过程 (Reasoning & Audit)", fill=(56, 189, 248), font=self.f_head)
        draw.line([776, 116, 1258, 116], fill=(51, 65, 85), width=1)

        rendered_blocks = []
        max_w = 468
        for tag, msg, col in self.thoughts:
            lines = wrap_text(draw, f"{tag} {msg}", self.f_body, max_w)
            rendered_blocks.append((lines, col))

        avail_h = 700 - 124
        chosen = []
        used_h = 0
        for lines, col in reversed(rendered_blocks):
            bh = len(lines) * 20 + 12
            if used_h + bh > avail_h and chosen:
                break
            chosen.append((lines, col, bh))
            used_h += bh
        chosen.reverse()

        cy = 124
        for idx, (lines, col, bh) in enumerate(chosen):
            is_last = idx == len(chosen) - 1
            bg = (30, 41, 59) if not is_last else (35, 53, 84)
            draw.rounded_rectangle([776, cy, 1258, cy + bh - 4], radius=6, fill=bg)
            for li, line in enumerate(lines):
                draw.text((784, cy + 4 + li * 20), line, fill=col, font=self.f_body)
            cy += bh

        return canvas


class ObservedJournal(Journal):
    def __init__(self, path: Path, hud: ShowcaseHUD, on_event_frame=None):
        super().__init__(path)
        self.hud = hud
        self.on_event_frame = on_event_frame

    def append(self, kind, **data):
        super().append(kind, **data)
        self.hud.on_journal_event(kind, data)
        if self.on_event_frame is not None and kind in (
            'MEMORY_INITIALIZED', 'DEFECT_INSPECTION', 'SPEC_ACCEPTED',
            'PICK_DISPATCHED', 'CLOSE_VETO', 'SCAN', 'VERDICT', 'SETTLEMENT',
        ):
            self.on_event_frame(kind)


def run_one_episode(index: int, total: int, slug: str, scene_id: str, family: str,
                    instruction: str, scarred_slots: tuple[str, ...], seed: int, args,
                    scenes_by_id: dict, compiler: Compiler, policy: Pi05PolicyClient,
                    perceptor: OnlinePerceptor, out_dir: Path) -> dict:
    setting = deepcopy(scenes_by_id[scene_id])
    for s in setting['slots']:
        s['scarred'] = s['id'] in scarred_slots
    ep_dir = out_dir / slug
    if ep_dir.exists():
        shutil.rmtree(ep_dir, ignore_errors=True)
    ep_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f'{slug}.mp4'

    hud = ShowcaseHUD(index, total, scene_id, family, instruction, args.font)
    writer = FfmpegWriter(mp4_path, fps=args.fps)
    latest = {'iso': None, 'non_targets': []}

    def capture_current(executor, repeat=1, force_iso=True):
        env_rgb, env_depth, wrist_rgb, cam = executor.render_sensors()
        if latest['non_targets']:
            if force_iso or latest['iso'] is None:
                iso_rgb, _ = isolate(env_rgb, env_depth, cam, latest['non_targets'], depth_kind='z')
            else:
                iso_rgb = latest['iso']
        else:
            iso_rgb = env_rgb
        latest['iso'] = iso_rgb
        annotated = draw_som_overlay(env_rgb, cam, executor._perceived_anchors,
                                     hud.memory_nodes, hud.current_target, hud.f_badge)
        hud.jaw_qpos_m = float(executor.data.qpos[executor.jaws].mean())
        hud.jaw_ctrl_m = float(executor.data.ctrl[executor.act_jaws].mean())
        writer.write(hud.render(annotated, iso_rgb, wrist_rgb), repeat=repeat)

    started = perf_counter()
    with VlaOrchardExecutor(
        args.repo,
        args.collection,
        setting,
        policy,
        perceptor=perceptor,
        thresholds=ReceiptThresholds(),
        execute_steps=4,
        smooth_alpha=0.5,
        max_pick_steps=600,
        max_home_steps=80,
        radius_padding_mm=DEFAULT_RADIUS_PADDING_MM,
        stem_extension_mm=DEFAULT_STEM_EXTENSION_MM,
        seed=seed,
        interpolate_substeps=True,
        evidence_dir=ep_dir / 'evidence',
        on_live_event=lambda ev: hud.on_journal_event('EXECUTOR_EVENT', {'event': ev}),
    ) as executor:

        def on_milestone(kind: str):
            if kind == 'PICK_DISPATCHED' and hud.current_target:
                latest['non_targets'] = build_non_target_slots(
                    hud.current_target, setting['slots'], executor._perceived_anchors,
                    radius_padding_m=executor.radius_padding_m,
                    stem_extension_m=executor.stem_extension_m,
                )
            elif kind in ('SCAN', 'SETTLEMENT'):
                latest['non_targets'] = []
            hold = {
                'MEMORY_INITIALIZED': 15,
                'DEFECT_INSPECTION': 20,
                'SPEC_ACCEPTED': 18,
                'PICK_DISPATCHED': 10,
                'SCAN': 12,
                'VERDICT': 15,
                'SETTLEMENT': 0,
            }.get(kind, 8)
            if hold > 0:
                capture_current(executor, repeat=hold, force_iso=True)

        orig_step = executor._step_physics

        def filmed_step(arm_ctrl, jaw_ctrl_m):
            orig_step(arm_ctrl, jaw_ctrl_m)
            hud.step_count += 1
            if hud.step_count % 2 == 0:
                capture_current(executor, repeat=1, force_iso=(hud.step_count % 4 == 0))

        executor._step_physics = filmed_step

        journal = ObservedJournal(ep_dir / 'events.jsonl', hud, on_event_frame=on_milestone)
        calls_before = len(compiler.calls)
        try:
            harness = Harness(compiler, executor, journal)
            report = harness.run(instruction)
            raw_truth = executor.judge_truth()
            truth = map_truth_to_dynamic(raw_truth, executor._perceived_anchors, setting)
            hud.final_judge = truth
            capture_current(executor, repeat=30, force_iso=True)
        finally:
            journal.close()
            writer.close()

        assert Memory.replay(ep_dir / 'events.jsonl') == harness.memory.nodes
        vlm_calls = compiler.calls[calls_before:]
        traces = [t.__dict__ for t in executor.traces]

    elapsed = round(perf_counter() - started, 2)
    result = dict(
        gripper_design=executor.gripper_design,
        index=index,
        slug=slug,
        video=mp4_path.name,
        scene=scene_id,
        family=family,
        instruction=instruction,
        scarred_physical_slots=list(scarred_slots),
        seed=seed,
        frames=writer.frames,
        duration_s=round(writer.frames / args.fps, 1),
        elapsed_s=elapsed,
        report=report,
        judge=truth,
        traces=traces,
        vlm_calls=vlm_calls,
        thoughts=[{'tag': t, 'text': m} for t, m, _ in hud.thoughts],
    )
    (ep_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(
        f"[{index:02d}/{total:02d}] {slug} ({scene_id} scar={list(scarred_slots)}) 「{instruction}」 -> "
        f"success={report['success']} delivered={report['delivered']} judge_basket={truth['basket']} "
        f"video={result['duration_s']}s (wall {elapsed}s)",
        flush=True,
    )
    return result


def stitch_videos(video_paths: list[Path], out_path: Path):
    concat_list = out_path.parent / 'concat_list.txt'
    concat_list.write_text('\n'.join(f"file '{p.resolve()}'" for p in video_paths) + '\n', encoding='utf-8')
    subprocess.run(
        [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'concat', '-safe', '0', '-i', str(concat_list),
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '22',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/media/fulei/fuleivla/ecm_vla'))
    parser.add_argument('--collection', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124'))
    parser.add_argument('--scenes', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124/scenes.json'))
    parser.add_argument('--model', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/Qwen3-VL-4B-Instruct'))
    parser.add_argument('--policy-url', default='http://127.0.0.1:23850')
    parser.add_argument('--sam3-url', default='http://127.0.0.1:23851')
    parser.add_argument('--font', type=Path, default=Path('/tmp/memharvest_v33_closedloop_bjl20/cjk_font.ttf'))
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--vlm-memory-fraction', type=float, default=0.45)
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    scenes_by_id = {s['id']: s for s in json.loads(args.scenes.read_text(encoding='utf-8'))['scenes']}
    policy = Pi05PolicyClient(args.policy_url)
    perceptor = OnlinePerceptor(Sam3Client(args.sam3_url), use_dynamic_ids=True)
    compiler = Compiler(QwenBackend(args.model, memory_fraction=args.vlm_memory_fraction, max_images=8))

    cases = DEFAULT_SHOWCASE_CASES[:args.limit]
    summaries = []
    videos = []
    for idx, (slug, scene_id, family, instruction, scarred_slots, seed) in enumerate(cases, 1):
        existing_res = args.out / slug / 'result.json'
        existing_mp4 = args.out / f'{slug}.mp4'
        if args.resume and existing_res.is_file() and existing_mp4.is_file():
            res = json.loads(existing_res.read_text(encoding='utf-8'))
            print(f"[{idx:02d}/{len(cases):02d}] {slug} RESUMED (success={res['report']['success']})", flush=True)
            summaries.append(res)
            videos.append(existing_mp4)
            continue
        res = run_one_episode(
            idx, len(cases), slug, scene_id, family, instruction, scarred_slots, seed,
            args, scenes_by_id, compiler, policy, perceptor, args.out,
        )
        summaries.append(res)
        videos.append(existing_mp4)

    stitched = args.out / 'showcase_v2_10_episodes.mp4'
    stitch_videos(videos, stitched)
    manifest = dict(
        version='v2_dynamic_som_scar_interpolated',
        checkpoint=policy.health().get('checkpoint'),
        total=len(summaries),
        success_count=sum(1 for s in summaries if s['report']['success']),
        false_success_claims=sum(
            1 for s in summaries
            if s['report']['success'] and set(s['report']['delivered']) != set(s['judge']['basket'])
        ),
        stitched_video=stitched.name,
        episodes=[
            {k: s[k] for k in ('index', 'slug', 'video', 'scene', 'family', 'instruction',
                               'scarred_physical_slots', 'duration_s', 'elapsed_s',
                               'report', 'judge', 'thoughts')}
            for s in summaries
        ],
    )
    (args.out / 'showcase_summary.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != 'episodes'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
