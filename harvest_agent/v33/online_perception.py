"""Truth-free online rest-pose perception: SAM3 segmentation, RGB-D anchors,
ripeness estimation, depth occupancy checks, and high-res fruit crop evidence.
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlparse
import urllib.request

import numpy as np
from PIL import Image

from harness.isolate import Camera
from perception import ORCHARD_DIAMETER_SCALE, anchor_from_mask, associate


# Empirically calibrated R/(R+G) boundaries from maturity-preview textures:
# fruit-0 (green)=0.506, fruit-1 (half-ripe)=0.585, fruit-2 (ripe red)=0.659.
RIPENESS_GREEN_MAX = 0.524
RIPENESS_HALF_MAX = 0.591


def estimate_ripeness(rgb: np.ndarray, mask: np.ndarray) -> int:
    """Estimate discrete ripeness (0=green, 1=half-ripe, 2=ripe) from masked RGB."""
    pixels = rgb[mask.astype(bool)].astype(np.float32)
    if len(pixels) == 0:
        return 1
    brightness = pixels.mean(axis=1)
    lit = pixels[brightness >= 20.0]
    if len(lit) >= 8:
        pixels = lit
        brightness = pixels.mean(axis=1)
    lo, hi = np.quantile(brightness, [0.15, 0.90])
    mid = pixels[(brightness >= lo) & (brightness <= hi)]
    if len(mid) < 8:
        mid = pixels
    r = float(mid[:, 0].mean())
    g = float(mid[:, 1].mean())
    ratio = r / (r + g + 1e-6)
    if ratio < RIPENESS_GREEN_MAX:
        return 0
    if ratio < RIPENESS_HALF_MAX:
        return 1
    return 2


def project_sphere(camera: Camera, center_m: tuple[float, float, float],
                   radius_m: float) -> tuple[float, float, float, float, np.ndarray] | None:
    """Project a 3D sphere into image coordinates. Returns (u, v, rx_px, ry_px, cam_xyz) or None."""
    transform = np.asarray(camera.world_to_camera, dtype=float)
    point = transform[:3, :3] @ np.asarray(center_m, dtype=float) + transform[:3, 3]
    z = float(point[2])
    if z <= radius_m:
        return None
    u = float(point[0] / z * camera.fx + camera.cx)
    v = float(point[1] / z * camera.fy + camera.cy)
    denom = float(np.sqrt(max(z * z - radius_m * radius_m, 1e-6)))
    rx = float(radius_m * camera.fx / denom)
    ry = float(radius_m * camera.fy / denom)
    return u, v, rx, ry, point


def crop_slot_image(rgb: np.ndarray, camera: Camera, center_m: tuple[float, float, float],
                    radius_m: float, *, margin: float = 1.8, out_size: int = 224) -> tuple[str | None, bytes | None]:
    """Extract a high-resolution PNG crop around a fruit slot for VLM inspection/arbitration."""
    proj = project_sphere(camera, center_m, radius_m)
    if proj is None:
        return None, None
    u, v, rx, ry, _ = proj
    h, w = rgb.shape[:2]
    half = max(int(np.ceil(max(rx, ry) * margin)), 24)
    x0 = max(0, int(round(u)) - half)
    y0 = max(0, int(round(v)) - half)
    x1 = min(w, int(round(u)) + half)
    y1 = min(h, int(round(v)) + half)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, None
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    if out_size > 0:
        crop = crop.resize((out_size, out_size), Image.Resampling.BILINEAR)
    buf = BytesIO()
    crop.save(buf, format='PNG')
    png_bytes = buf.getvalue()
    return base64.b64encode(png_bytes).decode('ascii'), png_bytes


def check_depth_occupancy(rgb: np.ndarray, depth: np.ndarray, camera: Camera,
                          anchors: dict[str, tuple[tuple[float, float, float], float]],
                          cycle: int, *, depth_kind: str = 'z',
                          evidence_dir: Path | None = None,
                          inner_scale: float = 0.75,
                          front_margin_m: float = 0.020,
                          back_margin_m: float = 0.015) -> dict:
    """Truth-free depth occupancy check for every known slot anchor.

    Uses radial ray distance per memharvest_v3_3.md Section 5.2 and classifies
    each slot as 'occupied', 'vacant', or 'uncertain', attaching cropped RGB
    evidence for uncertain slots (or all slots when `evidence_dir` is provided).
    """
    if depth_kind not in ('z', 'radial'):
        raise ValueError(f'Unknown depth_kind: {depth_kind}')
    h, w = depth.shape
    occupancy = {}
    evidence = {}
    if evidence_dir is not None:
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)

    for slot_id, (center_m, radius_m) in anchors.items():
        proj = project_sphere(camera, center_m, radius_m)
        if proj is None:
            occupancy[slot_id] = 'uncertain'
            continue
        u, v, rx, ry, point = proj
        rad_x = max(rx * inner_scale, 2.0)
        rad_y = max(ry * inner_scale, 2.0)
        x0 = max(0, int(np.floor(u - rad_x)))
        x1 = min(w, int(np.ceil(u + rad_x)) + 1)
        y0 = max(0, int(np.floor(v - rad_y)))
        y1 = min(h, int(np.ceil(v + rad_y)) + 1)
        if x1 <= x0 or y1 <= y0:
            occupancy[slot_id] = 'uncertain'
            continue

        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = ((xx - u) / rad_x) ** 2 + ((yy - v) / rad_y) ** 2 <= 1.0
        total_px = int(np.count_nonzero(disk))
        if total_px < 12:
            occupancy[slot_id] = 'uncertain'
            continue

        patch_depth = depth[y0:y1, x0:x1]
        ray_x = (xx - camera.cx) / camera.fx
        ray_y = (yy - camera.cy) / camera.fy
        norm = np.sqrt(1.0 + ray_x * ray_x + ray_y * ray_y)
        anchor_ray = (ray_x * point[0] + ray_y * point[1] + point[2]) / norm
        measured = patch_depth * norm if depth_kind == 'z' else patch_depth

        valid = disk & np.isfinite(measured) & (measured > 0)
        valid_px = int(np.count_nonzero(valid))
        if valid_px < max(12, int(0.35 * total_px)):
            status = 'uncertain'
            stats = dict(total_px=total_px, valid_px=valid_px)
        else:
            d_m = measured[valid]
            d_a = anchor_ray[valid]
            fg = d_m < (d_a - radius_m - front_margin_m)
            on_fruit = (d_m >= (d_a - radius_m - front_margin_m)) & (d_m <= (d_a + radius_m + back_margin_m))
            behind = d_m > (d_a + radius_m + back_margin_m)
            fg_ratio = float(np.mean(fg))
            unoccluded = ~fg
            unoccluded_px = int(np.count_nonzero(unoccluded))
            if fg_ratio >= 0.50 or unoccluded_px < 8:
                status = 'uncertain'
                on_ratio = 0.0
                behind_ratio = 0.0
            else:
                on_ratio = float(np.mean(on_fruit[unoccluded]))
                behind_ratio = float(np.mean(behind[unoccluded]))
                if on_ratio >= 0.45:
                    status = 'occupied'
                elif behind_ratio >= 0.55:
                    status = 'vacant'
                else:
                    status = 'uncertain'
            stats = dict(
                total_px=total_px,
                valid_px=valid_px,
                fg_ratio=round(fg_ratio, 4),
                on_fruit_ratio=round(on_ratio, 4),
                behind_ratio=round(behind_ratio, 4),
            )

        occupancy[slot_id] = status
        if status == 'uncertain' or evidence_dir is not None:
            crop_b64, png_bytes = crop_slot_image(rgb, camera, center_m, radius_m)
            item = dict(status=status, stats=stats)
            if crop_b64 is not None:
                item['crop_b64'] = crop_b64
            if evidence_dir is not None and png_bytes is not None:
                crop_path = Path(evidence_dir) / f'{slot_id}.png'
                crop_path.write_bytes(png_bytes)
                item['crop_path'] = str(crop_path)
            evidence[slot_id] = item

    return dict(cycle=int(cycle), occupancy=occupancy, evidence=evidence)


class LocalSam3Segmenter:
    """In-process SAM3 image segmenter (runs inside sam3-runtime venv)."""

    def __init__(self, weights_path: Path, *, prompt: str = 'apple', threshold: float = 0.5):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._torch = torch
        self.prompt = prompt
        self.threshold = float(threshold)
        self.model = build_sam3_image_model(checkpoint_path=str(weights_path), load_from_HF=False)
        self.processor = Sam3Processor(self.model, confidence_threshold=self.threshold)

    def segment(self, rgb: np.ndarray, *, prompt: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        use_prompt = self.prompt if prompt is None else prompt
        with self._torch.inference_mode(), self._torch.autocast('cuda', dtype=self._torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(rgb))
            state = self.processor.set_text_prompt(use_prompt, state)
            masks = state['masks'].squeeze(1).cpu().numpy().astype(bool)
            scores = state['scores'].float().cpu().numpy().astype(np.float32)
        return masks, scores


def make_sam3_handler(segmenter, metadata: dict):
    class Sam3Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            logging.debug(fmt, *args)

        def do_GET(self):
            if urlparse(self.path).path == '/health':
                raw = json.dumps({'status': 'ok', **metadata}).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != '/segment':
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get('Content-Length', '0'))
            body = self.rfile.read(length)
            query = parse_qs(parsed.query)
            prompt = query.get('prompt', [None])[0]
            try:
                with np.load(BytesIO(body), allow_pickle=False) as archive:
                    rgb = archive['rgb']
                masks, scores = segmenter.segment(rgb, prompt=prompt)
                out = BytesIO()
                np.savez(out, masks=masks.astype(bool), scores=scores.astype(np.float32))
                raw = out.getvalue()
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                logging.exception('SAM3 segmentation failed')
                err = json.dumps({'error': str(exc)}).encode('utf-8')
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    return Sam3Handler


class Sam3Client:
    """Stdlib HTTP client to query a running SAM3 segmentation service."""

    def __init__(self, base_url: str, *, prompt: str = 'apple', timeout_s: float = 60.0):
        self.base_url = base_url.rstrip('/')
        self.prompt = prompt
        self.timeout_s = float(timeout_s)

    def health(self) -> dict:
        with urllib.request.urlopen(f'{self.base_url}/health', timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def segment(self, rgb: np.ndarray, *, prompt: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        buf = BytesIO()
        np.savez(buf, rgb=np.ascontiguousarray(rgb, dtype=np.uint8))
        use_prompt = self.prompt if prompt is None else prompt
        req = urllib.request.Request(
            f'{self.base_url}/segment?prompt={use_prompt}',
            data=buf.getvalue(),
            headers={'Content-Type': 'application/octet-stream'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            with np.load(BytesIO(resp.read()), allow_pickle=False) as archive:
                return archive['masks'].astype(bool), archive['scores'].astype(np.float32)


class OnlinePerceptor:
    """End-to-end rest-pose perception adapter for Harness (zero simulator truth)."""

    def __init__(self, segmenter, *, diameter_scale: float = ORCHARD_DIAMETER_SCALE,
                 max_association_m: float = 0.045, depth_kind: str = 'z',
                 use_dynamic_ids: bool = False):
        self.segmenter = segmenter
        self.diameter_scale = float(diameter_scale)
        self.max_association_m = float(max_association_m)
        self.depth_kind = depth_kind
        self.use_dynamic_ids = bool(use_dynamic_ids)

    def scan_refresh(self, rgb, depth, camera, previous):
        """Re-detect using images only; retain IDs through conservative association."""
        from recovery import associate_stable
        slots, detected = self.scan_initial(rgb, depth, camera, [])
        matches = associate_stable(previous, detected)
        return dict(matches=matches, anchors=detected, slots={s['id']: s for s in slots})

    def wrist_fruit_at_contact(self, rgb, wrist_camera, contact_center):
        """Fruit segmentation must cover the projected tactile contact, not any apple."""
        if contact_center is None:
            return False
        proj = project_sphere(wrist_camera, contact_center, .001)
        if proj is None:
            return False
        u, v = int(round(proj[0])), int(round(proj[1]))
        h, w = rgb.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return False
        masks, _ = self.segmenter.segment(rgb)
        return any(np.count_nonzero(mask) >= 24 and
                   mask[max(0,v-8):min(h,v+9), max(0,u-8):min(w,u+9)].any()
                   for mask in masks)

    def scan_initial(self, rgb: np.ndarray, depth: np.ndarray, camera: Camera,
                     layout_slots: list[dict], *, evidence_dir: Path | None = None
                     ) -> tuple[list[dict], dict[str, tuple[tuple[float, float, float], float]]]:
        """Segment fruits, fit 3D anchors, associate to known layout slots, and crop evidence."""
        masks, _ = self.segmenter.segment(rgb)
        anchors_and_masks = []
        for mask in masks:
            anchor = anchor_from_mask(
                mask, depth, camera, depth_kind=self.depth_kind, diameter_scale=self.diameter_scale,
            )
            if anchor is not None:
                anchors_and_masks.append((anchor, mask))

        mask_by_anchor = {id(anchor): mask for anchor, mask in anchors_and_masks}
        if evidence_dir is not None:
            Path(evidence_dir).mkdir(parents=True, exist_ok=True)

        if self.use_dynamic_ids or not layout_slots:
            # Real-orchard mode: filter to robot workspace + 3D NMS (4 cm), then sort left-to-right.
            kept = []
            for anchor, mask in anchors_and_masks:
                x, y, z = anchor.center_m
                if not (-0.45 <= x <= 0.45 and -0.45 <= y <= 0.30 and 0.30 <= z <= 1.15):
                    continue
                if any(np.linalg.norm(np.asarray(anchor.center_m) - np.asarray(a.center_m)) < 0.04 for a in kept):
                    continue
                kept.append(anchor)
            projected = []
            for anchor in kept:
                proj = project_sphere(camera, anchor.center_m, anchor.diameter_mm / 2000.0)
                u_val = proj[0] if proj is not None else 0.0
                v_val = proj[1] if proj is not None else 0.0
                projected.append((u_val, v_val, anchor))
            projected.sort(key=lambda item: (item[0], item[1]))
            ordered_pairs = [(str(idx), anchor) for idx, (_, _, anchor) in enumerate(projected, 1)]
        else:
            nominal_map = {
                s['id']: np.asarray(s.get('nominal_center_m', s['center_m']), dtype=float)
                for s in layout_slots
            }
            anchor_list = [pair[0] for pair in anchors_and_masks]
            matched = associate(anchor_list, nominal_map, max_distance_m=self.max_association_m)
            ordered_pairs = [(slot_cfg['id'], matched[slot_cfg['id']]) for slot_cfg in layout_slots if slot_cfg['id'] in matched]

        slots_out = []
        anchors_out: dict[str, tuple[tuple[float, float, float], float]] = {}
        for sid, anchor in ordered_pairs:
            mask = mask_by_anchor[id(anchor)]
            radius_m = anchor.diameter_mm / 2000.0
            proj = project_sphere(camera, anchor.center_m, radius_m)
            expected_area = float(np.pi * proj[2] * proj[3]) if proj is not None else 1.0
            visible_ratio = float(np.clip(np.count_nonzero(mask) / max(expected_area, 1.0), 0.0, 1.0))
            ripeness = estimate_ripeness(rgb, mask)
            crop_b64, png_bytes = crop_slot_image(rgb, camera, anchor.center_m, radius_m)
            crop_path = None
            if evidence_dir is not None and png_bytes is not None:
                path = Path(evidence_dir) / f'{sid}.png'
                path.write_bytes(png_bytes)
                crop_path = str(path)

            anchors_out[sid] = (anchor.center_m, radius_m)
            slot_row = dict(
                id=sid,
                diameter_mm=round(float(anchor.diameter_mm), 2),
                ripeness_score=int(ripeness),
                height_m=round(float(anchor.center_m[2]), 4),
                scarred=None,
                anchor_std_m=[round(float(c), 5) for c in anchor.center_m],
                visible_ratio=round(visible_ratio, 3),
                checkable_now=True,
                evidence_crop_b64=crop_b64,
            )
            if crop_path is not None:
                slot_row['evidence_crop_path'] = crop_path
            slots_out.append(slot_row)
        return slots_out, anchors_out

    def check_occupancy(self, rgb: np.ndarray, depth: np.ndarray, camera: Camera,
                        anchors: dict[str, tuple[tuple[float, float, float], float]],
                        cycle: int, *, evidence_dir: Path | None = None) -> dict:
        return check_depth_occupancy(
            rgb, depth, camera, anchors, cycle,
            depth_kind=self.depth_kind, evidence_dir=evidence_dir,
        )


def serve_sam3(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    started = perf_counter()
    segmenter = LocalSam3Segmenter(args.weights, prompt=args.prompt, threshold=args.threshold)
    logging.info('Loaded SAM3 model in %.2fs', perf_counter() - started)
    metadata = {'weights': str(args.weights), 'prompt': args.prompt, 'threshold': args.threshold}
    server = ThreadingHTTPServer((args.host, args.port), make_sam3_handler(segmenter, metadata))
    logging.info('Serving SAM3 segmentation at http://%s:%d', args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    srv = sub.add_parser('serve-sam3', help='Serve SAM3 segmentation over HTTP')
    srv.add_argument('--weights', type=Path, required=True)
    srv.add_argument('--host', default='127.0.0.1')
    srv.add_argument('--port', type=int, default=23851)
    srv.add_argument('--prompt', default='apple')
    srv.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if args.command == 'serve-sam3':
        serve_sam3(args)


if __name__ == '__main__':
    main()


def annotate_set_of_mark(rgb: np.ndarray, camera: Camera,
                         anchors: dict[str, tuple[tuple[float, float, float], float]]) -> np.ndarray:
    """Draw numbered Set-of-Mark badges on a UI display copy (never on VLA input)."""
    from PIL import ImageDraw
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    for sid, (center_m, radius_m) in anchors.items():
        proj = project_sphere(camera, center_m, radius_m)
        if proj is None:
            continue
        u, v, rx, ry, _ = proj
        r = max(10, int(min(rx, ry) * 0.55))
        draw.ellipse([u - r, v - r, u + r, v + r], outline=(253, 224, 71), width=2)
        label = sid.replace('Apple_', '').lstrip('0') or sid
        tw = draw.textlength(label)
        bx0, by0 = int(u - tw / 2 - 4), int(v - r - 15)
        draw.rectangle([bx0, by0, int(u + tw / 2 + 4), by0 + 14], fill=(15, 23, 42))
        draw.text((bx0 + 4, by0 + 1), label, fill=(253, 224, 71))
    return np.asarray(im)
