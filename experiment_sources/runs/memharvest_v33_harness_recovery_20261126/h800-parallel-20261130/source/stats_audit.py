"""Publication statistical audit: Wilson 95% CI, exact McNemar test, paired Wilcoxon, and wall-clock latency."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities P(X <= k) for X ~ Bin(n, 0.5), doubled for two-sided.
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * prob)


def paired_wilcoxon_p(x: list[float], y: list[float]) -> float:
    """Normal-approximation paired Wilcoxon signed-rank p-value (uses scipy if available)."""
    try:
        from scipy.stats import wilcoxon
        diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
        if len(diffs) < 2:
            return 1.0
        return float(wilcoxon(diffs, alternative='two-sided').pvalue)
    except Exception:
        diffs = np.array([a - b for a, b in zip(x, y) if abs(a - b) > 1e-12], dtype=float)
        n = len(diffs)
        if n < 2:
            return 1.0
        ranks = np.argsort(np.argsort(np.abs(diffs))) + 1.0
        w_pos = float(np.sum(ranks[diffs > 0]))
        mean = n * (n + 1.0) / 4.0
        std = math.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0)
        z = abs(w_pos - mean) / std if std > 0 else 0.0
        return float(math.erfc(z / math.sqrt(2.0)))


def load_cases(path: Path) -> list[dict]:
    if path.is_file():
        d = json.loads(path.read_text())
        return d['cases'] if 'cases' in d else d
    step_dirs = [p for p in path.iterdir() if p.is_dir() and p.name.isdigit()]
    if step_dirs:
        return [json.loads(p.read_text()) for p in sorted(step_dirs[0].glob('*/result.json'))]
    return [json.loads(p.read_text()) for p in sorted(path.glob('*/result.json'))]


def summarize_one(cases: list[dict]) -> dict:
    n = len(cases)
    sr_k = sum(bool(c['strict_success']) for c in cases)
    det_cases = [c for c in cases if c.get('initial_target_matched')]
    psr_k = sum(bool(c['strict_success']) for c in det_cases)
    wrong_k = sum(bool(c['wrong_pick']) for c in cases)
    collat_k = sum(bool(c['collateral_detachment']) for c in cases)
    fsr_k = sum(bool(c['report']['success'] and not c['strict_success']) for c in cases)
    s_steps = [sum(t['steps'] for t in c.get('traces', [])) for c in cases]
    elapsed = [float(c.get('elapsed_s', 0.0)) for c in cases]
    sim_s = [float(c.get('simulation_s', 0.0)) for c in cases]
    vlm_secs = [float(v['seconds']) for c in cases for v in c.get('vlm_calls', []) if 'seconds' in v]
    vlm_diag_secs = [float(v['seconds']) for c in cases for v in c.get('vlm_calls', [])
                     if v.get('kind') == 'diagnose_failure' and 'seconds' in v]
    return dict(
        n=n,
        strict_sr=dict(k=sr_k, n=n, rate=round(sr_k / n, 4) if n else 0.0,
                       wilson_95=[round(v, 4) for v in wilson_ci(sr_k, n)]),
        psr=dict(k=psr_k, n=len(det_cases), rate=round(psr_k / len(det_cases), 4) if det_cases else 0.0,
                 wilson_95=[round(v, 4) for v in wilson_ci(psr_k, len(det_cases))]),
        wrong_pick=wrong_k,
        collateral_detachment=collat_k,
        fsr=fsr_k,
        total_S_steps=int(sum(s_steps)),
        mean_S_steps=round(float(np.mean(s_steps)), 1) if s_steps else 0.0,
        mean_wall_cycle_s=round(float(np.mean(elapsed)), 2) if elapsed else 0.0,
        mean_sim_cycle_s=round(float(np.mean(sim_s)), 2) if sim_s else 0.0,
        vlm_call_latency_s=dict(
            count=len(vlm_secs),
            mean=round(float(np.mean(vlm_secs)), 3) if vlm_secs else 0.0,
            p95=round(float(np.percentile(vlm_secs, 95)), 3) if vlm_secs else 0.0,
        ),
        vlm_diag_latency_s=dict(
            count=len(vlm_diag_secs),
            mean=round(float(np.mean(vlm_diag_secs)), 3) if vlm_diag_secs else 0.0,
            p95=round(float(np.percentile(vlm_diag_secs, 95)), 3) if vlm_diag_secs else 0.0,
        ),
    )


def compare_paired(a_cases: list[dict], b_cases: list[dict]) -> dict:
    am = {c['id']: c for c in a_cases}
    bm = {c['id']: c for c in b_cases}
    common = sorted(set(am) & set(bm))
    b_only = sum(bool(bm[i]['strict_success']) and not bool(am[i]['strict_success']) for i in common)
    a_only = sum(bool(am[i]['strict_success']) and not bool(bm[i]['strict_success']) for i in common)
    sa = [sum(t['steps'] for t in am[i].get('traces', [])) for i in common]
    sb = [sum(t['steps'] for t in bm[i].get('traces', [])) for i in common]
    return dict(
        paired_n=len(common),
        a_only_success=a_only,
        b_only_success=b_only,
        mcnemar_exact_p=round(exact_mcnemar_p(a_only, b_only), 6),
        S_steps_a=int(sum(sa)),
        S_steps_b=int(sum(sb)),
        S_steps_delta_pct=round(100.0 * (sum(sb) - sum(sa)) / sum(sa), 2) if sum(sa) else 0.0,
        S_steps_wilcoxon_p=round(paired_wilcoxon_p(sa, sb), 6),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('a', type=Path)
    p.add_argument('b', type=Path, nargs='?')
    args = p.parse_args()
    ca = load_cases(args.a)
    out = dict(a=summarize_one(ca))
    if args.b is not None:
        cb = load_cases(args.b)
        out['b'] = summarize_one(cb)
        out['paired'] = compare_paired(ca, cb)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
