"""Print the P1-P4 table for every official Gate 1 result JSON (markdown), for summary.md.

    PYTHONPATH=src python experiments/gate1_vlm_qlora_fit/summarize.py
"""

from __future__ import annotations

import json

from aitra.paths import RESULTS_DIR

DIR = RESULTS_DIR / "gate1-vlm-qlora-fit"


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def yn(b):
    return "pass" if b else "FAIL"


def main() -> None:
    rows = []
    for p in sorted(DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "criteria" not in d:
            continue
        c, log = d["criteria"], d["log"]
        ex = log.get("examples") or [{}]
        oom = f" (OOM @ step {log['oom_step']})" if log["oom"] else ""
        rows.append(
            f"| `{d['run']}` | {ex[0].get('image_tokens', '—')} | {ex[0].get('total_tokens', '—')} "
            f"| {yn(c['P1_no_oom_all_steps'])}{oom} "
            f"| {fmt(c['P2_peak_reserved_gib'], 3)} ({yn(c['P2_pass'])}) "
            f"| {fmt(c['P3_median_step_s_11_to_end'])} ({yn(c['P3_pass'])}) "
            f"| {fmt(c['P4_loss_ratio_last5_over_first5'], 3)} ({yn(c['P4_pass'])}) "
            f"| {'**yes**' if c['candidate_passes'] else 'no'} "
            f"| {fmt(log['memory'].get('peak_allocated_gib_process'), 3)} "
            f"| {fmt(log['vram_before']['torch_free_gib'], 2) if log.get('vram_before') else '—'} "
            f"| `{d['provenance']['commit'][:7]}`{' dirty' if d['provenance']['dirty'] else ''} |"
        )
    print("| Run | Image tokens | Total tokens | P1 no OOM | P2 peak reserved GiB (≤ 4.50) "
          "| P3 median s/step 11–50 (≤ 5.0) | P4 loss ratio (≤ 0.50) | All pass | Peak allocated GiB "
          "| Free VRAM before GiB | Commit |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(r)
    for p in sorted(DIR.glob("*-resume.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ck, rs = d["checkpoint"], d["resume"]
        print(f"\nResume check `{d['run']}`: checkpoint at step {ck['step']}, {ck['size_bytes'] / 1e6:.1f} MB, "
              f"save {ck['save_seconds']:.2f} s, checkpoint load {rs['load_seconds']:.2f} s, process start to ready "
              f"{rs['process_start_to_ready_seconds']:.1f} s, max |loss diff| vs uninterrupted over steps "
              f"{ck['step'] + 1}–50: {d['max_abs_loss_diff_vs_uninterrupted']}.")


if __name__ == "__main__":
    main()
