"""GC14 Praktikum 14 - bandingkan Training A vs Training B.

Membaca:
  results/<run>/MoveToTarget/events.out.tfevents.*  (TensorBoard, ditulis mlagents-learn)
  results/<run>/run_logs/timers.json                 (waktu training)
  Hasil/eval_<A|B>.csv                               (evaluasi Inference Only dari build Unity)
Menulis grafik PNG + Hasil/ringkasan.md + Hasil/ringkasan_training.csv.

Jalankan:  D:\\miniconda3\\envs\\mlagents\\python.exe tools\\analyze.py
"""
import csv
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Hasil")
RUNS = {
    "A": {"id": "A_Baseline", "label": "A - Baseline (DP 5)", "dp": 5, "color": "#2a78d6"},
    "B": {"id": "B_DecisionPeriod10", "label": "B - Decision Period 10", "dp": 10, "color": "#e0742b"},
}
TAGS = {
    "reward": "Environment/Cumulative Reward",
    "length": "Environment/Episode Length",
    "success": "MoveToTarget/SuccessRate",
    "fall": "MoveToTarget/FallRate",
    "steps_to_target": "MoveToTarget/StepsToTarget",
    "entropy": "Policy/Entropy",
}


def load_run(run_id):
    files = glob.glob(os.path.join(ROOT, "results", run_id, "MoveToTarget", "events.out.tfevents.*"))
    if not files:
        return None
    acc = EventAccumulator(os.path.dirname(files[0]), size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for key, tag in TAGS.items():
        if tag in acc.Tags()["scalars"]:
            ev = acc.Scalars(tag)
            data[key] = ([e.step for e in ev], [e.value for e in ev], [e.wall_time for e in ev])
    timers = os.path.join(ROOT, "results", run_id, "run_logs", "timers.json")
    data["total_seconds"] = json.load(open(timers))["total"] if os.path.exists(timers) else None
    return data


def first_reach(series, threshold):
    """(trainer step, seconds since training start) when the curve first reaches the threshold."""
    steps, vals, walls = series
    t0 = walls[0] - (walls[1] - walls[0]) if len(walls) > 1 else walls[0]  # estimated training start
    for s, v, w in zip(steps, vals, walls):
        if v >= threshold:
            return s, w - t0
    return None, None


def load_eval(name):
    path = os.path.join(OUT, f"eval_{name}.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize_eval(rows):
    n = len(rows)
    succ = [r for r in rows if r["outcome"] == "Success"]
    return {
        "episodes": n,
        "success_rate": 100.0 * len(succ) / n,
        "fall_rate": 100.0 * sum(r["outcome"] == "Fall" for r in rows) / n,
        "timeout_rate": 100.0 * sum(r["outcome"] == "Timeout" for r in rows) / n,
        "mean_reward": st.mean(float(r["reward"]) for r in rows),
        "steps_to_target": st.mean(int(r["steps"]) for r in succ) if succ else float("nan"),
        "steps_to_target_sd": st.pstdev(int(r["steps"]) for r in succ) if succ else float("nan"),
        "path_efficiency": st.mean(float(r["path_efficiency"]) for r in succ) if succ else float("nan"),
        "action_change": st.mean(float(r["action_change_per_decision"]) for r in rows),
    }


def line_chart(runs, key, title, ylabel, fname, scale=1.0, xlim=None):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for name, meta in RUNS.items():
        d = runs.get(name)
        if not d or key not in d:
            continue
        steps, vals, _ = d[key]
        ax.plot(steps, [v * scale for v in vals], color=meta["color"], lw=2, marker="o", ms=2.5, label=meta["label"])
    ax.set_title(title)
    ax.set_xlabel("Step training (trainer steps)")
    ax.set_ylabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def time_chart(runs):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for name, meta in RUNS.items():
        d = runs.get(name)
        if not d or "reward" not in d:
            continue
        steps, vals, walls = d["reward"]
        t0 = walls[0] - (walls[1] - walls[0]) if len(walls) > 1 else walls[0]  # first summary comes one interval after start
        ax.plot([(w - t0) / 60 for w in walls], vals, color=meta["color"], lw=2, label=meta["label"])
    ax.set_title("Cumulative Reward terhadap waktu nyata")
    ax.set_xlabel("Menit sejak training mulai (perkiraan)")
    ax.set_ylabel("Mean cumulative reward")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik_reward_vs_waktu.png"))
    plt.close(fig)


def eval_chart(evals, fname="grafik_evaluasi.png", scenario="target diam"):
    names = [n for n in RUNS if evals.get(n)]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=120)
    ax = axes[0]
    width = 0.35
    cats = ["Success", "Fall", "Timeout"]
    for i, n in enumerate(names):
        s = evals[n]["summary"]
        vals = [s["success_rate"], s["fall_rate"], s["timeout_rate"]]
        xs = [c + (i - (len(names) - 1) / 2) * width for c in range(len(cats))]
        bars = ax.bar(xs, vals, width, color=RUNS[n]["color"], label=RUNS[n]["label"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% episode")
    ax.set_title(f"Inference Only, {evals[names[0]]['summary']['episodes']} episode\n{scenario}", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    data = [[int(r["steps"]) for r in evals[n]["rows"] if r["outcome"] == "Success"] for n in names]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels([RUNS[n]["label"] for n in names])
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(RUNS[n]["color"])
        patch.set_alpha(0.6)
    ax.set_ylabel("Physics step sampai target")
    ax.set_title(f"Step sampai target (episode sukses)\n{scenario}", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float) and v != v:
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {n: load_run(m["id"]) for n, m in RUNS.items()}
    evals, moving = {}, {}
    for n in RUNS:
        for store, name in ((evals, n), (moving, f"{n}_moving")):
            rows = load_eval(name)
            if rows:
                store[n] = {"rows": rows, "summary": summarize_eval(rows)}

    line_chart(runs, "reward", "Environment / Cumulative Reward", "Mean cumulative reward", "grafik_cumulative_reward.png")
    line_chart(runs, "reward", "Cumulative Reward - 150k step pertama", "Mean cumulative reward",
               "grafik_cumulative_reward_awal.png", xlim=(0, 150000))
    line_chart(runs, "success", "Success Rate saat training", "% episode sukses", "grafik_success_rate.png", scale=100)
    line_chart(runs, "fall", "Fall Rate saat training", "% episode jatuh", "grafik_fall_rate.png", scale=100)
    line_chart(runs, "steps_to_target", "Physics step sampai target (episode sukses)", "step", "grafik_steps_to_target.png")
    line_chart(runs, "length", "Environment / Episode Length (keputusan per episode)", "decisions", "grafik_episode_length.png")
    line_chart(runs, "entropy", "Policy / Entropy", "entropy", "grafik_entropy.png")
    time_chart(runs)
    eval_chart(evals)
    eval_chart(moving, "grafik_evaluasi_moving.png", "target pindah tiap 30 step")

    rows = []
    for n, meta in RUNS.items():
        d = runs.get(n)
        if not d:
            continue
        last = lambda k: st.mean(d[k][1][-5:]) if k in d else float("nan")  # noqa: E731
        step95, sec95 = first_reach(d["success"], 0.95) if "success" in d else (None, None)
        step09, sec09 = first_reach(d["reward"], 0.9) if "reward" in d else (None, None)
        ev = evals.get(n, {}).get("summary", {})
        mv = moving.get(n, {}).get("summary", {})
        rows.append({
            "run": n, "label": meta["label"], "decision_period": meta["dp"],
            "train_minutes": d["total_seconds"] / 60 if d["total_seconds"] else float("nan"),
            "final_reward": last("reward"),
            "final_success": 100 * last("success"),
            "final_fall": 100 * last("fall"),
            "final_steps_to_target": last("steps_to_target"),
            "final_episode_length": last("length"),
            "step_success95": step95, "min_success95": sec95 / 60 if sec95 is not None else None,
            "step_reward09": step09,
            **{f"eval_{k}": v for k, v in ev.items()},
            **{f"moving_{k}": v for k, v in mv.items()},
        })

    with open(os.path.join(OUT, "ringkasan_training.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    md = ["# Ringkasan Perbandingan Training A vs B", "",
          "Dihasilkan otomatis oleh `tools/analyze.py`.", "",
          "## Training (TensorBoard, rata-rata 5 summary terakhir)", "",
          "| Metrik | " + " | ".join(r["label"] for r in rows) + " |",
          "|---|" + "---|" * len(rows)]

    def add(name, key, nd=1):
        md.append(f"| {name} | " + " | ".join(fmt(r.get(key), nd) for r in rows) + " |")

    add("Waktu training total (menit)", "train_minutes")
    add("Cumulative reward akhir", "final_reward", 3)
    add("Success rate akhir (%)", "final_success")
    add("Fall rate akhir (%)", "final_fall")
    add("Physics step ke target", "final_steps_to_target")
    add("Episode Length (keputusan)", "final_episode_length")
    add("Step pertama success rate >= 95%", "step_success95", 0)
    add("Menit sampai success rate >= 95% (perkiraan)", "min_success95")
    add("Step pertama reward >= 0.9", "step_reward09", 0)

    if evals:
        md += ["", "## Evaluasi Inference Only (skenario seed sama untuk kedua model)", "",
               "| Metrik | " + " | ".join(r["label"] for r in rows) + " |",
               "|---|" + "---|" * len(rows)]
        add("Jumlah episode", "eval_episodes", 0)
        add("Success rate (%)", "eval_success_rate")
        add("Fall rate (%)", "eval_fall_rate")
        add("Timeout rate (%)", "eval_timeout_rate")
        add("Mean reward per episode", "eval_mean_reward", 3)
        add("Physics step ke target (rata-rata)", "eval_steps_to_target")
        add("Physics step ke target (std)", "eval_steps_to_target_sd")
        add("Path efficiency (jarak lurus / jarak tempuh)", "eval_path_efficiency", 3)
        add("Perubahan aksi per keputusan (|da|)", "eval_action_change", 3)

    if moving:
        md += ["", "## Evaluasi Moving Target (target pindah acak tiap 30 physics step)", "",
               "| Metrik | " + " | ".join(r["label"] for r in rows) + " |",
               "|---|" + "---|" * len(rows)]
        add("Jumlah episode", "moving_episodes", 0)
        add("Success rate (%)", "moving_success_rate")
        add("Fall rate (%)", "moving_fall_rate")
        add("Timeout rate (%)", "moving_timeout_rate")
        add("Mean reward per episode", "moving_mean_reward", 3)
        add("Physics step ke target (rata-rata)", "moving_steps_to_target")
        add("Perubahan aksi per keputusan (|da|)", "moving_action_change", 3)

    md += ["", "## Grafik", ""]
    for png in ["grafik_cumulative_reward.png", "grafik_cumulative_reward_awal.png", "grafik_success_rate.png",
                "grafik_fall_rate.png", "grafik_steps_to_target.png", "grafik_episode_length.png",
                "grafik_entropy.png", "grafik_reward_vs_waktu.png", "grafik_evaluasi.png", "grafik_evaluasi_moving.png"]:
        if os.path.exists(os.path.join(OUT, png)):
            md.append(f"![{png}]({png})")
    open(os.path.join(OUT, "ringkasan.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
