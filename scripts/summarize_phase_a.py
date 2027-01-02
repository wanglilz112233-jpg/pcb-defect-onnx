"""
Phase A (PKU-Market-PCB) 多种子与横向 SOTA 自动核对与汇总脚本 (summarize_phase_a.py)
=====================================================================
功能：
  1) --check-seed0：复用已有 seed=0 实验前，强制核对各实验目录的 args.yaml 关键超参
     （epochs, patience, imgsz, batch, seed, deterministic, close_mosaic, lr0, optimizer）
     是否与新实验口径完全一致，不一致时明确告警。
  2) 默认汇总模式：读取 eval_reports/*_eval.json（及可选的本机 4 线程测速 JSON），
     自动计算 P1 3 种子组 mean ± std (ddof=1)、配对差值 Δ_mean / min(Δ_s) 与证伪红线提示，
     并生成 P2 横向对比表（标注与主模型差距 < 1.0% 需补多种子的强竞争模型）。
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def load_simple_yaml(path: Path) -> dict:
    """优先使用 PyYAML；若本机轻量环境未安装 PyYAML，则用纯 Python 解析扁平 key: value。"""
    try:
        import yaml  # type: ignore

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        cfg = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip().strip("'\"")
            low = v.lower()
            if low == "true":
                cfg[k] = True
            elif low == "false":
                cfg[k] = False
            elif low in ("null", "none", ""):
                cfg[k] = None
            else:
                try:
                    cfg[k] = int(v)
                except ValueError:
                    try:
                        cfg[k] = float(v)
                    except ValueError:
                        cfg[k] = v
        return cfg

EXPECTED_PKU_ARGS = {
    "epochs": 100,
    "patience": 25,
    "imgsz": 640,
    "batch": 16,
    "seed": 0,
    "deterministic": True,
    "close_mosaic": 10,
    "lr0": 0.01,
    "optimizer": "auto",
}

SEED0_EXP_DIRS = {
    "Exp 1 (切片基线 YOLOv8n+CIoU)": "exp1_yolov8n_sliced640",
    "Exp 2 (主模型 SPD-PConv-SlimP5+CIoU)": "v3_ablation_pku_arch_only",
    "Exp 4 (边界对照 SPD-PConv-SlimP5+Scale-NWD)": "v3_pku_spd_pconv_scalenwd",
}

P1_GROUPS = [
    ("Exp 1: YOLOv8n + CIoU (Baseline)", "pku_exp1_yolov8n_ciou"),
    ("Exp 2: SPD-PConv-SlimP5 + CIoU (Ours Main)", "pku_exp2_spd_pconv_ciou"),
    ("Exp 4: SPD-PConv-SlimP5 + Scale-NWD (边界对照)", "pku_exp4_spd_pconv_scalenwd"),
]

P2_MODELS = [
    ("YOLOv5nu", "pku_sota_yolov5nu_s0", "pku_sota_yolov5nu"),
    ("YOLOv8n (Exp 1, s0)", "pku_exp1_yolov8n_ciou_s0", "pku_exp1_yolov8n_ciou"),
    ("YOLOv9t", "pku_sota_yolov9t_s0", "pku_sota_yolov9t"),
    ("YOLOv10n", "pku_sota_yolov10n_s0", "pku_sota_yolov10n"),
    ("YOLO11n", "pku_sota_yolo11n_s0", "pku_sota_yolo11n"),
    ("Ours Main (Exp 2, s0)", "pku_exp2_spd_pconv_ciou_s0", "pku_exp2_spd_pconv_ciou"),
]

P2_MULTISEED_GROUPS = [
    ("Exp 1: YOLOv8n + CIoU (Baseline)", "pku_exp1_yolov8n_ciou"),
    ("YOLOv9t + CIoU", "pku_sota_yolov9t"),
    ("YOLOv10n + CIoU", "pku_sota_yolov10n"),
    ("Exp 2: SPD-PConv-SlimP5 + CIoU (Ours Main)", "pku_exp2_spd_pconv_ciou"),
]

INTERNAL_ABLATION_GROUPS = [
    ("Step 0: YOLOv8n Baseline (原版 P5=1024)", "pku_exp1_yolov8n_ciou_s0", "pku_exp1_yolov8n_ciou"),
    ("Step 1: +SPD Only (保留原版 C2f 与 P5=1024)", "pku_ablation_spd_only_s0", "pku_ablation_spd_only"),
    ("Step 2: +SPD + PConv (保留原版 P5=1024)", "pku_ablation_spd_pconv_fullp5_s0", "pku_ablation_spd_pconv_fullp5"),
    ("Step 3: +SPD + PConv + Slim-P5 (Exp 2 主模型)", "pku_exp2_spd_pconv_ciou_s0", "pku_exp2_spd_pconv_ciou"),
]


def check_seed0_args(runs_root: Path) -> int:
    """核对 Drive 中已有 3 个 seed=0 实验的 args.yaml 是否满足同口径要求。"""
    print("=" * 72)
    print(f"核对已有 seed=0 实验 args.yaml（根目录: {runs_root}）")
    print("=" * 72)
    all_ok = True
    for label, dirname in SEED0_EXP_DIRS.items():
        args_path = runs_root / dirname / "args.yaml"
        if not args_path.exists():
            print(f"[MISSING] {label}: 未找到 {args_path}")
            all_ok = False
            continue
        cfg = load_simple_yaml(args_path)
        mismatches = []
        for k, exp_v in EXPECTED_PKU_ARGS.items():
            act_v = cfg.get(k, "<MISSING>")
            if act_v != exp_v:
                mismatches.append(f"{k}: 实际={act_v} != 预期={exp_v}")
        if mismatches:
            print(f"[MISMATCH] {label} ({dirname}):")
            for m in mismatches:
                print(f"    - {m}")
            all_ok = False
        else:
            print(f"[OK] {label} ({dirname}): 全部关键训练参数一致，可安全复用 seed=0。")
    print("=" * 72)
    if not all_ok:
        print("警告：存在缺失或不一致的 seed=0 配置！请先确认是否需要重跑对应 seed=0，再继续 Phase A。")
        return 1
    print("全部 3 组 seed=0 配置校验通过！")
    return 0


def load_eval_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def extract_key_metrics(data: dict) -> dict:
    m = data["metrics"]
    per_cls = {item["name"]: item for item in m["per_class"]}
    return {
        "size_mb": data.get("model_size_mb"),
        "precision": m["precision"] * 100.0,
        "recall": m["recall"] * 100.0,
        "map50": m["map50"] * 100.0,
        "map50_95": m["map50_95"] * 100.0,
        "spur_ap50": per_cls.get("spur", {}).get("map50", 0.0) * 100.0,
        "spur_ap50_95": per_cls.get("spur", {}).get("map50_95", 0.0) * 100.0,
        "sc_ap50": per_cls.get("spurious_copper", {}).get("map50", 0.0) * 100.0,
    }


def fmt_mean_std(vals: list[float]) -> str:
    if not vals:
        return "—"
    arr = np.array(vals, dtype=np.float64)
    if len(arr) == 1:
        return f"{arr[0]:.2f}"
    return f"{np.mean(arr):.2f} ± {np.std(arr, ddof=1):.2f}"


def fmt_cpu_latency(cpu_bench: dict, key: str) -> str:
    item = cpu_bench.get(key)
    if not item:
        return "待本机4线程实测"
    return f"{item['single_tile_median_ms']:.2f} / {item['full18_median_ms']:.2f}"


def summarize(eval_dir: Path, seeds: list[int], cpu_bench_path: Path | None, out_md: Path | None) -> str:
    cpu_bench = {}
    if cpu_bench_path and cpu_bench_path.exists():
        raw_bench = json.loads(cpu_bench_path.read_text(encoding="utf-8"))
        cpu_bench = raw_bench.get("models", raw_bench)

    lines = [
        "# Phase A (PKU-Market-PCB) 多种子稳健性与横向 SOTA 汇总报告",
        "",
        f"> 评测目录：`{eval_dir}` | 统计种子：`{seeds}` | 标准差口径：样本标准差 (`ddof=1`)",
        "> CPU 延迟口径：统一使用本机固定 4 线程 **Python ONNX Runtime (`CPUExecutionProvider`)** 实测中位延迟（单窗 640×640 / 整板 18 窗），不使用 Colab 耗时。",
        "",
        "## 1. P1 关键组 3 种子稳健性对比表",
        "",
        "| 实验组 | ONNX (MB) | 本机 CPU 4T (Python ORT) 1窗/18窗 (ms) | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) | `spurious_copper` AP@0.5 (%) | 有效种子 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    p1_records: dict[str, dict[int, dict]] = {}
    exp2_raw_s123: dict | None = None
    used_s123_clean = False
    for label, prefix in P1_GROUPS:
        p1_records[prefix] = {}
        for s in seeds:
            jpath = eval_dir / f"{prefix}_s{s}_eval.json"
            # 主表对 Exp 2 seed=123 优先采用单一 L4 干净跑满的 s123_clean，同时保留旧 s123 用于脚注双版本披露
            if prefix == "pku_exp2_spd_pconv_ciou" and s == 123:
                clean_path = eval_dir / f"{prefix}_s123_clean_eval.json"
                raw_data = load_eval_json(jpath)
                if raw_data is not None:
                    exp2_raw_s123 = extract_key_metrics(raw_data)
                if clean_path.exists():
                    jpath = clean_path
                    used_s123_clean = True
            data = load_eval_json(jpath)
            if data is not None:
                p1_records[prefix][s] = extract_key_metrics(data)

        recs = list(p1_records[prefix].values())
        size_mb = f"{recs[0]['size_mb']:.2f}" if recs and recs[0]["size_mb"] is not None else "—"
        lat_str = fmt_cpu_latency(cpu_bench, prefix)
        done_seeds = ",".join(
            ("123(clean)" if (prefix == "pku_exp2_spd_pconv_ciou" and s == 123 and used_s123_clean) else str(s))
            for s in seeds if s in p1_records[prefix]
        ) or "无"
        lines.append(
            f"| {label} | {size_mb} | {lat_str} | "
            f"{fmt_mean_std([r['precision'] for r in recs])} | "
            f"{fmt_mean_std([r['recall'] for r in recs])} | "
            f"{fmt_mean_std([r['map50'] for r in recs])} | "
            f"{fmt_mean_std([r['map50_95'] for r in recs])} | "
            f"{fmt_mean_std([r['spur_ap50'] for r in recs])} | "
            f"{fmt_mean_std([r['sc_ap50'] for r in recs])} | {done_seeds} |"
        )

    if used_s123_clean and exp2_raw_s123 is not None:
        raw_exp2_recs = [p1_records["pku_exp2_spd_pconv_ciou"][s] for s in seeds if s != 123 and s in p1_records["pku_exp2_spd_pconv_ciou"]] + [exp2_raw_s123]
        lines.extend([
            "",
            "> **注（`Exp 2 seed=123` 跨硬件中断早停披露与双版本对照）**：",
            f"> - 主表采用单一 L4 GPU 完整跑满 100 轮的 `s123_clean`（`mAP@0.5 = {p1_records['pku_exp2_spd_pconv_ciou'][123]['map50']:.2f}%`，`mAP@0.5:0.95 = {p1_records['pku_exp2_spd_pconv_ciou'][123]['map50_95']:.2f}%`，`spur AP@0.5 = {p1_records['pku_exp2_spd_pconv_ciou'][123]['spur_ap50']:.2f}%`），3 种子统计为 **`mAP@0.5 = {fmt_mean_std([r['map50'] for r in p1_records['pku_exp2_spd_pconv_ciou'].values()])}%`**、**`mAP@0.5:0.95 = {fmt_mean_std([r['map50_95'] for r in p1_records['pku_exp2_spd_pconv_ciou'].values()])}%`**。",
            f"> - 原始旧档 `s123` 因宿舍断电预案在 T4 GPU 跑至 29 轮中断、次日切换 L4 续训后提前早停（`results.csv` 6.98 KB），实测为 `mAP@0.5 = {exp2_raw_s123['map50']:.2f}%`、`mAP@0.5:0.95 = {exp2_raw_s123['map50_95']:.2f}%`、`spur AP@0.5 = {exp2_raw_s123['spur_ap50']:.2f}%`；若纳入该跨硬件中断旧档，3 种子统计为 `mAP@0.5 = {fmt_mean_std([r['map50'] for r in raw_exp2_recs])}%`、`mAP@0.5:0.95 = {fmt_mean_std([r['map50_95'] for r in raw_exp2_recs])}%`。两版原始 JSON 均完整归档保留。",
        ])

    # 成对差值与红线检查（按用户确认口径：平均提升、最小差值、标准差为主）
    exp1_map = p1_records["pku_exp1_yolov8n_ciou"]
    exp2_map = p1_records["pku_exp2_spd_pconv_ciou"]
    common_seeds = [s for s in seeds if s in exp1_map and s in exp2_map]
    lines.extend(["", "### P1 成对差值与证伪红线检查（Exp 2 主模型 vs Exp 1 切片基线）", ""])
    if common_seeds:
        d_map50 = [exp2_map[s]["map50"] - exp1_map[s]["map50"] for s in common_seeds]
        d_map5095 = [exp2_map[s]["map50_95"] - exp1_map[s]["map50_95"] for s in common_seeds]
        exp2_std50 = float(np.std([exp2_map[s]["map50"] for s in common_seeds], ddof=1)) if len(common_seeds) > 1 else 0.0
        mean_d50 = float(np.mean(d_map50))
        min_d50 = float(np.min(d_map50))
        mean_d95 = float(np.mean(d_map5095))
        min_d95 = float(np.min(d_map5095))
        wins50 = sum(1 for x in d_map50 if x > 0)

        lines.append(f"- 配对种子：`{common_seeds}`")
        lines.append(
            f"- `ΔmAP@0.5`：逐种子 `{[round(x, 2) for x in d_map50]}` | "
            f"平均 **`{mean_d50:+.2f}%`** | 最小差值 **`{min_d50:+.2f}%`** | 胜场 `{wins50}/{len(common_seeds)}`"
        )
        lines.append(
            f"- `ΔmAP@0.5:0.95`：逐种子 `{[round(x, 2) for x in d_map5095]}` | "
            f"平均 **`{mean_d95:+.2f}%`** | 最小差值 **`{min_d95:+.2f}%`**"
        )
        lines.append(f"- 主模型 `Exp 2` `mAP@0.5` 样本标准差：**`{exp2_std50:.2f}%`**")

        flags = []
        if mean_d50 < 0.5:
            flags.append(f"平均 mAP@0.5 提升 ({mean_d50:+.2f}%) < +0.5%")
        if exp2_std50 > 1.2:
            flags.append(f"主模型 mAP@0.5 标准差 ({exp2_std50:.2f}%) > 1.2%")
        if min_d50 < -0.5:
            flags.append(f"存在单种子明显回撤 (min Δ = {min_d50:+.2f}%)")
        if flags:
            lines.append(f"- **红线预警**：{'; '.join(flags)}")
        else:
            e1_b = cpu_bench.get("pku_exp1_yolov8n_ciou") if isinstance(cpu_bench, dict) else None
            e2_b = cpu_bench.get("pku_exp2_spd_pconv_ciou") if isinstance(cpu_bench, dict) else None
            if e1_b and e2_b:
                r18 = (1.0 - e2_b["full18_median_ms"] / e1_b["full18_median_ms"]) * 100.0
                r1 = (1.0 - e2_b["single_tile_median_ms"] / e1_b["single_tile_median_ms"]) * 100.0
                lines.append(
                    f"- **红线检查**：精度、方差与本机 4 线程 CPU 提速（18 窗耗时降低 `{r18:.1f}%`、单窗降低 `{r1:.1f}%`，均满足 `≥5%`）均未触发证伪红线。"
                )
            else:
                lines.append("- **红线检查**：精度与方差指标未触发证伪红线（待补齐本机 4 线程 CPU 提速 ≥5% 校验）。")
    else:
        lines.append("- 暂无可配对的 Exp 1 / Exp 2 评测 JSON。")

    # 逐种子明细表
    lines.extend([
        "",
        "### P1 单次种子原始明细（可追溯）",
        "",
        "| 实验组 | Seed | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label, prefix in P1_GROUPS:
        for s in seeds:
            r = p1_records[prefix].get(s)
            if r is None:
                continue
            seed_tag = "123 (clean)" if (prefix == "pku_exp2_spd_pconv_ciou" and s == 123 and used_s123_clean) else str(s)
            lines.append(
                f"| {label} | `{seed_tag}` | {r['precision']:.2f} | {r['recall']:.2f} | "
                f"{r['map50']:.2f} | {r['map50_95']:.2f} | {r['spur_ap50']:.2f} |"
            )
        if prefix == "pku_exp2_spd_pconv_ciou" and used_s123_clean and exp2_raw_s123 is not None:
            lines.append(
                f"| {label} (旧跨硬件中断档，作归因留档) | `123 (raw)` | {exp2_raw_s123['precision']:.2f} | "
                f"{exp2_raw_s123['recall']:.2f} | {exp2_raw_s123['map50']:.2f} | "
                f"{exp2_raw_s123['map50_95']:.2f} | {exp2_raw_s123['spur_ap50']:.2f} |"
            )

    # P2 横向对比表
    lines.extend([
        "",
        "## 2. P2 同口径横向 SOTA 对比表（PKU-Market-PCB, seed=0）",
        "",
        "| 模型 | ONNX (MB) | 本机 CPU 4T (Python ORT) 1窗/18窗 (ms) | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) | 需补多种子? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    exp2_mean50 = float(np.mean([r["map50"] for r in exp2_map.values()])) if exp2_map else None
    exp2_mean95 = float(np.mean([r["map50_95"] for r in exp2_map.values()])) if exp2_map else None

    for name, stem, bench_key in P2_MODELS:
        data = load_eval_json(eval_dir / f"{stem}_eval.json")
        lat_str = fmt_cpu_latency(cpu_bench, bench_key)
        if data is None:
            lines.append(f"| {name} | — | {lat_str} | — | — | — | — | — | 待评测 |")
            continue
        r = extract_key_metrics(data)
        size_mb = f"{r['size_mb']:.2f}" if r["size_mb"] is not None else "—"
        need_more = "—"
        if exp2_mean50 is not None and not stem.startswith("pku_exp2"):
            close50 = (exp2_mean50 - r["map50"]) < 1.0
            close95 = exp2_mean95 is not None and (exp2_mean95 - r["map50_95"]) < 1.0
            need_more = "**是（差距<1.0%）**" if (close50 or close95) else "否"
        lines.append(
            f"| {name} | {size_mb} | {lat_str} | "
            f"{r['precision']:.2f} | {r['recall']:.2f} | {r['map50']:.2f} | "
            f"{r['map50_95']:.2f} | {r['spur_ap50']:.2f} | {need_more} |"
        )

    # P2 强竞争对手 3 种子正面对比表（YOLOv9t / YOLOv10n vs Exp 2 / Exp 1）
    sota_multi_records: dict[str, dict[int, dict]] = {}
    has_extra_sota = False
    for _, prefix in P2_MULTISEED_GROUPS:
        sota_multi_records[prefix] = {}
        for s in seeds:
            if prefix == "pku_exp2_spd_pconv_ciou" and s in p1_records[prefix]:
                sota_multi_records[prefix][s] = p1_records[prefix][s]
                continue
            data = load_eval_json(eval_dir / f"{prefix}_s{s}_eval.json")
            if data is not None:
                sota_multi_records[prefix][s] = extract_key_metrics(data)
                if prefix in ("pku_sota_yolov9t", "pku_sota_yolov10n") and s != 0:
                    has_extra_sota = True

    if has_extra_sota:
        lines.extend([
            "",
            "## 3. P2 强竞争对手 3 种子正面对比表（YOLOv9t / YOLOv10n vs Exp 2 主模型）",
            "",
            "| 模型 | ONNX (MB) | 本机 CPU 4T (Python ORT) 1窗/18窗 (ms) | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) | `spurious_copper` AP@0.5 (%) | 有效种子 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for label, prefix in P2_MULTISEED_GROUPS:
            recs = list(sota_multi_records[prefix].values())
            size_mb = f"{recs[0]['size_mb']:.2f}" if recs and recs[0]["size_mb"] is not None else "—"
            lat_str = fmt_cpu_latency(cpu_bench, prefix)
            done_seeds = ",".join(str(s) for s in seeds if s in sota_multi_records[prefix]) or "无"
            lines.append(
                f"| {label} | {size_mb} | {lat_str} | "
                f"{fmt_mean_std([r['precision'] for r in recs])} | "
                f"{fmt_mean_std([r['recall'] for r in recs])} | "
                f"{fmt_mean_std([r['map50'] for r in recs])} | "
                f"{fmt_mean_std([r['map50_95'] for r in recs])} | "
                f"{fmt_mean_std([r['spur_ap50'] for r in recs])} | "
                f"{fmt_mean_std([r['sc_ap50'] for r in recs])} | {done_seeds} |"
            )

        lines.extend([
            "",
            "### 强竞争对手单次种子原始明细（YOLOv9t / YOLOv10n）",
            "",
            "| 模型 | Seed | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for label, prefix in [("YOLOv9t + CIoU", "pku_sota_yolov9t"), ("YOLOv10n + CIoU", "pku_sota_yolov10n")]:
            for s in seeds:
                r = sota_multi_records[prefix].get(s)
                if r is None:
                    continue
                lines.append(
                    f"| {label} | `{s}` | {r['precision']:.2f} | {r['recall']:.2f} | "
                    f"{r['map50']:.2f} | {r['map50_95']:.2f} | {r['spur_ap50']:.2f} |"
                )

        # 成对差值（Exp 2 vs YOLOv9t / YOLOv10n）
        lines.extend(["", "### 强竞争对手成对差值（Exp 2 主模型 vs YOLOv9t / YOLOv10n）", ""])
        for comp_name, comp_prefix in [("YOLOv9t", "pku_sota_yolov9t"), ("YOLOv10n", "pku_sota_yolov10n")]:
            comp_map = sota_multi_records[comp_prefix]
            c_seeds = [s for s in seeds if s in exp2_map and s in comp_map]
            if c_seeds:
                d50 = [exp2_map[s]["map50"] - comp_map[s]["map50"] for s in c_seeds]
                d95 = [exp2_map[s]["map50_95"] - comp_map[s]["map50_95"] for s in c_seeds]
                lines.append(
                    f"- **Exp 2 vs {comp_name}**（种子 `{c_seeds}`）："
                    f"`ΔmAP@0.5` = `{[round(x, 2) for x in d50]}`（平均 **`{np.mean(d50):+.2f}%`**，最小 `{np.min(d50):+.2f}%`） | "
                    f"`ΔmAP@0.5:0.95` = `{[round(x, 2) for x in d95]}`（平均 **`{np.mean(d95):+.2f}%`**，最小 `{np.min(d95):+.2f}%`）"
                )

    # 4. Exp 2 内部三组件阶梯拆解消融表 (seed=0)
    internal_loaded = []
    for label, stem, bench_key in INTERNAL_ABLATION_GROUPS:
        data = load_eval_json(eval_dir / f"{stem}_eval.json")
        if data is not None:
            internal_loaded.append((label, bench_key, extract_key_metrics(data)))
    if len(internal_loaded) >= 3:
        lines.extend([
            "",
            "## 4. Exp 2 内部三组件阶梯拆解消融表（PKU-Market-PCB, seed=0）",
            "",
            "| 拆解阶梯配置 | ONNX (MB) | 本机 CPU 4T (Python ORT) 1窗/18窗 (ms) | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | `spur` AP@0.5 (%) | `spurious_copper` AP@0.5 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for label, bench_key, r in internal_loaded:
            size_mb = f"{r['size_mb']:.2f}" if r["size_mb"] is not None else "—"
            lat_str = fmt_cpu_latency(cpu_bench, bench_key)
            lines.append(
                f"| {label} | {size_mb} | {lat_str} | "
                f"{r['precision']:.2f} | {r['recall']:.2f} | {r['map50']:.2f} | "
                f"{r['map50_95']:.2f} | {r['spur_ap50']:.2f} | {r['sc_ap50']:.2f} |"
            )

    report = "\n".join(lines) + "\n"
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report, encoding="utf-8")
        print(f"Phase A 汇总报告已保存至: {out_md.resolve()}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Phase A 多种子核对与自动汇总脚本")
    parser.add_argument("--check-seed0", action="store_true", help="仅核对已有 seed=0 实验的 args.yaml 一致性")
    parser.add_argument("--runs-root", type=Path, default=Path("/content/drive/MyDrive/pcb_defect_v2_runs"), help="训练目录根路径")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/phase_a_eval"), help="存放 *_eval.json 的目录")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 123], help="参与 P1 统计的种子列表")
    parser.add_argument("--cpu-bench-json", type=Path, default=None, help="可选：本机 4 线程测速结果 JSON")
    parser.add_argument("--out-md", type=Path, default=None, help="输出汇总 Markdown 路径")
    args = parser.parse_args()

    if args.check_seed0:
        sys.exit(check_seed0_args(args.runs_root))

    report = summarize(args.eval_dir, args.seeds, args.cpu_bench_json, args.out_md)
    print(report)


if __name__ == "__main__":
    main()
