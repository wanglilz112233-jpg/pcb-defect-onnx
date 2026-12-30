"""
DeepPCB (第 2 公开基准数据集) 全自动拉取与 YOLO 格式转换脚本 (prepare_deeppcb.py)
=================================================================================
大白话说明（为什么发 SCI 必须加这个脚本？）：
  几乎所有 SCI 二区/三区审稿人都会问一句：“你的改进方法只在 PKU-Market-PCB 一个数据集上有效，
  还是换一种相机拍的电路板依然有效？”
  DeepPCB 包含 1,500 张 640×640 线阵工业相机二值化图像（官方固定 1,000 张训练 + 500 张测试），
  每张图有 3~12 处微小缺陷，是工业 PCB 缺陷检测论文最经典的“黄金第二数据集”。

本脚本已自动处理 DeepPCB 官方仓库的 3 个经典格式坑：
  1) 官方 trainval.txt / test.txt 里写的是 `20085000.jpg`，但磁盘真实带缺陷图片名叫 `20085000_test.jpg`
     （无缺陷模板图叫 `20085000_temp.jpg`，必须只取 `_test.jpg`，绝不能把无缺陷模板混进去！）；
  2) 官方文档写逗号分隔，实际标注 txt 为空格分隔 `x1 y1 x2 y2 cls_id`，本脚本同时兼容空格与逗号；
  3) 官方类别编号为 1~6 (1-open, 2-short, 3-mousebite, 4-spur, 5-copper, 6-pin-hole)，
     自动减 1 映射为 YOLO 标准 0~5，并按官方 trainval.txt (1000张) / test.txt (500张) 严格划分，
     确保算出来的 mAP 与已发表 SCI 论文 100% 同口径可比！

运行示例（Colab / Linux / Windows 通用）：
  # 一条命令自动从 GitHub 拉取官方 DeepPCB 并转换为 datasets/deeppcb
  python scripts/prepare_deeppcb.py --raw-dir /content/raw_deeppcb --dst /content/datasets/deeppcb --download
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

import cv2

DEEPPCB_CLASSES = [
    "open",       # 官方 1 -> YOLO 0
    "short",      # 官方 2 -> YOLO 1
    "mousebite",  # 官方 3 -> YOLO 2
    "spur",       # 官方 4 -> YOLO 3
    "copper",     # 官方 5 -> YOLO 4
    "pin_hole",   # 官方 6 -> YOLO 5
]

GITHUB_REPO_URL = "https://github.com/tangsanli5201/DeepPCB.git"
GITHUB_ZIP_URLS = [
    "https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master",
    "https://ghfast.top/https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.zip",
]


def download_deeppcb(raw_dir: Path) -> Path:
    """自动克隆或下载解压官方 DeepPCB 仓库，返回包含 PCBData 的根目录。"""
    for cand in [raw_dir / "PCBData", raw_dir / "DeepPCB-master" / "PCBData", raw_dir / "DeepPCB" / "PCBData"]:
        if (cand / "trainval.txt").exists() and (cand / "test.txt").exists():
            print(f"检测到本地已存在 DeepPCB 数据: {cand.resolve()}", flush=True)
            return cand

    raw_dir.mkdir(parents=True, exist_ok=True)
    clone_target = raw_dir / "DeepPCB"

    # 优先用 git clone --depth 1（Colab 上仅需 3~5 秒）
    try:
        print(f"正在通过 git clone --depth 1 拉取官方 DeepPCB -> {clone_target} ...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(clone_target)],
            check=True,
            timeout=180,
        )
        if (clone_target / "PCBData" / "trainval.txt").exists():
            return clone_target / "PCBData"
    except Exception as exc:
        print(f"git clone 未成功 ({exc})，自动切换至 ZIP 归档下载...", flush=True)

    zip_path = raw_dir / "DeepPCB-master.zip"
    last_err = None
    for url in GITHUB_ZIP_URLS:
        try:
            print(f"正在下载: {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                zip_path.write_bytes(resp.read())
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
            pcb_data = raw_dir / "DeepPCB-master" / "PCBData"
            if (pcb_data / "trainval.txt").exists():
                return pcb_data
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"无法自动下载 DeepPCB 数据集: {last_err}")


def resolve_test_image_path(pcb_data_dir: Path, rel_img_str: str) -> Path:
    """
    解析 trainval.txt / test.txt 中的图片路径：
    索引文件里写的是 `group20085/20085/20085000.jpg`，真实磁盘文件是 `20085000_test.jpg`。
    """
    rel_path = Path(rel_img_str)
    direct = pcb_data_dir / rel_path
    if direct.exists():
        return direct

    test_variant = pcb_data_dir / rel_path.parent / f"{rel_path.stem}_test{rel_path.suffix}"
    if test_variant.exists():
        return test_variant

    raise FileNotFoundError(f"找不到 DeepPCB 待测图片: {direct} 或 {test_variant}")


def convert_annotation_to_yolo(ann_path: Path, img_w: int, img_h: int) -> tuple[list[str], list[int]]:
    """
    将 DeepPCB 标注 (`x1 y1 x2 y2 type_1_to_6`) 转为 YOLO 归一化格式 (`cls_0_to_5 cx cy w h`)。
    """
    lines: list[str] = []
    cls_ids: list[int] = []
    if not ann_path.exists():
        return lines, cls_ids

    for raw in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cleaned = raw.replace(",", " ").strip()
        if not cleaned:
            continue
        parts = cleaned.split()
        if len(parts) < 5:
            continue

        x1, y1, x2, y2 = [float(v) for v in parts[:4]]
        raw_type = int(parts[4])
        if not (1 <= raw_type <= 6):
            continue
        cid = raw_type - 1

        x1 = max(0.0, min(x1, float(img_w)))
        x2 = max(0.0, min(x2, float(img_w)))
        y1 = max(0.0, min(y1, float(img_h)))
        y2 = max(0.0, min(y2, float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue

        cx = ((x1 + x2) * 0.5) / img_w
        cy = ((y1 + y2) * 0.5) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        cls_ids.append(cid)

    return lines, cls_ids


def process_split_list(
    pcb_data_dir: Path,
    list_file: Path,
    dst_root: Path,
    split_name: str,
) -> tuple[int, dict[str, int]]:
    """按官方索引列表转换单个划分 (trainval.txt -> train, test.txt -> val)。"""
    out_img_dir = dst_root / "images" / split_name
    out_lbl_dir = dst_root / "labels" / split_name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    cls_stats = {c: 0 for c in DEEPPCB_CLASSES}

    entries = [ln.strip() for ln in list_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    for entry in entries:
        parts = entry.split()
        if len(parts) < 2:
            continue
        img_path = resolve_test_image_path(pcb_data_dir, parts[0])
        ann_path = pcb_data_dir / Path(parts[1])

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        yolo_lines, cids = convert_annotation_to_yolo(ann_path, w, h)

        # 统一保持唯一文件名 (如 20085000_test.jpg 与 20085000_test.txt)
        stem = img_path.stem
        shutil.copy2(img_path, out_img_dir / f"{stem}{img_path.suffix}")
        (out_lbl_dir / f"{stem}.txt").write_text(
            ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
            encoding="utf-8",
        )
        count += 1
        for cid in cids:
            cls_stats[DEEPPCB_CLASSES[cid]] += 1

    return count, cls_stats


def main():
    parser = argparse.ArgumentParser(description="自动下载并转换官方 DeepPCB 数据集为标准 YOLO 格式")
    parser.add_argument("--raw-dir", type=Path, default=Path("/content/raw_deeppcb"), help="原始 DeepPCB 下载缓存目录")
    parser.add_argument("--dst", type=Path, default=Path("datasets/deeppcb"), help="转换后的 YOLO 数据集目录")
    parser.add_argument("--download", action="store_true", help="若本地不存在则自动从 GitHub 拉取官方 DeepPCB")
    args = parser.parse_args()

    if args.download:
        pcb_data_dir = download_deeppcb(args.raw_dir)
    else:
        pcb_data_dir = args.raw_dir / "PCBData" if (args.raw_dir / "PCBData").exists() else args.raw_dir
        if not (pcb_data_dir / "trainval.txt").exists():
            raise FileNotFoundError(
                f"在 {pcb_data_dir} 下未找到 trainval.txt，请加上 --download 自动拉取官方 DeepPCB！"
            )

    if args.dst.exists():
        shutil.rmtree(args.dst)

    train_cnt, train_cls = process_split_list(pcb_data_dir, pcb_data_dir / "trainval.txt", args.dst, "train")
    val_cnt, val_cls = process_split_list(pcb_data_dir, pcb_data_dir / "test.txt", args.dst, "val")

    print("=" * 64)
    print("DeepPCB 官方基准数据集转换完成！(与已发表 SCI 论文 1000/500 划分严格一致)")
    print(f"输出目录   : {args.dst.resolve()}")
    print(f"训练集(trainval): {train_cnt} 张 (640x640)")
    print(f"测试集(test)    : {val_cnt} 张 (640x640)")
    print("-" * 64)
    print(f"{'缺陷类别':<14} | {'训练集实例数':>10} | {'测试集实例数':>10} | {'总计':>8}")
    print("-" * 64)
    for cname in DEEPPCB_CLASSES:
        tr, va = train_cls[cname], val_cls[cname]
        print(f"  {cname:<12} | {tr:>12} | {va:>12} | {tr + va:>8}")
    print("=" * 64)


if __name__ == "__main__":
    main()
