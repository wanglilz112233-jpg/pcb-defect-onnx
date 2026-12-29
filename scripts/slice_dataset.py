"""
训练数据集离线滑窗切片脚本 (slice_dataset.py)
=====================================================================
大白话用途（配套 SAHI 原生小切片重训）：
  在 infer_sliced_onnx.py 的对照实验里我们发现：
  直接拿“整图训练出来的模型”去测 640×640 原生小切片，会因为【训练-推理尺度失配】产生大量误报。
  如果你想在下次开启云端 GPU（AutoDL）时，训练出一个专门针对 640×640 原生分辨率细小毛刺(spur)
  与鼠咬(mouse_bite)的高精度切片模型，就需要先把训练/验证集也切成同样大小的图块！

本脚本自动完成 3 件关键工程细节：
  1) 滑窗切图 + 标签坐标重算：把原图 YOLO 归一化框 [cls, cx, cy, w, h] 精确重算为每个子图块内的归一化坐标；
  2) 边缘残缺框过滤 (--min-area-ratio 0.35)：如果某个缺陷框刚好被切片边缘削掉一大半（只剩不到 35% 面积），
     在当前切片里就丢弃该残缺标签（它会在相邻重叠切片里被完整保留），防止脏标签误导模型；
  3) 纯背景负样本控比采样 (--neg-ratio 0.15)：一张 PCB 大图切开后，绝大多数子块没有缺陷。
     如果不保留负样本，模型推理时看到正常铜线也会乱画框；如果全保留，训练太慢且正负样本失衡。
     默认保留 15% 纯背景铜线子块作为负样本，专门压制正常走线误报！

运行示例：
  python scripts/slice_dataset.py --src datasets/pcb --dst datasets/pcb_sliced --tile-size 640 --overlap 0.25
  python scripts/train.py --dataset-dir datasets/pcb_sliced --epochs 100 --imgsz 640 --name yolov8n_pcb_sliced
"""

import argparse
from pathlib import Path
import random
import shutil

import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def generate_windows(img_w: int, img_h: int, tile_w: int, tile_h: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """生成覆盖全图的滑动窗口 [(x1, y1, x2, y2), ...]。"""
    tw = min(tile_w, img_w)
    th = min(tile_h, img_h)
    sx = max(1, int(round(tw * (1.0 - overlap))))
    sy = max(1, int(round(th * (1.0 - overlap))))

    xs = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += sx

    ys = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += sy

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    return [(vx, vy, vx + tw, vy + th) for vy in ys for vx in xs]


def load_yolo_boxes_px(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    """读取原图 YOLO txt 标签并转为像素级 [cls_id, x1, y1, x2, y2]。"""
    if not label_path.exists():
        return []
    boxes = []
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        w_px, h_px = bw * img_w, bh * img_h
        x1 = cx * img_w - w_px / 2.0
        y1 = cy * img_h - h_px / 2.0
        x2 = x1 + w_px
        y2 = y1 + h_px
        boxes.append((cid, x1, y1, x2, y2))
    return boxes


def slice_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    tile_size: int,
    overlap: float,
    min_area_ratio: float,
    neg_ratio: float,
    rng: random.Random,
) -> tuple[int, int, int]:
    """对单个数据集划分 (train 或 val) 执行滑窗切块。返回：(有缺陷子图数, 纯背景子图数, 总标注框数)。"""
    img_dir = src_root / "images" / split
    lbl_dir = src_root / "labels" / split
    out_img_dir = dst_root / "images" / split
    out_lbl_dir = dst_root / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    pos_tiles = 0
    neg_candidates: list[tuple[Path, tuple[int, int, int, int], str]] = []
    total_boxes = 0

    images = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_yolo_boxes_px(lbl_dir / f"{img_path.stem}.txt", w, h)
        windows = generate_windows(w, h, tile_size, tile_size, overlap)

        for idx, (wx1, wy1, wx2, wy2) in enumerate(windows):
            tw, th = wx2 - wx1, wy2 - wy1
            tile_lines: list[str] = []

            for (cid, bx1, by1, bx2, by2) in gt_boxes:
                orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                if orig_area <= 1.0:
                    continue
                ix1, iy1 = max( float(wx1), bx1 ), max( float(wy1), by1 )
                ix2, iy2 = min( float(wx2), bx2 ), min( float(wy2), by2 )
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter_area = iw * ih

                # 过滤被切片边界削得太碎的残缺标签
                if inter_area / orig_area < min_area_ratio or iw < 2.0 or ih < 2.0:
                    continue

                # 转为当前子图内的 YOLO 归一化坐标
                local_cx = ((ix1 + ix2) / 2.0 - wx1) / tw
                local_cy = ((iy1 + iy2) / 2.0 - wy1) / th
                local_w = iw / tw
                local_h = ih / th
                tile_lines.append(f"{cid} {local_cx:.6f} {local_cy:.6f} {local_w:.6f} {local_h:.6f}")

            tile_stem = f"{img_path.stem}_t{idx:02d}_{wx1}_{wy1}"
            if tile_lines:
                crop = img[wy1:wy2, wx1:wx2]
                cv2.imwrite(str(out_img_dir / f"{tile_stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_lbl_dir / f"{tile_stem}.txt").write_text("\n".join(tile_lines) + "\n", encoding="utf-8")
                pos_tiles += 1
                total_boxes += len(tile_lines)
            else:
                neg_candidates.append((img_path, (wx1, wy1, wx2, wy2), tile_stem))

    # 按比例随机保留一部分纯背景铜线子图（负样本），压制推理误报
    target_neg = min(len(neg_candidates), max(1, int(round(pos_tiles * neg_ratio)))) if neg_candidates and neg_ratio > 0 else 0
    sampled_negs = rng.sample(neg_candidates, target_neg) if target_neg > 0 else []

    cached_path: Path | None = None
    cached_img = None
    for img_path, (wx1, wy1, wx2, wy2), tile_stem in sorted(sampled_negs, key=lambda x: str(x[0])):
        if img_path != cached_path:
            cached_img = cv2.imread(str(img_path))
            cached_path = img_path
        if cached_img is None:
            continue
        crop = cached_img[wy1:wy2, wx1:wx2]
        cv2.imwrite(str(out_img_dir / f"{tile_stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        # YOLO 规范：空 .txt 表示纯背景负样本
        (out_lbl_dir / f"{tile_stem}.txt").write_text("", encoding="utf-8")

    return pos_tiles, len(sampled_negs), total_boxes


def main():
    parser = argparse.ArgumentParser(description="将 YOLO 格式 PCB 高清大图数据集离线切片为小目标训练子图集")
    parser.add_argument("--src", type=Path, default=Path("datasets/pcb"), help="prepare_data.py 生成的原图数据集目录")
    parser.add_argument("--dst", type=Path, default=Path("datasets/pcb_sliced"), help="切片后数据集输出目录")
    parser.add_argument("--tile-size", type=int, default=640, help="切片边长(默认 640)")
    parser.add_argument("--overlap", type=float, default=0.25, help="相邻切片重叠率(默认 0.25)")
    parser.add_argument("--min-area-ratio", type=float, default=0.35, help="边缘截断框最小保留面积比(默认 0.35)")
    parser.add_argument("--neg-ratio", type=float, default=0.15, help="纯背景负样本占正样本子图的比例(默认 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if not (args.src / "images" / "train").exists():
        raise FileNotFoundError(f"未找到源数据集: {args.src.resolve()}，请先运行 scripts/prepare_data.py")

    if args.dst.exists():
        shutil.rmtree(args.dst)

    rng = random.Random(args.seed)
    print("=" * 62)
    print(f"开始离线切片数据集: {args.src} -> {args.dst}")
    print(f"tile_size={args.tile_size} | overlap={args.overlap} | min_area={args.min_area_ratio} | neg_ratio={args.neg_ratio}")
    print("-" * 62)

    for split in ("train", "val"):
        if not (args.src / "images" / split).exists():
            continue
        pos_cnt, neg_cnt, box_cnt = slice_split(
            args.src, args.dst, split, args.tile_size, args.overlap, args.min_area_ratio, args.neg_ratio, rng
        )
        print(f"[{split:<5}] 正样本子图={pos_cnt:<5} | 背景负样本={neg_cnt:<4} | 有效标注框={box_cnt}")

    print("=" * 62)
    print(f"切片数据集构建完成: {args.dst.resolve()}")
    print("=" * 62)


if __name__ == "__main__":
    main()
