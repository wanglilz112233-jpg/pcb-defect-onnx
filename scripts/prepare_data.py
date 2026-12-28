"""
数据集整理与格式转换脚本 (prepare_data.py)
用途：
  把下载好的 PKU-Market-PCB 原始数据集整理成 YOLOv8 需要的标准目录结构：
    datasets/pcb/
      ├── images/train/   (80% 图片)
      ├── images/val/     (20% 图片)
      ├── labels/train/   (对应的 .txt 标注)
      └── labels/val/     (对应的 .txt 标注)

支持两种常见原始格式：
  1) Pascal VOC 格式（最常见）：图片(.jpg/.png) + 同名标注(.xml)
  2) 已经转好的 YOLO 格式：图片(.jpg/.png) + 同名标注(.txt)

运行示例（在云端 Linux 上）：
  python scripts/prepare_data.py --src /root/autodl-tmp/raw_pcb --dst datasets/pcb --val-ratio 0.2
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# 6 类缺陷名称 -> 类别编号（必须与 configs/pcb.yaml 严格一致）
CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def voc_xml_to_yolo_lines(xml_path: Path) -> list[str]:
    """把一张图的 Pascal VOC (.xml) 标注转成多行 YOLO 格式字符串。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        return []
    img_w = float(size.findtext("width", "0"))
    img_h = float(size.findtext("height", "0"))
    if img_w <= 0 or img_h <= 0:
        return []

    lines: list[str] = []
    for obj in root.findall("object"):
        cls_name = (obj.findtext("name") or "").strip().lower()
        if cls_name not in CLASS_TO_ID:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))

        # 裁剪到合法范围，防止标注越界导致 YOLO 报错
        xmin = max(0.0, min(xmin, img_w))
        xmax = max(0.0, min(xmax, img_w))
        ymin = max(0.0, min(ymin, img_h))
        ymax = max(0.0, min(ymax, img_h))
        if xmax <= xmin or ymax <= ymin:
            continue

        # 转为 YOLO 要求的归一化中心点坐标与宽高: class_id cx cy w h (0~1)
        cx = ((xmin + xmax) / 2.0) / img_w
        cy = ((ymin + ymax) / 2.0) / img_h
        bw = (xmax - xmin) / img_w
        bh = (ymax - ymin) / img_h
        cls_id = CLASS_TO_ID[cls_name]
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines


def find_pairs(src_dir: Path):
    """递归扫描原始目录，自动匹配图片与同名的 .xml 或 .txt 标注文件。"""
    xml_map = {p.stem: p for p in src_dir.rglob("*.xml")}
    txt_map = {p.stem: p for p in src_dir.rglob("*.txt")}

    pairs = []
    for img_path in sorted(src_dir.rglob("*")):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        stem = img_path.stem
        if stem in xml_map:
            pairs.append((img_path, xml_map[stem], "xml"))
        elif stem in txt_map:
            pairs.append((img_path, txt_map[stem], "txt"))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="整理 PKU-Market-PCB 数据集为 YOLO 格式")
    parser.add_argument("--src", type=Path, required=True, help="原始数据集根目录")
    parser.add_argument("--dst", type=Path, default=Path("datasets/pcb"), help="输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例，默认 0.2")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，保证每次划分一致")
    args = parser.parse_args()

    if not args.src.exists():
        raise FileNotFoundError(f"找不到原始数据集目录: {args.src}")

    pairs = find_pairs(args.src)
    if not pairs:
        raise RuntimeError(f"在 {args.src} 中没有找到成对的图片和标注(.xml 或 .txt)，请检查解压路径。")

    # 创建标准输出目录
    for split in ("train", "val"):
        (args.dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dst / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 固定随机种子打乱，保证实验可复现
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_ratio))
    val_set = pairs[:val_count]
    train_set = pairs[val_count:]

    stats = {"train": 0, "val": 0}
    class_counts = {c: 0 for c in CLASSES}

    for split_name, items in (("train", train_set), ("val", val_set)):
        for img_path, ann_path, fmt in items:
            if fmt == "xml":
                yolo_lines = voc_xml_to_yolo_lines(ann_path)
            else:
                yolo_lines = [
                    line.strip()
                    for line in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if line.strip()
                ]

            if not yolo_lines:
                continue

            # 拷贝图片（用“原文件名”防止重名覆盖）
            dst_img = args.dst / "images" / split_name / img_path.name
            dst_lbl = args.dst / "labels" / split_name / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            stats[split_name] += 1
            for line in yolo_lines:
                parts = line.split()
                if parts and parts[0].isdigit():
                    cid = int(parts[0])
                    if 0 <= cid < len(CLASSES):
                        class_counts[CLASSES[cid]] += 1

    print("=" * 55)
    print("数据集整理完成！")
    print(f"输出目录 : {args.dst.resolve()}")
    print(f"训练集   : {stats['train']} 张")
    print(f"验证集   : {stats['val']} 张")
    print("-" * 55)
    print("各类缺陷标注框数量：")
    for cls_name, cnt in class_counts.items():
        print(f"  {cls_name:<18}: {cnt}")
    print("=" * 55)


if __name__ == "__main__":
    main()
