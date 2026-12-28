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
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

# 6 类缺陷标准名称 -> 类别编号（与 configs/pcb.yaml 严格一致）
CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

# 兼容不同公开版本里的拼写差异（空格、连字符、别名）
CLASS_ALIASES = {
    "missing_hole": "missing_hole",
    "missinghole": "missing_hole",
    "leaky_hole": "missing_hole",
    "mouse_bite": "mouse_bite",
    "mousebite": "mouse_bite",
    "rat_bite": "mouse_bite",
    "open_circuit": "open_circuit",
    "opencircuit": "open_circuit",
    "open": "open_circuit",
    "short": "short",
    "short_circuit": "short",
    "spur": "spur",
    "spurious_copper": "spurious_copper",
    "spuriouscopper": "spurious_copper",
    "stray_copper": "spurious_copper",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IGNORE_TXT_NAMES = {
    "classes",
    "readme",
    "license",
    "train",
    "val",
    "test",
    "train_board",
    "val_board",
}


def normalize_class_name(raw_name: str) -> str | None:
    """将各种大小写/空格/别名统一映射为 6 类标准名。"""
    cleaned = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return CLASS_ALIASES.get(cleaned)


def auto_extract_archives(src_dir: Path) -> None:
    """如果目录里只有压缩包还没有解压出图片，自动帮忙解压。"""
    has_images = any(p.suffix.lower() in IMG_EXTS for p in src_dir.rglob("*") if p.is_file())
    if has_images:
        return

    for archive in list(src_dir.rglob("*")):
        if not archive.is_file():
            continue
        name_lower = archive.name.lower()
        extract_to = archive.parent / f"_extracted_{archive.stem}"
        if name_lower.endswith(".zip"):
            print(f"检测到压缩包 {archive.name}，正在自动解压...")
            extract_to.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, "r") as zf:
                zf.extractall(extract_to)
        elif name_lower.endswith((".tar.gz", ".tgz", ".tar")):
            print(f"检测到压缩包 {archive.name}，正在自动解压...")
            extract_to.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive, "r:*") as tf:
                tf.extractall(extract_to)


def is_valid_yolo_txt(txt_path: Path) -> bool:
    """检查 .txt 文件是否真的是 YOLO 标注（每行 5 个数: cls cx cy w h）。"""
    if txt_path.stem.lower() in IGNORE_TXT_NAMES:
        return False
    try:
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            return False
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                return False
            cid = int(parts[0])
            if not (0 <= cid < len(CLASSES)):
                return False
            vals = [float(x) for x in parts[1:]]
            if any(v < 0.0 or v > 1.05 for v in vals):
                return False
        return True
    except (ValueError, OSError):
        return False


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
        std_name = normalize_class_name(obj.findtext("name") or "")
        if std_name is None or std_name not in CLASS_TO_ID:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))

        xmin = max(0.0, min(xmin, img_w))
        xmax = max(0.0, min(xmax, img_w))
        ymin = max(0.0, min(ymin, img_h))
        ymax = max(0.0, min(ymax, img_h))
        if xmax <= xmin or ymax <= ymin:
            continue

        cx = ((xmin + xmax) / 2.0) / img_w
        cy = ((ymin + ymax) / 2.0) / img_h
        bw = (xmax - xmin) / img_w
        bh = (ymax - ymin) / img_h
        cls_id = CLASS_TO_ID[std_name]
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines


def find_pairs(src_dir: Path):
    """递归扫描原始目录，自动匹配图片与同名的 .xml 或 .txt 标注，并按文件名去重。"""
    auto_extract_archives(src_dir)

    xml_map: dict[str, Path] = {}
    for p in sorted(src_dir.rglob("*.xml")):
        xml_map.setdefault(p.stem.lower(), p)

    txt_map: dict[str, Path] = {}
    for p in sorted(src_dir.rglob("*.txt")):
        if is_valid_yolo_txt(p):
            txt_map.setdefault(p.stem.lower(), p)

    seen_stems: set[str] = set()
    pairs = []
    for img_path in sorted(src_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        key = img_path.stem.lower()
        if key in seen_stems:
            continue
        if key in xml_map:
            seen_stems.add(key)
            pairs.append((img_path, xml_map[key], "xml"))
        elif key in txt_map:
            seen_stems.add(key)
            pairs.append((img_path, txt_map[key], "txt"))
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

    # 若目标目录已存在旧数据则先清空，避免重复混合
    if args.dst.exists():
        shutil.rmtree(args.dst)

    for split in ("train", "val"):
        (args.dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dst / "labels" / split).mkdir(parents=True, exist_ok=True)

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
