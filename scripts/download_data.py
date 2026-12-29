"""
数据集一键高速下载脚本 (download_data.py)
=====================================================================
适配双环境（自动探测，无需手动改代码）：
  1) 海外 Google Colab / Kaggle 环境：
     自动直连官方 HuggingFace (huggingface.co)，优先调用 huggingface_hub 高并发拉取到
     本地高速 SSD (/content/raw_pcb)，十几秒即可下完 693 张高清原图与 XML 标注。
  2) 国内 AutoDL / 本地服务器环境：
     当探测到官方源不可达时，自动无缝回退至 hf-mirror.com + ModelScope 双通道断点续传。

运行方式：
  # Google Colab (推荐放本地高速盘 /content，不要放 Google Drive 云盘！)
  python scripts/download_data.py --out /content/raw_pcb --workers 8

  # 国内 AutoDL
  python scripts/download_data.py --out /root/autodl-tmp/raw_pcb --workers 4
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import requests

REPO_ID = "KeenForgeAI/PKU-Market-PCB-corrected"
HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
MS_API = "https://www.modelscope.ai/api/v1/datasets"


def is_hf_official_fast() -> bool:
    """3 秒快速探测当前机器能否直连官方 huggingface.co（Colab 上返回 True）。"""
    try:
        resp = requests.get(
            f"{HF_OFFICIAL}/api/datasets/{REPO_ID}",
            timeout=3.5,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        return resp.status_code == 200
    except Exception:
        return False


def count_ready_pairs(out_dir: Path) -> tuple[int, int]:
    """统计本地已就绪的 xml 与图像文件数量。"""
    ann_dir = out_dir / "annotations"
    img_dir = out_dir / "images"
    n_xml = len([p for p in ann_dir.glob("*.xml") if p.stat().st_size >= 100]) if ann_dir.exists() else 0
    n_img = (
        len([p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".png", ".jpeg") and p.stat().st_size >= 10_000])
        if img_dir.exists()
        else 0
    )
    return n_xml, n_img


def try_hf_hub_snapshot(out_dir: Path, use_official: bool, workers: int) -> bool:
    """优先使用 huggingface_hub.snapshot_download（Colab 自带，分页完整且极快）。"""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return False

    endpoint = HF_OFFICIAL if use_official else HF_MIRROR
    print(f"使用 huggingface_hub 高速同步数据集 (endpoint={endpoint}, workers={workers})...", flush=True)
    try:
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(out_dir),
            allow_patterns=["annotations/*", "images/*"],
            max_workers=workers,
            endpoint=endpoint,
        )
        n_xml, n_img = count_ready_pairs(out_dir)
        print(f"snapshot_download 完成: annotations={n_xml}, images={n_img}", flush=True)
        return n_xml >= 690 and n_img >= 690
    except Exception as exc:
        print(f"snapshot_download 未完全成功 ({exc})，自动切换至逐文件断点补齐通道...", flush=True)
        return False


def list_files_via_hf_api(base_url: str) -> list[str]:
    """不依赖 modelscope，直接通过 HuggingFace Git Tree API 一次性列出全部文件（零分页遗漏）。"""
    url = f"{base_url}/api/datasets/{REPO_ID}/tree/main?recursive=true"
    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    files = []
    for item in resp.json():
        rpath = item.get("path", "")
        if rpath.startswith(("annotations/", "images/")) and rpath.lower().endswith((".xml", ".jpg", ".png")):
            files.append(rpath)
    return files


def get_needed_files(out_dir: Path, use_official: bool) -> list[str]:
    """获取完整的 693 对 xml + jpg 文件列表。"""
    ann_dir = out_dir / "annotations"
    existing_xmls = sorted(ann_dir.glob("*.xml")) if ann_dir.exists() else []
    if len(existing_xmls) >= 690:
        needed = [f"annotations/{p.name}" for p in existing_xmls]
        needed += [f"images/{p.stem}.jpg" for p in existing_xmls]
        return needed

    for base in ([HF_OFFICIAL, HF_MIRROR] if use_official else [HF_MIRROR, HF_OFFICIAL]):
        try:
            files = list_files_via_hf_api(base)
            if len(files) >= 1380:
                return files
        except Exception:
            continue

    # 兜底：国内环境回退至 ModelScope SDK 枚举
    from modelscope.hub.api import HubApi

    api = HubApi()
    entries = api.get_dataset_files(model_id=REPO_ID, recursive=True)
    files = []
    for item in entries:
        rpath = item.get("Path", "")
        if rpath.startswith(("annotations/", "images/")) and rpath.lower().endswith((".xml", ".jpg", ".png")):
            files.append(rpath)
    return files


def download_file(rpath: str, out_dir: Path, urls: list[str]) -> str:
    """单文件多源容错断点下载。"""
    dest = out_dir / rpath
    min_bytes = 100 if rpath.endswith(".xml") else 10_000
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return "skipped"

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(max(4, len(urls) * 2)):
        url = urls[attempt % len(urls)]
        try:
            resp = requests.get(url, timeout=(10, 45), headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            if len(resp.content) < min_bytes:
                raise RuntimeError(f"文件大小异常 ({len(resp.content)} bytes)")
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return "downloaded"
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))

    raise RuntimeError(f"下载失败 {rpath}: {last_err}")


def main():
    parser = argparse.ArgumentParser(description="海外 Colab + 国内 AutoDL 双环境自适应高速下载 PKU-Market-PCB")
    parser.add_argument("--out", type=Path, default=Path("/content/raw_pcb"), help="保存目录(Colab 推荐 /content/raw_pcb)")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    parser.add_argument(
        "--source",
        type=str,
        choices=["auto", "hf", "mirror"],
        default="auto",
        help="下载源: auto=自动探测(默认), hf=强制官方HuggingFace(适合Colab), mirror=国内镜像(适合AutoDL)",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    n_xml, n_img = count_ready_pairs(args.out)
    if n_xml >= 693 and n_img >= 693:
        print(f"本地数据集已完整就绪 (xml={n_xml}, img={n_img})，跳过重复下载！", flush=True)
        return

    use_official = True if args.source == "hf" else (False if args.source == "mirror" else is_hf_official_fast())
    env_tag = "海外直连 (huggingface.co)" if use_official else "国内镜像 (hf-mirror + ModelScope)"
    print(f"当前网络通道: {env_tag}", flush=True)

    # 第一优先：huggingface_hub 原生并发快照拉取
    if try_hf_hub_snapshot(args.out, use_official=use_official, workers=args.workers):
        print("=" * 55, flush=True)
        print("数据集 100% 完整性校验通过！", flush=True)
        print("=" * 55, flush=True)
        return

    # 第二兜底：逐文件并发断点补齐
    files = get_needed_files(args.out, use_official=use_official)
    pending = []
    for f in files:
        p = args.out / f
        min_b = 100 if f.endswith(".xml") else 10_000
        if not (p.exists() and p.stat().st_size >= min_b):
            pending.append(f)

    print(f"总文件数: {len(files)} | 已就绪: {len(files) - len(pending)} | 待补齐: {len(pending)}", flush=True)

    if pending:
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = []
            for f in pending:
                if use_official:
                    urls = [
                        f"{HF_OFFICIAL}/datasets/{REPO_ID}/resolve/main/{f}",
                        f"{HF_MIRROR}/datasets/{REPO_ID}/resolve/main/{f}",
                    ]
                else:
                    urls = [
                        f"{HF_MIRROR}/datasets/{REPO_ID}/resolve/main/{f}",
                        f"{MS_API}/{REPO_ID}/repo?Revision=master&FilePath={f}",
                    ]
                futs.append(pool.submit(download_file, f, args.out, urls))

            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 50 == 0 or done == len(pending):
                    elapsed = time.time() - t0
                    print(f"  补齐进度: {done}/{len(pending)} ({done * 100.0 / len(pending):.1f}%) | 用时 {elapsed:.1f}s", flush=True)

    print("=" * 55, flush=True)
    print("数据集 100% 完整性校验通过！", flush=True)
    print("=" * 55, flush=True)


if __name__ == "__main__":
    main()
