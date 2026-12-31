"""
YOLOv8 PCB 缺陷检测训练与 SCI 消融实验统一入口 (train.py)
=====================================================================
v2.0 新增特性（专为 Google Colab 免费 T4 防断连与消融实验设计）：
  1) Google Drive 实时备份与一键断点续训 (--project & --auto-resume)：
     将 --project 指向挂载好的 Google Drive 目录后，每跑完 1 轮 (epoch) 自动在云盘更新 last.pt 与 best.pt。
     若 Colab 半路断连或超时踢出，重连后运行完全相同的命令（带 --auto-resume），
     脚本会自动检测到云盘里的 last.pt 并无缝接着上一轮继续跑，绝不白跑！

  2) 四组 SCI 消融实验一键切换 (--arch 与 --loss)：
     - 基线组 (Exp1): --arch baseline --loss ciou     (原版 YOLOv8n)
     - 消融 A (Exp2): --arch p2_lite  --loss ciou     (引入 160x160 P2 头 + 裁剪冗余 P5 重型层，减参 ~65%)
     - 消融 B (Exp3): --arch baseline --loss nwd      (引入微小目标 NWD 归一化高斯瓦瑟斯坦距离混合损失)
     - 完整组 (Exp4): --arch p2_lite  --loss nwd      (P2-Lite 轻量化高分架构 + NWD 损失协同)
     （另支持 --arch p2 保留完整四检测头 P2..P5 作补充对比）

  3) 无侵入式 NWD Loss 注入：
     不修改 site-packages/ultralytics 源码（防止 Colab 重启丢失），在运行时动态包装 BboxLoss，
     严格还原像素级尺度计算二维高斯 Wasserstein 距离并与 CIoU 按权重融合。
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from custom_modules import register_custom_modules  # noqa: E402

ARCH_MAP = {
    "baseline": None,  # 直接加载官方预训练结构 yolov8n.pt
    "p2": "configs/yolov8n_p2.yaml",
    "p2_lite": "configs/yolov8n_p2_lite.yaml",
    "spd_pconv": "configs/yolov8n_spd_pconv.yaml",  # v3 主模型: SPD(P2)无损注入 + PConv颈部 + Slim-P5 (保持极速 8400 锚框)
}

_NWD_PATCHED = False
_CACHED_STRIDE_TENSOR = None


def enable_nwd_loss(
    alpha: float = 0.35,
    nwd_c: float = 12.8,
    scale_aware: bool = False,
    scale_tau: float = 24.0,
) -> None:
    """
    运行时无侵入注入 NWD (Normalized Gaussian Wasserstein Distance) 微小目标回归损失：
      - 固定混合模式 (scale_aware=False): L_box = (1 - alpha) * L_CIoU + alpha * L_NWD
      - 尺度自适应模式 (scale_aware=True): w_i = alpha * exp(-Area_gt_px / tau^2)，
        仅对亚毫米级微小框施加平滑 Wasserstein 梯度辅助，中大框自动退化为纯 CIoU，防止掉 mAP@0.5:0.95！
    """
    global _NWD_PATCHED
    if _NWD_PATCHED:
        return

    import ultralytics.utils.loss as uloss
    from ultralytics.utils.metrics import bbox_iou
    import ultralytics.utils.tal as utal

    # 1. 钩住 make_anchors 缓存当前前向传播每个 anchor 对应的像素步幅 (4 / 8 / 16 / 32)，
    #    确保把特征图网格坐标精确还原为像素坐标后再与常数 C (默认 12.8 px) 计算 Wasserstein 距离
    orig_make_anchors = utal.make_anchors

    def tracked_make_anchors(feats, strides, grid_cell_offset=0.5):
        global _CACHED_STRIDE_TENSOR
        anchor_points, stride_tensor = orig_make_anchors(feats, strides, grid_cell_offset)
        _CACHED_STRIDE_TENSOR = stride_tensor
        return anchor_points, stride_tensor

    utal.make_anchors = tracked_make_anchors
    if hasattr(uloss, "make_anchors"):
        uloss.make_anchors = tracked_make_anchors

    # 2. 包装 BboxLoss.forward：保留原版 CIoU 与 DFL 计算图不变，按比例融合像素级 NWD 损失
    orig_forward = uloss.BboxLoss.forward

    def nwd_bbox_forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        *args,
        **kwargs,
    ):
        loss_ciou, loss_dfl = orig_forward(
            self,
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            *args,
            **kwargs,
        )
        if fg_mask.sum() == 0:
            return loss_ciou, loss_dfl

        # 获取每个前景框对应的像素步幅 stride (兼容 Ultralytics 8.1 ~ 8.4+ 所有签名)
        stride_tensor = None
        if len(args) >= 2 and torch.is_tensor(args[1]) and args[1].shape[0] == anchor_points.shape[0]:
            stride_tensor = args[1]
        elif _CACHED_STRIDE_TENSOR is not None and _CACHED_STRIDE_TENSOR.shape[0] == anchor_points.shape[0]:
            stride_tensor = _CACHED_STRIDE_TENSOR.to(pred_bboxes.device)

        if stride_tensor is not None:
            s_fg = stride_tensor.view(1, -1, 1).expand(pred_bboxes.shape[0], -1, 1)[fg_mask]
        else:
            s_fg = 8.0

        p_px = pred_bboxes[fg_mask].float() * (s_fg.float() if torch.is_tensor(s_fg) else float(s_fg))
        t_px = target_bboxes[fg_mask].float() * (s_fg.float() if torch.is_tensor(s_fg) else float(s_fg))

        pw = (p_px[:, 2] - p_px[:, 0]).clamp(min=1e-4)
        ph = (p_px[:, 3] - p_px[:, 1]).clamp(min=1e-4)
        pcx = (p_px[:, 0] + p_px[:, 2]) * 0.5
        pcy = (p_px[:, 1] + p_px[:, 3]) * 0.5

        tw = (t_px[:, 2] - t_px[:, 0]).clamp(min=1e-4)
        th = (t_px[:, 3] - t_px[:, 1]).clamp(min=1e-4)
        tcx = (t_px[:, 0] + t_px[:, 2]) * 0.5
        tcy = (t_px[:, 1] + t_px[:, 3]) * 0.5

        w2_sq = (pcx - tcx).pow(2) + (pcy - tcy).pow(2) + ((pw - tw).pow(2) + (ph - th).pow(2)) * 0.25
        nwd = torch.exp(-torch.sqrt(w2_sq + 1e-7) / nwd_c)

        denom = torch.clamp(target_scores_sum, min=1.0) if torch.is_tensor(target_scores_sum) else max(float(target_scores_sum), 1.0)
        if scale_aware:
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True).view(-1)
            area_px = (tw * th).detach()
            w_nwd = alpha * torch.exp(-area_px / (scale_tau * scale_tau))
            per_box = (1.0 - w_nwd) * (1.0 - iou) + w_nwd * (1.0 - nwd)
            weight_1d = target_scores.sum(-1)[fg_mask]
            loss_box = (per_box * weight_1d).sum() / denom
        else:
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            loss_nwd = ((1.0 - nwd.unsqueeze(-1)) * weight).sum() / denom
            loss_box = (1.0 - alpha) * loss_ciou + alpha * loss_nwd
        return loss_box, loss_dfl

    uloss.BboxLoss.forward = nwd_bbox_forward
    _NWD_PATCHED = True
    mode_desc = f"Scale-Aware 自适应 (alpha_max={alpha}, tau={scale_tau}px)" if scale_aware else f"固定混合 (alpha={alpha})"
    print(f"[NWD Loss 已激活] 模式={mode_desc}, 尺度常数 C={nwd_c} px", flush=True)


def build_resolved_data_yaml(yaml_path: Path, dataset_dir: Path, save_dir: Path) -> Path:
    """生成带绝对路径的运行时 YAML，避免 Ultralytics 因 datasets_dir 默认路径偏移报错。"""
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    cfg["path"] = dataset_dir.resolve().as_posix()

    save_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = save_dir / "pcb_resolved.yaml"
    resolved_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return resolved_yaml


def main():
    parser = argparse.ArgumentParser(description="训练 YOLOv8 PCB 缺陷检测模型（支持切片重训、断点续训与 P2/NWD 消融实验）")
    parser.add_argument("--data", type=str, default="configs/pcb.yaml", help="类别定义 YAML")
    parser.add_argument("--dataset-dir", type=str, default="datasets/pcb", help="数据集目录(切片训练传 datasets/pcb_sliced)")
    parser.add_argument(
        "--arch",
        type=str,
        choices=["baseline", "p2", "p2_lite", "spd_pconv"],
        default="baseline",
        help="网络结构: baseline=YOLOv8n, spd_pconv=v3主模型(SPD无损P2+PConv+SlimP5), p2_lite=P2..P4, p2=四头P2..P5",
    )
    parser.add_argument(
        "--model-cfg",
        type=str,
        default="",
        help="可选：显式指定横向对比模型权重或 YAML（如 yolov5nu.pt, yolov9t.pt, yolov10n.pt, yolo11n.pt）；设置后优先于 --arch",
    )
    parser.add_argument("--pretrained", type=str, default="yolov8n.pt", help="迁移学习预训练权重")
    parser.add_argument("--seed", type=int, default=0, help="训练随机种子（与已有实验默认 0 保持一致；多种子推荐 0, 42, 123）")
    parser.add_argument(
        "--loss",
        type=str,
        choices=["ciou", "nwd", "scale_nwd"],
        default="ciou",
        help="回归损失: ciou=默认, nwd=固定混合NWD, scale_nwd=尺度自适应NWD(推荐v3主模型，保小目标且不掉mAP50-95)",
    )
    parser.add_argument("--nwd-alpha", type=float, default=0.35, help="NWD 权重上限 (scale_nwd 默认 0.35; 固定 nwd 可设 0.5)")
    parser.add_argument("--nwd-c", type=float, default=12.8, help="NWD 高斯尺度常数 C (像素单位, 默认 12.8)")
    parser.add_argument("--nwd-tau", type=float, default=24.0, help="Scale-NWD 面积衰减特征尺度 tau (像素, 默认 24.0)")
    parser.add_argument("--epochs", type=int, default=100, help="训练总轮数")
    parser.add_argument(
        "--patience",
        type=int,
        default=100,
        help="早停容忍轮数 (默认 100 即跑满 100 轮，确保完整经历最后 10 轮 close_mosaic 边框精修；设 0 同样禁用早停)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    parser.add_argument("--batch", type=int, default=16, help="Batch 大小 (Colab T4 16GB 用 16 或 32 均很稳)")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader 进程数 (Colab 双核 CPU 建议设 2 避免共享内存爆掉)")
    parser.add_argument("--device", type=str, default="0", help="GPU 编号；无 GPU 填 cpu")
    parser.add_argument("--project", type=str, default="runs/detect", help="输出根目录(Colab 建议指到 /content/drive/MyDrive/pcb_runs)")
    parser.add_argument("--name", type=str, default="yolov8n_pcb", help="当前实验子目录名")
    parser.add_argument("--export-out", type=str, default="", help="训练结束后顺手复制最佳权重的目标路径(如 weights/best_sliced640.pt)")
    parser.add_argument("--auto-resume", action="store_true", help="若发现 <project>/<name>/weights/last.pt 未训完则自动断点续训")
    args = parser.parse_args()

    from ultralytics import YOLO

    register_custom_modules()

    dataset_dir = Path(args.dataset_dir)
    if not (dataset_dir / "images" / "train").exists():
        raise FileNotFoundError(
            f"未找到训练数据集: {dataset_dir.resolve()}\n"
            "请先执行 download_data.py -> prepare_data.py (若做切片重训再执行 slice_dataset.py)"
        )

    if args.loss == "nwd":
        enable_nwd_loss(alpha=args.nwd_alpha, nwd_c=args.nwd_c, scale_aware=False)
    elif args.loss == "scale_nwd":
        enable_nwd_loss(alpha=args.nwd_alpha, nwd_c=args.nwd_c, scale_aware=True, scale_tau=args.nwd_tau)

    exp_dir = Path(args.project) / args.name
    last_ckpt = exp_dir / "weights" / "last.pt"
    best_ckpt = exp_dir / "weights" / "best.pt"
    done_marker = exp_dir / "DONE.json"
    resolved_yaml = build_resolved_data_yaml(Path(args.data), dataset_dir, Path("runs"))

    print("=" * 68)
    print("启动 PCB 缺陷检测训练 / 消融实验")
    print(f"数据集目录 : {dataset_dir.resolve()}")
    print(f"网络架构   : {args.model_cfg or args.arch} | 损失函数: {args.loss.upper()} | seed={args.seed}")
    print(f"训练超参   : epochs={args.epochs} | patience={args.patience} | imgsz={args.imgsz} | batch={args.batch} | workers={args.workers}")
    print(f"保存路径   : {exp_dir.resolve()}")
    print("=" * 68)

    # 优先检查显式完成标记 DONE.json（彻底防止早停模型因 done_epoch < epochs-1 被误判为未训完）
    if args.auto_resume and done_marker.exists() and best_ckpt.exists():
        print(f"[跳过已完成实验] 检测到完成标记 {done_marker} 与最佳权重 {best_ckpt}。")
        if args.export_out:
            out_pt = Path(args.export_out)
            out_pt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt, out_pt)
            print(f"已同步最佳权重至: {out_pt.resolve()}")
        return

    # 检查是否可以断点续训（Colab 防掉线核心逻辑）
    resuming = False
    if args.auto_resume and last_ckpt.exists():
        ckpt_obj = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        done_epoch = ckpt_obj.get("epoch", -1)  # 已训练完的轮数索引；若已全部训完通常为 -1
        if isinstance(done_epoch, int) and 0 <= done_epoch < (args.epochs - 1):
            print(f"[自动断点续训] 检测到未完成存档 {last_ckpt} (已完成第 {done_epoch + 1}/{args.epochs} 轮)，无缝继续训练！")
            model = YOLO(str(last_ckpt))
            resuming = True
        elif best_ckpt.exists():
            print(f"[跳过重复训练] 检测到 {best_ckpt} 已完成全部训练轮次。")
            if args.export_out:
                out_pt = Path(args.export_out)
                out_pt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_ckpt, out_pt)
                print(f"已同步最佳权重至: {out_pt.resolve()}")
            return

    if not resuming:
        if args.model_cfg:
            if args.model_cfg.endswith(".yaml"):
                model = YOLO(args.model_cfg)
                if args.pretrained:
                    model = model.load(args.pretrained)
            else:
                model = YOLO(args.model_cfg)
        else:
            arch_yaml = ARCH_MAP[args.arch]
            if arch_yaml is None:
                model = YOLO(args.pretrained)
            else:
                # 从自定义 YAML 构建 P2 / P2-Lite / SPD-PConv 结构，并迁移官方 yolov8n.pt 匹配的骨干层权重
                model = YOLO(arch_yaml).load(args.pretrained)

    if resuming:
        results = model.train(resume=True)
    else:
        results = model.train(
            data=str(resolved_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            patience=args.patience,
            seed=args.seed,
            deterministic=True,
            project=args.project,
            name=args.name,
            exist_ok=True,
            save=True,
            save_period=10,  # 每 10 轮额外留存一份快照，配合每轮必存的 last.pt 双保险
            verbose=True,
        )

    final_best = Path(results.save_dir) / "weights" / "best.pt"
    if final_best.exists():
        # 写入 DONE.json，供后续 --auto-resume 精确跳过已完成（含早停完成）的实验
        done_payload = {
            "exp_name": args.name,
            "arch": args.arch,
            "model_cfg": args.model_cfg,
            "pretrained": args.pretrained,
            "loss": args.loss,
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "best_pt": str(final_best.resolve()),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        (Path(results.save_dir) / "DONE.json").write_text(
            json.dumps(done_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        default_dst = Path(args.export_out) if args.export_out else (Path("weights") / f"best_{args.name}.pt")
        default_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final_best, default_dst)
        print("=" * 68)
        print(f"训练完成！云盘/实验目录最佳权重: {final_best.resolve()}")
        print(f"已写入完成标记: {(Path(results.save_dir) / 'DONE.json').resolve()}")
        print(f"已同步导出副本至: {default_dst.resolve()}")
        print("=" * 68)
    else:
        print("警告：未找到 best.pt，请检查训练输出目录。")


if __name__ == "__main__":
    main()
