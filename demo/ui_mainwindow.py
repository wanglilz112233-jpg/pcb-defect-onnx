"""
PCB 缺陷检测 PySide6 桌面演示主界面 (demo/ui_mainwindow.py)
=====================================================================
功能特性：
  - 支持直接拖入单张图片或整个文件夹（Drag & Drop）
  - 左右双视图：原图 vs 检测结果（标注类别与置信度）
  - 右侧统计面板：各类别数量、缺陷率、单图耗时、逐框明细表
  - 底部批量汇总表：文件夹批量检测后点击任意行即时切换查看
  - 一键导出 Excel 友好型 CSV 报告（UTF-8-SIG）
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from engine import (
    CLASSES,
    CLASS_CN,
    IMAGE_EXTS,
    ImageInferenceResult,
    PCBOnnxEngine,
    list_images_in_folder,
    summarize_batch,
)
from exporter import export_results_to_csv


def bgr_to_qpixmap(image_bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class ImageCanvas(QLabel):
    """自适应缩放且保持纵横比的图像显示面板。"""

    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 260)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QLabel { background-color: #161b22; color: #8b949e; border: 1px solid #30363d; "
            "border-radius: 6px; font-size: 13px; }"
        )

    def set_image(self, image_bgr: np.ndarray) -> None:
        self._pixmap = bgr_to_qpixmap(image_bgr)
        self._render()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class InferenceWorker(QThread):
    """后台推理线程，防止批量检测阻塞 UI。"""

    progress = Signal(int, int, str)
    item_done = Signal(object, object, object)
    finished_all = Signal()
    failed = Signal(str)

    def __init__(self, engine: PCBOnnxEngine, image_paths: list[Path], conf_thres: float):
        super().__init__()
        self.engine = engine
        self.image_paths = image_paths
        self.conf_thres = conf_thres

    def run(self) -> None:
        total = len(self.image_paths)
        try:
            for idx, path in enumerate(self.image_paths, start=1):
                self.progress.emit(idx, total, path.name)
                res, orig_bgr, vis_bgr = self.engine.infer_image(path, conf_thres=self.conf_thres)
                self.item_done.emit(res, orig_bgr, vis_bgr)
            self.finished_all.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class PCBMainWindow(QMainWindow):
    def __init__(self, engine: PCBOnnxEngine):
        super().__init__()
        self.engine = engine
        self.results: list[ImageInferenceResult] = []
        self.image_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.worker: InferenceWorker | None = None

        self.setWindowTitle("PCB 微小缺陷检测演示系统 | Exp 2 (SPD-PConv-SlimP5 7.18 MB ONNX · 本地离线)")
        self.resize(1380, 860)
        self.setAcceptDrops(True)
        self._apply_theme()
        self._build_ui()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #0d1117; color: #e6edf3; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; }
            QGroupBox { border: 1px solid #30363d; border-radius: 6px; margin-top: 10px; padding-top: 10px; font-weight: bold; color: #58a6ff; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
            QPushButton { background-color: #21262d; border: 1px solid #30363d; border-radius: 5px; padding: 6px 14px; color: #e6edf3; font-weight: 600; }
            QPushButton:hover { background-color: #30363d; border-color: #58a6ff; }
            QPushButton#primaryBtn { background-color: #1f6feb; border-color: #388bfd; color: #ffffff; }
            QPushButton#primaryBtn:hover { background-color: #388bfd; }
            QTableWidget { background-color: #161b22; alternate-background-color: #1c2128; gridline-color: #30363d; border: 1px solid #30363d; border-radius: 4px; }
            QHeaderView::section { background-color: #21262d; color: #c9d1d9; padding: 5px; border: 1px solid #30363d; font-weight: 600; }
            QDoubleSpinBox { background-color: #161b22; border: 1px solid #30363d; border-radius: 4px; padding: 3px 6px; }
            QProgressBar { background-color: #161b22; border: 1px solid #30363d; border-radius: 4px; text-align: center; }
            QProgressBar::chunk { background-color: #238636; border-radius: 3px; }
            """
        )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 1. 顶部工具栏
        top_bar = QHBoxLayout()
        self.btn_open_img = QPushButton("选择单张图片")
        self.btn_open_img.setObjectName("primaryBtn")
        self.btn_open_img.clicked.connect(self.on_open_image)

        self.btn_open_dir = QPushButton("批量检测文件夹")
        self.btn_open_dir.clicked.connect(self.on_open_folder)

        self.btn_export = QPushButton("导出 CSV 报告")
        self.btn_export.clicked.connect(self.on_export_csv)

        top_bar.addWidget(self.btn_open_img)
        top_bar.addWidget(self.btn_open_dir)
        top_bar.addWidget(self.btn_export)

        top_bar.addSpacing(16)
        top_bar.addWidget(QLabel("置信度阈值:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.55)
        top_bar.addWidget(self.spin_conf)

        top_bar.addStretch()
        model_info = QLabel(
            f"模型: {self.engine.model_path.name} ({self.engine.size_mb:.2f} MB) | "
            f"CPU {self.engine.threads}T 离线 | 3种子指标: mAP50 98.12±0.52% / mAP50-95 54.30±0.25%"
        )
        model_info.setStyleSheet("color: #7ee787; font-size: 12px;")
        top_bar.addWidget(model_info)
        root.addLayout(top_bar)

        # 2. 中部主区（左：原图+结果双视图；右：统计区+当前图逐框明细）
        mid_splitter = QSplitter(Qt.Orientation.Horizontal)

        views_box = QGroupBox("视觉对比区（支持直接拖入单图或文件夹）")
        views_layout = QHBoxLayout(views_box)
        self.orig_canvas = ImageCanvas("原图预览\n（拖入 PCB 图片或文件夹）")
        self.det_canvas = ImageCanvas("检测结果预览\n（自动标注缺陷框、类别与置信度）")
        views_layout.addWidget(self.orig_canvas, 1)
        views_layout.addWidget(self.det_canvas, 1)
        mid_splitter.addWidget(views_box)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 统计卡片
        stats_box = QGroupBox("统计看板（缺陷率与各类别数量）")
        stats_grid = QGridLayout(stats_box)
        self.lbl_total_imgs = QLabel("0")
        self.lbl_defect_rate = QLabel("0.00%")
        self.lbl_cur_time = QLabel("— ms")
        self.lbl_total_boxes = QLabel("0")

        for lbl in (self.lbl_total_imgs, self.lbl_defect_rate, self.lbl_cur_time, self.lbl_total_boxes):
            lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffa657;")

        stats_grid.addWidget(QLabel("已检图数:"), 0, 0)
        stats_grid.addWidget(self.lbl_total_imgs, 0, 1)
        stats_grid.addWidget(QLabel("缺陷率(NG):"), 0, 2)
        stats_grid.addWidget(self.lbl_defect_rate, 0, 3)
        stats_grid.addWidget(QLabel("当前单图耗时:"), 1, 0)
        stats_grid.addWidget(self.lbl_cur_time, 1, 1)
        stats_grid.addWidget(QLabel("累计缺陷框:"), 1, 2)
        stats_grid.addWidget(self.lbl_total_boxes, 1, 3)

        self.class_count_labels: dict[str, QLabel] = {}
        for idx, cls_name in enumerate(CLASSES):
            row = 2 + idx // 2
            col = (idx % 2) * 2
            stats_grid.addWidget(QLabel(f"{CLASS_CN[cls_name]} ({cls_name}):"), row, col)
            val_lbl = QLabel("0")
            val_lbl.setStyleSheet("font-weight: bold; color: #79c0ff;")
            stats_grid.addWidget(val_lbl, row, col + 1)
            self.class_count_labels[cls_name] = val_lbl

        right_layout.addWidget(stats_box)

        # 当前图逐框明细表
        det_box = QGroupBox("当前图像缺陷明细")
        det_layout = QVBoxLayout(det_box)
        self.det_table = QTableWidget(0, 4)
        self.det_table.setHorizontalHeaderLabels(["缺陷类别", "中文", "置信度", "像素框 [x1,y1,x2,y2]"])
        self.det_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.det_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.det_table.setAlternatingRowColors(True)
        det_layout.addWidget(self.det_table)
        right_layout.addWidget(det_box, 1)

        mid_splitter.addWidget(right_panel)
        mid_splitter.setStretchFactor(0, 3)
        mid_splitter.setStretchFactor(1, 2)
        root.addWidget(mid_splitter, 3)

        # 3. 底部批量汇总表
        batch_box = QGroupBox("批量检测汇总表（点击任意行切换上方预览）")
        batch_layout = QVBoxLayout(batch_box)
        self.batch_table = QTableWidget(0, 7)
        self.batch_table.setHorizontalHeaderLabels(["文件名", "分辨率", "滑窗数", "判定", "缺陷数", "单图耗时(ms)", "类别分布"])
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.batch_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.batch_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.batch_table.setAlternatingRowColors(True)
        self.batch_table.cellClicked.connect(self.on_batch_row_clicked)
        batch_layout.addWidget(self.batch_table)
        root.addWidget(batch_box, 1)

        # 4. 底部进度条与状态栏
        bottom_bar = QHBoxLayout()
        self.lbl_status = QLabel("就绪：请拖入 PCB 图片/文件夹，或点击上方按钮开始本地推理。")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(260)
        self.progress.setValue(0)
        bottom_bar.addWidget(self.lbl_status, 1)
        bottom_bar.addWidget(self.progress)
        root.addLayout(bottom_bar)

    # --- 拖拽支持 ---
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        paths = [Path(u.toLocalFile()) for u in urls]
        image_files: list[Path] = []
        for p in paths:
            if p.is_dir():
                image_files.extend(list_images_in_folder(p))
            elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                image_files.append(p)
        if not image_files:
            QMessageBox.warning(self, "提示", "未检测到支持的图片文件（jpg/png/bmp/tif）。")
            return
        self.run_images(image_files)

    # --- 按钮回调 ---
    def on_open_image(self) -> None:
        file_str, _ = QFileDialog.getOpenFileName(
            self, "选择 PCB 图片", str(Path(__file__).resolve().parent / "samples"),
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)",
        )
        if file_str:
            self.run_images([Path(file_str)])

    def on_open_folder(self) -> None:
        dir_str = QFileDialog.getExistingDirectory(
            self, "选择批量检测文件夹", str(Path(__file__).resolve().parent / "samples")
        )
        if not dir_str:
            return
        files = list_images_in_folder(Path(dir_str))
        if not files:
            QMessageBox.warning(self, "提示", "该文件夹中未找到图片文件。")
            return
        self.run_images(files)

    def on_export_csv(self) -> None:
        if not self.results:
            QMessageBox.information(self, "提示", "暂无检测结果可导出，请先运行检测。")
            return
        out_str, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV 报告", str(Path(__file__).resolve().parent / "pcb_report.csv"), "CSV (*.csv)"
        )
        if out_str:
            saved = export_results_to_csv(self.results, Path(out_str))
            self.lbl_status.setText(f"已导出 CSV 报告: {saved}")
            QMessageBox.information(self, "导出成功", f"CSV 报告已保存至:\n{saved}")

    # --- 推理调度 ---
    def run_images(self, image_paths: list[Path]) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "提示", "当前正在检测，请稍候。")
            return
        self.results.clear()
        self.image_cache.clear()
        self.batch_table.setRowCount(0)
        self.det_table.setRowCount(0)
        self.progress.setMaximum(len(image_paths))
        self.progress.setValue(0)
        self._set_controls_enabled(False)

        self.worker = InferenceWorker(self.engine, image_paths, conf_thres=float(self.spin_conf.value()))
        self.worker.progress.connect(self._on_progress)
        self.worker.item_done.connect(self._on_item_done)
        self.worker.finished_all.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def run_images_sync(self, image_paths: list[Path]) -> None:
        """同步执行（供自动化截图脚本使用）。"""
        self.results.clear()
        self.image_cache.clear()
        self.batch_table.setRowCount(0)
        for idx, path in enumerate(image_paths, start=1):
            res, orig_bgr, vis_bgr = self.engine.infer_image(path, conf_thres=float(self.spin_conf.value()))
            self._on_item_done(res, orig_bgr, vis_bgr)
            self.progress.setMaximum(len(image_paths))
            self.progress.setValue(idx)
        self.lbl_status.setText(f"检测完成：共 {len(self.results)} 张图片。")

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.btn_open_img.setEnabled(enabled)
        self.btn_open_dir.setEnabled(enabled)
        self.btn_export.setEnabled(enabled)

    def _on_progress(self, idx: int, total: int, name: str) -> None:
        self.lbl_status.setText(f"正在本地推理 ({idx}/{total}): {name} ...")
        self.progress.setValue(idx - 1)

    def _on_item_done(self, res: ImageInferenceResult, orig_bgr: np.ndarray, vis_bgr: np.ndarray) -> None:
        self.results.append(res)
        self.image_cache[str(res.image_path)] = (orig_bgr, vis_bgr)
        self._append_batch_row(res)
        self._update_summary_cards()
        self.display_result(len(self.results) - 1)
        self.progress.setValue(len(self.results))

    def _on_finished(self) -> None:
        self._set_controls_enabled(True)
        self.lbl_status.setText(f"本地推理完成：共 {len(self.results)} 张，点击底部汇总表可切换任意图片预览。")

    def _on_failed(self, msg: str) -> None:
        self._set_controls_enabled(True)
        self.lbl_status.setText(f"推理失败: {msg}")
        QMessageBox.critical(self, "推理错误", msg)

    def _append_batch_row(self, res: ImageInferenceResult) -> None:
        row = self.batch_table.rowCount()
        self.batch_table.insertRow(row)
        dist = ", ".join(f"{CLASS_CN[c]}:{n}" for c, n in res.class_counts.items() if n > 0) or "无缺陷"
        vals = [
            res.image_path.name,
            f"{res.width}×{res.height}",
            str(res.num_tiles),
            res.status_text,
            str(len(res.detections)),
            f"{res.elapsed_ms:.2f}",
            dist,
        ]
        for col, text in enumerate(vals):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if col == 3:
                item.setForeground(QColor("#ff7b72") if res.is_defective else QColor("#7ee787"))
            self.batch_table.setItem(row, col, item)

    def _update_summary_cards(self) -> None:
        s = summarize_batch(self.results)
        self.lbl_total_imgs.setText(f"{s['total_images']} (NG:{s['defective_images']} / OK:{s['ok_images']})")
        self.lbl_defect_rate.setText(f"{s['defect_rate_pct']:.1f}%")
        self.lbl_total_boxes.setText(str(s["total_boxes"]))
        for c, val in s["class_totals"].items():
            self.class_count_labels[c].setText(str(val))

    def on_batch_row_clicked(self, row: int, _col: int) -> None:
        self.display_result(row)

    def display_result(self, row_idx: int) -> None:
        if not (0 <= row_idx < len(self.results)):
            return
        res = self.results[row_idx]
        orig_bgr, vis_bgr = self.image_cache[str(res.image_path)]
        self.orig_canvas.set_image(orig_bgr)
        self.det_canvas.set_image(vis_bgr)
        self.lbl_cur_time.setText(f"{res.elapsed_ms:.2f} ms ({res.num_tiles}窗)")

        self.det_table.setRowCount(0)
        for d in res.detections:
            r = self.det_table.rowCount()
            self.det_table.insertRow(r)
            x1, y1, x2, y2 = d.bbox_int()
            for col, text in enumerate([d.label, d.label_cn, f"{d.confidence:.3f}", f"[{x1}, {y1}, {x2}, {y2}]"]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.det_table.setItem(r, col, item)
        self.batch_table.selectRow(row_idx)
