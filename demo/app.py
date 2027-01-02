"""
PCB 缺陷检测桌面演示程序入口 (demo/app.py)
=====================================================================
常规启动（交互式桌面演示）：
    python demo/app.py

指定模型与线程数：
    python demo/app.py --model weights/best_v3_arch_only_pku.onnx --threads 4

自动化跑通演示并抓取截图与 CSV（无人工点击）：
    python demo/app.py --auto-demo demo/samples --screenshot-dir demo/screenshots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

# 确保以任意工作目录启动时均能导入同目录模块
DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from engine import PCBOnnxEngine, list_images_in_folder, resolve_default_model_path  # noqa: E402
from exporter import export_results_to_csv  # noqa: E402
from ui_mainwindow import PCBMainWindow  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCB 微小缺陷检测本地离线桌面演示程序 (PySide6 + ONNX Runtime)")
    parser.add_argument("--model", type=Path, default=resolve_default_model_path(), help="Exp 2 ONNX 模型路径 (默认 7.18 MB 主模型)")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU 线程数 (默认 4)")
    parser.add_argument("--conf", type=float, default=0.55, help="默认置信度阈值 (默认 0.55，贴近 Exp 2 最佳 F1 阈值 0.612)")
    parser.add_argument("--auto-demo", type=Path, default=None, help="自动批量检测该目录下图片并退出（用于验证与截图）")
    parser.add_argument("--screenshot-dir", type=Path, default=None, help="配合 --auto-demo 保存每张图切换后的界面截图与 CSV")
    return parser.parse_args()


def _ensure_cjk_font(app: QApplication) -> None:
    """在常规桌面与 offscreen 模式下均确保加载中文字体，避免乱码或方框。"""
    font_candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for fp in font_candidates:
        if fp.exists():
            fid = QFontDatabase.addApplicationFont(str(fp))
            if fid != -1:
                families = QFontDatabase.applicationFontFamilies(fid)
                if families:
                    app.setFont(QFont(families[0], 10))
                    return


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    _ensure_cjk_font(app)

    engine = PCBOnnxEngine(model_path=args.model, threads=args.threads)
    window = PCBMainWindow(engine=engine)
    window.spin_conf.setValue(args.conf)
    window.show()

    if args.auto_demo is not None:
        files = list_images_in_folder(args.auto_demo)
        if not files:
            print(f"[ERROR] 目录中未找到示例图片: {args.auto_demo}")
            return 1
        window.run_images_sync(files)
        app.processEvents()

        if args.screenshot_dir is not None:
            args.screenshot_dir.mkdir(parents=True, exist_ok=True)
            for idx, res in enumerate(window.results):
                window.display_result(idx)
                app.processEvents()
                shot_path = args.screenshot_dir / f"demo_{idx + 1:02d}_{res.image_path.stem}.png"
                window.grab().save(str(shot_path))
                print(f"[OK] 保存界面截图: {shot_path}")
            csv_path = args.screenshot_dir / "demo_batch_report.csv"
            export_results_to_csv(window.results, csv_path)
            print(f"[OK] 保存批量 CSV 报告: {csv_path}")
        return 0

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
