# -*- coding: utf-8 -*-
"""
yolo-ui - 主程序UI界面
================================
基于 PySide6 (Qt) 构建简洁可视化交互界面，集成 YOLO 检测模型。

# 功能模块：
  1. 图片识别：选择单张图片，检测目标并计数，显示标注结果
  2. 批量识别：选择文件夹，批量检测并统计，生成报告
  3. 视频识别：选择视频文件，逐帧检测并实时显示计数
  4. 摄像头识别：调用本机摄像头实时检测计数
  5. 智能解读：基于大模型模块对检测结果生成分析报告
  6. 结果保存：保存标注图片与分析报告

运行方式：
    python app.py
    或双击 yolo-ui.exe
"""
import sys
import os
import cv2
import time
import numpy as np
from pathlib import Path
from threading import Thread
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QFont, QPainter
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QTextEdit, QSpinBox,
    QDoubleSpinBox, QProgressBar, QMessageBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QSplitter
)
from ultralytics import YOLO

# 项目路径（兼容 PyInstaller 打包）
def _app_base():
    """获取资源根目录（PyInstaller 打包后为 _MEIPASS 临时解压目录）"""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).parent

def _exe_dir():
    """获取 exe 所在目录（用于放置权重等可替换外部文件）"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent

PROJECT_ROOT = _app_base()
# 权重查找顺序：exe同级目录 -> 打包资源内 -> 源码目录
WEIGHTS_PATH = _exe_dir() / "yolo_best.pt"
WEIGHTS_PATHS = [
    _exe_dir() / "yolo_best.pt",                                  # exe 同级（推荐，可替换）
    _exe_dir() / "models" / "weights" / "yolo_best.pt",           # exe 同级 models 目录
    _app_base() / "models" / "weights" / "yolo_best.pt",          # 打包资源内
    _app_base() / "yolo_best.pt",                                 # 打包资源根
    Path("runs/train/apple_det/weights/best.pt"),                 # 源码训练输出
    Path("models/weights/yolo_best.pt"),                          # 源码目录
]

# 导入大模型模块
sys.path.insert(0, str(_app_base()))
from llm.yolo_expert import interpret, generate_batch_report


def load_model():
    """加载YOLO模型权重（按优先级查找多个路径）"""
    for p in WEIGHTS_PATHS:
        if p.exists():
            return YOLO(str(p))
    raise FileNotFoundError(
        f"未找到模型权重文件。\n请将 yolo_best.pt 放到 exe 同级目录，\n"
        f"或先运行训练：python models/train.py\n已尝试路径:\n"
        + "\n".join(f"  {p}" for p in WEIGHTS_PATHS)
    )


def draw_results(image, boxes, confs):
    """在图像上绘制检测框与计数"""
    img = image.copy()
    count = len(boxes)
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"target {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 左上角显示总数
    text = f"Target Count: {count}"
    cv2.rectangle(img, (0, 0), (220, 40), (0, 0, 200), -1)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def cv2_to_qpixmap(img):
    """OpenCV BGR图像转QPixmap"""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


class DetectWorker(QThread):
    """批量检测后台线程"""
    progress = pyqtSignal(int, int)       # current, total
    result_ready = pyqtSignal(str, int, list)  # image_name, count, confidences
    finished_all = pyqtSignal(list)       # all results

    def __init__(self, model, file_list, conf):
        super().__init__()
        self.model = model
        self.file_list = file_list
        self.conf = conf
        self._running = True

    def run(self):
        all_results = []
        total = len(self.file_list)
        for i, fp in enumerate(self.file_list):
            if not self._running:
                break
            results = self.model.predict(source=fp, conf=self.conf, verbose=False, device='cpu')
            confs = []
            count = 0
            if results and len(results[0].boxes) > 0:
                count = len(results[0].boxes)
                confs = results[0].boxes.conf.tolist()
            self.result_ready.emit(Path(fp).name, count, confs)
            all_results.append({
                "image": Path(fp).name,
                "count": count,
                "confidences": confs,
            })
            self.progress.emit(i + 1, total)
        self.finished_all.emit(all_results)

    def stop(self):
        self._running = False


class SplashWindow(QWidget):
    """可拖动、可关闭的启动闪屏窗口"""

    finished = pyqtSignal()  # 闪屏展示结束，应显示主窗口

    def __init__(self, image_path, duration=2000, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        # 先记录时长，避免图片缺失走提前 return 分支时
        # showEvent 里访问 self._duration 抛 AttributeError
        self._drag_pos = None
        self._duration = duration

        self._pixmap = QPixmap(image_path)
        if self._pixmap.isNull():
            # 图片缺失则直接结束闪屏
            QTimer.singleShot(0, self._finish)
            return
        self.resize(self._pixmap.size())

        # 右上角关闭按钮（点击则退出整个程序）
        self.btn_close = QPushButton("×", self)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setStyleSheet(
            "QPushButton { background: rgba(0,0,0,0.35); color: white; border: none;"
            " border-radius: 14px; font-size: 20px; font-weight: bold; }"
            "QPushButton:hover { background: rgba(200,40,40,0.85); }"
        )
        self.btn_close.setFixedSize(28, 28)
        self.btn_close.move(self.width() - 34, 6)
        self.btn_close.clicked.connect(self._quit_app)

    def showEvent(self, event):
        super().showEvent(event)
        # 居中显示
        screen = QApplication.primaryScreen().geometry()
        self.move(
            (screen.width() - self.width()) // 2,
            (screen.height() - self.height()) // 2,
        )
        # 计时结束后自动进入主窗口
        QTimer.singleShot(self._duration, self._finish)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)

    def _finish(self):
        self.finished.emit()
        self.close()

    def _quit_app(self):
        QApplication.quit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._quit_app()
        else:
            self._finish()


class MainWindow(QMainWindow):
    """主窗口"""

    # 后台线程通过此信号通知主线程更新模型状态（跨线程改 GUI 必须用信号槽）
    _model_status_signal = pyqtSignal(str, str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("yolo-ui - YOLO")
        self.resize(1200, 780)

        # 信号槽：后台线程 emit -> 主线程更新 GUI（线程安全）
        self._model_status_signal.connect(self._on_model_status)

        # 状态变量
        self.model = None
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_camera_frame)
        self.video_mode = False
        self.worker = None
        self.last_detections = []

        self._init_ui()
        self._load_model_async()

    def _init_ui(self):
        """构建界面"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # ===== 左侧：图像显示区 =====
        left = QVBoxLayout()
        self.image_label = QLabel("图像显示区\n\n请选择图片/视频或开启摄像头")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #2b2b2b; color: #aaa; font-size: 16px; border: 1px solid #444;")
        self.image_label.setMinimumSize(640, 480)
        left.addWidget(self.image_label, stretch=1)

        main_layout.addLayout(left, stretch=3)

        # ===== 右侧：控制面板 =====
        right = QVBoxLayout()

        # 模型状态
        grp_model = QGroupBox("模型状态")
        ml = QVBoxLayout(grp_model)
        self.model_status = QLabel("请选择模型权重文件")
        self.model_status.setWordWrap(True)
        ml.addWidget(self.model_status)
        # 自定义权重加载按钮
        weight_row = QHBoxLayout()
        self.btn_load_weight = QPushButton("📂 自定义权重")
        self.btn_load_weight.setToolTip("手动选择 YOLO 权重文件 (.pt)\n点击后弹出文件选择窗口")
        self.btn_load_weight.clicked.connect(self.on_load_custom_weight)
        weight_row.addWidget(self.btn_load_weight)
        ml.addLayout(weight_row)
        right.addWidget(grp_model)

        # 参数设置
        grp_param = QGroupBox("检测参数")
        pl = QVBoxLayout(grp_param)
        conf_row = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        conf_label.setToolTip(
            "置信度阈值 (Confidence Threshold):\n"
            "  - 范围 0.05 ~ 0.95\n"
            "  - 模型对检测到的每个目标会输出一个置信度(0~1)\n"
            "  - 只有置信度 ≥ 该阈值的检测结果才会被保留\n"
            "  - 值越小(如0.15)：检出更多目标，但可能包含误检\n"
            "  - 值越大(如0.5)：检出更少但更准确，可能漏检\n"
            "  - 推荐值：0.25 (兼顾检出率与准确率)"
        )
        conf_row.addWidget(conf_label)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setToolTip(
            "置信度阈值：决定模型检测的严格程度\n"
            "  0.25 (默认)：平衡检出率与准确率\n"
            "  0.15：检出更多，可能有误检\n"
            "  0.50：更严格，只保留高置信度结果"
        )
        conf_row.addWidget(self.conf_spin)
        pl.addLayout(conf_row)
        # 参数说明
        param_hint = QLabel(
            "💡 置信度阈值说明：\n"
            "  • 0.25 = 默认值，平衡检出与准确\n"
            "  • 调低(0.15)→检出更多，可能误检\n"
            "  • 调高(0.50)→更准确，可能漏检"
        )
        param_hint.setWordWrap(True)
        param_hint.setStyleSheet("color: #666; font-size: 11px; padding: 4px;")
        pl.addWidget(param_hint)
        right.addWidget(grp_param)

        # 功能按钮
        grp_btn = QGroupBox("功能操作")
        bl = QVBoxLayout(grp_btn)
        self.btn_image = QPushButton("📷 图片识别")
        self.btn_batch = QPushButton("📁 批量识别(文件夹)")
        self.btn_video = QPushButton("🎬 视频识别")
        self.btn_camera = QPushButton("🎥 摄像头识别")
        self.btn_stop = QPushButton("⏹ 停止")
        self.btn_save = QPushButton("💾 保存结果")
        self.btn_interpret = QPushButton("🤖 智能解读")
        for b in [self.btn_image, self.btn_batch, self.btn_video, self.btn_camera]:
            bl.addWidget(b)
        bl.addWidget(self.btn_stop)
        bl.addWidget(self.btn_save)
        bl.addWidget(self.btn_interpret)
        self.btn_stop.setEnabled(False)
        right.addWidget(grp_btn)

        # 进度条
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        right.addWidget(self.progress)

        # 结果文本区
        grp_result = QGroupBox("分析报告")
        rl = QVBoxLayout(grp_result)
        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setFont(QFont("Consolas", 10))
        rl.addWidget(self.report_text)
        right.addWidget(grp_result, stretch=1)

        main_layout.addLayout(right, stretch=2)

        # 信号连接
        self.btn_image.clicked.connect(self.on_detect_image)
        self.btn_batch.clicked.connect(self.on_detect_batch)
        self.btn_video.clicked.connect(self.on_detect_video)
        self.btn_camera.clicked.connect(self.on_toggle_camera)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_save.clicked.connect(self.on_save_result)
        self.btn_interpret.clicked.connect(self.on_interpret)

        # 样式
        self.setStyleSheet("""
            QMainWindow { background: #f0f0f0; }
            QGroupBox { font-weight: bold; border: 1px solid #ccc; border-radius: 4px; margin-top: 10px; padding-top: 14px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QPushButton { padding: 8px; font-size: 13px; border-radius: 4px; background: #4a90d9; color: white; }
            QPushButton:hover { background: #357abd; }
            QPushButton:disabled { background: #bbb; }
            QPushButton:pressed { background: #2a5f9e; }
        """)

    def _on_model_status(self, text, color):
        """主线程槽：更新模型状态标签（由 _model_status_signal 触发）"""
        self.model_status.setText(text)
        self.model_status.setStyleSheet(f"color: {color};")

    def _load_model_async(self):
        """启动时不自动加载模型，仅提示用户手动选择权重"""
        self._on_model_status(
            "⚠️ 未加载模型权重\n\n请点击下方\n「📂 自定义权重」\n选择 .pt 权重文件", "#d97706")

    def on_load_custom_weight(self):
        """手动选择并加载自定义权重文件"""
        fp, _ = QFileDialog.getOpenFileName(
            self, "选择 YOLO 权重文件", "", "权重文件 (*.pt *.pth)"
        )
        if not fp:
            return
        self.model_status.setText(f"⏳ 加载成功:\n{Path(fp).name} ...")
        self.model_status.setStyleSheet("color: #d97706;")
        self.btn_load_weight.setEnabled(False)

        def _load():
            try:
                new_model = YOLO(str(fp))
                self.model = new_model
                weight_name = Path(fp).name
                # 通过 QTimer 把 GUI 更新调度到主线程（线程安全）
                QTimer.singleShot(0, lambda: (
                    self.model_status.setText(f"✅ 模型加载成功\n权重: {weight_name}\n(可点击下方按钮更换)"),
                    self.model_status.setStyleSheet("color: green;"),
                    self.report_text.append(f"[权重加载] 已加载权重: {weight_name}")
                ))
            except Exception as e:
                QTimer.singleShot(0, lambda: (
                    self.model_status.setText(f"❌ 权重加载失败\n{e}"),
                    self.model_status.setStyleSheet("color: red;"),
                    QMessageBox.critical(self, "加载失败", f"权重文件加载失败:\n{e}")
                ))
            finally:
                QTimer.singleShot(0, lambda: self.btn_load_weight.setEnabled(True))
        Thread(target=_load, daemon=True).start()

    # ===== 图片识别 =====
    def on_detect_image(self):
        if not self._check_model():
            return
        fp, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        if not fp:
            return
        self._stop_stream()
        conf = self.conf_spin.value()
        results = self.model.predict(source=fp, conf=conf, verbose=False, device='cpu')
        img = cv2.imread(fp)
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.tolist()
            confs = results[0].boxes.conf.tolist()
            self.last_detections = [{"confidence": c} for c in confs]
            img = draw_results(img, boxes, confs)
            count = len(boxes)
        else:
            self.last_detections = []
            count = 0
        self.current_image = img
        self._show_image(img)
        self.report_text.append(f"[图片识别] {Path(fp).name} -> 检测到 {count} 个目标")

    # ===== 批量识别 =====
    def on_detect_batch(self):
        if not self._check_model():
            return
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder:
            return
        self._stop_stream()
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        files = [str(p) for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in exts]
        if not files:
            QMessageBox.information(self, "提示", "所选文件夹无图片文件")
            return
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.btn_batch.setEnabled(False)
        conf = self.conf_spin.value()
        self.worker = DetectWorker(self.model, files, conf)
        self.worker.progress.connect(self._on_batch_progress)
        self.worker.finished_all.connect(self._on_batch_finished)
        self.worker.start()

    def _on_batch_progress(self, cur, total):
        self.progress.setMaximum(total)
        self.progress.setValue(cur)

    def _on_batch_finished(self, all_results):
        self.progress.setVisible(False)
        self.btn_batch.setEnabled(True)
        report = generate_batch_report(all_results)
        self.report_text.append(report)
        total = sum(r["count"] for r in all_results)
        QMessageBox.information(self, "完成", f"批量识别完成！\n共 {len(all_results)} 张图像\n检测到 {total} 个目标")

    # ===== 视频识别 =====
    def on_detect_video(self):
        if not self._check_model():
            return
        fp, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)")
        if not fp:
            return
        self._stop_stream()
        self.cap = cv2.VideoCapture(fp)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "错误", "无法打开视频文件")
            return
        self.video_mode = True
        self.btn_stop.setEnabled(True)
        self.timer.start(30)  # ~33fps

    # ===== 摄像头识别 =====
    def on_toggle_camera(self):
        if self.timer.isActive():
            self._stop_stream()
            return
        if not self._check_model():
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "错误", "无法打开摄像头")
            return
        self.video_mode = True
        self.btn_camera.setText("🎥 关闭摄像头")
        self.btn_stop.setEnabled(True)
        self.timer.start(30)

    def _update_camera_frame(self):
        if self.cap is None or not self.cap.isOpened():
            self._stop_stream()
            return
        ret, frame = self.cap.read()
        if not ret:
            self._stop_stream()
            return
        conf = self.conf_spin.value()
        results = self.model.predict(source=frame, conf=conf, verbose=False, device='cpu')
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.tolist()
            confs = results[0].boxes.conf.tolist()
            self.last_detections = [{"confidence": c} for c in confs]
            frame = draw_results(frame, boxes, confs)
            count = len(boxes)
        else:
            self.last_detections = []
            count = 0
        self.current_image = frame
        self._show_image(frame)

    def _stop_stream(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_mode = False
        self.btn_camera.setText("🎥 摄像头识别")
        self.btn_stop.setEnabled(False)

    def on_stop(self):
        self._stop_stream()

    # ===== 智能解读 =====
    def on_interpret(self):
        if not self.last_detections:
            QMessageBox.information(self, "提示", "请先执行检测，再进行智能解读")
            return
        text = interpret(self.last_detections, "当前图像")
        self.report_text.append("\n" + text + "\n")

    # ===== 保存结果 =====
    def on_save_result(self):
        if not hasattr(self, "current_image"):
            QMessageBox.information(self, "提示", "暂无可保存的结果")
            return
        fp, _ = QFileDialog.getSaveFileName(self, "保存结果", "result.jpg", "图片 (*.jpg *.png)")
        if fp:
            cv2.imwrite(fp, self.current_image)
            # 同时保存报告
            txt_path = Path(fp).with_suffix(".txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(self.report_text.toPlainText())
            QMessageBox.information(self, "成功", f"结果已保存:\n{fp}\n{txt_path}")

    # ===== 工具方法 =====
    def _check_model(self):
        if self.model is None:
            QMessageBox.warning(self, "提示", "模型尚未加载完成，请稍候...")
            return False
        return True

    def _show_image(self, img):
        pix = cv2_to_qpixmap(img)
        scaled = pix.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled)

    def closeEvent(self, event):
        self._stop_stream()
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # 预构造主窗口（后台加载模型），待闪屏结束后显示
    window = MainWindow()

    # 自定义闪屏：可拖动、可关闭（叉掉则退出整个程序）
    splash = SplashWindow(str(PROJECT_ROOT / "splash.png"))
    splash.finished.connect(window.show)
    splash.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
