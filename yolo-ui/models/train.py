# -*- coding: utf-8 -*-
"""
YOLOv8 通用目标检测模型训练脚本
===========================
针对8GB显存优化配置：
  - 模型: YOLOv8n（nano，参数量最小，适合8G显存）
  - 输入尺寸: 640x640
  - batch: 16（8G显存安全值）
  - epochs: 100
功能：
  1. 加载预训练权重 yolo11n.pt / yolov8n.pt 自动下载
  2. 读取 data/dataset.yaml 配置
  3. 训练并自动保存最优权重到 models/weights/
  4. 训练完成后在测试集上评估，输出 mAP 等指标
"""
import os
import sys
import shutil
from pathlib import Path
from ultralytics import YOLO


def train(data_yaml, epochs=100, batch=16, imgsz=640, model_name="yolov8n.pt"):
    """执行YOLOv8训练"""
    print("=" * 60)
    print(f"YOLOv8 通用目标检测模型训练 - {model_name}")
    print("=" * 60)
    print(f"  模型: {model_name}")
    print(f"  数据配置: {data_yaml}")
    print(f"  训练轮数: {epochs}")
    print(f"  批大小: {batch}")
    print(f"  输入尺寸: {imgsz}")

    # 加载预训练模型（首次会自动下载）
    model = YOLO(model_name)

    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=0,            # 使用GPU 0
        workers=4,           # 数据加载线程
        project="runs/train",# 输出目录
        name=f"{model_name}_det",    # 实验名称
        exist_ok=True,
        patience=20,         # 早停耐心值，20轮无提升则停止
        save=True,
        save_period=10,      # 每10轮保存一次
        cache=False,         # 8G显存不缓存到内存，避免OOM
        # 数据增强参数
        hsv_h=0.015,         # 色调增强
        hsv_s=0.7,           # 饱和度增强
        hsv_v=0.4,           # 明度增强
        degrees=10.0,        # 旋转角度
        translate=0.1,       # 平移比例
        scale=0.5,           # 缩放比例
        fliplr=0.5,          # 水平翻转概率
        mosaic=1.0,          # mosaic增强
        mixup=0.1,           # mixup增强
    )
    print("\n训练完成！")
    return results


def evaluate(model_path, data_yaml):
    """在测试集上评估模型"""
    print("\n" + "=" * 60)
    print("通用目标检测模型评估")
    print("=" * 60)
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, split="test")
    print(f"  精确率 Precision: {metrics.box.mp:.4f}")
    print(f"  召回率 Recall:    {metrics.box.mr:.4f}")
    print(f"  mAP@0.5:          {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:     {metrics.box.map:.4f}")
    return metrics


def save_weights():
    """将最优权重复制到 models/weights 目录"""
    # 更新权重保存路径中的实验名称，与训练脚本中的name参数保持一致
    best = Path("runs/train/yolov8n_det/weights/best.pt")
    dst_dir = Path(__file__).parent / "weights"
    dst_dir.mkdir(exist_ok=True)
    if best.exists():
        dst = dst_dir / "yolov8n_best.pt"
        shutil.copy2(best, dst)
        print(f"\n最优权重已保存到: {dst}")
        return dst
    else:
        print(f"警告: 未找到最优权重文件 {best}")
        return None


def main():
    # 路径配置
    project_root = Path(__file__).parent.parent
    data_yaml = str(project_root / "data" / "dataset.yaml")

    # 训练参数（可通过命令行覆盖）
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    model_name = sys.argv[4] if len(sys.argv) > 4 else "yolov8n.pt"

    # 切换到项目根目录
    os.chdir(project_root)

    # 训练
    train(data_yaml, epochs=epochs, batch=batch, imgsz=imgsz, model_name=model_name)

    # 评估最优模型
    # 更新评估路径中的实验名称，与训练脚本中的name参数保持一致
    best_path = Path("runs/train/yolov8n_general_det/weights/best.pt")
    if best_path.exists():
        evaluate(str(best_path), data_yaml)

    # 保存权重到 models/weights
    save_weights()


if __name__ == "__main__":
    main()
