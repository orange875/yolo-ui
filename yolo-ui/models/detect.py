# -*- coding: utf-8 -*-
"""
通用目标检测推理脚本
================
对单张图像、文件夹或视频执行通用目标检测与计数，并保存可视化结果。
用法：
    python detect.py --source 图片路径
    python detect.py --source 文件夹路径
    python detect.py --source 视频路径
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def detect(source, weights=None, conf=0.25, save_dir="runs/detect"):
    """执行目标检测"""
    # 默认权重路径
    if weights is None:
        project_root = Path(__file__).parent.parent
        weights = project_root / "models" / "weights" / f"{MODEL_NAME}.pt"
        if not weights.exists():
            # 回退到训练输出目录
            alt = Path(f"runs/train/{MODEL_NAME}/weights/best.pt")
            if alt.exists():
                weights = alt
            else:
                raise FileNotFoundError(
                    f"未找到模型权重，请先运行 train.py 训练模型。已尝试: {weights}"
                )

    model = YOLO(str(weights))
    print(f"加载模型: {weights}")
    print(f"输入源: {source}")
    print(f"置信度阈值: {conf}")

    results = model.predict(
        source=source,
        conf=conf,
        save=True,
        project=save_dir,
        name=f"{MODEL_NAME}_detect",
        exist_ok=True,
    )

    # 统计检测到的目标数量  
    total = 0
    for r in results:
        n = len(r.boxes)
        total += n
        print(f"  {Path(r.path).name}: 检测到 {n} 个目标")
    print(f"\n总计检测到 {total} 个目标")
    return results


def main():
    parser = argparse.ArgumentParser(description="目标检测推理")
    parser.add_argument("--source", type=str, required=True, help="输入图像/文件夹/视频路径")
    parser.add_argument("--weights", type=str, default=None, help="模型权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    args = parser.parse_args()
    detect(args.source, args.weights, args.conf)


if __name__ == "__main__":
    main()
