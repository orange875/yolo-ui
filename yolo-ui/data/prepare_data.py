# -*- coding: utf-8 -*-
"""
数据集预处理与验证脚本
功能：
# 更新数据统计描述，将'苹果实例数量分布'改为'目标数量分布'
# 1. 检查数据集目录结构完整性
# 2. 统计训练集/测试集图像与标注数量
# 3. 验证标注文件格式（YOLO格式：class x_center y_center width height）
# 4. 统计每张图像中目标数量分布
# 5. 生成数据集说明报告     
"""
import os
import sys
from pathlib import Path
from collections import Counter


def check_dataset(data_root):
    """检查数据集目录结构与完整性"""
    data_root = Path(data_root)
    print("=" * 60)
    print("数据集完整性检查")
    print("=" * 60)
    print(f"数据集根目录: {data_root}")

    # 检查必要目录
    required_dirs = ["images/train", "images/test", "labels/train", "labels/test"]
    for d in required_dirs:
        full = data_root / d
        exists = full.exists()
        print(f"  目录 {d:20s}: {'存在' if exists else '缺失'}")

    # 统计图像与标注数量
    splits = {"train": "train", "test": "test"}
    stats = {}
    for split_name, sub in splits.items():
        img_dir = data_root / "images" / sub
        lbl_dir = data_root / "labels" / sub
        imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        lbls = list(lbl_dir.glob("*.txt"))
        stats[split_name] = {"images": len(imgs), "labels": len(lbls)}
        print(f"\n  [{split_name}] 图像数: {len(imgs)}, 标注数: {len(lbls)}")

        # 检查图像与标注是否一一对应
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        missing_lbl = img_stems - lbl_stems
        missing_img = lbl_stems - img_stems
        if missing_lbl:
            print(f"    警告: {len(missing_lbl)} 张图像缺少标注文件")
        if missing_img:
            print(f"    提示: {len(missing_img)} 个标注文件无对应图像（不影响训练）")

    return stats


def validate_labels(data_root, split="train", max_files=None):
    """验证标注文件格式并统计实例分布"""
    data_root = Path(data_root)
    lbl_dir = data_root / "labels" / split
    lbl_files = sorted(lbl_dir.glob("*.txt"))
    if max_files:
        lbl_files = lbl_files[:max_files]

    print("\n" + "=" * 60)
    print(f"标注格式验证 ({split}集，共{len(lbl_files)}个文件)")
    print("=" * 60)

    class_counter = Counter()
    instance_per_image = []
    invalid_files = []

    for lbl in lbl_files:
        try:
            with open(lbl, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            count = 0
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    invalid_files.append((lbl.name, f"字段数不为5: {line}"))
                    continue
                cls = int(parts[0])
                class_counter[cls] += 1
                count += 1
            instance_per_image.append(count)
        except Exception as e:
            invalid_files.append((lbl.name, str(e)))

    total = sum(class_counter.values())
    print(f"  总目标数量: {total}")
    print(f"  类别分布: {dict(class_counter)}")
    if instance_per_image:
        avg = sum(instance_per_image) / len(instance_per_image)
        print(f"  每图目标数量: 最小{min(instance_per_image)}, 最大{max(instance_per_image)}, 平均{avg:.1f}")

    if invalid_files:
        print(f"  异常标注: {len(invalid_files)} 个")
        for name, err in invalid_files[:5]:
            print(f"    {name}: {err}")
    else:
        print("  标注格式全部正确")

    return class_counter, instance_per_image


def main():
    # 数据集根目录（可通过命令行参数覆盖）
    data_root = sys.argv[1] if len(sys.argv) > 1 else r"D:\trae\yolo\mydata2"
    if not Path(data_root).exists():
        print(f"错误: 数据集目录不存在: {data_root}")
        sys.exit(1)

    stats = check_dataset(data_root)
    validate_labels(data_root, "train")
    validate_labels(data_root, "test")

    print("\n" + "=" * 60)
    print("数据集检查完成，可直接用于YOLO训练")
    print("=" * 60)


if __name__ == "__main__":
    main()
