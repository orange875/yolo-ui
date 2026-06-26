# -*- coding: utf-8 -*-
"""
yolo-ui 单元测试 (unittest, 无需第三方测试框架)
================================
验证 exe 实际执行的核心代码路径：
  1. load_model() 能找到并加载 yolo_best.pt
  2. model.predict(device='cpu') 在 CPU 下可正常推理（与 exe 中调用一致）
  3. draw_results() 能在图像上绘制检测框，输出尺寸与输入一致
  4. llm.yolo_expert.generate_batch_report() / local_interpret() 能生成非空报告

运行：
    D:\\anaconda\\envs\\yolo\\python.exe tests/test_detection.py
"""
import sys
import unittest
from pathlib import Path

import cv2

# 将项目根目录加入 sys.path，使 app / llm 可被导入
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import load_model, draw_results  # noqa: E402
from llm.yolo_expert import generate_batch_report, local_interpret  # noqa: E402

# 测试用资源
WEIGHTS = PROJECT_ROOT / "models" / "weights" / "yolo_best.pt"
SAMPLE_IMAGE = PROJECT_ROOT / "runs" / "detect" / "apple_count" / "image-605.jpg"


class DetectionTest(unittest.TestCase):
    """检测管线测试（与 exe 内调用一致）"""

    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.img = cv2.imread(str(SAMPLE_IMAGE))
        assert cls.img is not None, f"无法读取样本图像: {SAMPLE_IMAGE}"

    def test_weights_exist(self):
        self.assertTrue(WEIGHTS.exists(), f"权重文件不存在: {WEIGHTS}")

    def test_sample_image_exists(self):
        self.assertTrue(SAMPLE_IMAGE.exists(), f"样本图像不存在: {SAMPLE_IMAGE}")

    def test_load_model(self):
        self.assertIsNotNone(self.model)
        self.assertTrue(hasattr(self.model, "predict"))

    def test_predict_on_cpu(self):
        """CPU 推理：与 exe 中 model.predict(..., device='cpu') 完全一致"""
        results = self.model.predict(source=str(SAMPLE_IMAGE), conf=0.25,
                                     verbose=False, device="cpu")
        self.assertIsNotNone(results)
        self.assertGreater(len(results), 0)
        r = results[0]
        self.assertTrue(hasattr(r, "boxes"))
        if len(r.boxes) > 0:
            self.assertEqual(len(r.boxes.conf.tolist()), len(r.boxes.xyxy.tolist()))

    def test_draw_results_shape(self):
        """draw_results 输出应与输入图像同尺寸"""
        results = self.model.predict(source=str(SAMPLE_IMAGE), conf=0.25,
                                     verbose=False, device="cpu")
        r = results[0]
        if len(r.boxes) > 0:
            boxes = r.boxes.xyxy.tolist()
            confs = r.boxes.conf.tolist()
        else:
            boxes, confs = [], []
        out = draw_results(self.img, boxes, confs)
        self.assertEqual(out.shape, self.img.shape)
        self.assertGreater(out.size, 0)


class LlmReportTest(unittest.TestCase):
    """LLM 报告生成测试"""

    def test_generate_batch_report(self):
        fake = [
            {"image": "image-605.jpg", "count": 5, "confidences": [0.9, 0.8, 0.7, 0.6, 0.5]},
            {"image": "image-606.jpg", "count": 0, "confidences": []},
        ]
        report = generate_batch_report(fake)
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)
        self.assertIn("yolo-ui", report)
        self.assertIn("批量分析报告", report)
        self.assertIn("2 张", report)   # 共 2 张图像
        self.assertIn("5 个", report)   # 共 5 个目标

    def test_local_interpret(self):
        detections = [{"confidence": 0.92}, {"confidence": 0.78}, {"confidence": 0.61}]
        text = local_interpret(detections, image_name="image-605.jpg")
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)
        self.assertIn("3", text)  # 应提及目标数量 3


if __name__ == "__main__":
    unittest.main(verbosity=2)
