# -*- coding: utf-8 -*-
"""下载YOLOv8n预训练权重 - 尝试HuggingFace镜像"""
import urllib.request
import ssl

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

mirrors = [
    "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt",
    "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n.pt",
    "https://hf-mirror.com/ultralytics/assets/resolve/main/yolov8n.pt",
]

dst = "yolov8n.pt"
for i, url in enumerate(mirrors):
    print(f"[{i+1}/{len(mirrors)}] 尝试: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            data = resp.read()
        if len(data) > 100000:
            with open(dst, "wb") as f:
                f.write(data)
            print(f"成功! {len(data)/1024/1024:.1f}MB -> {dst}")
            break
        else:
            print(f"文件过小({len(data)}字节)")
    except Exception as e:
        print(f"失败: {e}")
else:
    print("全部失败")
