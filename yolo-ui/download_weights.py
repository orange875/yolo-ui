# -*- coding: utf-8 -*-
"""下载YOLOv8n预训练权重，尝试多个镜像源"""
import urllib.request
import os
import ssl

# 关闭SSL验证（部分镜像证书问题）
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

mirrors = [
    "https://ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "https://mirror.ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "https://gh.api.99988866.xyz/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "https://objects.githubusercontent.com/github-production-release-asset-2e65be/513187508/yolov8n.pt",
]

dst = "yolov8n.pt"
for i, url in enumerate(mirrors):
    print(f"[{i+1}/{len(mirrors)}] 尝试下载: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            data = resp.read()
        if len(data) > 100000:  # 至少100KB
            with open(dst, "wb") as f:
                f.write(data)
            print(f"成功! 文件大小: {len(data)/1024/1024:.1f}MB, 保存到: {os.path.abspath(dst)}")
            break
        else:
            print(f"文件过小({len(data)}字节)，可能不是有效文件")
    except Exception as e:
        print(f"失败: {e}")
else:
    print("所有镜像均下载失败！")
    print("请手动下载 yolov8n.pt 并放到当前目录:")
    print("  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt")
