# yolo-ui

基于 YOLO + PyQt6 的通用目标检测桌面应用。支持自定义权重、图像/批量检测、结果可视化与智能分析报告生成，可一键打包为 Windows 可执行文件。

## 功能特性

- **自定义权重加载**：启动后手动选择 `.pt` 权重文件，加载成功实时反馈状态，不局限于特定 YOLO 版本。
- **图像检测**：单张图片目标检测，带边界框、类别、置信度可视化。
- **批量检测**：文件夹批量推理，自动汇总统计。
- **智能分析报告**：内置规则引擎对检测结果做密度评估、置信度分析、处理建议；可选接入在线大模型 API 生成自然语言解读。
- **可移动闪屏**：启动时显示可拖动、可关闭的闪屏窗口。
- **一键打包**：通过 PyInstaller spec 打包为单文件 `yolo-ui.exe`（CPU 版 PyTorch，无需 CUDA 环境）。

## 项目结构

```
yolo-ui/                        # 仓库根目录
├── AGENTS.md                   # 项目说明与命令清单
├── README.md                   # 项目简介（本文件）
├── .gitignore
├── mydata2/                    # 数据集（800 张苹果图片，单类 "apple"，不入 git）
└── yolo-ui/                    # 应用源码
    ├── app.py                  # 主程序：PyQt6 GUI + 检测流程 + 闪屏
    ├── apple_cpu.spec          # PyInstaller 打包配置（CPU torch）
    ├── requirements.txt        # 依赖清单
    ├── splash.png              # 启动闪屏图片
    ├── yolov8n.pt              # YOLOv8n 预训练权重（示例）
    ├── llm/                    # 智能分析模块
    │   ├── __init__.py
    │   └── yolo_expert.py      # 规则引擎 + 在线大模型 API 解读
    ├── models/                 # 训练与推理脚本
    │   ├── detect.py           # 检测脚本
    │   ├── train.py            # 训练脚本
    │   └── weights/            # 权重文件目录
    ├── data/                   # 数据集配置
    │   ├── dataset.yaml
    │   └── prepare_data.py
    ├── tests/                  # 单元测试
    │   └── test_detection.py
    ├── download_weights.py     # 权重下载脚本
    └── dl_hf.py                # HuggingFace 下载辅助
```

> 数据集 `mydata2/` 因体积较大（约 281MB）未纳入 git，请按 `data/dataset.yaml` 的目录结构自行准备，或联系作者获取。

## 环境依赖

- Python 3.10+
- 主要依赖见 [yolo-ui/requirements.txt](yolo-ui/requirements.txt)，核心组件：
  - PyQt6（GUI 框架）
  - ultralytics（YOLO 检测）
  - torch / torchvision（**CPU 版**，避免 CUDA 依赖）
  - opencv-python（图像处理）

## 快速开始

### 1. 安装依赖

```bash
conda create -n yolo python=3.10 -y
conda activate yolo
pip install -r yolo-ui/requirements.txt
```

> 打包 exe 时务必使用 CPU 版 PyTorch（`torch==2.0.1+cpu`），否则会因 CUDA DLL 缺失导致 exe 启动失败。

### 2. 运行

```bash
python yolo-ui/app.py
```

启动后：
1. 闪屏显示约 2 秒后进入主界面。
2. 点击「📂 自定义权重」选择 `.pt` 权重文件，状态栏显示「✅ 模型加载成功」。
3. 选择图片执行检测，点击「🤖 智能解读」生成分析报告。

### 3. 打包为 exe

```bash
python -m PyInstaller yolo-ui/apple_cpu.spec --noconfirm
```

生成的 `yolo-ui/dist/yolo-ui.exe` 为单文件可执行程序。

## 智能分析实现原理

智能分析模块位于 [yolo-ui/llm/yolo_expert.py](yolo-ui/llm/yolo_expert.py)，采用 **「本地规则引擎优先 + 在线大模型可选」** 的双层架构，保证离线可用，同时支持接入大模型增强解读。

### 调用链路

```
用户点击「🤖 智能解读」
        ↓
yolo-ui/app.py: on_interpret()
        ↓ 传入 self.last_detections（检测结果列表）
yolo-ui/llm/yolo_expert.py: interpret(detections, image_name, use_api)
        ↓
┌─────────────────────────────────────────────┐
│  use_api=True?                              │
│   ├─ 是 → api_interpret() 调在线大模型       │
│   │        成功 → 返回自然语言解读            │
│   │        失败/未配置 → 回退 ↓              │
│   └─ 否 → local_interpret() 本地规则引擎     │
└─────────────────────────────────────────────┘
        ↓
报告文本追加到 GUI 的 report_text 区域
```

### 本地规则引擎（`local_interpret`）

完全离线，基于检测结果统计量生成结构化报告，分三部分：

1. **检测结果概览**：目标数量、平均置信度、置信度评估、目标密度等级。
2. **目标密度分析**：`_grade_density()` 按数量分级（无目标 / 稀疏 / 适中 / 较多 / 密集），给出分布建议（如「分区域细查」）。
3. **数据质量**：`_analyze_confidence()` 评估整体可信度，标记低置信度目标（<0.4）数量，提示是否需要人工复核。

### 批量报告（`generate_batch_report`）

对多张图像的检测结果汇总：总图数、总目标数、平均每图目标数，逐图明细表（图名 / 目标数 / 平均置信度 / 密度等级），并给出整体建议。

### 在线大模型 API（`api_interpret`，可选）

通过环境变量配置 OpenAI 兼容接口：

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `LLM_API_KEY` | API 密钥（未设置则跳过 API，用本地引擎） | — |
| `LLM_BASE_URL` | 接口地址 | `https://api.openai.com/v1` |
| `LLM_MODEL` | 模型名 | `gpt-3.5-turbo` |

将检测统计量组装为 prompt，调用大模型生成 150 字以内的自然语言分析。API 调用失败时自动回退到本地规则引擎，保证稳定性。

### 设计要点

- **离线优先**：无 API 配置时完全本地运行，零外部依赖。
- **平滑降级**：API 异常自动回退，不影响主流程。
- **通用化**：分析逻辑基于「目标数量 + 置信度」通用指标，不绑定特定检测类别。

## 测试

```bash
python yolo-ui/tests/test_detection.py
```

覆盖模型加载、推理、绘图、报告生成等核心流程。

## 许可证

本项目仅供学习与交流使用。
