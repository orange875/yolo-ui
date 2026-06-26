# yolo-ui — Agent guide

## Entrypoints

- `yolo-ui/app.py` — Main GUI (PyQt6). Run: `python app.py`
- `yolo-ui/models/train.py` — Training with YOLOv8n. Args: `[epochs] [batch] [imgsz] [model_name]`
- `yolo-ui/models/detect.py` — CLI inference: `python detect.py --source <path> [--weights ...] [--conf 0.25]`

## Commands

```powershell
# Install
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# Run app
python yolo-ui/app.py

# Run tests (uses unittest, no framework needed)
D:\anaconda\envs\yolo\python.exe yolo-ui/tests/test_detection.py

# Train
python yolo-ui/models/train.py [epochs] [batch] [imgsz] [model_name]

# CLI detect
python yolo-ui/models/detect.py --source <img_or_dir> --conf 0.25

# PyInstaller CPU-only build
# 1. Install CPU-only torch into .cputorch first:
pip install --target yolo-ui/.cputorch --no-deps torch==2.0.1+cpu torchvision==0.15.2+cpu --index-url https://download.pytorch.org/whl/cpu
# 2. Build:
D:\anaconda\envs\yolo\python.exe -m PyInstaller yolo-ui/apple_cpu.spec --noconfirm
```

## Key facts

- **Python 3.10** required. Conda env named `yolo` is assumed.
- **PyQt6** (not PySide6). Qt6 import paths differ from Qt5.
- **Weights are NOT auto-loaded** on startup. User must click "📂 自定义权重" to select a `.pt` file.
- All inference uses `device='cpu'` — no GPU in the GUI path.
- Weight search order defined in `app.py:WEIGHTS_PATHS`. Place `yolo_best.pt` beside the exe for portable use.
- Tests use built-in `unittest`, not pytest. Run with the conda env's Python interpreter directly.
- `dataset.yaml` (`yolo-ui/data/dataset.yaml`) has hardcoded absolute `path:` — must be updated per machine.
- LLM module (`yolo-ui/llm/yolo_expert.py`) uses a local rules engine by default. Optional OpenAI-compatible API can be enabled via env vars `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`.
- PyInstaller spec (`apple_cpu.spec`) uses a CPU-only torch directory (`.cputorch`) placed beside the spec file. CUDA DLLs and `.lib` files are stripped. Native PyInstaller Splash is disabled; a PyQt6 `SplashWindow` in `app.py` handles splash.
- Dataset lives in `mydata2/` (800 apple images, single class "apple").
- `yolo-ui/build/` and `yolo-ui/dist/` are PyInstaller output (git-ignored).
