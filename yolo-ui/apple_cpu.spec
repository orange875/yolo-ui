# -*- mode: python ; coding: utf-8 -*-
"""
精简版 PyInstaller 打包配置 (CPU-only)
======================================
使用 CPU-only PyTorch，排除 CUDA 相关库，大幅减小体积
构建: pyinstaller apple_cpu.spec
"""
import sys as _sys
import os as _os

# ============================================================================
# 关键：在 spec 执行的最前面把 CPU-only torch 目录插入 sys.path 首位。
# 这样 collect_all('torch') 会从 CPU torch 目录收集，而非 conda 环境的 CUDA torch。
# 之前用 PYTHONPATH 环境变量不可靠（临时目录被清理、环境变量未设置等），
# 硬编码到 spec 文件里更可靠。
# CPU torch 安装命令：
#   pip install --target .cputorch --no-deps torch==2.0.1+cpu torchvision==0.15.2+cpu \
#       --index-url https://download.pytorch.org/whl/cpu
# 注：spec 文件由 PyInstaller exec 执行，无 __file__，用 SPECPATH（PyInstaller 注入）。
# ============================================================================
_spec_dir = globals().get('SPECPATH', _os.getcwd())
_CPUTORCH = _os.path.join(_spec_dir, '.cputorch')
if _CPUTORCH not in _sys.path:
    _sys.path.insert(0, _CPUTORCH)

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

datas = []
binaries = []
hiddenimports = []

# 仅收集必要库
for pkg in ['ultralytics', 'PyQt6', 'cv2']:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# torch CPU-only
# ============================================================================
# 关键：必须使用 CPU-only 版 torch 构建，不能用 CUDA 版。
# 原因：CUDA 版 torch 的 torch_python.dll 对 torch_cuda.dll 是 **硬导入**
# （非 delay-load），而 torch_cuda.dll 又依赖 cublas/cusparse/cudnn 等 CUDA
# 运行时 DLL（不在 torch/lib 内，来自 CUDA Toolkit），目标机器没装 CUDA 时
# `import torch` 直接 WinError 126 崩溃。剔除 CUDA DLL 也不行——torch_python.dll
# 自身就加载不起来。
# 解决：构建时把 CPU 版 torch（pip install torch==2.0.1+cpu）所在目录通过
# PYTHONPATH 前置，使 collect_all('torch') 抓取 CPU torch（无 torch_cuda.dll）。
# 训练环境（CUDA torch）不受影响。
# 构建命令（PowerShell）：
#   $env:PYTHONPATH = "<cputorch 目录>"
#   D:\anaconda\envs\yolo\python.exe -m PyInstaller apple_cpu.spec --noconfirm
# 下方 CUDA-DLL 过滤作为防御性兜底（CPU torch 下应为 0 命中）。
# ============================================================================
import os as _os, re as _re
torch_d, torch_b, torch_h = collect_all('torch')
datas += torch_d
binaries += torch_b
hiddenimports += torch_h
# CUDA 依赖 DLL 文件名前缀/全名（按 basename 匹配，忽略路径）
_cuda_dll_pat = _re.compile(
    r'^(torch_cuda|c10_cuda|caffe2_nvrtc|cupti64|nvToolsExt64|nvfuser_codegen|'
    r'cudnn|cudart|cublas|cufft|curand|cusolver|cusparse|nvrtc|nccl|nvjpeg|'
    r'nvrtc-builtins)',
    _re.IGNORECASE)

hiddenimports += ['numpy', 'PIL', 'PIL.Image', 'llm', 'llm.yolo_expert']

# 修复 pkg_resources 运行时钩子报错：No module named 'jaraco'
# 原因：setuptools 80.x 的 pkg_resources 在 __init__ 顶部执行
#   `from jaraco.text import ...` 和 `from platformdirs import ...`
# 这些原本 vendored 在 setuptools/_vendor 下，PyInstaller 不会自动收集，
# 导致打包后 pkg_resources import 失败、exe 启动即崩溃。
# 解决：在环境内安装真实的顶层包 jaraco.text / platformdirs，并用
# collect_all 将其子模块与数据完整打包进来。
for _pkg in ['jaraco', 'platformdirs', 'more_itertools', 'pkg_resources']:
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h

# 模型权重 + LLM模块 + 闪屏图
# splash.png 必须打包进 _MEIPASS：app.py 的 SplashWindow 用
# PROJECT_ROOT/'splash.png' 加载（PROJECT_ROOT=_MEIPASS）。
# spec 顶部 Splash('splash.png', ...) 仅用于 bootloader 阶段显示，
# 不会自动解压到 _MEIPASS，必须在此显式加入 datas。
datas += [('models/weights/yolo_best.pt', '.')]
datas += [('llm', 'llm')]
datas += [('splash.png', '.')]

a = Analysis(
    ['app.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 排除 CUDA 相关（CPU-only 构建）
        'torch.cuda',
        'torch.backends.cudnn',
        'torch.utils.cpp_extension',
        # nvfuser 是 CUDA 专用 JIT 融合引擎，CPU 推理用不到；
        # yolo 环境内的 nvfuser/_C.pyd 是 CUDA 编译产物，打包进来会在
        # 被间接 import 时触发 c10_cuda/torch_cuda 加载失败。
        'nvfuser',
        # 排除 onnxruntime（DLL 初始化失败，且我们只用 .pt 权重）
        'onnxruntime',
        'onnxruntime.capi',
        'onnxruntime.training',
        'onnx',
        # 排除不需要的库（注意：tkinter 需保留，PyInstaller Splash 依赖 tcl/tk）
        'IPython',
        'jupyter',
        'notebook',
        'torchaudio',
        'pytest',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ===== 剔除 CUDA 相关 DLL（CPU-only 构建）=====
# Analysis 通过 PE 依赖分析会把 torch/lib 下的 torch_cuda.dll / cudnn*.dll /
# nvfuser_codegen.dll 等加入 a.binaries。这些 DLL 依赖 cudart64_xxx.dll，
# 而 CPU-only 包不打包 CUDA 运行时，启动时 torch 预加载它们会抛 WinError 126。
# torch_cpu.dll 仅依赖 c10.dll / fbgemm.dll / asmjit.dll 等 CPU 库，移除 CUDA DLL 安全。
def _is_cuda_bin(_entry):
    _dst = _entry[0]  # TOC 第一项为目标相对路径，如 'torch/lib/nvfuser_codegen.dll'
    return _cuda_dll_pat.match(_os.path.basename(_dst)) is not None

_before = len(a.binaries)
a.binaries = [b for b in a.binaries if not _is_cuda_bin(b)]
_dropped = _before - len(a.binaries)
print(f'[spec] CUDA binaries dropped: {_dropped} (of {_before} total)')

# ===== 剔除 .lib 文件（导入库/静态库）=====
# .lib 是链接期产物，运行时只需对应的 .dll。collect_all('torch') 把 torch/lib 下的
# dnnl.lib / c10.lib 等 17 个 .lib 收进 a.datas（当数据文件）。UPX/CArchive 压缩后
# exe 启动解压会报：
#   Failed to extract torch\lib\dnnl.lib: decompression resulted in return code -1
# 导致进程直接退出。剔除所有 .lib 安全且减小体积（binaries 与 datas 都过滤）。
_before_lib = len(a.binaries) + len(a.datas)
a.binaries = [b for b in a.binaries if not _os.path.basename(b[0]).lower().endswith('.lib')]
a.datas = [d for d in a.datas if not _os.path.basename(d[0]).lower().endswith('.lib')]
print(f'[spec] .lib files dropped: {_before_lib - len(a.binaries) - len(a.datas)}')

# ===== Splash 策略 =====
# 不使用 PyInstaller 原生 Splash（bootloader 的 tk 窗口）。
# 原因：原生 tk splash 在 exe 里无法被 pyi_splash.close() 可靠关闭，
# 会残留并挡住主窗口；且 tk 事件循环与 PyQt6 可能冲突，导致
# 自定义 SplashWindow 的 finished 信号链异常、主窗口不显示。
# 改用 app.py 内的 SplashWindow（PyQt6）独自负责闪屏：
#   双击 exe → onefile 解压 → Python 启动 → SplashWindow 显示 2s → 主窗口
# splash.png 通过上方 datas 打包到 _MEIPASS，供 SplashWindow 加载。
splash = None

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='yolo-ui',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=['torch/*.dll', 'PyQt6/*.dll'],
    console=False,  # GUI程序，无控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
