# llm 模块：通用目标检测大模型交互与智能解读
from .yolo_expert import interpret, generate_batch_report, local_interpret

__all__ = ["interpret", "generate_batch_report", "local_interpret"]
