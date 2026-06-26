# -*- coding: utf-8 -*-
"""
通用目标检测智能解读模块
================================
本模块实现检测结果的智能解读与报告生成。

设计思路：
1. 优先使用本地轻量规则引擎生成结构化解读（保证离线可运行，无需API密钥）
2. 可选支持接入在线大模型API（OpenAI兼容接口）做自然语言解读
   - 通过环境变量 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 配置
   - 未配置时自动回退到本地规则引擎

应用场景：
- 检测结果智能解读：根据目标数量、置信度、分布给出分析建议
- 自动报告生成：将检测结果整理为可读的分析报告
- 智能问答：基于检测结果回答常见问题
"""
import os
import json
from datetime import datetime


# ==================== 本地规则引擎（离线可用） ====================

def _grade_density(count):
    """根据目标数量评估密度等级"""
    if count == 0:
        return "无目标", "未检测到目标，可能为空场景或目标不在视野内。"
    elif count <= 5:
        return "稀疏", "目标数量较少，分布较为分散。"
    elif count <= 15:
        return "适中", "目标数量适中，分布较为合理。"
    elif count <= 30:
        return "较多", "目标数量较多，注意目标间相互遮挡的情况。"
    else:
        return "密集", "目标高度密集，建议分区域分析以提升准确性。"


def _analyze_confidence(confs):
    """分析检测置信度"""
    if not confs:
        return 0.0, "无数据"
    avg = sum(confs) / len(confs)
    low = sum(1 for c in confs if c < 0.4)
    if avg >= 0.7:
        quality = "高置信度，检测结果可靠"
    elif avg >= 0.5:
        quality = "中等置信度，部分目标可能存在误检"
    else:
        quality = "低置信度，建议人工复核"
    if low > 0:
        quality += f"（{low}个目标置信度偏低）"
    return avg, quality


def local_interpret(detections, image_name="图像"):
    """
    本地规则引擎：根据检测结果生成智能解读文本
    参数:
        detections: 检测结果列表，每项含 confidence
        image_name: 图像名称
    返回:
        解读文本字符串
    """
    count = len(detections)
    confs = [d.get("confidence", 0) for d in detections]
    avg_conf, conf_desc = _analyze_confidence(confs)
    density, advice = _grade_density(count)

    lines = []
    lines.append(f"【{image_name} 智能分析报告】")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(f"一、检测结果概览")
    lines.append(f"  检测到目标数量：{count} 个")
    lines.append(f"  平均置信度：{avg_conf:.2%}")
    lines.append(f"  置信度评估：{conf_desc}")
    lines.append(f"  目标密度：{density}")
    lines.append("")
    lines.append(f"二、目标密度分析")
    lines.append(f"  {advice}")
    if count > 0:
        lines.append(f"  目标分布等级：{density}")
        lines.append(f"  建议分析策略：{'分区域细查' if count > 15 else '整体分析'}")
    lines.append("")
    lines.append(f"三、数据质量")
    if avg_conf >= 0.6:
        lines.append(f"  检测结果可信度高，可用于后续分析。")
    else:
        lines.append(f"  检测结果存在不确定性，建议结合多角度图像综合判断。")
    return "\n".join(lines)


def generate_batch_report(all_results):
    """
    批量检测结果报告生成
    参数:
        all_results: 列表，每项为 dict {image, count, confidences}
    返回:
        报告文本
    """
    total_images = len(all_results)
    total_targets = sum(r["count"] for r in all_results)
    avg_per_image = total_targets / total_images if total_images else 0

    lines = []
    lines.append("=" * 50)
    lines.append("yolo-ui - 批量分析报告")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 50)
    lines.append("")
    lines.append(f"分析图像总数：{total_images} 张")
    lines.append(f"检测目标总数：{total_targets} 个")
    lines.append(f"平均每图目标数：{avg_per_image:.1f} 个")
    lines.append("")
    lines.append("逐图明细：")
    lines.append(f"{'图像名':<25}{'目标数':<10}{'平均置信度':<12}{'密度等级'}")
    lines.append("-" * 60)
    for r in all_results:
        confs = r.get("confidences", [])
        avg_c = sum(confs) / len(confs) if confs else 0
        density, _ = _grade_density(r["count"])
        name = r["image"][:23]
        lines.append(f"{name:<25}{r['count']:<10}{avg_c:<12.2%}{density}")
    lines.append("")
    lines.append("总结：")
    if avg_per_image > 20:
        lines.append("  整体目标量较大，属于密集目标，建议分区域处理以提升精度。")
    elif avg_per_image > 5:
        lines.append("  整体目标量适中，目标分布状态良好。")
    else:
        lines.append("  整体目标量偏低，建议检查目标密度与分布是否正常。")
    return "\n".join(lines)


# ==================== 在线大模型API（可选） ====================

def api_interpret(detections, image_name="图像"):
    """
    调用在线大模型API进行自然语言解读（OpenAI兼容接口）
    需配置环境变量：
        LLM_API_KEY: API密钥
        LLM_BASE_URL: 接口地址（默认 https://api.openai.com/v1）
        LLM_MODEL: 模型名称（默认 gpt-3.5-turbo）
    未配置时返回 None，由调用方回退到本地引擎。
    """
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    try:
        import openai
    except ImportError:
        return None

    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("LLM_MODEL", "gpt-3.5-turbo")

    count = len(detections)
    confs = [d.get("confidence", 0) for d in detections]
    avg_conf = sum(confs) / len(confs) if confs else 0

    prompt = (
        f"你是一位通用目标检测与计算机视觉专家。请根据以下检测结果生成一段简洁的中文分析：\n"
        f"图像名称：{image_name}\n"
        f"检测到目标数量：{count} 个\n"
        f"平均置信度：{avg_conf:.2%}\n"
        f"请给出目标密度评估、分布特征分析和处理建议，150字以内。"
    )

    try:
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是通用目标检测专家，请用专业但通俗的中文回答。"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=300,
            temperature=0.7,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"[LLM] API调用失败: {e}，回退到本地引擎")
        return None


def interpret(detections, image_name="图像", use_api=False):
    """
    智能解读入口：优先API，回退本地引擎
    参数:
        detections: 检测结果列表
        image_name: 图像名
        use_api: 是否尝试调用在线API
    返回:
        解读文本
    """
    if use_api:
        api_result = api_interpret(detections, image_name)
        if api_result:
            return api_result
    return local_interpret(detections, image_name)


if __name__ == "__main__":
    # 自测
    demo = [{"confidence": 0.92}, {"confidence": 0.85}, {"confidence": 0.71}]
    print(interpret(demo, "demo.jpg"))
