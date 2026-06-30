from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(r"E:\policy_agent\codex_v3_work")
INFILE = ROOT / "inputs" / "shard_30.jsonl"
OUTFILE = ROOT / "outputs" / "shard_30.events.jsonl"


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def pick_theme(title: str, content: str) -> str:
    t = title
    if "医保" in t or "医疗保险" in t:
        return "医疗卫生"
    if "抗肿瘤" in t or "肥胖症" in t or "医疗质量" in t or "中医药" in t:
        return "医疗卫生"
    if "药品目录" in t or "麻醉药品" in t or "精神药品" in t:
        return "医药"
    if "低空经济" in t:
        return "先进制造"
    if "通信" in t or "信息通信" in t or "数字化" in t or "互联网应用程序" in t:
        return "数字经济"
    if "稀土" in t:
        return "有色金属"
    if "碳达峰" in t or "碳足迹" in t or "新污染物" in t or "建筑垃圾" in t:
        return "环保"
    if "财政" in t or "预算" in t or "税" in t:
        return "金融"
    if "房地产" in t or "住房" in t or "建筑" in t or "智能建造" in t:
        return "房地产"
    if "消费" in t or "商业" in t or "兑奖" in t:
        return "消费"
    if "农业" in t or "食堂" in t or "农民" in t or "食物" in t or "食品" in t:
        return "食品农业"
    if "海关" in t or "通关" in t or "贸易" in t or "自贸" in t or "外汇" in t:
        return "对外开放"
    if "金融" in t or "保险" in t or "银行" in t or "证券" in t or "基金" in t or "资管" in t:
        return "金融"
    if "交通" in t or "道路客运" in t or "航空口岸" in t:
        return "交通运输"
    if "教育" in t or "教师" in t or "高校" in t:
        return "教育"
    if "消防" in t:
        return "安全生产"
    return "其他"


def infer_tool(title: str, content: str) -> str:
    t = title + content[:500]
    if any(k in t for k in ["实施办法", "管理办法", "规定", "标准", "指南", "目录"]):
        return "监管收紧" if any(k in t for k in ["整治", "安全", "规范", "监管", "标准"]) else "产业规划"
    if any(k in t for k in ["通知", "意见", "方案", "行动", "工作要点"]):
        if any(k in t for k in ["支持", "促进", "培育", "专项行动", "专项"]):
            return "产业规划"
        if any(k in t for k in ["监管", "整治", "规范", "安全", "质量", "风险"]):
            return "监管收紧"
        return "产业规划"
    if "保险" in t:
        return "监管收紧"
    if "税" in t or "税收" in t:
        return "税收优惠"
    if "资金" in t or "预算" in t:
        return "财政支持"
    if "市场" in t and "试点" in t:
        return "资本市场改革"
    return "其他"


def direction_for(title: str, content: str, theme: str, tool: str) -> str:
    t = title + content[:1200]
    neg_hits = ["整治", "收紧", "规范", "监管", "安全", "淘汰", "限制", "约束", "处罚", "风险", "降价", "控费", "检查", "禁止"]
    pos_hits = ["支持", "促进", "推进", "试点", "培育", "优化", "便利", "下沉", "创新", "提升", "扩容", "减免", "专项行动"]
    if any(k in t for k in neg_hits) and not any(k in t for k in ["支持", "促进"]):
        return "negative"
    if any(k in t for k in pos_hits):
        return "positive"
    return "neutral"


def period_for(title: str, content: str) -> str:
    t = title + content[:800]
    if any(k in t for k in ["2025—2027", "2024—2026", "2024—2025", "2035", "2029", "五年", "长期"]):
        return "long"
    if any(k in t for k in ["试点", "行动方案", "通知", "意见", "办法", "指南", "工作要点", "专项"]):
        return "medium"
    return "short"


def strength_for(title: str, content: str, direction: str, theme: str) -> float:
    t = title + content[:1200]
    if any(k in t for k in ["国家战略", "长期机制", "重大规划", "五年", "2035", "2029", "全国推广", "大规模支持"]):
        s = 5
    elif any(k in t for k in ["试点", "专项行动", "专项", "资金", "明确部署"]):
        s = 4
    elif any(k in t for k in ["通知", "办法", "意见", "方案", "指南", "目录"]):
        s = 3
    elif any(k in t for k in ["原则", "鼓励", "倡导", "支持"]):
        s = 2
    else:
        s = 1
    if direction == "neutral":
        s = min(s, 2)
    return s / 5.0


def evidence_sentences(title: str, content: str) -> list[str]:
    raw = re.split(r"[。！？\n]", content)
    cand = [x.strip() for x in raw if x.strip()]
    out = []
    for s in cand:
        if any(k in s for k in ["印发", "通知", "公告", "意见", "方案", "办法", "指南", "试点", "支持", "促进", "整治", "收紧", "规范", "调整", "开展"]):
            out.append(s[:120])
        if len(out) >= 2:
            break
    if not out:
        out = [title]
    return out[:2]


def build_industries(theme: str, title: str, content: str, direction: str) -> list[str]:
    t = title + content[:1200]
    inds = []
    if theme == "医疗卫生":
        inds = ["医疗卫生", "医药"] if "药品" in t or "抗肿瘤" in t else ["医疗卫生"]
    elif theme == "金融":
        inds = ["金融", "保险"] if "保险" in t else ["金融"]
    elif theme == "交通运输":
        inds = ["交通运输", "航空机场"] if "航空" in t else ["交通运输"]
    elif theme == "房地产":
        inds = ["房地产", "建筑装饰"] if "建筑" in t else ["房地产"]
    elif theme == "食品农业":
        inds = ["食品农业", "农林牧渔"]
    elif theme == "环保":
        inds = ["环保", "化工"] if "新污染物" in t else ["环保"]
    elif theme == "数字经济":
        inds = ["通信", "计算机"] if "互联网" in t or "数字化" in t else ["通信"]
    elif theme == "先进制造":
        inds = ["低空经济", "计算机"] if "低空" in t else ["先进制造"]
    elif theme == "对外开放":
        inds = ["贸易", "航空机场"] if "航空" in t else ["贸易"]
    else:
        inds = [theme]
    return inds[:3]


def main() -> None:
    events = []
    with INFILE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            title = doc.get("title", "")
            content = doc.get("content_clean", "")
            theme = pick_theme(title, content)
            tool = infer_tool(title, content)
            direction = direction_for(title, content, theme, tool)
            period = period_for(title, content)
            strength = strength_for(title, content, direction, theme)
            evidence = evidence_sentences(title, content)
            inds = build_industries(theme, title, content, direction)
            pub = doc.get("publish_date")
            src = doc.get("source_org", "")
            pid = doc.get("policy_id")
            for idx, ind in enumerate(inds, 1):
                ev = {
                    "event_id": f"{pid}_codexv3_{idx}",
                    "source_doc_id": pid,
                    "source": src,
                    "pub_date": pub[:10] if isinstance(pub, str) and len(pub) >= 10 else pub,
                    "industry": ind,
                    "direction": direction,
                    "period": period,
                    "theme": theme,
                    "tool_type": tool,
                    "strength": round(strength if idx == 1 else max(0.1, strength - 0.1), 2),
                    "evidence": evidence,
                    "extract_confidence": round(0.72 if len(evidence) == 1 else 0.84, 2),
                }
                events.append(ev)

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTFILE.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    print(len(events))


if __name__ == "__main__":
    main()
