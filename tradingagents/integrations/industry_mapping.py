"""Normalize two messy industry vocabularies onto the 31 SW L1 (申万一级 2021) names.

- Tushare ``stock_basic.industry`` uses ~110 legacy fine-grained names
  (白酒 / 空运 / 煤炭开采 …).
- policy_gate event data carries ~96 LLM-extracted names that mix true SW L1
  names with themes (低空经济 / 数字经济) and synonyms (医药 / 医药生物 / 医疗卫生).

Both are mapped to the canonical SW L1 set so a ticker's industry and the
policy memory can actually meet. Mappings marked "theme/broad" are judgement
calls — tune freely.
"""

from __future__ import annotations

# 申万一级 2021 (31)
SW_L1: frozenset[str] = frozenset(
    {
        "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "家用电器",
        "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业", "交通运输",
        "房地产", "商贸零售", "社会服务", "综合", "建筑材料", "建筑装饰",
        "电力设备", "机械设备", "国防军工", "汽车", "计算机", "传媒",
        "通信", "银行", "非银金融", "煤炭", "石油石化", "环保", "美容护理",
    }
)


# Tushare legacy industry -> SW L1
TUSHARE_TO_SW: dict[str, str] = {
    "IT设备": "计算机", "专用机械": "机械设备", "中成药": "医药生物", "乳制品": "食品饮料",
    "互联网": "传媒", "仓储物流": "交通运输", "供气供热": "公用事业", "保险": "非银金融",
    "元器件": "电子", "全国地产": "房地产", "公共交通": "交通运输", "公路": "交通运输",
    "其他商业": "商贸零售", "其他建材": "建筑材料", "农业综合": "农林牧渔", "农用机械": "机械设备",
    "农药化肥": "基础化工", "出版业": "传媒", "化学制药": "医药生物", "化工原料": "基础化工",
    "化工机械": "机械设备", "化纤": "基础化工", "区域地产": "房地产", "医疗保健": "医药生物",
    "医药商业": "医药生物", "半导体": "电子", "商品城": "商贸零售", "商贸代理": "商贸零售",
    "啤酒": "食品饮料", "园区开发": "房地产", "塑料": "基础化工", "多元金融": "非银金融",
    "家居用品": "轻工制造", "家用电器": "家用电器", "小金属": "有色金属", "工程机械": "机械设备",
    "广告包装": "传媒", "建筑工程": "建筑装饰", "影视音像": "传媒", "房产服务": "房地产",
    "批发业": "商贸零售", "摩托车": "汽车", "文教休闲": "社会服务", "新型电力": "电力设备",
    "旅游景点": "社会服务", "旅游服务": "社会服务", "日用化工": "美容护理", "普钢": "钢铁",
    "染料涂料": "基础化工", "橡胶": "基础化工", "水力发电": "公用事业", "水务": "公用事业",
    "水泥": "建筑材料", "水运": "交通运输", "汽车整车": "汽车", "汽车服务": "汽车",
    "汽车配件": "汽车", "渔业": "农林牧渔", "港口": "交通运输", "火力发电": "公用事业",
    "焦炭加工": "煤炭", "煤炭开采": "煤炭", "特种钢": "钢铁", "环境保护": "环保",
    "玻璃": "建筑材料", "生物制药": "医药生物", "电信运营": "通信", "电器仪表": "电子",
    "电器连锁": "商贸零售", "电气设备": "电力设备", "白酒": "食品饮料", "百货": "商贸零售",
    "石油加工": "石油石化", "石油开采": "石油石化", "石油贸易": "石油石化", "矿物制品": "建筑材料",
    "种植业": "农林牧渔", "空运": "交通运输", "红黄酒": "食品饮料", "纺织": "纺织服饰",
    "纺织机械": "机械设备", "综合类": "综合", "航空": "国防军工", "船舶": "国防军工",
    "装修装饰": "建筑装饰", "证券": "非银金融", "超市连锁": "商贸零售", "路桥": "交通运输",
    "软件服务": "计算机", "软饮料": "食品饮料", "轻工机械": "机械设备", "运输设备": "机械设备",
    "通信设备": "通信", "造纸": "轻工制造", "酒店餐饮": "社会服务", "钢加工": "钢铁",
    "铁路": "交通运输", "铅锌": "有色金属", "铜": "有色金属", "铝": "有色金属",
    "银行": "银行", "陶瓷": "建筑材料", "食品": "食品饮料", "饲料": "农林牧渔", "黄金": "有色金属",
}


# policy_gate LLM-extracted industry name -> SW L1.
# Names already equal to an SW L1 name are handled by passthrough below;
# this table only lists the ones that differ. "#theme" = broad/theme mapping.
POLICY_NAME_TO_SW: dict[str, str] = {
    "中小企业": "综合",          # theme
    "中药": "医药生物",
    "互联网": "传媒",
    "人工智能": "计算机",        # theme
    "仪器仪表": "机械设备",
    "休闲服务": "社会服务",
    "低空经济": "国防军工",      # theme (eVTOL/无人机偏军工)
    "住宿餐饮": "社会服务",
    "体育": "社会服务",
    "保险": "非银金融",
    "信息技术": "计算机",
    "先进制造": "机械设备",      # theme
    "其他": "综合",
    "养老服务": "社会服务",
    "军工": "国防军工",
    "制造业": "机械设备",        # broad
    "化工": "基础化工",
    "化工新材料": "基础化工",
    "医疗卫生": "医药生物",
    "医疗器械": "医药生物",
    "医疗服务": "医药生物",
    "医药": "医药生物",
    "半导体": "电子",
    "卫生健康": "医药生物",
    "商业贸易": "商贸零售",
    "国资国企": "综合",          # theme (跨行业)
    "工程机械": "机械设备",
    "建材": "建筑材料",
    "建筑": "建筑装饰",
    "建筑建材": "建筑材料",
    "批发零售": "商贸零售",
    "教育": "社会服务",
    "数字经济": "计算机",        # theme
    "数据要素": "计算机",        # theme
    "文旅": "社会服务",
    "文旅体育": "社会服务",
    "新能源": "电力设备",        # theme
    "旅游": "社会服务",
    "机器人": "机械设备",
    "机械": "机械设备",
    "水利": "建筑装饰",
    "消费": "商贸零售",          # theme
    "消费电子": "电子",
    "消费者服务": "社会服务",
    "燃气": "公用事业",
    "生物科技": "医药生物",      # theme
    "电力": "公用事业",
    "电网": "电力设备",
    "畜牧养殖": "农林牧渔",
    "石油化工": "石油石化",
    "科技": "计算机",            # theme
    "纺织服装": "纺织服饰",
    "能源": "公用事业",          # theme
    "航空航天": "国防军工",
    "船舶制造": "国防军工",
    "证券": "非银金融",
    "财税": "综合",              # theme (跨行业)
    "资本市场": "非银金融",      # theme
    "轻工": "轻工制造",
    "造纸": "轻工制造",
    "金融服务": "非银金融",
    "食品农业": "食品饮料",
    "食品加工": "食品饮料",
    # deliberately NOT mapped (stay isolated; no ticker resolves to them):
    #   采掘, 金融  — too broad to assign confidently
}


# --- Sector ETF → SW L1 --------------------------------------------------
# ETFs aren't in stock_basic, so they have no `industry` field. We infer the
# sector from the fund's name + tracked-index (benchmark) text, which for
# sector ETFs reliably contains an industry keyword (医药 / 光伏 / 半导体 …).
# Ordered list: first keyword found in (name + benchmark) wins, so put more
# specific terms before broader ones (光伏 before 新能源 doesn't matter since
# both → 电力设备; but 新能源车 must not be shadowed). Broad-index ETFs
# (沪深300 / 中证500 / 创业板 / 科创…) contain NO sector keyword → return
# None → advisor passes through (no policy gate), which is correct: a broad
# index has no single industry to attach policy to.
_ETF_KEYWORD_TO_SW: list[tuple[str, str]] = [
    # 医药生物
    ("医药", "医药生物"), ("医疗", "医药生物"), ("生物", "医药生物"), ("创新药", "医药生物"),
    ("中药", "医药生物"), ("疫苗", "医药生物"),
    # 电力设备 / 新能源
    ("新能源车", "电力设备"), ("新能源汽车", "电力设备"), ("光伏", "电力设备"),
    ("风电", "电力设备"), ("储能", "电力设备"), ("电池", "电力设备"), ("新能源", "电力设备"),
    ("电力设备", "电力设备"),
    # 电子
    ("半导体", "电子"), ("芯片", "电子"), ("集成电路", "电子"), ("消费电子", "电子"),
    ("电子", "电子"),
    # 计算机 / 传媒 / 通信
    ("计算机", "计算机"), ("软件", "计算机"), ("云计算", "计算机"), ("人工智能", "计算机"),
    ("大数据", "计算机"), ("传媒", "传媒"), ("游戏", "传媒"), ("通信", "通信"), ("5G", "通信"),
    # 金融
    ("证券", "非银金融"), ("券商", "非银金融"), ("保险", "非银金融"), ("银行", "银行"),
    ("金融", "非银金融"),
    # 食品饮料 / 消费
    ("酒", "食品饮料"), ("食品", "食品饮料"), ("饮料", "食品饮料"), ("消费", "食品饮料"),
    # 资源 / 周期
    ("有色", "有色金属"), ("黄金", "有色金属"), ("稀土", "有色金属"), ("煤炭", "煤炭"),
    ("钢铁", "钢铁"), ("石油", "石油石化"), ("化工", "基础化工"),
    # 制造 / 军工 / 汽车
    ("军工", "国防军工"), ("国防", "国防军工"), ("航空", "国防军工"), ("机械", "机械设备"),
    ("机器人", "机械设备"), ("汽车", "汽车"),
    # 其他
    ("房地产", "房地产"), ("地产", "房地产"), ("环保", "环保"), ("建筑", "建筑装饰"),
    ("建材", "建筑材料"), ("家电", "家用电器"), ("农业", "农林牧渔"), ("养殖", "农林牧渔"),
    ("纺织", "纺织服饰"), ("交通", "交通运输"), ("电力", "公用事业"), ("公用", "公用事业"),
]

# Broad-index keywords: if the ETF name/benchmark matches these, it's a
# broad index with no single sector — return None explicitly (don't let a
# stray substring like "300" pull it into a sector).
_BROAD_INDEX_MARKERS = (
    "沪深300", "中证300", "中证500", "中证800", "中证1000", "中证2000",
    "上证50", "上证180", "上证综", "创业板", "科创", "深证成指", "深证100",
    "全指", "A股", "MSCI", "国证2000", "中证全指", "央企", "国企", "红利", "价值", "成长",
)


def etf_to_sw(name: str, benchmark: str = "") -> str | None:
    """Infer SW L1 industry for a sector ETF from its name + benchmark text.

    Returns the SW L1 name, or None when (a) it's a broad index (no single
    sector) or (b) no sector keyword matches. None means "don't gate" —
    the advisor passes the rating through unchanged.
    """
    text = f"{name or ''} {benchmark or ''}"
    if not text.strip():
        return None
    # Broad index → no single sector. But a sector keyword still wins if the
    # name leads with it (e.g. "中证全指证券" is really 证券), so only bail to
    # None on broad markers when NO sector keyword is present.
    for kw, sw in _ETF_KEYWORD_TO_SW:
        if kw in text:
            return sw
    for marker in _BROAD_INDEX_MARKERS:
        if marker in text:
            return None
    return None


def normalize_tushare(name: str) -> str | None:
    """Tushare legacy industry -> SW L1, or None if unmappable."""
    name = (name or "").strip()
    if not name:
        return None
    if name in SW_L1:
        return name
    return TUSHARE_TO_SW.get(name)


def normalize_policy_industry(name: str) -> str:
    """policy_gate industry name -> SW L1. Unmapped names pass through unchanged
    (they simply become isolated keys that no ticker will resolve to)."""
    name = (name or "").strip()
    if name in SW_L1:
        return name
    return POLICY_NAME_TO_SW.get(name, name)
