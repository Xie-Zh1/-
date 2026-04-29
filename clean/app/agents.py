from typing import Dict, List

from app.llm import dumps_for_prompt, llm_json_or_none, call_llm
from app.utils import extract_dates, split_sentences
from app.vector_store import CaseVectorStore

LEGAL_DISCLAIMER = "本系统输出仅用于学习、信息整理和初步分析，不构成正式法律意见；具体案件请咨询执业律师。"


def consultation_agent(case_text: str) -> Dict:
    """
    咨询分流 Agent：判断案件类型、紧急程度和建议路径。
    优先用 LLM；没有 API 时走规则。
    """
    prompt = f"""
请阅读用户案件描述，输出严格 JSON，不要输出解释文字。
字段如下：
{{
  "案件类型": "合同纠纷/劳动争议/婚姻家事/民间借贷/侵权纠纷/消费者纠纷/建设工程纠纷/人格权纠纷/其他",
  "紧急程度": "低/中/高",
  "建议路径": "协商/仲裁/诉讼/先取证再协商/先仲裁后诉讼",
  "分流理由": "一句话说明"
}}

用户案件描述：
{case_text}
"""
    data = llm_json_or_none(prompt, system="你是法律咨询分流 Agent，只输出合法 JSON。")
    if data:
        return data
    return _rule_based_consultation(case_text)


def _rule_based_consultation(text: str) -> Dict:
    rules = [
        ("劳动争议", ["工资", "离职", "辞退", "解除劳动", "劳动合同", "工伤", "加班", "社保"]),
        ("婚姻家事", ["离婚", "抚养", "夫妻", "彩礼", "共同财产", "探望权"]),
        ("民间借贷", ["借款", "借条", "欠条", "还钱", "本金", "利息"]),
        ("消费者纠纷", ["网购", "退款", "退货", "质量问题", "消费者", "商家"]),
        ("建设工程纠纷", ["工程", "施工", "装修", "工程款", "验收"]),
        ("人格权纠纷", ["名誉", "辱骂", "诽谤", "隐私", "肖像"]),
        ("侵权纠纷", ["交通事故", "受伤", "赔偿", "侵权", "撞"]),
        ("合同纠纷", ["合同", "违约", "押金", "租金", "货款", "买卖", "租赁"]),
    ]
    case_type = "其他"
    for label, keywords in rules:
        if any(k in text for k in keywords):
            case_type = label
            break

    high_words = ["开庭", "传票", "查封", "冻结", "马上", "今天", "明天", "拘留", "仲裁时效", "诉讼时效快到"]
    medium_words = ["拖欠", "拒绝", "逾期", "解除", "受伤", "损失", "催告"]
    urgency = "高" if any(w in text for w in high_words) else "中" if any(w in text for w in medium_words) else "低"

    if case_type == "劳动争议":
        path = "先仲裁后诉讼"
    elif urgency == "高":
        path = "先取证再诉讼"
    elif case_type in ["合同纠纷", "民间借贷", "消费者纠纷"]:
        path = "先取证再协商"
    else:
        path = "协商"

    return {
        "案件类型": case_type,
        "紧急程度": urgency,
        "建议路径": path,
        "分流理由": f"文本中出现与{case_type}相关的关键词，且存在{urgency}程度处理需求。",
    }


def structure_agent(case_text: str) -> Dict:
    """
    案情结构化 Agent：把自然语言提取为结构化字段。
    """
    prompt = f"""
请把用户案件描述提取成严格 JSON，不要输出解释文字。
字段如下：
{{
  "当事人关系": "",
  "争议焦点": "",
  "关键事实": [""],
  "时间线": [{{"时间": "", "事件": ""}}],
  "证据线索": [""],
  "用户诉求": [""]
}}

要求：
1. 不确定的信息写“未提及”；
2. 关键事实尽量使用短句；
3. 时间线没有明确日期时，可以写“未明确时间”。

用户案件描述：
{case_text}
"""
    data = llm_json_or_none(prompt, system="你是案情结构化 Agent，只输出合法 JSON。")
    if data:
        return data
    return _rule_based_structure(case_text)


def _rule_based_structure(text: str) -> Dict:
    sentences = split_sentences(text)
    dates = extract_dates(text)

    relation = "未提及"
    relation_rules = [
        ("劳动者与用人单位", ["公司", "员工", "工资", "劳动合同", "辞退"]),
        ("出借人与借款人", ["借款", "借条", "欠条", "还钱"]),
        ("出租人与承租人", ["房东", "租客", "租赁", "押金", "租金"]),
        ("买卖合同双方", ["买方", "卖方", "货款", "供货"]),
        ("夫妻双方", ["夫妻", "离婚", "抚养"]),
        ("消费者与经营者", ["消费者", "商家", "网购", "退款"]),
    ]
    for label, keywords in relation_rules:
        if any(k in text for k in keywords):
            relation = label
            break

    if "未签" in text and "劳动合同" in text:
        focus = "是否存在劳动关系，以及用人单位是否应支付未签劳动合同二倍工资差额"
    elif "拖欠" in text or "不还" in text or "拒绝支付" in text:
        focus = "欠款或价款是否成立，以及违约责任如何承担"
    elif "押金" in text:
        focus = "押金是否应退还，以及是否存在违约责任"
    elif "离婚" in text:
        focus = "是否准予离婚、财产分割和子女抚养问题"
    elif "退款" in text or "质量" in text:
        focus = "商品或服务是否存在瑕疵，以及是否支持退款赔偿"
    else:
        focus = "争议焦点需结合证据进一步确认"

    timeline = []
    if dates:
        for d in dates:
            related = next((s for s in sentences if d in s), "未提及具体事件")
            timeline.append({"时间": d, "事件": related})
    else:
        timeline.append({"时间": "未明确时间", "事件": sentences[0] if sentences else "未提及"})

    evidence_keywords = ["合同", "聊天记录", "微信", "转账", "流水", "发票", "收据", "录音", "照片", "考勤", "工资", "借条"]
    evidence = [k for k in evidence_keywords if k in text] or ["未提及"]

    claims = []
    if "退款" in text:
        claims.append("要求退款")
    if "赔偿" in text:
        claims.append("要求赔偿损失")
    if "还钱" in text or "欠款" in text or "货款" in text:
        claims.append("要求支付欠款")
    if "押金" in text:
        claims.append("要求返还押金")
    if "工资" in text:
        claims.append("要求支付工资或补偿")
    if not claims:
        claims.append("维护自身合法权益")

    return {
        "当事人关系": relation,
        "争议焦点": focus,
        "关键事实": sentences[:6] or [text],
        "时间线": timeline,
        "证据线索": evidence,
        "用户诉求": claims,
    }


def retrieval_agent(structured_case: Dict, store: CaseVectorStore, top_k: int = 3) -> List[Dict]:
    """
    判例检索 Agent：把结构化案情拼成查询文本，检索 Top K 类案。
    """
    query = "\n".join(
        [
            f"当事人关系：{structured_case.get('当事人关系', '')}",
            f"争议焦点：{structured_case.get('争议焦点', '')}",
            f"关键事实：{'；'.join(structured_case.get('关键事实', []))}",
            f"用户诉求：{'；'.join(structured_case.get('用户诉求', []))}",
        ]
    )
    return store.search(query, top_k=top_k)


def reasoning_agent(case_text: str, intake: Dict, structured_case: Dict, similar_cases: List[Dict]) -> str:
    """
    类案推理 Agent：基于 Top3 类案做对比分析和法律适用推理。
    """
    prompt = f"""
你要基于用户案情、分流结果、结构化案情和相似案例，输出类案分析。
请用中文 Markdown，包含：
1. 相似案例摘要
2. 类案对比分析
3. 法律适用推理
4. 证据补强建议
5. 风险提示

注意：不要编造真实案号；相似案例是模拟数据，只能作为类案推理样例。

用户原始案情：
{case_text}

分流结果：
{dumps_for_prompt(intake)}

结构化案情：
{dumps_for_prompt(structured_case)}

相似案例：
{dumps_for_prompt(similar_cases)}
"""
    try:
        return call_llm(prompt, system="你是类案检索与法律推理 Agent，输出清晰、谨慎、可读的分析。")
    except Exception:
        return _fallback_reasoning(intake, structured_case, similar_cases)


def _fallback_reasoning(intake: Dict, structured_case: Dict, similar_cases: List[Dict]) -> str:
    lines = []
    lines.append("## 类案分析")
    lines.append("### 1. 相似案例摘要")
    for i, c in enumerate(similar_cases, 1):
        lines.append(
            f"{i}. **{c['title']}**（相似度：{c.get('similarity_score')}）：{c.get('summary')}"
        )

    lines.append("\n### 2. 类案对比分析")
    if similar_cases:
        first = similar_cases[0]
        lines.append(
            f"本案初步归类为 **{intake.get('案件类型')}**，与首个类案在“{first.get('focus')}”方面较为接近。"
        )
    lines.append(
        f"本案核心争议可概括为：{structured_case.get('争议焦点')}。需要重点审查合同、付款、履行、催告、损失等事实是否有证据支持。"
    )

    lines.append("\n### 3. 法律适用推理")
    law_refs = []
    for c in similar_cases:
        law_refs.extend(c.get("law_refs", []))
    law_refs = list(dict.fromkeys(law_refs))[:5]
    if law_refs:
        lines.append("可参考的法律依据包括：" + "、".join(law_refs) + "。")
    lines.append(
        "推理路径为：先确认法律关系是否成立，再确认对方是否违反约定或法定义务，最后结合损失、因果关系和证据强度判断责任承担。"
    )

    lines.append("\n### 4. 证据补强建议")
    evidence = structured_case.get("证据线索", [])
    lines.append("现有证据线索：" + "、".join(evidence))
    lines.append("建议补充：身份信息、合同或聊天记录、付款凭证、催告记录、损失票据、对方承认事实的录音或书面材料。")

    lines.append("\n### 5. 风险提示")
    lines.append("注意诉讼时效、仲裁前置程序、证据真实性和损失金额证明问题。")
    return "\n".join(lines)


def document_agent(case_text: str, intake: Dict, structured_case: Dict, analysis: str, similar_cases: List[Dict]) -> str:
    """
    法律文书生成 Agent：默认生成民事起诉状；劳动争议提示可改成仲裁申请书。
    """
    doc_type = "劳动仲裁申请书" if intake.get("案件类型") == "劳动争议" else "民事起诉状"
    prompt = f"""
请根据以下信息生成一份【{doc_type}】。
要求：
1. 格式完整；
2. 当事人身份信息未知时用占位符，如【姓名】【身份证号】【地址】；
3. 自动填充事实与理由；
4. 引用可参考法律依据，但不要编造真实案号；
5. 文末加入“证据目录”和“风险提示”；
6. 输出中文 Markdown。

用户原始案情：
{case_text}

分流结果：
{dumps_for_prompt(intake)}

结构化案情：
{dumps_for_prompt(structured_case)}

类案分析：
{analysis}

相似案例：
{dumps_for_prompt(similar_cases)}
"""
    try:
        return call_llm(prompt, system="你是法律文书生成 Agent，擅长生成规范、谨慎的法律文书草稿。")
    except Exception:
        return _fallback_document(doc_type, intake, structured_case, similar_cases)


def _fallback_document(doc_type: str, intake: Dict, structured_case: Dict, similar_cases: List[Dict]) -> str:
    law_refs = []
    for c in similar_cases:
        law_refs.extend(c.get("law_refs", []))
    law_refs = list(dict.fromkeys(law_refs))[:6]

    claims = structured_case.get("用户诉求", ["请求依法维护申请人/原告合法权益"])
    facts = structured_case.get("关键事实", [])
    evidence = structured_case.get("证据线索", ["相关证据材料"])

    if doc_type == "劳动仲裁申请书":
        title = "# 劳动仲裁申请书"
        receiver = "此致\n【劳动人事争议仲裁委员会】"
        party_a = "申请人：【姓名】，身份证号：【身份证号】，住址：【地址】，联系电话：【电话】。"
        party_b = "被申请人：【公司名称】，统一社会信用代码：【统一社会信用代码】，住所地：【公司地址】，法定代表人：【姓名】。"
        claim_title = "## 仲裁请求"
    else:
        title = "# 民事起诉状"
        receiver = "此致\n【人民法院】"
        party_a = "原告：【姓名/名称】，身份证号/统一社会信用代码：【填写】，住址/住所地：【填写】，联系电话：【填写】。"
        party_b = "被告：【姓名/名称】，身份证号/统一社会信用代码：【填写】，住址/住所地：【填写】，联系电话：【填写】。"
        claim_title = "## 诉讼请求"

    claim_lines = "\n".join([f"{i}. {claim}；" for i, claim in enumerate(claims, 1)])
    fact_lines = "\n".join([f"{i}. {fact}。" for i, fact in enumerate(facts, 1)])
    evidence_lines = "\n".join([f"{i}. {evidence_name}；" for i, evidence_name in enumerate(evidence, 1)])
    law_text = "、".join(law_refs) if law_refs else "相关法律规定"

    return f"""{title}

## 当事人信息
{party_a}

{party_b}

{claim_title}
{claim_lines}
{len(claims) + 1}. 本案受理费、保全费等合理维权费用由对方承担。

## 事实与理由
原告/申请人与对方之间初步属于“{structured_case.get('当事人关系', '未明确')}”。根据现有描述，本案争议焦点为：{structured_case.get('争议焦点', '未明确')}。

主要事实如下：
{fact_lines}

结合上述事实，对方的行为可能已违反约定或相关法定义务。参照类案裁判思路，本案应先确认基础法律关系，再结合履行情况、违约事实、损失结果及证据材料判断责任承担。可参考法律依据包括：{law_text}。

## 证据目录
{evidence_lines}
{len(evidence) + 1}. 双方身份信息、主体资格材料；
{len(evidence) + 2}. 其他能够证明案件事实和损失金额的材料。

## 风险提示
1. 本文书为自动生成草稿，正式提交前应补充准确身份信息、金额、日期和管辖法院/仲裁委；
2. 注意诉讼时效或仲裁时效；
3. 金额类请求应有计算明细和对应证据；
4. 如涉及重大金额或复杂事实，建议由执业律师复核。

{receiver}

具状人/申请人：【签名】

日期：【年】年【月】月【日】
"""


def run_pipeline(case_text: str, rebuild_index: bool = False) -> Dict:
    """串联完整流程：输入 → 分流 → 结构化 → 检索 → 推理 → 文书。"""
    store = CaseVectorStore()
    if rebuild_index:
        store.rebuild()
    else:
        store.load_or_build()

    intake = consultation_agent(case_text)
    structured = structure_agent(case_text)
    similar_cases = retrieval_agent(structured, store, top_k=3)
    analysis = reasoning_agent(case_text, intake, structured, similar_cases)
    document = document_agent(case_text, intake, structured, analysis, similar_cases)

    return {
        "免责声明": LEGAL_DISCLAIMER,
        "咨询分流": intake,
        "案情结构化": structured,
        "相似案例": similar_cases,
        "类案分析": analysis,
        "法律文书": document,
    }
