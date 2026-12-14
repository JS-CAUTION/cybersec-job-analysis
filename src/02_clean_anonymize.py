"""
02_clean_anonymize.py
对采集的原始网工/网安招聘 JD 进行清洗、去噪、去重与隐私脱敏处理。
严格遵循课程约束：数据仅用于课程学术研究，不可商用，不上传任何未脱敏原始数据。
"""
import os
import re
import json
import html
import hashlib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "raw_jds.jsonl")
OUT_JSONL = os.path.join(BASE_DIR, "data", "processed", "cybersec_jds_clean.jsonl")
OUT_CSV = os.path.join(BASE_DIR, "data", "processed", "cybersec_jds_clean.csv")
STATS_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaning_stats.json")

# 1. 非网工/网安技术岗位的噪声关键词（如物理安防、消防EHS、纯内容审核员等）
NOISE_TITLE_PATTERNS = [
    r"消防", r"物业", r"治安", r"生产安全", r"EHS", r"环境健康", r"食品安全",
    r"施工安全", r"交通安全", r"驾驶安全", r"安保", r"保安", r"职业健康",
    r"工地", r"仓库安全", r"物流安全员", r"审核专员", r"内容审核", r"标注实习生", r"策略运营", r"风险运营", r"模型运营", r"治理运营", r"产品运营"
]

# 必须命中的网工/网安技术特征词（标题或正文中至少包含核心技术信号）
TECH_MUST_HAVE = [
    "网络安全", "信息安全", "系统安全", "应用安全", "Web安全", "渗透", "漏洞",
    "红队", "蓝队", "攻防", "安全运营", "SOC", "SIEM", "威胁情报", "应急响应",
    "云安全", "数据安全", "隐私保护", "密码", "加密", "零信任", "IAM", "WAF",
    "IDS", "IPS", "防火墙", "态势感知", "安全开发", "SDL", "DevSecOps", "代码审计",
    "逆向", "二进制", "恶意代码", "终端安全", "EDR", "主机安全", "风控安全", "反作弊",
    "黑产", "大模型安全", "AI安全", "LLM", "AIGC安全", "提示词", "模型安全", "算法安全",
    "安全合规", "等保", "ISO27001", "网络工程", "网络架构", "路由", "交换", "BGP",
    "OSPF", "SDN", "TCP/IP", "IDC网络", "基础网络", "运维安全", "安全测试", "车联网安全"
]

# 2. 企业名称与内部事业群脱敏映射表
COMPANY_TAG_MAP = {
    "tencent": "头部互联网与云厂商A",
    "bytedance": "头部互联网与AI企业B",
    "jd": "大型电商与云科技企业C",
    "xiaomi": "知名智能终端与科技企业D",
    "chaitin": "专业网络安全厂商E",
    "qianxin": "大型综合网络安全厂商F",
    "sangfor": "知名云计算与网络安全厂商G",
    "meituan": "大型生活服务互联网企业H",
    "baidu": "头部AI与搜索科技企业I",
    "alibaba": "头部云计算与电商科技企业J",
    "kuaishou": "大型短视频互联网企业K",
    "xiaohongshu": "知名社区互联网企业L",
    "bilibili": "知名泛娱乐互联网企业M",
    "nio": "知名智能网联汽车企业N",
    "lixiang": "知名新能源汽车科技企业O",
}

TEXT_SENSITIVE_REPLACEMENTS = [
    (r"腾讯云计算|腾讯云|腾讯科技|腾讯安全|腾讯|Tencent", "[某互联网与云企业]"),
    (r"CSIG|IEG|WXG|TEG|PCG|CDG|微信事业群|云与智慧产业事业群|互动娱乐事业群", "[某核心技术事业群]"),
    (r"字节跳动|ByteDance|抖音集团|抖音|飞书|火山引擎|TikTok", "[某互联网与AI企业]"),
    (r"微信|WeChat|企业微信|QQ|《三角洲行动》|王者荣耀|和平精英", "[某核心业务平台]"),
    (r"豆包|扣子|Coze|剪映|CapCut|番茄小说|今日头条|西瓜视频|飞连|Seed Model", "[某AI与内容产品线]"),
    (r"京东集团|京东科技|京东零售|京东物流|京东云|京东|JD\.com", "[某电商科技企业]"),
    (r"小米集团|小米科技|小米汽车|小米|Xiaomi|澎湃OS", "[某智能终端企业]"),
    (r"长亭科技|长亭|Chaitin", "[某专业网安厂商]"),
    (r"奇安信|QiAnXin", "[某综合网安厂商]"),
    (r"深信服|Sangfor", "[某云与网安厂商]"),
    (r"美团|Meituan", "[某互联网平台企业]"),
    (r"百度|Baidu|文心一言", "[某AI科技企业]"),
    (r"阿里巴巴|阿里云|蚂蚁集团|Alibaba|淘宝|天猫", "[某云与电商企业]"),
    (r"快手|Kuaishou", "[某短视频平台企业]"),
    (r"小红书", "[某社区平台企业]"),
    (r"哔哩哔哩|B站|Bilibili", "[某视频社区企业]"),
    (r"蔚来汽车|蔚来|NIO", "[某智能网联车企]"),
    (r"理想汽车|Li Auto", "[某新能源车企]"),
]

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|0\d{2,3}-\d{7,8})(?!\d)")
URL_RE = re.compile(r"https?://[^\s<>\"')）]+")
HTML_TAG_RE = re.compile(r"<[^>]+>")

CITY_LIST = [
    "北京", "上海", "深圳", "广州", "杭州", "成都", "武汉", "西安",
    "南京", "苏州", "天津", "重庆", "长沙", "合肥", "郑州", "济南", "青岛", "厦门", "珠海"
]

def clean_html_and_whitespace(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"<br\s*/?>|</p>|</li>|</div>", "\n", text, flags=re.IGNORECASE)
    text = HTML_TAG_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)

def anonymize_text(text: str) -> str:
    if not text:
        return ""
    text = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = PHONE_RE.sub("[PHONE_REDACTED]", text)
    text = URL_RE.sub("[URL_REDACTED]", text)
    for pat, repl in TEXT_SENSITIVE_REPLACEMENTS:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return text

def normalize_city(raw_city: str, full_text: str) -> str:
    combined = f"{raw_city or ''} {full_text[:100]}"
    for c in CITY_LIST:
        if c in combined:
            return c
    if raw_city and str(raw_city).strip():
        return str(raw_city).strip().split()[0][:10]
    return "一线/多地"

def extract_education(raw_edu: str, text: str) -> str:
    combined = f"{raw_edu or ''} {text}"
    if re.search(r"博士", combined) and not re.search(r"本科|硕士", combined):
        return "博士"
    if re.search(r"硕士及以上|研究生及以上|硕士优先.*硕士", combined) and not re.search(r"本科及以上|统招本科|全日制本科", combined):
        return "硕士及以上"
    if re.search(r"本科|学士", combined):
        return "本科及以上"
    if re.search(r"硕士|研究生", combined):
        return "硕士及以上"
    if re.search(r"大专|专科", combined):
        return "大专及以上"
    return "本科及以上"

def extract_experience(raw_exp: str, title: str, text: str) -> str:
    combined = f"{raw_exp or ''} {title}"
    if re.search(r"实习|校招|应届|毕业生", combined):
        return "应届/校招"
    m = re.search(r"(\d+)\s*[-~至到]\s*(\d+)\s*年", f"{raw_exp or ''} {text}")
    if m:
        low = int(m.group(1))
        if low == 0:
            return "1-3年"
        elif low <= 2:
            return "1-3年"
        elif low <= 4:
            return "3-5年"
        else:
            return "5年以上"
    m2 = re.search(r"(\d+)\s*年以上", f"{raw_exp or ''} {text}")
    if m2:
        yr = int(m2.group(1))
        if yr <= 2:
            return "1-3年"
        elif yr <= 4:
            return "3-5年"
        else:
            return "5年以上"
    if "资深" in title or "专家" in title or "架构师" in title or "高级" in title:
        return "3-5年"
    return "不限/1-3年"

def is_relevant_cyber_or_net_jd(title: str, full_text: str) -> bool:
    for pat in NOISE_TITLE_PATTERNS:
        if re.search(pat, title, flags=re.IGNORECASE):
            return False
    # Check title or body strong technical signal
    hits = sum(1 for kw in TECH_MUST_HAVE if kw.lower() in f"{title}\n{full_text}".lower())
    title_hit = any(kw.lower() in title.lower() for kw in [
        "安全", "渗透", "红队", "蓝队", "漏洞", "攻防", "风控", "逆向", "密码",
        "网络工程", "网络架构", "基础网络", "云网络", "SDN", "运维安全", "Sec", "Security"
    ])
    return title_hit and hits >= 2

def char_trigrams(s: str) -> set:
    s_norm = re.sub(r"\s+", "", s.lower())
    if len(s_norm) < 3:
        return {s_norm}
    return {s_norm[i:i+3] for i in range(len(s_norm) - 2)}

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"未找到原始采集文件: {RAW_PATH}")

    raw_records = []
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_records.append(json.loads(line))

    stats = {
        "raw_total": len(raw_records),
        "dropped_short_or_empty": 0,
        "dropped_non_tech_noise": 0,
        "dropped_duplicates": 0,
        "final_clean_count": 0,
        "source_distribution": {}
    }

    cleaned = []
    seen_hashes = set()
    kept_trigrams = []

    for rec in raw_records:
        title_raw = clean_html_and_whitespace(rec.get("title", ""))
        resp_raw = clean_html_and_whitespace(rec.get("responsibilities", ""))
        req_raw = clean_html_and_whitespace(rec.get("requirements", ""))
        combined_raw = f"{resp_raw}\n{req_raw}".strip()

        if len(title_raw) < 2 or len(combined_raw) < 60:
            stats["dropped_short_or_empty"] += 1
            continue

        if not is_relevant_cyber_or_net_jd(title_raw, combined_raw):
            stats["dropped_non_tech_noise"] += 1
            continue

        title_clean = anonymize_text(title_raw)
        resp_clean = anonymize_text(resp_raw)
        req_clean = anonymize_text(req_raw)
        full_clean = f"【岗位职责】\n{resp_clean}\n【任职要求】\n{req_clean}".strip()

        # Exact fingerprint dedup
        fp = hashlib.md5(re.sub(r"\s+", "", f"{title_clean}|{resp_clean[:180]}|{req_clean[:180]}").encode("utf-8")).hexdigest()
        if fp in seen_hashes:
            stats["dropped_duplicates"] += 1
            continue

        # Near-duplicate Jaccard trigram dedup (>0.88)
        tri = char_trigrams(f"{title_clean}{resp_clean[:250]}{req_clean[:250]}")
        is_near_dup = False
        for prev_tri in kept_trigrams:
            inter = len(tri & prev_tri)
            union = len(tri | prev_tri)
            if union > 0 and (inter / union) > 0.88:
                is_near_dup = True
                break
        if is_near_dup:
            stats["dropped_duplicates"] += 1
            continue

        seen_hashes.add(fp)
        kept_trigrams.append(tri)

        src = rec.get("source_key", "other")
        company_tag = COMPANY_TAG_MAP.get(src, "知名科技与互联网企业P")
        city = normalize_city(rec.get("city", ""), full_clean)
        edu = extract_education(rec.get("education", ""), req_clean)
        exp = extract_experience(rec.get("experience", ""), title_clean, req_clean)

        cleaned.append({
            "source_key_internal": src,
            "company_tag": company_tag,
            "title": title_clean,
            "category": anonymize_text(clean_html_and_whitespace(rec.get("category", "网络安全/网络工程"))),
            "city": city,
            "experience": exp,
            "education": edu,
            "publish_date": str(rec.get("publish_date", ""))[:10] or "2026",
            "responsibilities": resp_clean,
            "requirements": req_clean,
            "full_text": full_clean,
        })

    # Assign sequential anonymized IDs and drop internal source key
    final_records = []
    for idx, item in enumerate(cleaned, 1):
        src = item.pop("source_key_internal")
        stats["source_distribution"][item["company_tag"]] = stats["source_distribution"].get(item["company_tag"], 0) + 1
        ordered = {"jd_id": f"JD_{idx:04d}"}
        ordered.update(item)
        final_records.append(ordered)

    stats["final_clean_count"] = len(final_records)

    os.makedirs(os.path.dirname(OUT_JSONL), exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(final_records)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"清洗与脱敏完成: 原始 {stats['raw_total']} 条 -> 最终保留 {stats['final_clean_count']} 条高质量脱敏 JD。")
    print("清洗统计明细:", json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
