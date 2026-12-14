"""
04_regex_baseline_and_eval.py
在 45 条人工标注测试集 (ground_truth_45.jsonl) 上对比评估：
1) 本地开源大模型 Qwen2.5-7B-Instruct
2) 正则表达式规则 Baseline (RegexBaselineExtractor)
计算各维度 Micro / Macro 精确率 (Precision)、召回率 (Recall)、F1 值，并输出真实误差案例 (Error Analysis)。
"""
import os
import re
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_JSONL = os.path.join(BASE_DIR, "data", "processed", "cybersec_jds_clean.jsonl")
LLM_JSONL = os.path.join(BASE_DIR, "data", "processed", "llm_extractions.jsonl")
GT_JSONL = os.path.join(BASE_DIR, "data", "eval", "ground_truth_45.jsonl")
EVAL_OUT = os.path.join(BASE_DIR, "data", "eval", "evaluation_results.json")
ERR_OUT = os.path.join(BASE_DIR, "data", "eval", "error_analysis_cases.json")

# 1. 正则表达式 Baseline
REGEX_LANG_PATTERNS = {
    "Python": re.compile(r"python", re.I),
    "Go": re.compile(r"\bgo\b|golang|go语言", re.I),
    "Java": re.compile(r"java(?!script)", re.I),
    # 典型正则陷阱：单独匹配 C 容易误命中 C端/CISP/CVE/SRC/SOC/CCPA 等
    "C/C++": re.compile(r"c\+\+|cpp|c/c\+\+|(?<![a-zA-Z])c(?![a-zA-Z+#])", re.I),
    "Shell": re.compile(r"\bshell\b|\bbash\b", re.I),
    "SQL": re.compile(r"\bsql\b|mysql|postgresql", re.I),
    "Rust": re.compile(r"\brust\b", re.I),
    "JavaScript": re.compile(r"javascript|\bjs\b", re.I),
}

REGEX_SKILL_PATTERNS = {
    "Linux": re.compile(r"linux", re.I),
    "Docker": re.compile(r"docker", re.I),
    "Kubernetes": re.compile(r"kubernetes|\bk8s\b", re.I),
    "渗透测试": re.compile(r"渗透测试"),
    "漏洞挖掘": re.compile(r"漏洞挖掘"),
    "代码审计": re.compile(r"代码审计"),
    "逆向工程": re.compile(r"逆向工程"),
    "Web安全": re.compile(r"web安全", re.I),
    "终端与主机安全": re.compile(r"终端安全|主机安全|\bedr\b|\bhids\b", re.I),
    "安全运营与SOC": re.compile(r"安全运营|\bsoc\b|\bsiem\b|\bsoar\b", re.I),
    "威胁情报": re.compile(r"威胁情报"),
    "应急响应": re.compile(r"应急响应"),
    "入侵检测与WAF": re.compile(r"入侵检测|\bwaf\b|ddos|防火墙", re.I),
    "数据安全与DLP": re.compile(r"数据安全|数据防泄露|\bdlp\b", re.I),
    "密码学与加密": re.compile(r"密码学|数据加密|同态加密"),
    "IAM与零信任": re.compile(r"零信任|\biam\b", re.I),
    "云安全": re.compile(r"云安全|云原生安全"),
    "SDL与DevSecOps": re.compile(r"\bsdl\b|sdlc|devsecops", re.I),
    "风控与黑灰产对抗": re.compile(r"风控|反作弊|黑灰产"),
    "网络协议与架构": re.compile(r"tcp/ip|\bbgp\b|\bospf\b|\bsdn\b", re.I),
    "大数据技术": re.compile(r"hadoop|spark|flink|hive", re.I),
    "深度学习框架": re.compile(r"pytorch|tensorflow", re.I),
    "大模型安全": re.compile(r"大模型安全|llm安全", re.I),
    "AI Agent与RAG安全": re.compile(r"agent安全|智能体安全|\brag\b", re.I),
    "提示词攻防与红队评测": re.compile(r"提示词注入|prompt\s*注入|大模型评测", re.I),
}

REGEX_CERT_PATTERNS = {
    "CISSP": re.compile(r"\bcissp\b", re.I),
    "CISP": re.compile(r"\bcisp\b", re.I),
    "CTF/SRC/CVE": re.compile(r"\bctf\b|\bsrc\b|\bcve\b", re.I),
    "GDPR/海外合规": re.compile(r"\bgdpr\b|\bccpa\b", re.I),
    "国内网安数安AI法规": re.compile(r"网络安全法|数据安全法|个人信息保护法"),
}

# 正则判断 AI/大模型相关：使用常见关键词匹配（容易在传统“风控模型/算法”上产生假阳性）
REGEX_AI_PATTERN = re.compile(r"\bai\b|人工智能|大模型|\bllm\b|aigc|机器学习|深度学习|智能体|agent|算法|模型", re.I)


def run_regex_baseline(rec: dict) -> dict:
    text = f"{rec['title']}\n{rec['full_text']}"
    langs = [k for k, pat in REGEX_LANG_PATTERNS.items() if pat.search(text)]
    skills = [k for k, pat in REGEX_SKILL_PATTERNS.items() if pat.search(text)]
    certs = [k for k, pat in REGEX_CERT_PATTERNS.items() if pat.search(text)]
    ai_rel = bool(REGEX_AI_PATTERN.search(text))
    return {
        "programming_languages": langs,
        "skills_and_tools": skills,
        "certs_and_standards": certs,
        "ai_llm_related": ai_rel,
    }


# 2. 大模型抽取结果对齐
LLM_SKILL_KEYWORDS_TO_CANONICAL = [
    ("Linux", ["linux"]),
    ("Docker", ["docker"]),
    ("Kubernetes", ["kubernetes", "k8s", "容器与k8s"]),
    ("渗透测试", ["渗透测试", "渗透"]),
    ("漏洞挖掘", ["漏洞挖掘", "漏洞分析", "漏洞研究", "0day", "漏洞利用", "漏洞管理", "漏洞检测"]),
    ("代码审计", ["代码审计", "白盒", "代码分析", "代码安全"]),
    ("逆向工程", ["逆向", "二进制", "ida"]),
    ("Web安全", ["web安全", "owasp", "应用安全"]),
    ("终端与主机安全", ["终端安全", "客户端安全", "主机安全", "edr", "hids", "硬件信任根", "可信启动", "沙箱"]),
    ("安全运营与SOC", ["安全运营", "soc", "siem", "soar", "态势感知", "告警研判"]),
    ("威胁情报", ["威胁情报"]),
    ("应急响应", ["应急响应", "事件响应", "应急处置", "攻击溯源", "威胁检测与响应"]),
    ("入侵检测与WAF", ["入侵检测", "反入侵", "异常检测", "行为异常", "waf", "ddos", "防火墙", "ids", "ips"]),
    ("数据安全与DLP", ["数据安全", "数据防泄露", "数据防泄漏", "dlp", "数据分类分级", "数据保护", "数据治理", "隐私保护", "数据隐私", "敏感数据", "数据血缘"]),
    ("密码学与加密", ["密码", "加密", "加解密", "同态", "差分隐私", "机密计算", "tee", "隐私计算", "密钥管理"]),
    ("IAM与零信任", ["零信任", "iam", "身份安全", "身份认证", "权限治理", "权限管理", "访问控制", "最小权限"]),
    ("云安全", ["云安全", "云原生", "容器安全", "虚拟化安全", "私有云安全"]),
    ("SDL与DevSecOps", ["sdl", "devsecops", "安全左移", "ci/cd"]),
    ("风控与黑灰产对抗", ["风控", "反作弊", "反欺诈", "反爬", "黑灰产", "黑产", "业务安全", "风险策略", "风险识别"]),
    ("网络协议与架构", ["tcp/ip", "bgp", "ospf", "sdn", "网络协议", "路由", "交换", "云网络", "骨干网", "idc网络", "dns", "nat", "rdma", "quic"]),
    ("大数据技术", ["hadoop", "spark", "flink", "hive", "kafka", "大数据", "elasticsearch", "hdfs", "数据仓库"]),
    ("深度学习框架", ["pytorch", "tensorflow", "深度学习框架"]),
    ("大模型安全", ["大模型安全", "llm安全", "大模型(llm)", "大模型技术", "模型安全", "模型投毒", "模型窃取", "安全对齐", "aigc", "大模型防火墙", "大模型风险", "模型加固", "训推安全", "生成式ai安全"]),
    ("AI Agent与RAG安全", ["agent", "智能体", "rag", "langchain", "mcp", "vllm"]),
    ("提示词攻防与红队评测", ["提示词", "prompt", "越狱", "红队评测", "大模型评测", "红蓝对抗", "benchmark", "对抗评测", "安全评测"]),
]

LLM_CERT_KEYWORDS_TO_CANONICAL = [
    ("CISSP", ["cissp"]),
    ("CISP", ["cisp"]),
    ("CTF/SRC/CVE", ["ctf", "src", "cve", "cnvd", "hackerone", "0day", "漏洞平台"]),
    ("GDPR/海外合规", ["gdpr", "ccpa", "欧盟ai法案"]),
    ("国内网安数安AI法规", ["网络安全法", "数据安全法", "个人信息保护法", "生成式人工智能", "监管法规", "合规标准"]),
]


def map_llm_to_canonical(llm_rec: dict) -> dict:
    # 1) 编程语言
    valid_langs = {"Python", "Go", "Java", "C/C++", "Shell", "SQL", "Rust", "JavaScript"}
    langs = []
    for x in llm_rec.get("programming_languages", []):
        if x in valid_langs:
            langs.append(x)
        elif "c" in x.lower() and ("++" in x or x.lower() in {"c", "cpp"}):
            langs.append("C/C++")
        elif "sql" in x.lower():
            langs.append("SQL")

    # 2) 技能与工具（仅依据大模型自己抽出的字段池，绝不回读原文本）
    pool_terms = (
        llm_rec.get("technical_skills", [])
        + llm_rec.get("tools_and_platforms", [])
        + llm_rec.get("ai_topics", [])
    )
    pool_joined = " | ".join(pool_terms).lower()

    skills = []
    for canon, kws in LLM_SKILL_KEYWORDS_TO_CANONICAL:
        if any(kw in pool_joined for kw in kws):
            skills.append(canon)

    # 3) 证书与法规（依据 certs_and_standards + technical_skills 中提及的法规名）
    cert_joined = " | ".join(llm_rec.get("certs_and_standards", []) + llm_rec.get("technical_skills", [])).lower()
    certs = []
    for canon, kws in LLM_CERT_KEYWORDS_TO_CANONICAL:
        if any(kw in cert_joined for kw in kws):
            certs.append(canon)

    return {
        "programming_languages": list(dict.fromkeys(langs)),
        "skills_and_tools": list(dict.fromkeys(skills)),
        "certs_and_standards": list(dict.fromkeys(certs)),
        "ai_llm_related": bool(llm_rec.get("ai_llm_related", False)),
    }


# 3. 指标计算与误差统计
def compute_set_metrics(gt_sets: list, pred_sets: list) -> dict:
    tp_total, fp_total, fn_total = 0, 0, 0
    macro_p, macro_r, macro_f1 = [], [], []

    for gt, pred in zip(gt_sets, pred_sets):
        g_set, p_set = set(gt), set(pred)
        tp = len(g_set & p_set)
        fp = len(p_set - g_set)
        fn = len(g_set - p_set)
        tp_total += tp
        fp_total += fp
        fn_total += fn

        if len(g_set) == 0 and len(p_set) == 0:
            p_i, r_i, f1_i = 1.0, 1.0, 1.0
        else:
            p_i = tp / len(p_set) if len(p_set) > 0 else 0.0
            r_i = tp / len(g_set) if len(g_set) > 0 else 0.0
            f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0
        macro_p.append(p_i)
        macro_r.append(r_i)
        macro_f1.append(f1_i)

    micro_p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    micro_r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(sum(macro_p) / len(macro_p), 4),
        "macro_recall": round(sum(macro_r) / len(macro_r), 4),
        "macro_f1": round(sum(macro_f1) / len(macro_f1), 4),
    }


def compute_binary_metrics(gt_bools: list, pred_bools: list) -> dict:
    tp = sum(1 for g, p in zip(gt_bools, pred_bools) if g and p)
    fp = sum(1 for g, p in zip(gt_bools, pred_bools) if (not g) and p)
    fn = sum(1 for g, p in zip(gt_bools, pred_bools) if g and (not p))
    tn = sum(1 for g, p in zip(gt_bools, pred_bools) if (not g) and (not p))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(gt_bools)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }


def main():
    clean_map = {json.loads(l)["jd_id"]: json.loads(l) for l in open(CLEAN_JSONL, encoding="utf-8") if l.strip()}
    llm_map = {json.loads(l)["jd_id"]: json.loads(l) for l in open(LLM_JSONL, encoding="utf-8") if l.strip()}
    gt_list = [json.loads(l) for l in open(GT_JSONL, encoding="utf-8") if l.strip()]

    regex_preds = []
    llm_preds = []
    error_cases = {
        "regex_false_positives": [],
        "regex_false_negatives": [],
        "llm_false_negatives": [],
        "llm_false_positives": [],
        "ai_classification_discrepancies": [],
    }

    for gt in gt_list:
        jid = gt["jd_id"]
        raw_rec = clean_map[jid]
        llm_raw = llm_map[jid]

        r_pred = run_regex_baseline(raw_rec)
        l_pred = map_llm_to_canonical(llm_raw)
        regex_preds.append(r_pred)
        llm_preds.append(l_pred)

        gt_all = set(gt["programming_languages"] + gt["skills_and_tools"] + gt["certs_and_standards"])
        r_all = set(r_pred["programming_languages"] + r_pred["skills_and_tools"] + r_pred["certs_and_standards"])
        l_all = set(l_pred["programming_languages"] + l_pred["skills_and_tools"] + l_pred["certs_and_standards"])

        if r_all - gt_all:
            error_cases["regex_false_positives"].append({
                "jd_id": jid, "title": gt["title"],
                "regex_extra_fp": sorted(list(r_all - gt_all)),
                "llm_matched_correctly": sorted(list((r_all - gt_all) - l_all)),
            })
        if gt_all - r_all:
            error_cases["regex_false_negatives"].append({
                "jd_id": jid, "title": gt["title"],
                "regex_missed_fn": sorted(list(gt_all - r_all)),
                "llm_recovered": sorted(list((gt_all - r_all) & l_all)),
            })
        if gt_all - l_all:
            error_cases["llm_false_negatives"].append({
                "jd_id": jid, "title": gt["title"],
                "llm_missed_fn": sorted(list(gt_all - l_all)),
                "llm_raw_skills": llm_raw.get("technical_skills", []) + llm_raw.get("tools_and_platforms", []),
            })
        if l_all - gt_all:
            error_cases["llm_false_positives"].append({
                "jd_id": jid, "title": gt["title"],
                "llm_extra_fp": sorted(list(l_all - gt_all)),
                "llm_raw_skills": llm_raw.get("technical_skills", []) + llm_raw.get("tools_and_platforms", []),
            })
        if (r_pred["ai_llm_related"] != gt["ai_llm_related"]) or (l_pred["ai_llm_related"] != gt["ai_llm_related"]):
            error_cases["ai_classification_discrepancies"].append({
                "jd_id": jid, "title": gt["title"],
                "ground_truth_ai": gt["ai_llm_related"],
                "regex_ai": r_pred["ai_llm_related"],
                "llm_ai": l_pred["ai_llm_related"],
            })

    dims = ["programming_languages", "skills_and_tools", "certs_and_standards"]
    results = {"sample_size": len(gt_list), "dimensions": {}}

    for d in dims:
        gt_d = [g[d] for g in gt_list]
        r_d = [p[d] for p in regex_preds]
        l_d = [p[d] for p in llm_preds]
        results["dimensions"][d] = {
            "qwen2.5_7b": compute_set_metrics(gt_d, l_d),
            "regex_baseline": compute_set_metrics(gt_d, r_d),
        }

    # Overall entity union metrics
    gt_overall = [g["programming_languages"] + g["skills_and_tools"] + g["certs_and_standards"] for g in gt_list]
    r_overall = [p["programming_languages"] + p["skills_and_tools"] + p["certs_and_standards"] for p in regex_preds]
    l_overall = [p["programming_languages"] + p["skills_and_tools"] + p["certs_and_standards"] for p in llm_preds]
    results["dimensions"]["overall_entities"] = {
        "qwen2.5_7b": compute_set_metrics(gt_overall, l_overall),
        "regex_baseline": compute_set_metrics(gt_overall, r_overall),
    }

    # AI/LLM binary classification metrics
    gt_ai = [g["ai_llm_related"] for g in gt_list]
    r_ai = [p["ai_llm_related"] for p in regex_preds]
    l_ai = [p["ai_llm_related"] for p in llm_preds]
    results["dimensions"]["ai_llm_classification"] = {
        "qwen2.5_7b": compute_binary_metrics(gt_ai, l_ai),
        "regex_baseline": compute_binary_metrics(gt_ai, r_ai),
    }

    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Trim error cases to top representative examples while keeping full counts
    summary_errors = {
        "counts": {k: len(v) for k, v in error_cases.items()},
        "examples": {k: v[:12] for k, v in error_cases.items()},
    }
    with open(ERR_OUT, "w", encoding="utf-8") as f:
        json.dump(summary_errors, f, ensure_ascii=False, indent=2)

    print("=== 开源大模型 (Qwen2.5-7B) vs 正则 Baseline 评测结果 (N=45) ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("\n=== 误差案例统计 ===")
    print(json.dumps(summary_errors["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
