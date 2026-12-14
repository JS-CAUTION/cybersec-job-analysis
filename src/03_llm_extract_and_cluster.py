"""
03_llm_extract_and_cluster.py
使用本地部署的开源大模型 Qwen2.5-7B-Instruct (Ollama) 对 243 条脱敏网安/网工 JD 进行结构化信息抽取，
并结合本地开源向量模型 BAAI/bge-m3 + 层次聚类 (Agglomerative Clustering) 完成技能语义聚类统计。
"""
import os
import re
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_JSONL = os.path.join(BASE_DIR, "data", "processed", "cybersec_jds_clean.jsonl")
EXTRACT_OUT = os.path.join(BASE_DIR, "data", "processed", "llm_extractions.jsonl")
CLUSTER_OUT = os.path.join(BASE_DIR, "data", "processed", "skill_clusters.json")

OLLAMA_LLM_URL = os.getenv("OLLAMA_LLM_URL", "http://127.0.0.1:11435")
OLLAMA_EMBED_URL = os.getenv("OLLAMA_EMBED_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3:latest")

VALID_CATEGORIES = [
    "AI与大模型安全",
    "渗透测试与安全攻防",
    "安全运营与威胁检测",
    "应用与研发安全",
    "云与基础设施安全",
    "数据安全与业务风控",
    "网络工程与网络架构",
]

SYSTEM_PROMPT = """你是一名网络安全与人力资源数据挖掘专家。请从给定的招聘JD文本中精准抽取结构化信息，并严格输出合法的 JSON 对象（不要输出任何额外解释）。
JSON 字段定义如下：
{
  "role_category": "必须从以下7类中选最匹配的1项：AI与大模型安全 / 渗透测试与安全攻防 / 安全运营与威胁检测 / 应用与研发安全 / 云与基础设施安全 / 数据安全与业务风控 / 网络工程与网络架构",
  "programming_languages": ["JD中明确提及的编程或脚本语言，如 Python, Go, Java, C/C++, Shell, SQL, Rust, PHP, JavaScript 等；未提及填空列表"],
  "technical_skills": ["JD要求的核心专业技能、安全领域知识或网络协议，使用简短规范术语（2~8字），如 渗透测试, 漏洞挖掘, 代码审计, 逆向工程, 威胁情报, 应急响应, 大模型安全, 提示词注入防护, AI Agent安全, 数据防泄露, 零信任, IAM身份安全, TCP/IP, BGP/OSPF, 云原生安全 等，最多10项"],
  "tools_and_platforms": ["JD中明确提及的工具、系统组件或框架，如 Linux, Docker, Kubernetes, BurpSuite, Wireshark, Nmap, WAF, EDR, SIEM, SOC, PyTorch, LangChain, Hadoop/Spark 等；未提及填空列表"],
  "certs_and_standards": ["JD中提及的资质证书、竞赛漏洞经历或合规标准，如 CISSP, CISP, OSCP, CTF, SRC, CVE, OWASP, NIST, ISO27001, 等保2.0, GDPR, 数据安全法 等；未提及填空列表"],
  "ai_llm_related": true或false（判断该岗位是否涉及大模型、LLM、AIGC、AI Agent、机器学习算法或AI赋能安全场景）,
  "ai_topics": ["若ai_llm_related为true，提取具体的AI相关方向，如 大模型红队评测, Agent安全网关, 内容风控大模型, AIOps智能研判 等；否则为空列表"]
}
注意：只抽取JD文本中有依据的内容，严禁凭空编造未出现的证书或工具。"""

# 同义技能标准化字典（用于消除大小写与常见中英文别名差异）
SKILL_SYNONYM_MAP = {
    "python3": "Python", "python": "Python", "python语言": "Python",
    "golang": "Go", "go": "Go", "go语言": "Go",
    "java": "Java", "java语言": "Java",
    "c": "C/C++", "c++": "C/C++", "c/c++": "C/C++", "c语言": "C/C++",
    "js": "JavaScript", "javascript": "JavaScript", "typescript": "TypeScript",
    "shell": "Shell", "bash": "Shell", "shell脚本": "Shell",
    "sql": "SQL", "mysql": "SQL/数据库", "postgresql": "SQL/数据库",
    "rust": "Rust", "php": "PHP",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "容器编排": "Kubernetes",
    "docker": "Docker", "容器安全": "容器与K8s安全", "k8s安全": "容器与K8s安全",
    "linux": "Linux", "linux系统": "Linux", "unix/linux": "Linux",
    "burp": "BurpSuite", "burpsuite": "BurpSuite", "burp suite": "BurpSuite",
    "wireshark": "Wireshark", "nmap": "Nmap", "metasploit": "Metasploit", "msf": "Metasploit",
    "ida": "IDA Pro", "ida pro": "IDA Pro",
    "waf": "WAF", "edr": "EDR", "hids": "HIDS/EDR", "ids": "IDS/IPS", "ips": "IDS/IPS", "ids/ips": "IDS/IPS",
    "siem": "SIEM/SOC", "soc": "SIEM/SOC", "态势感知": "态势感知",
    "llm": "大模型(LLM)", "大语言模型": "大模型(LLM)", "大模型": "大模型(LLM)",
    "agent": "AI Agent", "ai agent": "AI Agent", "智能体": "AI Agent",
    "agent安全": "AI Agent安全", "智能体安全": "AI Agent安全", "ai agent安全": "AI Agent安全",
    "prompt injection": "提示词注入防护", "提示词注入": "提示词注入防护", "越狱攻击": "提示词与越狱攻防",
    "rag": "RAG检索增强", "langchain": "LangChain/Agent框架", "llamaindex": "LangChain/Agent框架",
    "pytorch": "PyTorch/深度学习框架", "tensorflow": "PyTorch/深度学习框架",
    "hadoop": "Hadoop/Spark大数据", "spark": "Hadoop/Spark大数据", "hadoop/spark": "Hadoop/Spark大数据", "flink": "Flink实时计算",
    "tcp/ip": "TCP/IP协议栈", "tcp/ip协议": "TCP/IP协议栈", "bgp": "BGP/OSPF路由协议", "ospf": "BGP/OSPF路由协议", "bgp/ospf": "BGP/OSPF路由协议",
    "sdn": "SDN/云网络", "vpc": "SDN/云网络",
    "iam": "IAM与身份安全", "身份认证": "IAM与身份安全", "零信任": "零信任架构",
    "dlp": "数据防泄露(DLP)", "数据防泄露": "数据防泄露(DLP)", "数据脱敏": "数据加密与脱敏", "数据加密": "数据加密与脱敏",
    "sdl": "SDL安全开发生命周期", "devsecops": "DevSecOps",
    "web安全": "Web安全", "渗透测试": "渗透测试", "漏洞挖掘": "漏洞挖掘", "代码审计": "代码审计",
    "逆向分析": "逆向工程", "逆向": "逆向工程", "二进制安全": "二进制与逆向安全",
    "应急响应": "应急响应", "威胁情报": "威胁情报", "入侵检测": "入侵检测与防御",
    "风控策略": "风控与反作弊", "反作弊": "风控与反作弊", "黑灰产对抗": "黑灰产对抗",
    "等保": "等保2.0", "等级保护": "等保2.0", "等保2.0": "等保2.0",
    "iso27001": "ISO27001", "iso 27001": "ISO27001",
    "owasp": "OWASP安全规范", "owasp top 10": "OWASP安全规范", "owasp top10": "OWASP安全规范",
    "nist": "NIST安全框架", "gdpr": "GDPR/隐私合规",
}


def normalize_skill_term(term: str) -> str:
    if not term or not isinstance(term, str):
        return ""
    t = re.sub(r"\s+", " ", term.strip())
    t = t.strip(".,;，。；、()（）[]【】")
    if len(t) < 1 or len(t) > 24:
        return ""
    low = t.lower()
    if low in SKILL_SYNONYM_MAP:
        return SKILL_SYNONYM_MAP[low]
    return t


def ensure_list(val) -> list:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [x.strip() for x in re.split(r"[,，;；、/]", val) if x.strip()]
    return []


def extract_single_jd(rec: dict) -> dict:
    user_prompt = f"职位名称：{rec['title']}\n工作城市：{rec['city']} | 经验要求：{rec['experience']} | 学历要求：{rec['education']}\n{rec['full_text'][:2600]}"
    t0 = time.time()
    raw_content = ""
    parsed = None
    error_msg = None

    for attempt in range(3):
        try:
            resp = requests.post(
                f"{OLLAMA_LLM_URL}/api/chat",
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": "json",
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_ctx": 4096,
                        "num_predict": 512,
                    },
                },
                timeout=90,
            )
            resp.raise_for_status()
            raw_content = resp.json().get("message", {}).get("content", "")
            parsed = json.loads(raw_content)
            break
        except Exception as e:
            error_msg = str(e)
            time.sleep(1.0)

    latency_ms = round((time.time() - t0) * 1000, 1)
    if not isinstance(parsed, dict):
        parsed = {}

    cat = str(parsed.get("role_category", "")).strip()
    if cat not in VALID_CATEGORIES:
        # 模糊回退匹配类别
        matched_cat = "安全运营与威胁检测"
        for vc in VALID_CATEGORIES:
            if vc[:3] in cat:
                matched_cat = vc
                break
        cat = matched_cat

    langs = [normalize_skill_term(x) for x in ensure_list(parsed.get("programming_languages"))]
    skills = [normalize_skill_term(x) for x in ensure_list(parsed.get("technical_skills"))]
    tools = [normalize_skill_term(x) for x in ensure_list(parsed.get("tools_and_platforms"))]
    certs = [normalize_skill_term(x) for x in ensure_list(parsed.get("certs_and_standards"))]
    ai_topics = [str(x).strip() for x in ensure_list(parsed.get("ai_topics")) if str(x).strip()]

    return {
        "jd_id": rec["jd_id"],
        "title": rec["title"],
        "company_tag": rec["company_tag"],
        "city": rec["city"],
        "experience": rec["experience"],
        "education": rec["education"],
        "role_category": cat,
        "programming_languages": list(dict.fromkeys([x for x in langs if x])),
        "technical_skills": list(dict.fromkeys([x for x in skills if x])),
        "tools_and_platforms": list(dict.fromkeys([x for x in tools if x])),
        "certs_and_standards": list(dict.fromkeys([x for x in certs if x])),
        "ai_llm_related": bool(parsed.get("ai_llm_related", False)),
        "ai_topics": ai_topics[:6],
        "latency_ms": latency_ms,
        "parse_error": error_msg if not parsed else None,
    }


def get_skill_embeddings(skill_list: list):
    """优先调用本地开源 BGE-M3 模型计算技能语义向量，失败则回退至字符级 TF-IDF"""
    try:
        resp = requests.post(
            f"{OLLAMA_EMBED_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": [f"网络安全与计算机技术技能：{s}" for s in skill_list]},
            timeout=60,
        )
        if resp.status_code == 200:
            embs = resp.json().get("embeddings")
            if embs and len(embs) == len(skill_list):
                print(f"[Embedding] 成功使用本地开源模型 {EMBED_MODEL} 生成 {len(skill_list)} 个技能的 {len(embs[0])} 维稠密语义向量。")
                return normalize(np.array(embs, dtype=np.float32)), EMBED_MODEL
    except Exception as e:
        print(f"[Embedding warn] BGE-M3 接口不可达 ({e})，使用字符 n-gram TF-IDF 特征回退。")

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
    mat = vec.fit_transform(skill_list).toarray().astype(np.float32)
    return normalize(mat), "char_tfidf_fallback"


def run_skill_clustering(extractions: list):
    skill_counter = Counter()
    lang_counter = Counter()
    tool_counter = Counter()
    cert_counter = Counter()
    cat_counter = Counter()
    ai_topic_counter = Counter()
    ai_count = 0

    for item in extractions:
        cat_counter[item["role_category"]] += 1
        if item["ai_llm_related"]:
            ai_count += 1
        for l in item["programming_languages"]:
            lang_counter[l] += 1
            skill_counter[l] += 1
        for s in item["technical_skills"]:
            skill_counter[s] += 1
        for t in item["tools_and_platforms"]:
            tool_counter[t] += 1
            skill_counter[t] += 1
        for c in item["certs_and_standards"]:
            cert_counter[c] += 1
        for at in item["ai_topics"]:
            ai_topic_counter[at] += 1

    # 选取出现频次 >= 3 的核心技能进行语义聚类（控制噪声长尾词）
    top_skills_items = [(s, cnt) for s, cnt in skill_counter.most_common(90) if cnt >= 3]
    if len(top_skills_items) < 20:
        top_skills_items = skill_counter.most_common(45)

    skill_names = [s for s, _ in top_skills_items]
    skill_freqs = [cnt for _, cnt in top_skills_items]

    embs_raw, embed_backend = get_skill_embeddings(skill_names)
    # 中心化消除同领域前缀各向异性 (Isotropy Centering) 后再做 L2 归一化，提升语义聚类区分度
    embs = normalize(embs_raw - embs_raw.mean(axis=0, keepdims=True))

    # 使用 Ward 层次聚类（避免高维余弦 Average Linkage 链式效应产生单点簇），在 K=6..8 中优选
    best_k = 7
    best_score = -1.0
    best_labels = None
    k_scores = {}

    for k in range(6, min(9, len(skill_names) - 1)):
        clustering = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        labels = clustering.fit_predict(embs)
        score = float(silhouette_score(embs, labels, metric="cosine"))
        k_scores[str(k)] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    # t-SNE 2D 降维坐标用于可视化散点图
    perp = min(15, max(5, len(skill_names) // 4))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto")
    coords_2d = tsne.fit_transform(embs)

    clusters_dict = defaultdict(list)
    points_2d = []
    for idx, (sname, sfreq, lbl) in enumerate(zip(skill_names, skill_freqs, best_labels)):
        cid = int(lbl)
        clusters_dict[cid].append({"skill": sname, "count": sfreq})
        points_2d.append({
            "skill": sname,
            "count": sfreq,
            "cluster_id": cid,
            "x": round(float(coords_2d[idx, 0]), 4),
            "y": round(float(coords_2d[idx, 1]), 4),
        })

    cluster_summaries = []
    for cid in sorted(clusters_dict.keys()):
        members = sorted(clusters_dict[cid], key=lambda x: x["count"], reverse=True)
        top3 = " / ".join(m["skill"] for m in members[:3])
        total_mentions = sum(m["count"] for m in members)
        cluster_summaries.append({
            "cluster_id": cid,
            "cluster_label": f"簇{cid + 1}: {top3}",
            "total_mentions": total_mentions,
            "member_count": len(members),
            "members": members,
        })
    cluster_summaries.sort(key=lambda x: x["total_mentions"], reverse=True)

    summary = {
        "total_jds": len(extractions),
        "llm_model": LLM_MODEL,
        "embedding_model": embed_backend,
        "avg_latency_ms": round(float(np.mean([x["latency_ms"] for x in extractions])), 1),
        "ai_llm_related_count": ai_count,
        "ai_llm_related_ratio": round(ai_count / max(len(extractions), 1), 4),
        "role_category_distribution": dict(cat_counter.most_common()),
        "top_overall_skills": dict(skill_counter.most_common(35)),
        "top_programming_languages": dict(lang_counter.most_common(15)),
        "top_tools_and_platforms": dict(tool_counter.most_common(25)),
        "top_certs_and_standards": dict(cert_counter.most_common(20)),
        "top_ai_topics": dict(ai_topic_counter.most_common(20)),
        "clustering": {
            "best_k": best_k,
            "best_silhouette_cosine": round(best_score, 4),
            "silhouette_by_k": k_scores,
            "clusters": cluster_summaries,
            "tsne_points": points_2d,
        },
    }

    with open(CLUSTER_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Clustering] 技能聚类完成：最优簇数 K={best_k} (Cosine Silhouette={best_score:.4f})，结果已写入 {CLUSTER_OUT}")


def main():
    with open(CLEAN_JSONL, "r", encoding="utf-8") as f:
        jds = [json.loads(line) for line in f if line.strip()]

    done_map = {}
    if os.path.exists(EXTRACT_OUT):
        with open(EXTRACT_OUT, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if not obj.get("parse_error"):
                        done_map[obj["jd_id"]] = obj

    todo = [r for r in jds if r["jd_id"] not in done_map]
    print(f"总计 {len(jds)} 条 JD，已完成缓存 {len(done_map)} 条，待本地 Qwen2.5-7B 抽取 {len(todo)} 条...", flush=True)

    if todo:
        t_start = time.time()
        completed_now = 0
        with open(EXTRACT_OUT, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=2) as pool:
                future_to_id = {pool.submit(extract_single_jd, rec): rec["jd_id"] for rec in todo}
                for fut in as_completed(future_to_id):
                    res = fut.result()
                    done_map[res["jd_id"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_now += 1
                    if completed_now % 20 == 0 or completed_now == len(todo):
                        elapsed = time.time() - t_start
                        rate = completed_now / max(elapsed, 0.1)
                        eta = (len(todo) - completed_now) / max(rate, 0.01)
                        print(f"  [Qwen2.5-7B] 进度 {completed_now}/{len(todo)} ({rate:.2f} 条/秒, 预计剩余 {eta:.0f}s)", flush=True)

    # 按 jd_id 顺序重写整齐的 JSONL
    ordered_extractions = [done_map[r["jd_id"]] for r in jds if r["jd_id"] in done_map]
    with open(EXTRACT_OUT, "w", encoding="utf-8") as f:
        for item in ordered_extractions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    run_skill_clustering(ordered_extractions)


if __name__ == "__main__":
    main()
