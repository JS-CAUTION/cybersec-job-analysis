"""
05_visualize.py
基于 243 条网安/网工招聘 JD 的本地开源大模型抽取结果、BGE-M3 语义聚类及评测指标，
生成 6 张 300 DPI 学术报告级高分辨率中文可视化图表（输出至 figures/ 目录）。
"""
import os
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 配置 Windows 高清中文字体，彻底杜绝乱码方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLM_JSONL = os.path.join(BASE_DIR, "data", "processed", "llm_extractions.jsonl")
CLUSTER_JSON = os.path.join(BASE_DIR, "data", "processed", "skill_clusters.json")
EVAL_JSON = os.path.join(BASE_DIR, "data", "eval", "evaluation_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")

PALETTE = ["#2B5B84", "#E06D53", "#3B9A9C", "#F2B134", "#7D5BA6", "#4E9F3D", "#D9534F", "#5BC0DE"]


def load_data():
    extractions = [json.loads(l) for l in open(LLM_JSONL, encoding="utf-8") if l.strip()]
    clusters = json.load(open(CLUSTER_JSON, encoding="utf-8"))
    eval_res = json.load(open(EVAL_JSON, encoding="utf-8"))
    return extractions, clusters, eval_res


def plot_fig1_role_and_ai(extractions):
    df = pd.DataFrame(extractions)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.35, 1]})

    # 左图：各细分方向的岗位数量与 AI/大模型相关堆叠图
    ct = pd.crosstab(df["role_category"], df["ai_llm_related"])
    if True not in ct.columns:
        ct[True] = 0
    if False not in ct.columns:
        ct[False] = 0
    ct["total"] = ct[True] + ct[False]
    ct = ct.sort_values("total", ascending=True)

    ax = axes[0]
    y = np.arange(len(ct))
    b1 = ax.barh(y, ct[True], color="#2B5B84", height=0.62, label="涉及 AI / 大模型需求")
    b2 = ax.barh(y, ct[False], left=ct[True], color="#A9C4D9", height=0.62, label="传统安全 / 网络技术需求")
    ax.set_yticks(y)
    ax.set_yticklabels(ct.index, fontsize=10.5)
    ax.set_xlabel("招聘岗位数量（条）", fontsize=10.5)
    ax.set_title(f"(a) 细分岗位方向分布及 AI 需求渗透情况 (N={len(df)})", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0, ct["total"].max() * 1.18)

    for i, (ai_cnt, tot) in enumerate(zip(ct[True], ct["total"])):
        pct = ai_cnt / tot * 100 if tot > 0 else 0
        ax.text(tot + 1.0, i, f"{tot}条 (AI占{pct:.0f}%)", va="center", fontsize=9, color="#222222")

    # 右图：城市 Top 7 与经验要求分布双子面板（用右轴上半/下半或干净柱状图）
    ax2 = axes[1]
    city_counts = df["city"].value_counts().head(7).sort_values(ascending=True)
    yc = np.arange(len(city_counts))
    bars = ax2.barh(yc, city_counts.values, color="#3B9A9C", height=0.56)
    ax2.set_yticks(yc)
    ax2.set_yticklabels(city_counts.index, fontsize=10.5)
    ax2.set_xlabel("招聘岗位数量（条）", fontsize=10.5)
    ax2.set_title("(b) 网安/网工招聘岗位主要城市分布 Top 7", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, city_counts.max() * 1.18)
    for b in bars:
        w = b.get_width()
        ax2.text(w + 1.5, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_role_and_ai_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_top_skills_and_langs(extractions, clusters):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw={"width_ratios": [1.25, 1]})

    # 左图：除编程语言外的核心网安/网工技能与工具 Top 18
    langs_set = {"Python", "Go", "C/C++", "Java", "Shell", "SQL", "Rust", "JavaScript", "PHP", "TypeScript"}
    tech_counter = Counter()
    for item in extractions:
        seen_in_jd = set()
        for s in item["technical_skills"] + item["tools_and_platforms"]:
            if s not in langs_set:
                seen_in_jd.add(s)
        for s in seen_in_jd:
            tech_counter[s] += 1

    top_tech = tech_counter.most_common(18)[::-1]
    ax1 = axes[0]
    names = [k for k, _ in top_tech]
    vals = [v for _, v in top_tech]
    colors1 = ["#E06D53" if any(w in n for w in ["大模型", "Agent", "PyTorch", "机器学习", "深度学习", "提示词", "AI"]) else "#2B5B84" for n in names]
    bars1 = ax1.barh(np.arange(len(names)), vals, color=colors1, height=0.66)
    ax1.set_yticks(np.arange(len(names)))
    ax1.set_yticklabels(names, fontsize=10)
    ax1.set_xlabel("提及该技能的 JD 数量（条）", fontsize=10.5)
    ax1.set_title("(a) 核心网安/网工专业技能与工具需求 Top 18\n（橙色为 AI/大模型相关技术栈）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(vals) * 1.18)
    for b in bars1:
        w = b.get_width()
        ax1.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=9)

    # 右图：编程语言需求 Top 8
    ax2 = axes[1]
    lang_cnt = Counter()
    for item in extractions:
        for s in set(item["programming_languages"] + item["technical_skills"] + item["tools_and_platforms"]):
            if s in langs_set:
                lang_cnt[s] += 1
    top_langs = lang_cnt.most_common(8)[::-1]
    lnames = [k for k, _ in top_langs]
    lvals = [v for _, v in top_langs]
    bars2 = ax2.barh(np.arange(len(lnames)), lvals, color="#3B9A9C", height=0.55)
    ax2.set_yticks(np.arange(len(lnames)))
    ax2.set_yticklabels(lnames, fontsize=10.5)
    ax2.set_xlabel("提及该语言的 JD 数量（条）", fontsize=10.5)
    ax2.set_title("(b) 编程与脚本语言需求排行 Top 8", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, max(lvals) * 1.26)
    for b in bars2:
        w = b.get_width()
        pct = w / clusters["total_jds"] * 100
        ax2.text(w + 1.8, b.get_y() + b.get_height() / 2, f"{int(w)} ({pct:.1f}%)", va="center", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_top_skills_and_languages.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_skill_clusters_tsne(clusters):
    pts = pd.DataFrame(clusters["clustering"]["tsne_points"])
    cluster_meta = {c["cluster_id"]: c["cluster_label"] for c in clusters["clustering"]["clusters"]}

    fig, ax = plt.subplots(figsize=(14.5, 7.8))
    unique_cids = sorted(pts["cluster_id"].unique())

    for idx, cid in enumerate(unique_cids):
        sub = pts[pts["cluster_id"] == cid]
        color = PALETTE[idx % len(PALETTE)]
        ax.scatter(
            sub["x"], sub["y"],
            s=sub["count"] * 11 + 55,
            c=color,
            alpha=0.78,
            edgecolors="white",
            linewidth=1.0,
            label=cluster_meta.get(cid, f"簇{cid+1}")
        )

    # 为出现频次较高的代表性技能添加文字标签
    for _, row in pts.iterrows():
        if row["count"] >= 7:
            ax.annotate(
                f"{row['skill']}({row['count']})",
                (row["x"], row["y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8.6,
                color="#1F1F1F",
                alpha=0.92,
            )

    ax.set_title(
        f"基于本地开源 BAAI/bge-m3 语义嵌入与 Ward 层次聚类的网安技能图谱 (K={clusters['clustering']['best_k']})",
        fontsize=12.5, fontweight="bold", pad=12
    )
    ax.set_xlabel("t-SNE 语义维 1", fontsize=10.5)
    ax.set_ylabel("t-SNE 语义维 2", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(bbox_to_anchor=(1.01, 1.0), loc="upper left", frameon=True, fontsize=9, title="技能语义聚类簇（按核心代表词命名）", title_fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_bge_m3_skill_clusters_tsne.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_llm_vs_regex_eval(eval_res):
    dims_map = [
        ("programming_languages", "编程语言抽取"),
        ("skills_and_tools", "核心技能与工具"),
        ("certs_and_standards", "证书与合规标准"),
        ("overall_entities", "全实体综合抽取"),
        ("ai_llm_classification", "AI/大模型相关性识别"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    metric_specs = [
        ("精确率 (Precision)", "micro_precision", "precision"),
        ("召回率 (Recall)", "micro_recall", "recall"),
        ("F1 综合得分 (F1-Score)", "micro_f1", "f1"),
    ]

    labels = [label for _, label in dims_map]
    x = np.arange(len(labels))
    width = 0.38

    for ax, (m_title, set_key, bin_key) in zip(axes, metric_specs):
        llm_vals, reg_vals = [], []
        for d_key, _ in dims_map:
            d_obj = eval_res["dimensions"][d_key]
            k_use = bin_key if d_key == "ai_llm_classification" else set_key
            llm_vals.append(d_obj["qwen2.5_7b"][k_use] * 100)
            reg_vals.append(d_obj["regex_baseline"][k_use] * 100)

        b1 = ax.bar(x - width / 2, llm_vals, width, label="Qwen2.5-7B (本地开源模型)", color="#2B5B84")
        b2 = ax.bar(x + width / 2, reg_vals, width, label="正则表达式 Baseline", color="#E06D53")

        ax.set_title(m_title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
        ax.set_ylim(0, 115)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for b in b1:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#1D3F5E", fontweight="bold")
        for b in b2:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#A8432B")

    axes[0].set_ylabel("评测指标得分 (%)", fontsize=10.5)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=True, fontsize=10)
    fig.suptitle("人工标注评测集 (N=45) 上本地开源大模型 Qwen2.5-7B 与正则 Baseline 定量对比", fontsize=13, fontweight="bold", y=1.09)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_llm_vs_regex_eval.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig5_ai_security_persona(extractions):
    """对比『AI与大模型安全』岗位 (n=74) 与其他网安/网工岗位的能力维度覆盖率雷达图 + 学历经验门槛"""
    ai_roles = [r for r in extractions if r["role_category"] == "AI与大模型安全"]
    other_roles = [r for r in extractions if r["role_category"] != "AI与大模型安全"]

    dimensions = [
        ("Python/Go工程开发", ["python", "go"]),
        ("大模型/深度学习原理", ["大模型", "llm", "pytorch", "深度学习", "机器学习", "模型训练"]),
        ("Agent与提示词攻防", ["agent", "智能体", "提示词", "prompt", "rag", "langchain", "红队"]),
        ("漏洞挖掘与渗透代码审计", ["漏洞", "渗透", "代码审计", "逆向", "攻防"]),
        ("云原生与基础设施安全", ["kubernetes", "docker", "linux", "云安全", "零信任", "iam"]),
        ("数据安全与合规治理", ["数据安全", "数据防泄露", "dlp", "加密", "隐私", "合规", "gdpr"]),
    ]

    def calc_rates(records):
        rates = []
        for _, kws in dimensions:
            hit = 0
            for r in records:
                joined = " ".join(
                    r["programming_languages"] + r["technical_skills"] + r["tools_and_platforms"] + r["certs_and_standards"] + r["ai_topics"]
                ).lower()
                if any(kw in joined for kw in kws):
                    hit += 1
            rates.append(round(hit / max(len(records), 1) * 100, 1))
        return rates

    ai_rates = calc_rates(ai_roles)
    other_rates = calc_rates(other_roles)

    labels = [d[0] for d in dimensions]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ai_plot = ai_rates + ai_rates[:1]
    other_plot = other_rates + other_rates[:1]
    angles_plot = angles + angles[:1]

    fig = plt.figure(figsize=(13.5, 5.8))
    ax1 = fig.add_subplot(121, polar=True)
    ax1.plot(angles_plot, ai_plot, "o-", linewidth=2.2, color="#E06D53", label=f"AI与大模型安全岗位 (n={len(ai_roles)})")
    ax1.fill(angles_plot, ai_plot, alpha=0.22, color="#E06D53")
    ax1.plot(angles_plot, other_plot, "s--", linewidth=1.8, color="#2B5B84", label=f"其他网安/网工岗位 (n={len(other_roles)})")
    ax1.fill(angles_plot, other_plot, alpha=0.12, color="#2B5B84")
    ax1.set_thetagrids(np.degrees(angles), labels, fontsize=9.8)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 目标岗位『AI/大模型应用安全工程师』六维能力画像对比 (%)", fontsize=11.5, fontweight="bold", pad=18)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=9.5, frameon=True)

    # 右图：AI与大模型安全岗位的学历与工作年限分布
    ax2 = fig.add_subplot(122)
    df_ai = pd.DataFrame(ai_roles)
    exp_order = ["应届/校招", "不限/1-3年", "1-3年", "3-5年", "5年以上"]
    ct_exp_edu = pd.crosstab(df_ai["experience"], df_ai["education"])
    ct_exp_edu = ct_exp_edu.reindex([e for e in exp_order if e in ct_exp_edu.index])
    ct_exp_edu.plot(kind="bar", stacked=True, ax=ax2, color=["#2B5B84", "#E06D53", "#3B9A9C"], width=0.55)
    ax2.set_title(f"(b) AI与大模型安全岗位经验与学历门槛分布 (n={len(ai_roles)})", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel("工作经验要求", fontsize=10.5)
    ax2.set_ylabel("岗位数量（条）", fontsize=10.5)
    ax2.set_xticklabels(ct_exp_edu.index, rotation=15, fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(title="学历要求", frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_ai_security_persona_radar.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig6_cooccurrence_heatmap(extractions):
    # 统计 Top 14 代表性技能的共现矩阵
    target_skills = [
        "Python", "Go", "C/C++", "SQL",
        "大模型安全", "AI Agent安全", "PyTorch/深度学习框架", "提示词注入防护",
        "漏洞挖掘", "渗透测试", "代码审计", "逆向工程",
        "Kubernetes", "零信任架构", "数据防泄露(DLP)", "Linux",
    ]
    n = len(target_skills)
    mat = np.zeros((n, n), dtype=int)

    for r in extractions:
        s_set = set(r["programming_languages"] + r["technical_skills"] + r["tools_and_platforms"])
        present = [i for i, sk in enumerate(target_skills) if sk in s_set]
        for i in present:
            for j in present:
                mat[i, j] += 1

    # 对角线置零以便突出跨技能共现强度，或保留但在色阶上截断最大值
    mat_off = mat.copy()
    np.fill_diagonal(mat_off, 0)

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    sns.heatmap(
        mat_off,
        xticklabels=target_skills,
        yticklabels=target_skills,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        cbar_kws={"label": "共同出现在同一条 JD 的频次"},
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("网安/网工岗位核心技术栈共现关联热力图（对角线已置零以凸显跨技能组合）", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_skill_cooccurrence_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    extractions, clusters, eval_res = load_data()
    plot_fig1_role_and_ai(extractions)
    plot_fig2_top_skills_and_langs(extractions, clusters)
    plot_fig3_skill_clusters_tsne(clusters)
    plot_fig4_llm_vs_regex_eval(eval_res)
    plot_fig5_ai_security_persona(extractions)
    plot_fig6_cooccurrence_heatmap(extractions)
    print("已成功生成全部 6 张 300 DPI 可视化图表至:", FIG_DIR)


if __name__ == "__main__":
    main()
