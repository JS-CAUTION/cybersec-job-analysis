# cybersec-job-analysis

《开源人工智能》课程作业：大模型时代网络安全/网络工程就业分析、岗位画像与学习路径设计。

说明：仓库内招聘数据采集自公开招聘官网，已完成企业与个人信息脱敏，仅用于课程学习与研究，不可商用（未脱敏原始数据已通过 `.gitignore` 忽略）。

## 目录结构

- `data/processed/`：清洗脱敏后的 243 条招聘 JD（CSV / JSONL）、`robots.txt` 检查记录、本地模型抽取结果与聚类数据
- `data/eval/`：45 条人工标注测试集、模型与正则 baseline 的评测结果及误差案例
- `src/`：数据采集、清洗脱敏、本地模型抽取聚类、正则对比评测与绘图脚本
- `figures/`：统计分析与岗位画像图表
- `report/`：课程分析报告（含参考文献）

## 运行环境与复现步骤

本地测试环境：Windows + RTX 4060 Laptop (8GB) + Python 3.13 + Ollama (`qwen2.5:7b`、`bge-m3:latest`)

1. 安装依赖：
```powershell
pip install -r requirements.txt
```

2. 按顺序运行脚本（已包含脱敏后的数据集，可直接从抽取或评测步骤运行）：
```powershell
# 1. 数据采集与清洗脱敏
python src/01_crawl_jds.py
python src/02_clean_anonymize.py

# 2. 调用本地 Ollama 模型做信息抽取与技能聚类
python src/03_llm_extract_and_cluster.py

# 3. 运行正则 baseline 并计算精确率、召回率、F1
python src/04_regex_baseline_and_eval.py

# 4. 生成可视化图表
python src/05_visualize.py
```
