# LLM 品牌暴露监测系统 (Brand SOV Monitor)

本项目用于监测和分析不同品牌在 LLM（大语言模型）回答中的**声量份额 (Share of Voice, SOV)**，重点探究**“联网搜索 (RAG)”**如何影响模型的品牌推荐倾向。

## 📂 项目结构

```text
llm_brand_monitor/
├── config.py           # 核心配置（品牌词、维度定义、模型参数）
├── generate_queries.py # 样本生成器（基于 LLM 批量生成结构化测试集）
├── main.py             # 主程序入口（异步并发执行实验）
├── model_runner.py     # 模型调用层（支持 AsyncOpenAI & Tool Calls）
├── brand_detector.py   # 品牌检测器（提及率、排名位置、情感倾向）
├── analyzer.py         # 统计分析报告（SOV、细分市场渗透率、Top-1率）
├── storage.py          # 数据持久化（SQLite）
└── requirements.txt    # 项目依赖
```

## 🚀 实验步骤指南

### 0. 环境准备

确保项目根目录存在 `.env` 文件，并填入 DeepSeek API Key：

```env
deepseek=sk-your-key-here
```

安装 Python 依赖：

```bash
pip install -r llm_brand_monitor/requirements.txt
```

### 1. 配置实验 (`config.py`)

在 `config.py` 中定义你的实验参数：

- **`BRAND_CONFIG`**: 需要监测的目标品牌及竞品（如比亚迪、理想、特斯拉）。
- **`QUERY_DIMENSIONS`**: 定义测试覆盖的维度（价格段、车型、查询场景）。
- **`EXPERIMENT_CONFIG`**: 设置采样数量 (`num_samples`) 和并发度 (`max_concurrency`)。

### 2. 生成测试样本 (`generate_queries.py`)

使用 LLM 根据配置的维度自动生成结构化的用户查询集。这能确保测试覆盖了长尾场景（如“30万左右的智驾SUV”）。

```bash
python llm_brand_monitor/generate_queries.py
```

> **输出**: 生成 `generated_queries.json` 文件，包含所有组合的测试 Query。

### 3. 运行监测实验 (`main.py`)

执行主程序，系统将：

1.  读取生成的 Query。
2.  分别在 **联网 (ON)** 和 **断网 (OFF)** 模式下调用模型。
3.  联网模式下，自动调用 DuckDuckGo 搜索垂直媒体（懂车帝/汽车之家）。
4.  记录回答内容并实时存入 SQLite 数据库。

```bash
# 运行实验（建议首次运行时加上 --clear-db 清空旧数据）
python llm_brand_monitor/main.py --clear-db
```

### 4. 查看分析报告

实验完成后，脚本会自动调用 `analyzer.py` 生成包含以下指标的分析报告：

- **总体 SOV**: 联网前后各品牌的声量变化。
- **细分市场统治力**: 谁占领了“30-50万”这个价格段？
- **场景渗透率**: 谁在“技术科普”或“参数对比”中出现最多？
- **Top-1 推荐率**: 模型最倾向于将哪个品牌排在第一位？

## 🛠️ 核心模块说明

- **ModelRunner (Async)**: 基于 `AsyncOpenAI` 封装，支持 Tool Calls。实现了 `search_car_portals` 工具，通过 `duckduckgo-search` 模拟对特定站点的深度搜索。
- **BrandDetector**: 使用正则匹配提取品牌实体，并能智能解析列表格式（如 "1. 理想L7..."）以获取排名信息。
- **ResultAnalyzer**: 提供多维度的 Pandas 数据透视分析，揭示隐藏在数据背后的 SEO 洞察。
