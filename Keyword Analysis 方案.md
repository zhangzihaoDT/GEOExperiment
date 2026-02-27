很好 👍 你现在已经从“词频统计”升级到“观点级分析”，下一步就是：

> **自动生成观点标签（不依赖人工命名）**

下面给你一套完整的可落地升级方案（适合做成自动分析系统）。

---

# 一、总体目标升级

从原来：

> 品牌 → 关键词 → 频次

升级为：

> 品牌 → 观点句 → 自动聚类 → 自动生成标签 → 强度分析

输出结果：

1️⃣ 品牌-观点标签 TopN
2️⃣ 品牌-观点标签共现矩阵
3️⃣ 自动生成的标签描述
4️⃣ 负面/争议/强情绪雷达图

---

# 二、完整Pipeline设计（升级版）

---

# Step 1️⃣ 数据预处理（保持不变）

清洗：

- 去HTML
- 去广告
- 去无意义字符
- 分句（关键）

```python
import re

def split_sentences(text):
    return re.split(r'[。！？!?]', text)
```

---

# Step 2️⃣ 句子级向量化（替代jieba）

这里是核心升级。

不要再用：

> jieba → TF-IDF

改用：

> 句向量模型（Sentence-BERT / BGE / m3e）

推荐模型：

- `BAAI/bge-base-zh`
- `moka-ai/m3e-base`
- `text2vec-base-chinese`

示例：

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("moka-ai/m3e-base")

sentence_embeddings = model.encode(sentences)
```

现在每个句子变成一个语义向量。

---

# Step 3️⃣ 自动观点聚类（核心）

目标：

> 自动找出“价格波动”“智驾保守”这种观点簇

使用：

- HDBSCAN（推荐）
- 或 KMeans（需指定K）

推荐：

```python
import hdbscan

clusterer = hdbscan.HDBSCAN(min_cluster_size=20)
labels = clusterer.fit_predict(sentence_embeddings)
```

优点：

- 不用提前设定K
- 自动识别离群点
- 适合观点聚类

---

# Step 4️⃣ 自动生成“观点标签”

现在关键问题：

> 怎么给每个聚类自动起名字？

方法有三种升级方案 👇

---

# 🟢 方法一：KeyBERT 自动关键词生成（简单）

对每个cluster：

```python
from keybert import KeyBERT

kw_model = KeyBERT(model)

cluster_text = " ".join(cluster_sentences)
keywords = kw_model.extract_keywords(cluster_text, top_n=5)
```

输出：

```
价格波动
销量下滑
优惠减少
```

自动组合成标签：

> 价格与销量问题

---

# 🟡 方法二：TF-IDF + 中心句抽取（更稳定）

步骤：

1. 计算cluster内部TF-IDF
2. 找权重最高的词
3. 找“距离中心最近的句子”

```python
from sklearn.metrics.pairwise import cosine_similarity

# 找最接近聚类中心的句子
center = sentence_embeddings[cluster_index].mean(axis=0)
sims = cosine_similarity([center], cluster_embeddings)
representative_sentence = cluster_sentences[sims.argmax()]
```

然后用这句作为标签：

> “高阶智驾宣传与体验存在落差”

优点：

- 保留真实用户表达
- 不会过度抽象

---

# 🔴 方法三（推荐）：自动摘要生成标签

对每个cluster文本：

使用大模型生成一句标签。

Prompt：

```
请用8个字以内概括以下用户观点核心问题：
{cluster_text}
```

输出：

- 价格波动明显
- 智驾体验落差
- 依赖华为生态
- 渠道覆盖不足
- 软件偶发故障

这一步是你现在最应该升级的部分。

---

# Step 5️⃣ 品牌-观点标签统计

构建结构：

```
品牌 | 观点标签 | 次数 | 占比
```

示例：

| 品牌 | 观点标签 | 次数 |
| ---- | -------- | ---- |
| A    | 价格偏高 | 342  |
| A    | 智驾保守 | 221  |
| A    | 渠道不足 | 188  |

---

# Step 6️⃣ 品牌-观点共现矩阵

逻辑：

同一评论里如果出现：

- 价格问题
- 销量问题

则：

```
price_issue += 1
sales_issue += 1
co_matrix[price][sales] += 1
```

得到：

|      | 价格 | 智驾 | 渠道 |
| ---- | ---- | ---- | ---- |
| 价格 | –    | 52   | 38   |
| 智驾 | 52   | –    | 44   |
| 渠道 | 38   | 44   | –    |

这就是：

> 品牌问题结构图谱

---

# Step 7️⃣ 可视化设计

---

## ① 品牌观点Top30柱状图

- X轴：次数
- Y轴：自动标签

---

## ② 观点聚类气泡图（UMAP降维）

```python
import umap

reducer = umap.UMAP()
embedding_2d = reducer.fit_transform(sentence_embeddings)
```

颜色 = cluster

---

## ③ 品牌-观点热力图

```python
import seaborn as sns

sns.heatmap(co_matrix)
```

---

## ④ 品牌舆情雷达图

维度：

- 价格
- 智驾
- 生态
- 渠道
- 软件
- 品牌力

---

# 三、最终输出效果升级

你将得到：

从：

> “价格 3000次”

升级为：

> 🔴 价格波动明显
> 🔴 智驾宣传与体验落差
> 🔴 高阶智驾依赖华为生态
> 🔴 渠道覆盖不足
> 🔴 软件偶发故障

这已经是：

> 战略级洞察
> 而不是词频统计

---

# 四、架构升级总结

| 层级     | 老方案 | 新方案       |
| -------- | ------ | ------------ |
| 分析单位 | 词     | 句子         |
| 特征     | TF-IDF | 句向量       |
| 结构     | 词频   | 语义聚类     |
| 输出     | 关键词 | 自动观点标签 |
| 深度     | 表层   | 语义级       |

---

# 六、建议的最终技术栈

- 句向量：m3e / BGE
- 聚类：HDBSCAN
- 降维：UMAP
- 自动标签：LLM摘要
- 共现：NetworkX
- 可视化：Plotly + seaborn
