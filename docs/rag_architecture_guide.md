# MiniRAG 混合检索架构原理速查

## 什么是 RAG（Retrieval-Augmented Generation）？
RAG（检索增强生成）通过先从外部本地知识库中检索出与用户问题最相关的文档片段（Chunk），再把这些片段拼进大模型的 Prompt 中生成回答。它能显著降低大模型“幻觉”（Hallucination），支持私有资料实时更新，并且可以精确标注引用来源。

## MiniRAG 的三大核心组件
1. **滑动窗口分块（Sliding-Window Chunking）**：
   - 将长文档按段落边界切分为固定大小（默认 420 字符）的文本块，并保留相邻块之间的重叠区（Overlap，默认 80 字符），防止关键句子在边界被截断。
2. **中英文双语分词器（Bilingual Tokenizer）**：
   - 无需安装 Jieba 或大型分词库：英文按正则提取小写单词，中文同时提取单字（Unigram）和双字词组（Bigram），兼顾召回率与精确度。
3. **混合检索与 RRF 倒数排名融合（Hybrid Retrieval + RRF）**：
   - **BM25**：经典的概率检索模型（参数 k1=1.5, b=0.75），对词频饱和度和文档长度做了归一化惩罚，擅长关键词精确匹配。
   - **TF-IDF 余弦相似度**：将查询和文档映射到加权词袋向量空间，通过向量夹角余弦衡量整体主题相似度。
   - **RRF（Reciprocal Rank Fusion）公式**：`RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_TFIDF(d))`，其中平滑常数默认取 `k = 60`。RRF 不依赖两种算法的绝对分数量纲，直接融合排名位置，鲁棒性极强。
