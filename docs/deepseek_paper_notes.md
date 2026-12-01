# DeepSeek 提示词策略实证论文笔记（DOI: 10.5281/zenodo.24721988）

## 基本信息
- 标题：Accuracy, Latency, and Token Efficiency of Prompting Strategies on Multi-Category Reasoning: An Empirical Evaluation of DeepSeek
- 作者：褚沁尧 (Qinyao Chu)
- 平台与 DOI：Zenodo Preprint，DOI 为 `10.5281/zenodo.24721988`，共 240 次 API 实验调用，总计消耗 77,246 tokens。

## 四种策略核心数据对比（N=40 道程序化校验推理题）
1. **Zero-Shot 直接作答**：准确率 47.5%（19/40），平均耗时 0.52s，平均总 Token 119.8。反直觉陷阱题拿到 100%（10/10），但多步算术仅 10%、算法追踪仅 20%。
2. **Few-Shot（3-shot 直接作答）**：准确率 40.0%（16/40），平均耗时 0.55s，平均总 Token 267.4。不带推理过程的示例不仅没有提分，反而增加了一倍多 Token 消耗。
3. **Zero-Shot CoT（思维链）**：准确率飙升至 97.5%（39/40），比 Zero-Shot 高出 +50.0 个百分点（exact McNemar p = 1.1e-5），平均耗时 1.40s（2.69x），平均总 Token 368.1（3.07x）。与 Zero-Shot 共同构成帕累托最优前沿。
4. **Self-Consistency（k=3 多数投票）**：准确率同样为 97.5%（39/40），39/40 题三路完全一致，但串行耗时高达 4.69s（并行 1.82s），Token 消耗 1,175.9（CoT 的 3.19 倍），收益递减明显。

## 关键错误分析：LG08 过度思考截断悖论
- 唯一一道 CoT 和 Self-Consistency 都做错的题是 `LG08`（4 队单循环赛积分题，标准答案为 `1`），但 Zero-Shot 和 Few-Shot 反而答对了。
- 查看原始输出日志发现：全部 4 次 CoT/SC 推理都撞上了 1,024 tokens 的 `max_tokens` 上限。其中两路其实在第 7 步就已经算出正确答案 `D = 1`，但在反复验证每场胜负可行性时写得太冗长，导致在输出 `FINAL: 1` 前一两个 token 被截断。
