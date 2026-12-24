# Retail：硅基流动统一版

课程 A4 主对照在上级目录的 online_study.py 中。这里的三种提示词用于完整对话，与主对照的三种工具恢复策略不同。为本轮复盘另加了可选的 guarded 策略，运行 explore.py 时可用 --strategy guarded 启用。它增加库存与报价检查、一次性修改提醒和冲突澄清。完整对话调用会额外计费。本次只离线测了检查逻辑，没有报告 guarded 的整题通过率。

保留队友的 research_baseline、research_retry 和 research_recovery 实现与提示词。三者都使用同一份 config.py。未修改 τ²-bench 仓库源码。新实验固定使用 results_siliconflow/，不会复用或覆盖原来的 results/。

## 运行条件

- 在 [τ²-bench](https://github.com/sierra-research/tau2-bench) 仓库的根目录使用。测试版本 d92229001ad574251e4696545abcae1e74c3edaf，Python 3.12，依赖由仓库 uv.lock 固定。
- 建议使用独立检出目录。把压缩包内的 research 文件夹解压到该目录，使 research 与 src、data 同级。不要覆盖队友的源码。在仓库根执行 `uv sync --frozen --no-dev`。
- 首次运行会在终端请求硅基流动 Key，不回显、不写入文件。也可以在环境变量或本地 research/.env 中配置 SILICONFLOW_API_KEY。旧的 OPENAI_API_KEY 只在同一配置源明确指定硅基流动地址时使用。不要分享 .env 或上传密钥。
- 模型 [deepseek-ai/DeepSeek-V4.1-Flash](https://www.siliconflow.cn/models/deepseek-ai%2FDeepSeek-V4.1-Flash)，接口 https://api.siliconflow.cn/v1 。openai/ 只是 LiteLLM 的兼容协议前缀。Agent、模拟用户、自然语言断言评分器和语义评分器均指定这一模型。没有额外的错误注入或 Agent 框架。
- 温度 0；不额外覆盖平台思考模式。按队友代码，run_single_task 首轮传入 42；TextRunConfig 的用户角色分配种子为 300。两者不是同一参数。API 结果仍可能波动。
- 原附件只记录了 Agent 和用户模型，未记录原自然语言评分模型。新实验明确记下评分模型，不能把历史分数说成已用统一评分模型复现。

## 在仓库根目录执行

先试跑一题（会计费，结果作为第 0 题保留）：

```sh
uv run --frozen python research/explore.py --num-tasks 1
```

继续跑一轮英文 Retail Baseline 并汇总：

```sh
uv run --frozen python research/explore.py --num-tasks 114
uv run --frozen python research/analyze.py
uv run --frozen python research/analyze_failures.py
uv run --frozen python research/extract_failure_traces.py
```

如需三策略成对比较，建议使用单独的 comparison 目录，三组重新跑相同的 114 题，共 342 条轨迹。不需要为了该比较另跑一轮 exploration：

```sh
uv run --frozen python research/compare.py --num-tasks 114 --repeats 1
uv run --frozen python research/analyze.py
```

只跑两个新策略：给 compare.py 增加 `--strategies retry recovery`。不指定题数时 compare.py 默认为 2 题。已评分的同组结果（包括 0 分）会跳过；若要重新跑，先将 results_siliconflow 整个目录改名备份。注意 exploration 与 comparison 是两个独立批次，不能自动互相续跑。

## 输出和解释

- results_siliconflow/exploration：单策略轨迹、进度与接口错误。结果按任务保存，连续两次基础设施异常会暂停。
- results_siliconflow/comparison：各轮对照轨迹。summary.csv 包含每次调用轨迹的统计，summary.json 按策略汇总 comparison。analyze_failures.py 与 extract_failure_traces.py 只读取本轮 exploration 中实际 0 分的 Baseline。
- τ²-bench 的最终奖励取决于该题的 reward_basis。动作没有逐项匹配不代表丢分。工具报错只是轨迹中出现的事件，不证明它导致了失败。现有 retry 和 recovery 只在首次显式工具报错时追加不同提示，并非强制原样重试。
- Token 统计来自对话消息，可能不包含额外评分调用，不等同于硅基流动账单。每轮会产生 API 费用。
