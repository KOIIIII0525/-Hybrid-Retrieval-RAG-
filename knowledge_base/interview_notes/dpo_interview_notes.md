# DPO中文指令项目_面试准备知识梳理


> 定位：这是一份面向面试前系统复习的项目知识梳理。主线围绕 Qwen2.5-0.5B 中文指令 SFT、QLoRA、DPO 偏好对齐和 Base/SFT/DPO 评估闭环。


## 阅读优先级


| 优先级 | 必须掌握 | 加分拓展 | 简单了解 |
| --- | --- | --- | --- |
| P0 | 项目闭环、SFT、LoRA/QLoRA、DPO、评估指标、失败案例 | DPO vs PPO/RLHF、偏好数据质量控制 | Web demo、更多模型对比 |
| P1 | 能解释每个脚本输入输出、每个指标含义 | rank 消融、beta 调参、preference accuracy | ORPO/KTO/IPO/SimPO/GRPO |
| P2 | 能诚实说明项目边界 | 后续优化路线 | 大规模 RLHF 工程细节 |


# 1. 项目总览


## 项目一句话介绍


基于 Qwen2.5-0.5B-Instruct，在 RTX 3060 Laptop 6GB 显存约束下完成中文指令 QLoRA 微调、小规模 DPO 偏好对齐，以及 Base/SFT/DPO 三阶段评估对比的后训练实验项目。


## 30 秒介绍版本


> 我做的是一个轻量中文大模型后训练实验。用 Qwen2.5-0.5B-Instruct 做基座模型，先基于中文指令数据用 QLoRA 做 SFT，再构造 prompt/chosen/rejected 偏好数据做 DPO。最后从 eval loss、perplexity、ROUGE-L、固定 prompt 对比和失败案例分析几个维度比较 Base、SFT、DPO 的变化。


## 2 分钟介绍版本


这个项目的核心目标是在消费级 6GB 显存环境下，把大模型后训练的关键流程完整跑通。第一阶段是数据处理，从 BELLE 中文指令数据中构造小规模 train/valid/test/manual prompt 划分。第二阶段用 Qwen2.5-0.5B-Instruct 作为基座模型，采用 QLoRA 训练 SFT adapter。第三阶段用 held-out prompt 让 SFT adapter 生成 rejected response，并用 BELLE 参考答案作为 chosen，构造偏好数据。第四阶段基于这些偏好数据训练 DPO adapter。最后比较 Base、SFT、DPO 的自动指标和固定 prompt 输出，重点分析哪些地方有改善，哪些地方仍然失败。


## 5 分钟详细介绍版本


我的设计思路不是追求大模型规模，而是围绕后训练闭环拆解每个阶段的输入、输出和风险。SFT 阶段关注模型是否更稳定地遵循中文指令，DPO 阶段关注模型是否在 chosen/rejected 偏好上更倾向参考答案。工程上我把配置放在 configs，把训练、推理、评估脚本拆开放在 scripts，把数据处理、DPO、偏好评估工具函数放在 src，并用 tests 覆盖关键数据逻辑和参数解析。评估上我没有只看一条生成样例，而是使用固定 test set 计算 ROUGE-L、eval loss、perplexity，并用 manual_prompts_30 做 Base/SFT/DPO 输出对比，记录成功和失败案例。实验结论保持保守：SFT 对结构化输出和任务导向回答有一定帮助；DPO 在 preference accuracy 上相对 SFT 有提升，但绝对准确率仍低，因此只能说观察到局部偏好变化，不能说模型能力全面提升。


```text
项目技术路线图

Base / Instruct Model: Qwen2.5-0.5B-Instruct
↓
SFT 数据构造: train_100 / train_1k / train_3k / valid_300 / test_100
↓
QLoRA 指令微调
↓
SFT Adapter
↓
偏好数据构造: prompt / chosen / rejected
↓
DPO 偏好优化
↓
DPO Adapter
↓
Base vs SFT vs DPO 对比评估
```


# 2. 项目定位与边界


> 必须掌握：本项目是轻量级中文指令微调 + 离线 DPO 偏好优化实验，不是完整 RLHF。没有训练 Reward Model，没有使用 PPO，也没有做大规模在线采样。

| 概念 | 本项目是否包含 | 说明 |
| --- | --- | --- |
| SFT | 包含 | 使用中文指令数据对 Qwen2.5-0.5B 做 QLoRA 微调。 |
| DPO | 包含 | 使用 prompt/chosen/rejected 偏好数据训练 DPO adapter。 |
| Reward Model | 不包含 | 没有单独训练打分模型。 |
| PPO | 不包含 | 没有 rollout、critic、value head 或 on-policy 强化学习训练。 |
| 完整 RLHF | 不包含 | 只能说接近偏好对齐中的 DPO 环节。 |


## 面试回答模板：这个项目算 RLHF 吗？


> 严格来说不能说是完整 RLHF。完整 RLHF 通常包含 SFT、Reward Model 训练和 PPO 强化学习优化。我的项目实现的是后训练流程中的 SFT 和 DPO，其中 DPO 使用偏好数据直接优化 policy，不需要显式 Reward Model 和 PPO。所以我会把它表述为轻量级离线偏好优化或 DPO 对齐实验，而不是完整 RLHF。


# 3. SFT 知识梳理


## 核心概念


| 概念 | 解释 | 项目对应 |
| --- | --- | --- |
| SFT | Supervised Fine-Tuning，用指令-回答样本继续训练模型。 | 让 Qwen2.5-0.5B 更适应中文指令回答。 |
| instruction | 用户希望模型完成的任务。 | BELLE 样本中的用户指令或 prompt。 |
| input | 可选上下文或补充材料。 | 部分样本包含待处理文本。 |
| output | 目标回答。 | BELLE 原始参考答案。 |
| max_seq_len | 训练时截断或填充到的最大 token 长度。 | 默认 512，控制显存和训练速度。 |
| train loss | 训练集语言建模损失。 | 观察训练是否稳定。 |
| eval loss | 验证集损失。 | 观察泛化趋势。 |
| perplexity | loss 的指数形式。 | 测试集语言建模难度辅助指标。 |

## 项目中的 SFT 作用


- 让 base model 更稳定地按中文指令输出。
- 为 DPO 提供一个已有基本指令跟随能力的 policy 初始点。
- 生成 rejected response，作为偏好数据构造的一部分。


## 为什么不能直接 DPO


DPO 假设 policy 已经有基本生成能力和指令格式稳定性。如果直接在未 SFT 的小模型上做 DPO，模型可能还没学好任务格式，偏好优化就会变成在不稳定输出上做相对调整，训练信号更噪，效果也更难解释。


## 高频问题


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| SFT 是什么？ | 用 instruction-response 数据做监督学习。 | SFT 是 Supervised Fine-Tuning，用人工或数据集中的指令-回答样本继续训练模型，让模型更习惯按用户指令输出答案。 | 把 SFT 说成预训练或强化学习。 |
| SFT 和预训练有什么区别？ | 预训练学语言分布，SFT 学指令跟随格式。 | 预训练主要在大规模文本上做 next token prediction，SFT 则使用更结构化的 instruction/response 数据，让模型学会对用户请求给出符合格式的回答。 | 说 SFT 能直接让模型掌握大量新知识。 |
| 为什么 SFT 后可能更规范但知识不一定更多？ | 小规模 SFT 改变输出分布，不等于注入知识。 | 我的 SFT 数据规模较小，主要影响回答格式、结构和指令遵循倾向。知识型问题仍依赖 base model 原有能力，所以可能更像样地回答，但事实仍会错。 | 把格式改善解释成知识能力提升。 |
| 为什么要划分 train/valid/test？ | 训练、调参观察、最终评估分离。 | train 用于更新参数，valid 用于训练过程观察 eval loss，test 用于最终自动评估。分开可以降低数据泄露和过拟合判断错误的风险。 | 把验证集和测试集混用。 |
| perplexity 怎么理解？ | 由 loss 指数变换，越低通常越好。 | perplexity 可以理解为模型对下一个 token 的平均困惑程度，是 eval loss 的指数形式。它适合观察语言建模难度，但不能直接代表回答是否事实正确。 | 说 perplexity 低就一定回答好。 |
| 为什么先 SFT 再 DPO？ | 先获得基本指令跟随，再优化偏好。 | DPO 依赖模型已有基础回答能力。先 SFT 能让模型更稳定地按指令回答，再用 DPO 调整 chosen/rejected 的相对偏好。如果直接 DPO，小模型可能连基本格式都不稳定。 | 说 DPO 可以替代所有 SFT。 |


# 4. LoRA / QLoRA 知识梳理


## LoRA 直觉


> LoRA 的核心是：不直接更新大模型原始权重，而是在关键线性层旁边学习一个低秩增量矩阵。原权重冻结，新增 adapter 参数可训练。

如果原始权重更新可以理解为 `W + ΔW`，LoRA 用两个低秩矩阵近似 `ΔW = B @ A`。rank r 越大，adapter 容量越大，但训练参数和显存压力也会增加。


| 参数 | 含义 | 项目设置/解释 |
| --- | --- | --- |
| target_modules | LoRA 注入层 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj。 |
| rank r | 低秩矩阵维度 | 主实验 r=8，rank4 作为消融预留。 |
| lora_alpha | 缩放系数 | 控制 LoRA 增量影响强度。 |
| lora_dropout | adapter dropout | 降低过拟合风险。 |
| adapter | 增量权重 | 保存 LoRA 参数，不包含完整 base model。 |

## QLoRA 直觉


QLoRA 可以理解为 LoRA + 量化加载 base model。base model 使用 4-bit 形式驻留显存，训练时只更新少量 LoRA adapter 参数。这样能在 6GB 显存下跑通 0.5B 模型 SFT。


| 精度/格式 | 含义 | 项目中怎么用 |
| --- | --- | --- |
| FP16 | 16 位浮点，常用于训练和推理加速。 | SFT 阶段使用 fp16。 |
| BF16 | bfloat16，指数范围更大。 | 当前 DPO 组合下相关 AMP 路径有兼容问题。 |
| INT4 | 4-bit 量化表示。 | 主要用于量化加载 base model。 |

## 高频问题


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| LoRA 的核心思想是什么？ | 冻结原模型，只训练低秩增量。 | LoRA 冻结 base model 权重，在部分线性层旁边加入低秩矩阵 A/B，用很少参数学习权重增量，推理时与原权重叠加。 | 说 LoRA 会训练全部模型参数。 |
| QLoRA 和 LoRA 的区别？ | QLoRA 量化加载 base，LoRA 训练 adapter。 | LoRA 是参数高效微调方法，QLoRA 在此基础上把 base model 用 4-bit 量化加载，只训练 LoRA adapter，从而进一步降低显存占用。 | 说 adapter 也被 4-bit 训练。 |
| 4-bit 量化的是谁？ | 主要是 base model 权重。 | 在我的项目里，4-bit 量化加载的是基座模型权重，LoRA adapter 仍作为可训练的小规模参数存在。 | 说所有计算都变成 INT4。 |
| 推理为什么还需要 base model？ | adapter 只是增量参数。 | LoRA adapter 保存的是增量权重和配置，不是完整模型。推理时需要先加载 base model，再加载 adapter，组合后才能得到微调后的模型行为。 | 把 adapter 当成完整模型。 |
| 6GB 显存怎么训练？ | 0.5B 模型、4-bit、batch=1、梯度累积、checkpointing。 | 我使用 Qwen2.5-0.5B，4-bit 加载 base model，只训练 LoRA adapter，同时设置 batch size=1、gradient accumulation=8、max_seq_len=512 和 gradient checkpointing，所以能在 6GB 显存下跑通。 | 只说用了 QLoRA，不解释其他配置。 |
| LoRA rank 控制什么？ | 低秩增量容量和参数量。 | rank 越大，adapter 表达能力和参数量越大，显存与过拟合风险也可能增加。我的主实验使用 r=8，并预留了 r=4 消融。 | 说 rank 越大一定越好。 |


# 5. DPO 核心知识梳理


> 全文重点：DPO 不是训练 Reward Model，也不是 PPO。DPO 用偏好对直接训练 policy，让同一 prompt 下 chosen 相对 rejected 更被模型偏好，同时通过 reference model 约束偏离。

## DPO 是什么


DPO，全称 Direct Preference Optimization，是一种直接使用偏好数据优化语言模型的方法。它的输入通常是 `prompt / chosen / rejected`，其中 chosen 是更符合偏好的回答，rejected 是较差回答。DPO 的目标不是简单让 chosen 的概率绝对变大，而是让 policy 相比 reference 更倾向 chosen 而不是 rejected。


## 关键角色


| 角色 | 作用 | 项目对应 |
| --- | --- | --- |
| policy model | 当前要训练的模型。 | DPO 训练中的 adapter policy。 |
| reference model | 稳定参照，约束 policy 不要偏离太远。 | 通常是 DPO 前的 SFT 模型。 |
| chosen | 偏好中更好的回答。 | BELLE 原始参考答案。 |
| rejected | 偏好中较差回答。 | SFT adapter 生成答案。 |
| beta | 控制偏好优化强度和偏离 reference 的尺度。 | 配置中 beta=0.1。 |

## DPO loss 简化公式直觉


可以用下面的直觉解释：


```text
score = beta * [ (policy 对 chosen 的倾向 - policy 对 rejected 的倾向)
               - (reference 对 chosen 的倾向 - reference 对 rejected 的倾向) ]

DPO 希望 score 越大越好。
也就是说：policy 不只是喜欢 chosen，而是要比 reference 更明显地偏向 chosen 而不是 rejected。
```

如果面试官追问数学形式，可以补充：DPO loss 常写成 `-log sigmoid(beta * margin)`，其中 margin 是 policy 与 reference 在 chosen/rejected log probability 差值上的差异。


## DPO 可能改善什么


| 可能改善 | 解释 |
| --- | --- |
| 指令遵循 | 更倾向选择符合任务要求的回答。 |
| 回答结构 | 更容易形成列表、步骤、分段。 |
| 表达风格 | 更贴近 chosen 数据风格。 |
| 偏好一致性 | 在 chosen/rejected 对比中更偏向 chosen。 |
| 格式稳定性 | 减少无关扩展或答非所问。 |

## DPO 不擅长什么


- 不主要用于注入大量新知识。
- 不能自动解决幻觉。
- 偏好数据质量差时可能放大问题。
- 小规模数据下容易风格模板化。
- 如果 chosen/rejected 差异不稳定，训练信号会很噪。


## 高频问题


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| DPO 和 RLHF 有什么区别？ | DPO 是偏好优化方法，省略显式 RM 和 PPO。 | 传统 RLHF 通常包含 SFT、Reward Model、PPO。DPO 使用 chosen/rejected 偏好对直接优化 policy，相当于绕开显式 Reward Model 和 PPO，因此更适合小算力复现。 | 说 DPO 完全等同于完整 RLHF。 |
| DPO 为什么不需要 Reward Model？ | 偏好关系直接进入 loss。 | DPO 将偏好概率写进训练目标，直接让模型在同一 prompt 下相对更偏向 chosen，而不需要先训练一个单独的 Reward Model 来打分。 | 说 DPO 没有 reward 概念。 |
| DPO 为什么不需要 PPO？ | 它把 RL 目标改写成监督式优化。 | DPO 不做 on-policy 采样和策略梯度更新，而是用静态偏好数据构造 loss，用类似监督学习的方式优化，因此不需要 PPO 的 rollout、critic 和复杂稳定化技巧。 | 说 PPO 没用或已经过时。 |
| reference model 是什么？ | 通常是 DPO 前的 SFT 模型，用作约束基准。 | reference model 提供一个稳定参照，DPO 比较 policy 和 reference 对 chosen/rejected 的相对倾向，防止 policy 偏离原模型太远。 | 把 reference model 说成验证集模型。 |
| beta 参数控制什么？ | 偏好优化强度和 KL 约束尺度。 | beta 可以理解为控制 policy 偏离 reference 的强度。beta 过大可能更新太激进，过小可能偏好学习不明显，实际需要结合数据规模和验证表现调整。 | 说 beta 是普通学习率。 |
| chosen/rejected 怎么构造？ | chosen 为参考答案，rejected 为 SFT adapter 生成答案。 | 我的第一版使用 BELLE 原始参考答案作为 chosen，用 SFT adapter 针对 held-out prompt 生成 rejected，构成 prompt/chosen/rejected 三元组。 | 不说明 held-out，导致数据泄露质疑。 |
| DPO 会不会让模型知识变多？ | 主要不会，它优化偏好和输出风格。 | DPO 主要调整同一 prompt 下不同回答的相对偏好，更擅长改善结构、风格和偏好一致性，不适合当作大量新知识注入方法。 | 说 DPO 能自动解决知识不足。 |
| DPO 后效果变差可能是什么原因？ | 偏好数据噪声、规模小、beta/学习率、过度模板化。 | 如果 DPO 后自动指标下降，可能是偏好数据质量有限、chosen/rejected 差异不稳定、beta 或学习率不合适，也可能是 DPO 优化风格偏好而不是 ROUGE-L 字面重合。 | 只说数据量小，缺少方法边界解释。 |


# 6. PPO / RLHF 拓展知识


## 完整 RLHF 流程


```text
RLHF Pipeline

Pretraining: 大规模文本预训练
↓
SFT: 指令监督微调
↓
Reward Model: 用偏好数据训练打分模型
↓
PPO: 基于 reward 优化 policy，并用 KL 约束 reference 偏离
```

| 组件 | 作用 |
| --- | --- |
| policy model | 被优化的语言模型。 |
| reference model | 通常是 SFT 模型，用于 KL 约束。 |
| reward model | 给生成回答打分。 |
| value model / critic | 估计价值，辅助 PPO 计算 advantage。 |
| value head | 接在模型上输出 value 的小头。 |
| KL penalty | 防止 policy 为追 reward 偏离 reference 太远。 |

## 为什么 PPO 成本更高


- 需要训练 Reward Model。
- 需要模型在线采样生成回答。
- 需要维护 policy、reference、reward、value/critic 等多个组件。
- 训练稳定性更敏感，超参和工程复杂度更高。


## DPO 相比 PPO


| 维度 | DPO 优势 | DPO 局限 |
| --- | --- | --- |
| 流程 | 不需要显式 Reward Model 和 PPO。 | 优化形式更固定。 |
| 数据 | 可用离线偏好对训练。 | 高度依赖偏好数据质量。 |
| 稳定性 | 更像监督学习，复现更简单。 | 复杂奖励设计不如 RLHF 灵活。 |
| 算力 | 更适合小算力实验。 | 不适合替代所有 RLHF 场景。 |

## 面试回答模板：你只做了 DPO，了解 PPO 吗？


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 你只做了 DPO，了解 PPO 吗？ | 说明 PPO 在完整 RLHF 中的位置和取舍。 | 了解。完整 RLHF 通常先 SFT，再用偏好数据训练 Reward Model，然后用 PPO 优化 policy，同时用 KL penalty 约束模型不要偏离 reference。我的项目没有实现 PPO，是因为 6GB 显存和复现成本限制下，DPO 更适合验证偏好优化闭环。 | 说 PPO 太复杂所以没看。 |


# 7. 其他偏好优化方法拓展


以下属于加分了解，不需要在面试中推公式。重点是知道它们和 DPO/PPO 的关系，以及能说明后续可探索方向。


| 方法 | 一句话解释 | 和 DPO/PPO 的关系 | 掌握程度 | 对项目启发 |
| --- | --- | --- | --- | --- |
| ORPO | 把 SFT 和偏好优化合并到一个目标中，不需要 reference model。 | 和 DPO 一样偏向简化偏好优化流程。 | 知道核心思想即可。 | 可以启发后续减少 SFT+DPO 两阶段复杂度。 |
| KTO | 基于 Kahneman-Tversky Optimization，用 desirable/undesirable 样本学习偏好。 | 不一定需要成对 chosen/rejected。 | 了解数据格式差异即可。 | 当偏好数据不是严格成对时可考虑。 |
| IPO | Identity Preference Optimization，改进 DPO 中偏好概率过度优化问题。 | 是 DPO 类目标的变体。 | 了解它针对 DPO loss 稳定性问题即可。 | 可作为 DPO 后效果不稳时的替代方向。 |
| SimPO | 简化 reference-free 偏好优化方法，常用平均 log probability margin。 | 相比 DPO 进一步弱化 reference 依赖。 | 知道它是轻量偏好优化方法即可。 | 适合小算力条件下继续实验。 |
| GRPO | Group Relative Policy Optimization，使用组内相对奖励做策略优化。 | 更接近 RL 优化路径，常见于推理模型训练讨论。 | 知道概念和适用场景即可。 | 可作为 PPO/RLHF 之外的强化学习拓展视野。 |
| RLAIF | Reinforcement Learning from AI Feedback，用 AI 反馈替代或辅助人类偏好。 | 可以给 DPO/RLHF 提供偏好数据来源。 | 掌握数据来源和风险即可。 | 本项目 chosen/rejected 可保守称为 RLAIF 风格离线偏好实验。 |


# 8. 数据处理与偏好数据构造


## SFT 数据处理


- 数据来源：BELLE 中文指令数据子集。
- 格式：JSONL，每行一个样本。
- 清洗：去除空值、格式异常样本、缺少 user/assistant 的样本、超长或不适合训练的样本。
- 切分：train_100、train_1k、train_3k、valid_300、test_100、manual_prompts_30。
- 固定 seed：保证抽样和划分可复现。


## 偏好数据构造


| 字段 | 项目构造方式 | 说明 |
| --- | --- | --- |
| prompt | 从训练集外样本抽取 | 避免和 SFT train/valid/test/manual prompt 重叠。 |
| chosen | BELLE 原始参考答案 | 作为第一版偏好中的较优回答。 |
| rejected | QLoRA-3k SFT adapter 生成答案 | 作为待比较的较差回答。 |
| source | reference_vs_adapter_response | 记录数据来源。 |

## chosen/rejected 判断标准


| 维度 | 说明 |
| --- | --- |
| 指令遵循程度 | 是否按 prompt 要求回答。 |
| 回答完整性 | 是否覆盖关键步骤或要点。 |
| 中文表达流畅度 | 是否自然、清楚、少病句。 |
| 结构化程度 | 是否适合列表、步骤或分段。 |
| 是否答非所问 | 是否偏离任务。 |
| 是否有明显幻觉 | 是否编造事实或操作路径。 |
| 是否过度啰嗦 | 是否有无关扩展。 |
| 是否格式混乱 | 是否难以阅读。 |

## 面对质疑的回答


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 偏好数据质量被质疑怎么办？ | 承认小规模限制，说明构造和校验策略。 | 我会承认这不是大规模人工标注偏好数据，而是第一版离线偏好实验。为降低噪声，我保证 preference prompt 与 SFT/valid/test/manual prompt 不重叠，检查 chosen/rejected 非空且不同，并用人工分析观察局限。 | 强行说参考答案一定比生成答案好。 |
| 为什么固定随机种子？ | 可复现划分和实验比较。 | 固定 seed 可以让数据抽样和切分稳定，方便复现实验，也避免每次训练集变化导致指标不可比较。 | 只说习惯性设置。 |
| 怎么避免测试集泄露？ | train/valid/test/manual/preference prompt 去重。 | 我在偏好数据构造时把已有 SFT train、valid、test 和 manual prompt 都加入 exclude list，确保 preference prompt pool 与这些集合 prompt 重叠为 0。 | 只说随机划分就不会泄露。 |
| JSONL 有什么好处？ | 流式、易追加、适合大数据。 | JSONL 每行一个样本，便于流式读取、分批处理和错误定位，也适合保存预测结果与评估记录。 | 把 JSONL 和 JSON 混为一谈。 |


# 9. 训练配置与工程实现


## 推荐项目目录结构


| 目录/文件 | 作用 |
| --- | --- |
| README.md | 项目说明、快速开始、实验结果摘要。 |
| configs/ | 训练、推理、评估、DPO 配置。 |
| scripts/ | 数据处理、训练、推理、评估入口脚本。 |
| src/ | 可复用工具函数，如数据、训练、评估、DPO 工具。 |
| data/ | 本地数据目录，原始和 processed 数据不提交。 |
| results/ | 本地预测与指标结果，完整 JSON/JSONL 不提交。 |
| docs/ | 实验记录、环境说明、结果分析。 |
| outputs/ | 训练 checkpoint 和 adapter，不提交。 |
| tests/ | 单元测试和脚本参数解析测试。 |

## 关键工程概念


| 概念 | 解释 |
| --- | --- |
| batch size | 单次前向/反向处理的样本数。低显存下通常设为 1。 |
| gradient accumulation | 累积多步梯度再更新，模拟更大 batch。 |
| learning rate | 参数更新步长。过大易不稳，过小学习慢。 |
| epoch | 训练数据完整遍历次数。 |
| step | 优化器更新次数。 |
| warmup | 训练初期逐步增大学习率，减少不稳定。 |
| weight decay | 权重衰减正则，降低过拟合。 |
| checkpoint | 训练中间状态，可恢复训练。 |
| adapter | LoRA/DPO 的增量权重，用于推理加载。 |

## 加载 base model + adapter


```text
1. 加载 tokenizer
2. 用 4-bit 或 fp16 加载 base model
3. 用 PEFT 加载 adapter
4. 构造 chat template
5. generate 得到回答
```

## 高频工程问题


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| configs 里应该放什么？ | 模型、数据、训练、评估、输出路径。 | configs 负责把可变参数集中管理，例如 base model 路径、adapter 路径、数据 split、max_seq_len、LoRA rank、学习率和输出文件。 | 把路径和超参硬编码在脚本里。 |
| checkpoint 和 adapter 区别？ | checkpoint 是训练状态，adapter 是最终增量权重。 | checkpoint 通常包含训练中间状态，可用于恢复训练；adapter_model.safetensors 是 LoRA/DPO 得到的增量参数，推理时与 base model 一起加载。 | 把 checkpoint 当最终模型交付。 |
| 如何避免 OOM？ | 模型小、量化、短序列、小 batch、梯度累积、checkpointing。 | 我主要用 0.5B 模型、4-bit 量化、max_seq_len=512、batch size=1、gradient accumulation 和 gradient checkpointing 控制显存。 | 只说换更大显卡。 |
| 如何保存预测结果？ | JSONL 记录 prompt/reference/response/metadata。 | 批量推理时把每条 prompt、reference、base response、adapter response 和 id 保存为 JSONL，便于后续评估和人工分析。 | 只在终端看结果，不落盘。 |


# 10. 模型评估体系


## 指标解释


| 指标 | 含义 | 局限 |
| --- | --- | --- |
| eval loss | 模型在评估集答案上的语言建模损失。 | 不能直接代表回答事实正确。 |
| perplexity | eval loss 的指数形式，越低通常越好。 | 开放问答中只能做辅助指标。 |
| ROUGE-L | 最长公共子序列重合度。 | 不理解语义、事实和多种正确表达。 |
| preference accuracy | 模型是否更偏向 chosen。 | 依赖偏好数据质量和打分方式。 |
| 固定 prompt 人工分析 | 观察输出结构、完整性、错误类型。 | 主观性较强，需要固定样本避免挑例子。 |

## 建议评估表格


| 模型版本 | eval loss | perplexity | ROUGE-L | 指令遵循 | 回答完整性 | 中文表达 | 结构化程度 | 主要问题 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | - | - | - | 基线 | 不稳定 | 较通顺 | 不稳定 | 可能发散或自我说明 |
| SFT-3k | 1.8221 | 6.1851 | 0.2539 | 局部改善 | 仍有截断 | 较通顺 | 更常列表化 | 事实错误、概念混淆 |
| DPO-300 | 1.8466 | 6.3381 | 0.2436 | 局部变化 | 部分任务退化 | 风格更短 | 格式更偏 chosen | preference accuracy 仍低 |

## 判断 DPO 是否有效


不能只看 DPO loss。应该同时看 preference accuracy、固定 prompt 人工分析、自动指标和失败案例。本项目中 preference accuracy 从 SFT 的 0.07 到 DPO 的 0.13，有相对提升但绝对值仍低，所以结论应写成局部偏好变化，而不是整体质量提升。


## 高频评估问题


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| ROUGE-L 为什么不完全适合开放问答？ | 只看字面序列重合，不懂语义和事实。 | ROUGE-L 关注最长公共子序列，适合摘要等有参考答案的任务，但开放问答可能有多个正确表达，因此它不能判断事实正确性、逻辑和指令遵循。 | 说 ROUGE-L 越高模型越好。 |
| 怎么判断 DPO 是否有效？ | 看 preference accuracy、fixed prompt、失败案例，而非单一指标。 | 我会结合 preference accuracy、固定 prompt 人工分析、自动指标和失败案例。DPO 在我的实验中 preference accuracy 从 0.07 到 0.13，但绝对值仍低，所以只说有局部偏好变化。 | 只看 DPO loss 或只看一条样例。 |
| 自动指标下降但人工看有改善怎么办？ | 解释指标目标不同，保守下结论。 | 这可能说明模型输出风格更符合偏好，但与参考答案字面重合下降。需要报告两者差异，不能只选对自己有利的指标。 | 只强调人工观察，忽略自动指标。 |
| 为什么要展示失败案例？ | 说明边界，避免过度解释。 | LLM 后训练很容易出现局部改善和局部退化。展示失败案例能帮助判断方法边界，也能证明评估不是只挑好看的输出。 | 把失败案例藏起来。 |


# 11. 失败案例与项目局限


| 失败/局限 | 可能原因 | 合理解释 |
| --- | --- | --- |
| DPO 后回答更长但信息密度不高 | 偏好数据风格导致输出扩展。 | 长度不是质量，应结合完整性和事实性看。 |
| 偏好数据规模小导致模板化 | 300 条训练样本覆盖不足。 | 第一版用于验证流程，后续需扩充高质量偏好数据。 |
| 知识型问题仍答错 | DPO 不主要注入新知识，小模型本身上限有限。 | 知识增强需要检索、继续预训练或更高质量领域数据。 |
| 自动指标变化不明显 | ROUGE-L 与偏好目标不完全一致。 | 报告指标差异，不选择性解释。 |
| 数据质量差时放大噪声 | chosen/rejected 标准不稳定。 | 需要人工标注、AI 评分校验和噪声过滤。 |
| 小模型能力上限 | 0.5B 参数规模有限。 | 项目目标是流程复现，不是追求最强效果。 |

## 面试回答模板：你的项目有什么不足？


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 你的项目有什么不足？ | 从数据、模型、算力、评估、方法边界五方面回答。 | 数据上偏好样本规模小且不是大规模人工标注；模型上 0.5B 上限有限；算力上 6GB 限制了规模和消融；评估上 ROUGE-L 不能完全代表开放问答质量；方法上 DPO 主要优化偏好和风格，不能自动补充知识或彻底解决幻觉。 | 只说数据量小。 |


# 12. 简历表达优化


## 项目名称


基于 Qwen2.5-0.5B 的中文指令微调与 DPO 偏好对齐实验


## 一句话项目简介


在 RTX 3060 Laptop 6GB 显存约束下，基于 Qwen2.5-0.5B 完成中文指令 QLoRA 微调、小规模 DPO 偏好对齐和 Base/SFT/DPO 评估闭环。


## 3 条技术亮点


- 使用 QLoRA 在低显存环境下完成中文指令 SFT。
- 构造 held-out prompt 的 prompt/chosen/rejected 偏好数据并完成 DPO-300 实验。
- 建立 eval loss、perplexity、ROUGE-L、preference accuracy、fixed prompt 人工分析的综合评估体系。


## 5 条项目职责


- 设计 SFT 数据切分和 JSONL 数据处理脚本。
- 编写 LoRA/QLoRA 训练、推理和评估脚本。
- 下载并配置本地 Qwen2.5-0.5B-Instruct 模型。
- 构造 DPO 偏好数据并实现 DPO 训练入口。
- 整理结果表、失败案例和复现实验文档。


## 3 条项目成果


- 完成 `train_100 / train_1k / train_3k` QLoRA SFT 实验，3k valid eval loss 约 1.7448。
- 完成 DPO-50 smoke 和 DPO-300 主实验，DPO-300 eval rewards/accuracies 约 0.93。
- 完成 Base/SFT/DPO 对比评估，记录 SFT 与 DPO 的自动指标、preference accuracy 和人工分析结论。


## 技术栈关键词


Qwen2.5、Transformers、PEFT、LoRA、QLoRA、TRL、DPO、bitsandbytes、ROUGE-L、perplexity、JSONL、Python、PyTorch。


## 不夸大的表达方式


| 不建议写 | 建议改成 | 原因 |
| --- | --- | --- |
| 实现完整 RLHF 流程 | 完成轻量级 DPO 偏好对齐实验闭环 | 本项目没有训练 Reward Model，也没有使用 PPO。 |
| 显著提升模型能力 | 在固定 prompt 上观察到结构化输出和偏好排序的局部改善 | 自动指标和人工观察都需要保守解释。 |
| 工业级大模型训练平台 | 低资源环境下的中文指令微调与偏好对齐实验项目 | 项目规模和目标是实验复现，不是平台化系统。 |
| 大规模对齐训练 | 小规模离线偏好优化实验 | 数据规模和算力边界需要如实说明。 |


# 13. 高频面试问题总表


下面共整理 60 个高频问题。前面的模块已经展开了部分重点问题，本表用于面试前快速查阅。



## 项目整体


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 你这个项目一句话是什么？ | 中文指令 SFT + 小规模 DPO + 三阶段评估闭环。 | 这是一个基于 Qwen2.5-0.5B 的中文指令微调与 DPO 偏好对齐实验。我在 6GB 显存约束下，用 QLoRA 完成 SFT，再构造 chosen/rejected 偏好数据做 DPO，并比较 Base、SFT、DPO 的自动指标和固定 prompt 输出。 | 说成完整 RLHF 或说显著提升模型能力。 |
| 为什么选 Qwen2.5-0.5B？ | 轻量、中文能力较好、适合 6GB 显存复现。 | 我优先选择能在本地稳定复现的轻量模型。0.5B 模型虽然上限有限，但适合验证数据处理、QLoRA、DPO 和评估流程。 | 只说因为电脑带不动，显得没有设计考虑。 |
| 项目最核心的闭环是什么？ | 数据 -> SFT -> 偏好数据 -> DPO -> 评估。 | 核心闭环是先构造中文 SFT 数据，使用 QLoRA 微调，再用 SFT adapter 生成 rejected response，与参考答案组成偏好数据，最后做 DPO 并评估 Base/SFT/DPO 差异。 | 只讲训练成功，不讲评估和失败案例。 |
| 你怎么证明不是只跑了脚本？ | 有数据隔离、指标、fixed prompt、失败案例和文档。 | 我保留了 train/valid/test/manual prompt 切分，记录 eval loss、ppl、ROUGE-L、preference accuracy，并用固定 prompt 做人工分析，包含成功和失败样例。 | 只拿单条好看的生成结果证明效果。 |
| 项目最大的价值是什么？ | 理解后训练流程和工程复现。 | 这个项目的价值是把后训练关键环节在低资源环境下串起来，重点理解每个阶段的输入输出、限制和评估方式，而不是追求大规模指标。 | 夸大为平台或工业系统。 |
| 为什么要比较 Base/SFT/DPO？ | 分阶段观察变化，避免只看最终模型。 | Base 是未微调基线，SFT 观察指令微调后的变化，DPO 观察偏好优化是否改变输出风格和偏好排序。三者比较能更清楚地定位改动来自哪个阶段。 | 只比较 SFT 和 DPO，不保留基线。 |


## SFT


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| SFT 是什么？ | 用 instruction-response 数据做监督学习。 | SFT 是 Supervised Fine-Tuning，用人工或数据集中的指令-回答样本继续训练模型，让模型更习惯按用户指令输出答案。 | 把 SFT 说成预训练或强化学习。 |
| SFT 和预训练有什么区别？ | 预训练学语言分布，SFT 学指令跟随格式。 | 预训练主要在大规模文本上做 next token prediction，SFT 则使用更结构化的 instruction/response 数据，让模型学会对用户请求给出符合格式的回答。 | 说 SFT 能直接让模型掌握大量新知识。 |
| 为什么 SFT 后可能更规范但知识不一定更多？ | 小规模 SFT 改变输出分布，不等于注入知识。 | 我的 SFT 数据规模较小，主要影响回答格式、结构和指令遵循倾向。知识型问题仍依赖 base model 原有能力，所以可能更像样地回答，但事实仍会错。 | 把格式改善解释成知识能力提升。 |
| 为什么要划分 train/valid/test？ | 训练、调参观察、最终评估分离。 | train 用于更新参数，valid 用于训练过程观察 eval loss，test 用于最终自动评估。分开可以降低数据泄露和过拟合判断错误的风险。 | 把验证集和测试集混用。 |
| perplexity 怎么理解？ | 由 loss 指数变换，越低通常越好。 | perplexity 可以理解为模型对下一个 token 的平均困惑程度，是 eval loss 的指数形式。它适合观察语言建模难度，但不能直接代表回答是否事实正确。 | 说 perplexity 低就一定回答好。 |
| 为什么先 SFT 再 DPO？ | 先获得基本指令跟随，再优化偏好。 | DPO 依赖模型已有基础回答能力。先 SFT 能让模型更稳定地按指令回答，再用 DPO 调整 chosen/rejected 的相对偏好。如果直接 DPO，小模型可能连基本格式都不稳定。 | 说 DPO 可以替代所有 SFT。 |


## LoRA / QLoRA


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| LoRA 的核心思想是什么？ | 冻结原模型，只训练低秩增量。 | LoRA 冻结 base model 权重，在部分线性层旁边加入低秩矩阵 A/B，用很少参数学习权重增量，推理时与原权重叠加。 | 说 LoRA 会训练全部模型参数。 |
| QLoRA 和 LoRA 的区别？ | QLoRA 量化加载 base，LoRA 训练 adapter。 | LoRA 是参数高效微调方法，QLoRA 在此基础上把 base model 用 4-bit 量化加载，只训练 LoRA adapter，从而进一步降低显存占用。 | 说 adapter 也被 4-bit 训练。 |
| 4-bit 量化的是谁？ | 主要是 base model 权重。 | 在我的项目里，4-bit 量化加载的是基座模型权重，LoRA adapter 仍作为可训练的小规模参数存在。 | 说所有计算都变成 INT4。 |
| 推理为什么还需要 base model？ | adapter 只是增量参数。 | LoRA adapter 保存的是增量权重和配置，不是完整模型。推理时需要先加载 base model，再加载 adapter，组合后才能得到微调后的模型行为。 | 把 adapter 当成完整模型。 |
| 6GB 显存怎么训练？ | 0.5B 模型、4-bit、batch=1、梯度累积、checkpointing。 | 我使用 Qwen2.5-0.5B，4-bit 加载 base model，只训练 LoRA adapter，同时设置 batch size=1、gradient accumulation=8、max_seq_len=512 和 gradient checkpointing，所以能在 6GB 显存下跑通。 | 只说用了 QLoRA，不解释其他配置。 |
| LoRA rank 控制什么？ | 低秩增量容量和参数量。 | rank 越大，adapter 表达能力和参数量越大，显存与过拟合风险也可能增加。我的主实验使用 r=8，并预留了 r=4 消融。 | 说 rank 越大一定越好。 |


## DPO


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| DPO 和 RLHF 有什么区别？ | DPO 是偏好优化方法，省略显式 RM 和 PPO。 | 传统 RLHF 通常包含 SFT、Reward Model、PPO。DPO 使用 chosen/rejected 偏好对直接优化 policy，相当于绕开显式 Reward Model 和 PPO，因此更适合小算力复现。 | 说 DPO 完全等同于完整 RLHF。 |
| DPO 为什么不需要 Reward Model？ | 偏好关系直接进入 loss。 | DPO 将偏好概率写进训练目标，直接让模型在同一 prompt 下相对更偏向 chosen，而不需要先训练一个单独的 Reward Model 来打分。 | 说 DPO 没有 reward 概念。 |
| DPO 为什么不需要 PPO？ | 它把 RL 目标改写成监督式优化。 | DPO 不做 on-policy 采样和策略梯度更新，而是用静态偏好数据构造 loss，用类似监督学习的方式优化，因此不需要 PPO 的 rollout、critic 和复杂稳定化技巧。 | 说 PPO 没用或已经过时。 |
| reference model 是什么？ | 通常是 DPO 前的 SFT 模型，用作约束基准。 | reference model 提供一个稳定参照，DPO 比较 policy 和 reference 对 chosen/rejected 的相对倾向，防止 policy 偏离原模型太远。 | 把 reference model 说成验证集模型。 |
| beta 参数控制什么？ | 偏好优化强度和 KL 约束尺度。 | beta 可以理解为控制 policy 偏离 reference 的强度。beta 过大可能更新太激进，过小可能偏好学习不明显，实际需要结合数据规模和验证表现调整。 | 说 beta 是普通学习率。 |
| chosen/rejected 怎么构造？ | chosen 为参考答案，rejected 为 SFT adapter 生成答案。 | 我的第一版使用 BELLE 原始参考答案作为 chosen，用 SFT adapter 针对 held-out prompt 生成 rejected，构成 prompt/chosen/rejected 三元组。 | 不说明 held-out，导致数据泄露质疑。 |
| DPO 会不会让模型知识变多？ | 主要不会，它优化偏好和输出风格。 | DPO 主要调整同一 prompt 下不同回答的相对偏好，更擅长改善结构、风格和偏好一致性，不适合当作大量新知识注入方法。 | 说 DPO 能自动解决知识不足。 |
| DPO 后效果变差可能是什么原因？ | 偏好数据噪声、规模小、beta/学习率、过度模板化。 | 如果 DPO 后自动指标下降，可能是偏好数据质量有限、chosen/rejected 差异不稳定、beta 或学习率不合适，也可能是 DPO 优化风格偏好而不是 ROUGE-L 字面重合。 | 只说数据量小，缺少方法边界解释。 |


## RLHF / PPO


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 你只做了 DPO，了解 PPO 吗？ | 说明 PPO 在完整 RLHF 中的位置和取舍。 | 了解。完整 RLHF 通常先 SFT，再用偏好数据训练 Reward Model，然后用 PPO 优化 policy，同时用 KL penalty 约束模型不要偏离 reference。我的项目没有实现 PPO，是因为 6GB 显存和复现成本限制下，DPO 更适合验证偏好优化闭环。 | 说 PPO 太复杂所以没看。 |
| Reward Model 是什么？ | 把回答映射成偏好分数的模型。 | Reward Model 用 prompt、chosen、rejected 训练，目标是给更符合偏好的回答更高分。PPO 阶段用它给模型生成的回答提供奖励信号。 | 把 RM 当成分类器但不解释用途。 |
| PPO 中 critic/value model 做什么？ | 估计价值，降低策略梯度方差。 | PPO 需要估计当前状态或 token 序列的价值，critic/value head 用来辅助计算 advantage，让策略更新更稳定。 | 完全不知道 value head。 |
| KL penalty 为什么重要？ | 限制 policy 偏离 reference。 | RL 优化如果只追 reward，模型可能 reward hacking 或语言质量退化。KL penalty 约束 policy 与 reference 的差异，保持基本语言能力和安全边界。 | 说 KL 只是正则化但不知道约束谁。 |


## 数据构造


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 偏好数据质量被质疑怎么办？ | 承认小规模限制，说明构造和校验策略。 | 我会承认这不是大规模人工标注偏好数据，而是第一版离线偏好实验。为降低噪声，我保证 preference prompt 与 SFT/valid/test/manual prompt 不重叠，检查 chosen/rejected 非空且不同，并用人工分析观察局限。 | 强行说参考答案一定比生成答案好。 |
| 为什么固定随机种子？ | 可复现划分和实验比较。 | 固定 seed 可以让数据抽样和切分稳定，方便复现实验，也避免每次训练集变化导致指标不可比较。 | 只说习惯性设置。 |
| 怎么避免测试集泄露？ | train/valid/test/manual/preference prompt 去重。 | 我在偏好数据构造时把已有 SFT train、valid、test 和 manual prompt 都加入 exclude list，确保 preference prompt pool 与这些集合 prompt 重叠为 0。 | 只说随机划分就不会泄露。 |
| JSONL 有什么好处？ | 流式、易追加、适合大数据。 | JSONL 每行一个样本，便于流式读取、分批处理和错误定位，也适合保存预测结果与评估记录。 | 把 JSONL 和 JSON 混为一谈。 |


## 评估指标


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| ROUGE-L 为什么不完全适合开放问答？ | 只看字面序列重合，不懂语义和事实。 | ROUGE-L 关注最长公共子序列，适合摘要等有参考答案的任务，但开放问答可能有多个正确表达，因此它不能判断事实正确性、逻辑和指令遵循。 | 说 ROUGE-L 越高模型越好。 |
| 怎么判断 DPO 是否有效？ | 看 preference accuracy、fixed prompt、失败案例，而非单一指标。 | 我会结合 preference accuracy、固定 prompt 人工分析、自动指标和失败案例。DPO 在我的实验中 preference accuracy 从 0.07 到 0.13，但绝对值仍低，所以只说有局部偏好变化。 | 只看 DPO loss 或只看一条样例。 |
| 自动指标下降但人工看有改善怎么办？ | 解释指标目标不同，保守下结论。 | 这可能说明模型输出风格更符合偏好，但与参考答案字面重合下降。需要报告两者差异，不能只选对自己有利的指标。 | 只强调人工观察，忽略自动指标。 |
| 为什么要展示失败案例？ | 说明边界，避免过度解释。 | LLM 后训练很容易出现局部改善和局部退化。展示失败案例能帮助判断方法边界，也能证明评估不是只挑好看的输出。 | 把失败案例藏起来。 |


## 工程实现


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| configs 里应该放什么？ | 模型、数据、训练、评估、输出路径。 | configs 负责把可变参数集中管理，例如 base model 路径、adapter 路径、数据 split、max_seq_len、LoRA rank、学习率和输出文件。 | 把路径和超参硬编码在脚本里。 |
| checkpoint 和 adapter 区别？ | checkpoint 是训练状态，adapter 是最终增量权重。 | checkpoint 通常包含训练中间状态，可用于恢复训练；adapter_model.safetensors 是 LoRA/DPO 得到的增量参数，推理时与 base model 一起加载。 | 把 checkpoint 当最终模型交付。 |
| 如何避免 OOM？ | 模型小、量化、短序列、小 batch、梯度累积、checkpointing。 | 我主要用 0.5B 模型、4-bit 量化、max_seq_len=512、batch size=1、gradient accumulation 和 gradient checkpointing 控制显存。 | 只说换更大显卡。 |
| 如何保存预测结果？ | JSONL 记录 prompt/reference/response/metadata。 | 批量推理时把每条 prompt、reference、base response、adapter response 和 id 保存为 JSONL，便于后续评估和人工分析。 | 只在终端看结果，不落盘。 |


## 项目局限


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 你的项目有什么不足？ | 从数据、模型、算力、评估、方法边界五方面回答。 | 数据上偏好样本规模小且不是大规模人工标注；模型上 0.5B 上限有限；算力上 6GB 限制了规模和消融；评估上 ROUGE-L 不能完全代表开放问答质量；方法上 DPO 主要优化偏好和风格，不能自动补充知识或彻底解决幻觉。 | 只说数据量小。 |
| 如果继续优化你会做什么？ | 扩大数据、改进偏好标注、做消融、引入更强评估。 | 我会优先提高偏好数据质量，补充人工或 RLAIF 评分，做 beta、rank、数据规模消融，并引入更多固定评估集和人工评分表，再考虑更大模型或 Gradio demo。 | 直接说换大模型，忽略工程闭环。 |
| DPO 后自动指标不如 SFT 怎么解释？ | 目标不同，且小规模 DPO 可能风格变化大于字面提升。 | DPO 优化的是 chosen/rejected 相对偏好，不一定优化 ROUGE-L 或 test loss。我的结果中 DPO 自动指标略低，因此我不会说全面提升，只说偏好排序有局部改善。 | 强行说 DPO 一定更好。 |


## 拓展优化


| 面试官可能怎么问 | 回答要点 | 推荐回答模板 | 容易踩坑的回答 |
| --- | --- | --- | --- |
| 为什么不用 1.5B？ | 硬件约束和复现优先。 | 当前目标是低显存完整闭环，0.5B 更稳。 | 说 1.5B 没必要。 |
| 为什么不用全量 BELLE？ | 第一版重流程和可控实验。 | 全量数据会增加训练成本和噪声，先用小规模验证。 | 说数据越多越好。 |
| 如何扩展到 5k？ | 保持相同切分和配置，补自动评估。 | 先复用脚本生成 5k split，再训练并和 3k 对比。 | 直接扩大不做对比。 |
| 如何做 rank 消融？ | 只改 rank，其他配置尽量固定。 | 比较 r=4 和 r=8 的 loss、ROUGE-L、人工样例。 | 同时改多个超参。 |
| 如何改善偏好数据？ | 人工标注、AI 评分、多模型生成 rejected。 | 后续可引入多种 rejected 和人工校验降低噪声。 | 只增加数量不管质量。 |
| 如何减少幻觉？ | 数据、检索、评估和拒答策略。 | DPO 不是主要知识增强方法，幻觉需要专门数据或 RAG 等方案。 | 说 DPO 会自动解决。 |
| 如何上线 demo？ | 加载 base+adapter，提供单条推理。 | 可做 Gradio，但不提交模型权重。 | 把 demo 当核心贡献。 |
| 如何处理 Windows bitsandbytes 问题？ | 优先 WSL2/Colab 或版本兼容。 | 我记录环境边界，必要时迁移训练环境。 | 不断改训练逻辑绕环境。 |
| 为什么 DPO fp16 关闭？ | 当前依赖组合 AMP 路径兼容问题。 | DPO 下 fp16 触发 bfloat16 GradScaler 错误，所以关闭 fp16 保持 4-bit 加载。 | 说 fp16 一定不能用。 |
| 如何保证 README 可信？ | 写清边界、指标和失败案例。 | 不写完整 RLHF 和显著提升，只写观察到的实验现象。 | 夸大结果。 |
| 如果面试官问公式怎么办？ | 讲 margin 和 sigmoid 直觉。 | DPO 是 -log sigmoid(beta * margin)，margin 比较 policy/reference 对 chosen/rejected 的相对倾向。 | 背不出就完全回避。 |
| 下一步最优先做什么？ | 偏好数据质量和系统评估。 | 先扩大高质量偏好数据和人工评分，再做 beta/rank/数据规模消融。 | 马上上大模型。 |
| 如何判断过拟合？ | train loss 降但 eval loss 不降，输出模板化。 | 结合 eval loss、manual prompt 和重复表达观察。 | 只看 train loss。 |
| 为什么保留 failure cases？ | 显示边界和真实评估。 | 失败案例帮助定位 SFT/DPO 方法不能解决的问题。 | 只展示成功。 |
| 如何讲项目难点？ | 低显存、依赖兼容、数据隔离、评估解释。 | 难点不只是训练，还有环境、数据、指标和结论边界。 | 只说训练花时间。 |
| 如果换成更大模型会怎样？ | 效果上限可能更高，但成本和环境复杂度增加。 | 更大模型可能提升基础知识和表达能力，但项目第一版优先验证后训练流程，后续可以迁移到 1.5B 或服务器做对比。 | 说更大模型一定全面更好。 |
| 为什么要做 dry-run？ | 提前检查配置、路径和样本数，避免长任务失败。 | 训练和评估加载模型很耗时，dry-run 可以先验证配置、数据路径、输出路径和样本数量，降低真实训练时踩坑概率。 | 认为 dry-run 没技术含量。 |
| 如何解释 preference accuracy 绝对值低？ | 承认偏好排序仍弱，结合相对变化解释。 | SFT 为 0.07，DPO 为 0.13，说明 DPO 相对更偏向 chosen，但绝对值仍低，所以我不会把它解释为偏好能力强，只作为局部变化证据。 | 只强调相对翻倍，忽略绝对值低。 |


# 14. 面试速记版


## 一页速记


> 项目一句话：基于 Qwen2.5-0.5B，在 6GB 显存下完成中文指令 QLoRA SFT、小规模 DPO 偏好对齐和 Base/SFT/DPO 评估闭环。
> 
> 技术路线：BELLE 数据 -> SFT split -> QLoRA SFT -> SFT adapter -> held-out preference prompt -> chosen/rejected -> DPO -> DPO adapter -> 自动指标 + fixed prompt + 失败案例。
> 
> 必背概念：SFT、LoRA、QLoRA、adapter、4-bit、DPO、chosen/rejected、reference model、policy model、beta、ROUGE-L、perplexity、preference accuracy。
> 
> 公式直觉：DPO 不是简单提高 chosen 概率，而是让 policy 相比 reference 更偏向 chosen 而不是 rejected；loss 可理解为 -log sigmoid(beta * margin)。
> 
> 不能说：完整 RLHF、训练了 Reward Model、用了 PPO、显著提升模型能力、工业级对齐。
> 
> 推荐说：轻量级离线偏好优化实验；观察到结构化输出和偏好排序的局部变化；DPO 结果需要结合自动指标和人工分析保守解释。

## 最后 1 分钟总结话术


> 这个项目我重点验证的是低资源环境下的后训练闭环，而不是追求大规模指标。SFT 阶段让我理解了指令数据、QLoRA 和 adapter 微调；DPO 阶段让我进一步理解偏好数据、reference model、policy model 和直接偏好优化。评估上我没有只展示好看的生成，而是保留 test set 自动指标、fixed prompt 对比和失败案例。最终结论是：小规模 SFT 和 DPO 可以带来一些结构和偏好上的变化，但受数据规模、小模型能力和评估指标限制，不能夸大为通用能力显著提升。


# 15. PDF 排版说明


本 PDF 由 Markdown 源文件生成，采用 A4 页面、中文字体、标题层级、表格、引用重点框和代码块。源 Markdown、HTML 和生成脚本均保留在同一目录，方便继续修改。
