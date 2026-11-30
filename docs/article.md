# 权重空间编程，真的需要大语言模型吗？

一篇面向机器学习课堂的论文导读 · 从整体框架到核心数学

**原论文**：Lin Yao, *Do We Really Need an LLM for Weight-Space Programming? A Deterministic Forward-Only Paradigm and Its Capability Boundaries*, arXiv:2611.34612v1，2026-11-25。本文根据 v1 预印本整理，尚非同行评议结论。文中的小算例为教学构造，实验数值均标出原文出处。 [arXiv 摘要](https://arxiv.org/abs/2611.34612v1) · [原文 PDF](https://arxiv.org/pdf/2611.34612v1)

## 01 · 摘要速读（3 分钟）

<div class="lesson"><p><strong>开场问题：</strong>神经网络的权重能否像程序一样直接修改？如果能，执行修改的人一定要是 LLM 吗？</p><p><strong>摘要的三条线索：</strong>（1）FWSP：用确定性探测、定位、算子与验证替代即兴脚本；（2）Protected FisherGate：用协方差与正交约束选择性编辑推理读出层；（3）能力边界：特征纠缠、冻结表征空间，以及与局部 LoRA 的互补。</p><p class="note">原文 p.1 摘要、p.2 Figure 1。建议课堂总时长 40 分钟：摘要 3、数学 7、背景 5、FWSP 4、算子 6、PFG 5、实验 3、边界 2、讨论 5；时间不足时略去 PFG 推导，保留实验结论和讨论。</p></div>

## 02 · 数学前置：函数、算子、泛函（7 分钟）

<div class="demo"><h4>先提问，再揭晓答案</h4><details><summary>Q1 · 函数、算子和泛函有什么关系？</summary><p>它们都是映射，概念并非互斥。函数是一般映射；算子强调对数学对象的变换，例如向量、矩阵、函数；泛函强调将向量空间中的元素映射为标量，例如范数、积分或固定数据下的损失。</p><p>例如 \(f(x)=x^2\)，\(T(f)=f'\)，\(F(f)=\int_0^1 f(x)\,dx\)。求导本身通常是算子，不是泛函；固定点的导数值 \(f\mapsto f'(0)\) 则是泛函。矩阵也可表示有限维线性算子。</p></details><details><summary>Q2 · 神经网络的损失函数可以看作泛函吗？</summary><p>固定输入和标签，\(\mathcal L(W)=\frac12\|Wx-y^*\|_2^2\) 将权重矩阵映射为标量，所以可以视为定义在有限维矩阵空间上的泛函。</p></details><details><summary>Q3 · 梯度下降和权重编辑能否看成算子？</summary><p>固定损失与学习率，\(T_\eta(W)=W-\eta\nabla_W\mathcal L(W)\) 是一个权重到权重的映射。直接编辑也可表示为 \(W'=\mathcal O(W;D)\)，其中 \(D\) 是诊断数据。算子不一定线性，也不一定需要反向传播。</p></details><details><summary>Q4 · 不做梯度下降，能不能直接求出权重？</summary><p>在特定结构化问题中可以。下面通过一个单样本线性网络演示，复杂非线性网络并不因此获得任意目标的闭式解。</p></details></div>

<div class="demo" id="weight-demo"><h4>课堂实验 · 直接编辑一个 2×2 线性网络</h4><p>\(x=(1,2)^\top,\ W_0=\begin{bmatrix}2&1\\1&3\end{bmatrix},\ y=Wx=(4,7)^\top,\ y^*=(6,7)^\top\)。只修改第一行；第二行固定。</p><div class="demo-grid"><div><label for="weight-a">w₁₁：<output id="weight-a-val">2.0</output></label><input type="range" id="weight-a" min="0" max="6" step="0.1" value="2"><label for="weight-b">w₁₂：<output id="weight-b-val">1.0</output></label><input type="range" id="weight-b" min="0" max="4" step="0.1" value="1"></div><div><p>输出：<strong id="weight-y">(4.0, 7)</strong><br>损失：<strong id="weight-loss">2.000</strong><br>修改量范数：<strong id="weight-norm">0.000</strong></p><button id="weight-single">单权重修改</button> <button id="weight-min">最小范数解</button> <button id="weight-reset">重置</button></div></div><details><summary>展开数学解释</summary><p>满足 \(\Delta w_{11}+2\Delta w_{12}=2\) 的编辑方案有无穷多个。例如单权重编辑 \((2,0)\)，而最小欧氏范数编辑为 \((0.4,0.8)\)。一般地，对非零单样本输入 \(x\)，使 \(W'x=y^*\) 的最小 Frobenius 范数补丁为 \(\Delta W=(y^*-Wx)x^\top/(x^\top x)\)。</p><p>该例仅用于教学，不是论文实验，也不证明该补丁能够泛化至其他输入。</p></details></div>

## 03 · 研究背景：一个更根本的问题（5 分钟）

设训练好的神经网络为 $f_\theta$。如果网络的部分权重损坏、环境发生变化，或者模型反复输出无效思考，我们如何修复它？传统微调使用反向传播；提示词方法不改变权重；已有 WSP 研究则让 LLM 分析网络并生成权重编辑代码。

作者追问：**究竟是 LLM 的推理能力产生了修复，还是脚本背后的数学运算产生了修复？** 如果故障具有可识别的数学结构，能否用确定性算法直接修改权重？

| 方法 | 修改权重 | 反向传播 | 主要特点 |
|---|---|---|---|
| SGD / LoRA | 是 | 是 | 学习新表征的能力较强，需梯度计算 |
| Prompt / ICL | 否 | 否 | 通过上下文影响输出，可能增加每次查询成本 |
| LLM-agent WSP | 是 | 不一定 | Agent 分析故障、生成或选择编辑程序 |
| FWSP | 是 | 否 | 预先定义统计诊断、编辑算子及验证规则 |

**本文回答的是结构化编辑场景下的必要性问题，并非证明所有任务都不需要 LLM 或梯度。**（原文 §1、Figure 1）

## 04 · FWSP 是怎样工作的？（4 分钟）

<div class="pipeline"><div><b>01 探测</b><span>权重异常与激活统计</span></div><i>→</i><div><b>02 定位</b><span>故障层与编辑路由</span></div><i>→</i><div><b>03 编辑</b><span>O1–O4 / PFG</span></div><i>→</i><div><b>04 验证</b><span>提交或回滚</span></div></div>

FWSP 是 **Forward Weight-Space Programming**。它不是单个万能公式，而是一个带诊断、路由、编辑和验证的框架。

给定原模型 $f_\theta$、诊断集 $D_{diag}$、独立验证集 $D_{val}$、能力保留集 $D_{ret}$，寻找一个短编辑程序 $P$，在资源预算内提高目标性能并限制能力退化：

$$
\max_P M(f_{P(\theta)};D_{val})
$$

$$
M_{ret}(f_{P(\theta)};D_{ret})\ge M_{ret}(f_\theta;D_{ret})-\epsilon,\qquad \mathrm{FPE}(P)\le B.
$$

- **Stage 1**：统计权重异常值、行范数和谱范数，通过前向 hooks 收集正常与失败激活的均值、协方差。
- **Stage 2**：按结构异常分数及行为分离度选择候选层；根据数据条件和固定阈值选择算子（Algorithm 2）。
- **Stage 3**：应用数学算子生成候选权重，不进行反向传播。
- **Stage 4**：在相同验证样本上比较前后效果，同时检查能力保留；达标才提交，否则回滚。

FPE（Forward-Pass Equivalents）是论文的计算量代理：N 个样本的前向计为 N FPE，反向计为 2N FPE。论文另报告峰值显存和实际时间，因为闭式矩阵求解也有成本。权重折叠后无额外每 Token 运算，不等于编辑过程免费。（§3.1–3.2，Algorithm 1–2）

## 05 · 四类编辑算子（6 分钟）

| 算子 | 解决什么 | 核心方法 |
|---|---|---|
| O1 | 结构性参数损坏 | 异常值截断、异常行重缩放 |
| O2 | 可分离的失败特征 | 子空间投影与权重折叠 |
| O3 | 激活分布偏移 | 均值、方差等统计量校准 |
| O4 | 已有表征能够支持的目标输出 | 正则化闭式岭回归、低秩补丁 |

### O1：为什么可以直接修复异常权重？

例如一个权重矩阵中，通常数值的绝对值约为 0.2，却有一个值变成 99。可用最大绝对值与中位数的比值诊断异常，再将超阈值的权重截断，并对异常输出行重缩放。这不需要训练。但不是所有大数值都代表故障，仍需独立验证。

### O2：消除失败子空间

假设 $U$ 的列是失败子空间的正交单位基，即 $U^\top U=I$。构造

$$
P_U=I-\alpha UU^\top.
$$

当 $\alpha=1$ 时，$P_U$ 为到失败子空间正交补的投影；当 $0<\alpha<1$ 时，它只是衰减相应分量。若原层 $h=Wx+b$，可以将投影折叠进权重：$W'=P_UW$，并按原文选择偏置对齐。这样推理时不需要额外投影模块。

<div class="demo" id="projection"><h4>课堂实验：消除垂直方向上的失败分量</h4><div class="demo-grid"><svg viewBox="0 0 360 220" aria-label="投影演示"><path d="M38 16 V190 H340" fill="none" stroke="#87919e"/><path d="M38 190 H340" stroke="#158078" stroke-width="4" opacity=".35"/><line x1="38" y1="190" x2="230" y2="54" stroke="#385ab1" stroke-width="4"/><line id="projection-out" x1="38" y1="190" x2="230" y2="54" stroke="#158078" stroke-width="5"/><line x1="230" y1="54" x2="230" y2="190" stroke="#c46a36" stroke-dasharray="5 4"/><circle id="projection-dot" cx="230" cy="54" r="5" fill="#158078"/><text x="239" y="45" fill="#385ab1">h=(3,4)</text><text x="190" y="209" fill="#158078">正常方向</text></svg><div><label for="alpha">抑制强度 α：<output id="alpha-value">0.00</output></label><input id="alpha" type="range" min="0" max="1" step="0.01" value="0"><p>编辑后的激活：<strong id="projection-result">(3, 4.00)</strong></p><p class="note">拖至 1，失败分量消失，水平分量保留。这是人为构造的二维理想情形。</p></div></div></div>

### O3：校准分布而不是重新学习

如果正常环境下的激活标准差为 $\sigma_{clean}$，变化环境下为 $\sigma_{shift}$，可构造逐维缩放系数 $g=\sigma_{clean}/\sigma_{shift}$，配合均值对齐。对于有 BN 的网络，可直接校准 BN 统计量；对其他架构也可以把相应仿射变换折叠进线性层。原文还讨论推理模型的时间步偏置校准。

### O4：从梯度迭代到闭式求解

用中心化特征 $X_c$ 与目标 $Y_c$，论文 Algorithm 1 给出的低秩更新是：

$$
\Delta W^*=\mathrm{SVD}_k\left[(Y_c^\top X_c)(X_c^\top X_c+\lambda I)^{-1}\right].
$$

这是论文的记号；其中 $\mathrm{SVD}_k$ 表示保留低秩结构，具体目标定义、偏置及 Woodbury 求解见原文 §3.2。不要把它误解为所有神经网络的完整训练都存在闭式解。

从机器学习角度，它与岭回归的关系在于：通过二次误差和 L2 正则化构成结构化优化问题，直接求解线性系统，而非逐步梯度更新。固定上游表征是其重要限制。

## 06 · Protected FisherGate：本文重点（5 分钟）

推理模型可能在较紧的 Token 预算内重复检查答案，导致最终答案被截断。常数式提高 `</think>` 的 logit 又可能干扰正常推理、导致闭合后重复标签。因此作者仅编辑 untied LM Head 中结束思考 token 对应的权重行，令编辑效果随隐藏状态变化。

$$
z'_{end}-z_{end}=\Delta w^\top h.
$$

这意味着当 $\Delta w$ 与某个正常激活正交时，它不会改变该状态下这个 token 的 logit。该数学结论只针对对应状态和该线性读出层，不是完整模型能力保留保证。

### 从 Fisher LDA 出发

作者收集早期推导、重复思考尾部、结束后的答案状态；若有合适长链，还使用中期推导状态。构建类内协方差 $\Sigma_w$、均值差 $b=\mu_{tail}-\mu_{neg}$，其中负类为早期与结束后状态；定义 $A=\Sigma_w+\lambda I$。

$$
J(d)=\frac{(d^\top b)^2}{d^\top Ad},\qquad d_{LDA}\propto A^{-1}b.
$$

分子是投影后两类中心差的平方，分母刻画类内波动及正则化。Fisher 希望在最大化类别分离的同时降低不稳定方向的影响。

<div class="demo" id="fisher"><h4>课堂实验：Fisher 为什么不直接取均值差？</h4><p>教学设定：均值差 (2,2)，协方差 A=diag(1,9)。</p><div class="demo-grid"><svg id="fisher-plot" viewBox="0 0 360 220" aria-label="Fisher 判别准则曲线"><path d="M40 15 V185 H340" stroke="#87919e" fill="none"/><path id="fisher-curve" fill="none" stroke="#385ab1" stroke-width="3"/><circle id="fisher-dot" r="5" fill="#c46a36"/><text x="39" y="207">0°</text><text x="178" y="207">45°</text><text x="312" y="207">90°</text><text x="5" y="23">J</text></svg><div><label for="angle">方向角度：<output id="angle-value">45.00°</output></label><input id="angle" type="range" min="0" max="90" step="0.01" value="45"><p>分离度：<strong id="fisher-value">1.600</strong></p><button id="best-angle">使用闭式最优方向</button><p class="note">理论最优角度约 6.34°，J≈4.444。</p></div></div></div>

### 加入保护约束

普通 Fisher 只关心分离度；PFG 还要求编辑方向与保护子空间正交。将正常状态均值归一化并 QR 正交化，得到基矩阵 $Q=Q_{keep}$。目标为：

$$
\max_{d\ne0}\frac{(d^\top b)^2}{d^\top Ad},\qquad Q^\top d=0.
$$

原文公式 (3) 给出闭式解：

$$
d^* = A^{-1}b-A^{-1}Q(Q^\top A^{-1}Q)^{-1}Q^\top A^{-1}b.
$$

第一项是普通 Fisher 方向，第二项负责以协方差加权的方式去除违反保护约束的分量。它一般不等于简单的欧氏投影。最后对非零方向归一化，根据实践样本估计增益 $\gamma$，更新目标行 $w_{end}\leftarrow w_{end}+\gamma\hat d$。

**可选数学推导**：最大化 Fisher 商的方向可由等价的二次优化 $\min_d\frac12d^\top Ad-b^\top d$ 并施加 $Q^\top d=0$ 得到（假设 $A$ 正定、Q 满列秩且可行判别方向非零）。拉格朗日驻点条件为 $Ad-b+Q\nu=0$；代入约束求出 $\nu=(Q^\top A^{-1}Q)^{-1}Q^\top A^{-1}b$，即可得到上式。这里的受约束 Fisher 本身是经典数学，论文贡献在于将它用于解析读出层编辑与显式保护。（§3.2，Eq. 3）

## 07 · 实验：作者的证据是什么？（3 分钟）

### 证据 A：不用 LLM 也能选对工具吗？

DINOv2-Base，六种隐藏故障 × 三个随机种子，共 18 次。27B Agent 获得相同 O1–O4 工具库，以减少代码生成错误的干扰。

<div class="bars"><div><span>随机路由</span><i style="--v:5.6%"></i><b>5.6%</b></div><div><span>27B + 工具</span><i style="--v:33.3%"></i><b>33.3%</b></div><div><span>穷举搜索</span><i style="--v:83.3%"></i><b>83.3%</b></div><div class="accent"><span>FWSP</span><i style="--v:83.3%"></i><b>83.3%</b></div></div>

FWSP 正确路由 15/18 次，耗时 780 ms；27B 为 6/18 次、4,443 ms。注意：这是**精确路由率**而不是模型测试准确率；FWSP 对读出层 BadNets 盲路由三次均未正确分派。其整体任务准确率 63.2%，低于穷举的 67.0%。（Table 1b）

### 证据 B：纯前向方法的效率和修复效果

| 场景 | 原文结果 | 出处 |
|---|---|---|
| DINOv2 已指定 O2 后门实验 | ASR 100%→0%，干净准确率 98.39%→98.44% | Table 2b |
| DINOv2 50 类持续学习 | 递归 O4 96.4%，1,250 FPE；Head-FT 91.0%，112,500 FPE；NCM 97.0% | Table 2c |
| DINOv2 O4 vs 五步 Full-FT | 峰值显存 2.24 vs 14.28 GB；73.5 vs 994.1 ms | Table 3 |

这里的已指定 O2 实验不能与盲路由失败混为一谈。倍率也属于给定配置，不代表所有模型都能获得同等收益。

### 证据 C：PFG 能否跨任务迁移？

DeepSeek-R1-0528-8B，在数学任务校准后冻结补丁，直接测试 HumanEval（164 题，1K token 预算，greedy）。

<div class="bars"><div><span>原模型</span><i style="--v:33.54%"></i><b>33.54%</b></div><div><span>BF-512</span><i style="--v:69.51%"></i><b>69.51%</b></div><div><span>普通 Fisher</span><i style="--v:25.61%"></i><b>25.61%</b></div><div class="accent"><span>PFG</span><i style="--v:84.15%"></i><b>84.15%</b></div></div>

PFG 相较 BF-512 提升 14.6 个百分点，平均生成 token 从 837.6 降至 641.2（减少 23.4%）。但是单一补丁结果不能代替稳定性检验：另有五个独立校准子集，只有三个通过 Stage 4；通过组 HumanEval 均值 75.4% ± 9.4%，全部五组原始均值 58.7% ± 23.9%。（Table 6、§4.4）

同一补丁从 HF 迁移到 vLLM，在完整 GSM8K 1K 预算下达到 87.9%，但 MATH-500 8K 预算下 PFG 66.2%，Budget Forcing 80.2%。这表明该方法更适合受限计算场景，不代表对困难题或较大预算均占优。（Table 7）

## 08 · 能力边界：什么时候不应该用 FWSP？（2 分钟）

**边界一：特征纠缠。** 当失败与正常特征共享子空间，删除失败方向可能同时删除正常信息。Proposition 1 的风险项涉及 $\operatorname{tr}(U^\top\Sigma^+U)$，衡量正常激活在待删除方向上的波动；它依赖论文给出的假设，并非无条件的能力保持定理。

**边界二：冻结表征空间。** 固定上游特征矩阵 $\Phi$，任何仿射编辑的输出都局限在增广特征矩阵 $\widetilde\Phi=[\Phi,\mathbf1]$ 的列空间。Proposition 2 给出最小平方误差：

$$
\min_{\Delta W,\Delta b}\|\widehat Y-Y^*\|_F^2
=\|(I-\Pi_{\widetilde\Phi})Y^*\|_F^2.
$$

若目标不在该空间内，单层仿射编辑无法精确表达。原文 3-Patch Spatial XOR 实验中，ResNet-18 的 O4 约 49.1%，Full-FT 100%；ViT-Small 的 O4 达到 100%。这只是相应架构和实验设置下的结果。（Table 8）

作者进一步尝试混合方法：先用 FWSP 定位与修复，再用局部 LoRA 处理剩余问题。损坏且偏移的 DINOv2 实验中，纯 FWSP 85.33%，FWSP + 定位的单层 LoRA 88.10%，相较全层 LoRA 的可训练参数约少 10.7 倍。（Table 9c）

## 09 · 创新点、个人科研思考与讨论（5 分钟）

论文的三项贡献是确定性 FWSP 框架和自动路由、Protected FisherGate 的显式子空间保护读出编辑，以及能力和保留边界的分析。很多底层数学方法本身并不新；创新更多体现在组合、适配、验证和应用。

值得课堂讨论的问题：

1. 18 次结构化故障实验能否推广到开放式语义行为？比较对象为开源 8B/27B Agent，不能由此否定更强 Agent 的假设发现能力。
2. PFG 对所选正常均值子空间的正交保护，是否足以保障未见正常状态？
3. 闭式求解的矩阵计算成本随维度增加如何变化？为什么报告 FPE 之外还要报告实际时间和显存？
4. 如果将方法迁移至 VLA，成功/失败轨迹的相位、动作目标与闭环环境如何对齐？如何排除统计相关而非因果的假象？（此项是课堂延伸，非原文实验。）

**结论**：对于可诊断、可分离、可由已有表征表达的结构化任务，纯前向确定性编辑是值得采用的工具；当目标涉及复杂表征重塑或开放式诊断时，LLM Agent 与梯度训练仍可能有价值。

<div class="lesson"><h3>个人思考一 · 把 Astra 的 VLA 权重编辑脚本抽象成算法</h3><p>若 Agent 在不同失败案例中使用了相似的数学机制，是否可以把它们提炼为一个不依赖临时生成代码的编辑算子？</p><div class="pipeline"><div><b>Agent 探索</b><span>分析脚本与失败轨迹</span></div><i>→</i><div><b>数学抽象</b><span>定位、目标、更新与约束</span></div><i>→</i><div><b>确定性算子</b><span>冻结规则与超参数</span></div><i>→</i><div><b>跨模型验证</b><span>SmolVLA / π₀.₅ / 其他 VLA</span></div></div><p>可将方法写为 \(W'=\mathcal O(W;D^+,D^-)\)。研究重点不是把脚本封装为函数，而是识别可复用的数学机制，明确它适用的故障类型与边界。跨模型有效是重要证据，但不足以单独证明创新性。</p><p><strong>最低实验要求：</strong>固定编辑规则，划分诊断/验证/未见任务/保留集；按任务阶段与去噪步对齐激活；对比原模型、随机编辑（位置与范数匹配）、原 Agent 脚本、O2/O4 等相关方法及资源匹配的微调；报告成功率、能力保留、资源消耗与多种子不确定性。避免在测试结果上反复选择超参数。</p><h3>个人思考二 · LLM 的价值是否在于发现算法，而非执行算法？</h3><p>FWSP 的数学算子和路由阈值是预先设计的。对于新的失败行为，Agent 能否提出超出现有算子库的假设，再将有效规律转化为可验证、可复用的确定性算法？</p><div class="pipeline"><div><b>发现</b><span>LLM 提出假设</span></div><i>→</i><div><b>抽象</b><span>数学建模</span></div><i>→</i><div><b>执行</b><span>确定性程序</span></div><i>→</i><div><b>检验</b><span>未见任务与模型</span></div></div><p>课堂讨论：LLM 参与发现与 LLM 每次参与执行，是两个不同的科学问题。论文的 Limitations（p.16）也保留了更强 Agent 在开放式假设发现中的可能作用。</p><p class="note">以上两点是基于既有 VLA 权重编辑探索提出的研究构想，并非本文已经验证的结论；不宣称 Astra 已发现通用算法或跨模型成功。</p></div>

## 原文阅读导航

| 想讲什么 | 原文位置（PDF 页） |
|---|---|
| 整体框架 | [Figure 1，p.2](https://arxiv.org/pdf/2611.34612v1#page=2) |
| 算法流程与自动路由 | [Algorithm 1–2，p.5](https://arxiv.org/pdf/2611.34612v1#page=5) |
| PFG 公式与机制 | [Eq. (3)，p.6](https://arxiv.org/pdf/2611.34612v1#page=6) |
| 两个能力边界 | [Proposition 1，p.6](https://arxiv.org/pdf/2611.34612v1#page=6) · [Proposition 2，p.7](https://arxiv.org/pdf/2611.34612v1#page=7) |
| Agent 比较 | [Table 1，p.9](https://arxiv.org/pdf/2611.34612v1#page=9) |
| 效率及后门修复 | [Table 2–3，p.10](https://arxiv.org/pdf/2611.34612v1#page=10) |
| 推理跨任务与跨后端 | [Figure 5、Table 5，p.13](https://arxiv.org/pdf/2611.34612v1#page=13) · [Table 6–7，p.14](https://arxiv.org/pdf/2611.34612v1#page=14) |
| 边界与混合 LoRA | [Table 8，p.15](https://arxiv.org/pdf/2611.34612v1#page=15) · [Table 9，p.16](https://arxiv.org/pdf/2611.34612v1#page=16) |
