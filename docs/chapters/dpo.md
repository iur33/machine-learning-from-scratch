# DPO 如何从偏好对直接更新策略

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#dpo) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#dpo/ide) · [手写接口](../../labs/unit/dpo.py) · [参考实现](../../labs/solutions/dpo.py) <!-- handbook-navigation -->

你让模型在正确回答和错误回答之间更偏向前者。训练损失下降了，可自由生成时，答对的题反而变少。这个现象符合 DPO 的数学目标吗？用两条回答的概率就可以构造一个反例，再回到第 9 章的真实记录。

<!-- widget:paths -->

## 三条训练路径在哪一步分开 {#offline}

直接偏好优化（Direct Preference Optimization，DPO）的标准输入是一组固定三元组 $(x,y_w,y_l)$。$x$ 是同一个提示，$y_w$ 是优选回答，$y_l$ 是拒选回答。两条回答都已经写好。训练时分别计算当前策略和固定参考策略对它们给出的整句对数概率。

在 [RLHF](https://iur33.github.io/dl-posttraining-handbook/#rlhf) 的典型在线流程中，先拟合一个打分器，再让策略生成新回答，拿到奖励后更新。DPO 借助一个带 KL 正则的优化问题，把奖励的作用改写成可以用两份策略概率表达的形式，因此标准离线训练不需要在每一轮都生成新回答，也不用另训一个显式奖励模型。

先别急着背最终公式。它来自三个条件。策略不希望离参考分布太远，偏好可以用奖励差来解释，比较的两个回答共享同一个提示。第三个条件决定了下一步能消掉哪一项。

## 固定一道题，先解最优分布 {#optimum}

为简洁，先在有限回答集合上推导。把提示 $x$ 暂时省掉，令 $p_y$ 为待求的回答概率，$q_y$ 为参考概率，$r_y$ 为给定的标量奖励，$\beta>0$。假设候选上 $q_y>0$。给某个回答更高概率会增加它贡献的期望奖励，同时偏离参考有代价。

$$
\max_{p}\ \sum_y p_y r_y-\beta\sum_y p_y\ln\frac{p_y}{q_y},\qquad
\sum_y p_y=1
$$

这里的 KL 方向是当前分布到参考分布。它在当前分布下取平均。用拉格朗日乘子 $\lambda$ 加入概率和约束。对 $p_y$ 求导时，注意 $p_y\ln p_y$ 的导数有一个额外的 1。

$$
\mathcal L=\sum_y p_y r_y-\beta\sum_y p_y\ln\frac{p_y}{q_y}
+\lambda\left(\sum_y p_y-1\right)
$$

$$
0=r_y-\beta\left(\ln\frac{p_y}{q_y}+1\right)+\lambda
$$

解出对数概率比，取指数，所有回答都共享一个尚未确定的常数。

$$
p_y=q_y e^{r_y/\beta}\,e^{\lambda/\beta-1}
$$

把左右两边分别对 $y$ 求和。左边必须是 1，所以那个常数等于 $\left(\sum_yq_ye^{r_y/\beta}\right)^{-1}$。恢复提示条件，得到

$$
Z(x)=\sum_y\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}
$$

$$
\pi^*(y\mid x)=\frac{\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}
$$

在正概率区间，每一项对 $p_y$ 的二阶导数为 $-\beta/p_y<0$，目标严格凹，约束下这个解给出最大值。回答空间极大时还要保证归一化常数有限。参考分布完全不支持的回答不能在有限 KL 代价下随意赋予正概率。

手算一下。两个回答的参考概率均为 0.5，奖励分别为 $\ln 3$ 和 0，$\beta=1$。未归一化的权重是 1.5 和 0.5，总和 2，最优分布为 $(0.75,0.25)$。增大 $\beta$ 会减弱给定奖励差引起的倾斜。

## 消掉无法枚举的归一化常数 {#cancel}

把最优策略表达式取对数，再移项。

$$
r(x,y)=\beta\ln\frac{\pi^*(y\mid x)}{\pi_{\rm ref}(y\mid x)}
+\beta\ln Z(x)
$$

同一道题的两个回答共享最后一项。在 [Bradley–Terry 模型](https://iur33.github.io/dl-posttraining-handbook/#rlhf/bt) 中胜率只看奖励差。用可训练的 $\pi_\theta$ 代替希望拟合的最优策略，并定义相对于参考的增量 $u_\theta(x,y)$。

$$
u_\theta(x,y)=\log\pi_\theta(y\mid x)-\log\pi_{\rm ref}(y\mid x)
$$

$$
m=\beta\left[u_\theta(x,y_w)-u_\theta(x,y_l)\right],\qquad
L_{\rm DPO}=-\mathbb E\ln\sigma(m)
$$

$m$ 是带系数的偏好间隔，也称 margin。$\sigma(m)$ 表示在这对回答之间模型隐含的偏好胜率。它与「直接从语言模型生成优选回答的概率」不是同一个事件。若两个提示不同，归一化常数无法直接抵消，这个偏好对就失去了上面的依据。

把 $\ell_w,\ell_l$ 记为当前两条回答的对数概率，参考项固定。对单对损失沿 $m$ 求导，再乘内层系数。

$$
\frac{\partial L}{\partial\ell_w}=-\beta\sigma(-m),\qquad
\frac{\partial L}{\partial\ell_l}=+\beta\sigma(-m)
$$

当模型和参考完全相同时，$m=0$、损失是 $\ln2$，两项导数的幅度却都是 $\beta/2$。因此起点损失固定不意味着模型没法更新。对于已经很有把握的正确偏好，梯度会变小。

## 反例，优选回答也变少了 {#counterexample}

<!-- widget:margin -->

设参考给优选和拒选的整句概率分别为 0.2 和 0.1。当前策略给 0.1 和 0.025。另有大量其他可能的回答，所以这一对概率无须加起来等于 1。模型把未列出的概率质量从 0.7 增加到了 0.875。

$$
u_w=\ln 0.5,\qquad u_l=\ln 0.25
$$

取 $\beta=1$，间隔为 $\ln 0.5-\ln 0.25=\ln2$，偏好胜率 $2/3$，损失约 0.4055，比初始的 0.6931 小。优选回答的概率却从 0.2 降到了 0.1。

为什么刚才对 $\ell_w$ 的偏导鼓励它升高，实际两条却都能下降？两项是同一个网络给出的函数，共享前缀和参数，还和词表里的其他候选争夺概率。沿参数梯度更新时，改变的是整个分布。设 $g_w=\nabla_\theta\ell_w$、$g_l=\nabla_\theta\ell_l$，一小步更新方向正比于 $g_w-g_l$。这一步导致 $\ell_w$ 的一阶变化正比于

$$
g_w^\top(g_w-g_l)=\lVert g_w\rVert^2-g_w^\top g_l
$$

若两者同向且 $g_l$ 足够大，右边可以小于 0。例如一维局部导数分别为 1 和 2，更新方向为 −1，优选量减少 1 份，拒选量减少 2 份，间隔却扩大了 1 份。再考虑小批中的其他样本，更不能靠一个偏导断言两条概率各自提升多少。

## 从词级分数到一对概率 {#code}

语言模型用自回归分解把一个回答写成若干个条件概率的乘积。取对数后，对回答和约定的结束词求和。提示词可以作为条件，不能混入回答的有效词数。

$$
\ell(x,y)=\sum_{t=1}^{|y|}\log \pi(y_t\mid x,y_{<t})
$$

| 计算 | 形状 | 容易出错的地方 |
|---|---|---|
| 每题两条回答并入批轴 | $[2B,T,V]$ | 排列为题 1 胜、题 1 负、题 2 胜、题 2 负 |
| 按真实词编号抽取 | $[2B,T-1]$ | 分数与标签错开一位 |
| 掩码后沿时间求和 | $[2B]$ | 删去提示与填充，保留所需结束词 |
| 恢复每题两列 | $[B,2]$ | 第一列必须始终对应优选 |

调用 [SFT 中的 sequence_logp](https://iur33.github.io/dl-posttraining-handbook/#sft/code) 完成前三步。下面的函数只关心最后这两列。调用前若先堆了全部优选再堆全部拒选，直接 `reshape(B,2)` 就会给不同题配对，应改用按列堆叠。

<!-- code:dpo -->

`reference.detach()` 防止错误地更新参考模型。训练时还要确保参考分布稳定，例如关闭其随机失活、冻结参数。若共享同一个基础模型并切换适配器，关掉适配器是否恰好恢复你需要的 SFT 参考，也要用固定前缀复核。

## 离线数据、长度与真实曲线 {#evidence}

标准 DPO 对已给定的数据对学习。若模型开始生成数据集中从未比较过的另一类回答，离线损失很少直接约束它。参考项能改变比较基准，无法保证覆盖所有失误。记录拒选的来源与难度，保留一份提示隔离的生成评估集。

整句对数概率是多项之和，长回答有更多贡献项。不应据此断言 DPO 必然偏长或必然偏短，因为参考项和数据偏好也参与比较。把平均词级值替换总和会改变目标。先按优选与拒选的长度差分桶，再用近等长或交换长度偏好的对照检查。

在 [第 9 章的实测](https://iur33.github.io/dl-posttraining-handbook/#alignment) 中，种子 314159 的 250 道验证题上，平均间隔从 0 增至 0.7593，其中 152 对两条对数概率一起下降且间隔上升。同一批问题的自由生成全对率从 79.6% 下降到 55.6%。这是短算术任务和所选负例构造下的记录。验证集保存了聚合统计，另有独立测试集逐题输出。

## 动手验收 {#practice}

网页题输入整句概率，先用手算反例核对。练习包则直接处理对数概率，补 `labs/unit/dpo.py` 并运行 `python -m labs.check dpo`。把两列同时交换，间隔应该反号。把参考设为当前策略的独立副本，初始损失应是 $\ln2$。最后在不看公式的情况下解释为什么不同问题的两条回答不能任意配对。

<!-- widget:questions -->

在练习包中运行 `python -m labs.gradients dpo`，[对照两条回答的导数](https://iur33.github.io/dl-posttraining-handbook/#setup/gradients)。间隔为 $\ln 2$ 时，优选与拒选两行应当等大反向。想一想，这是否也保证更新后优选的实际概率会上升？

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [Direct Preference Optimization，第 4 节与附录](https://arxiv.org/abs/2305.18290) 用于带 KL 的目标、最优分布和偏好似然。
- [TRL 的 DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) 用于核对偏好数据列、参考模型与监控量。练习采用标准 Sigmoid 损失。
- [SimPO](https://arxiv.org/abs/2405.14734) 作为长度归一化和不同奖励定义的对照阅读。上面的数值反例和梯度内积分析可以独立复算。
