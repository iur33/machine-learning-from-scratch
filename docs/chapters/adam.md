# 从梯度下降到 AdamW

> [打开互动版](https://iur33.github.io/dl-posttraining-handbook/#adam) · [网页判题](https://iur33.github.io/dl-posttraining-handbook/#adam/ide) · [手写接口](../../labs/unit/adam.py) · [参考实现](../../labs/solutions/adam.py) <!-- handbook-navigation -->

梯度告诉你当前位置的损失向哪里升得最快。该往回走多远？上一批的梯度还要不要算？先把图拖到第 1 步，再拖到第 7 步，看同一个起点为什么产生三种运动。

<!-- widget:canyon -->

## 第一条轨迹为什么来回摆 {#sgd}

设 $w=(x,y)$ 是两个待调参数。教学目标函数 $L(x,y)=(x^2+10y^2)/2$ 在原点取得最小值。对两个坐标分别求偏导，梯度为 $(x,10y)$。沿负梯度按学习率 $\eta$ 走一步，

$$
w_t=w_{t-1}-\eta g_t,\qquad
x_t=(1-\eta)x_{t-1},\quad y_t=(1-10\eta)y_{t-1}.
$$

从 $(3,1.5)$ 开始，$\eta=0.18$，更新后为 $(2.46,-1.2)$。横坐标保留原值的 82%，纵坐标乘上 $-0.8$，每步都穿过横轴。若 $\eta=0.21$，纵坐标每次乘 $-1.1$，离最优点反而越来越远。图中的等高线表示相同损失，跨得太远时负梯度也可能把你送到更高处。

训练时目标通常是 $N$ 个样本损失的平均。用全部数据求梯度叫批量梯度下降。随机梯度下降（SGD）用抽出的样本估计它，实践中通常是一小批。若固定当前参数、均匀抽取 $B$ 条样本且不按结果偏选，批平均梯度的期望等于全数据梯度。

$$
g_t=\frac1B\sum_{i\in\mathcal B_t}\nabla_w\ell_i(w_{t-1}).
$$

图里每一步都使用同一条确定的解析梯度，方便单独观察优化器的作用。蓝色是无动量 SGD 的更新规则，没有额外抽样噪声。

## 动量里存的是梯度还是位移 {#momentum}

梯度有时左右摇摆，有时连续几批都指向同一侧。指数移动平均（EMA）用一个参数 $\beta\in[0,1)$ 保留历史。为方便与 Adam 对照，本节动量曲线采用

$$
m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad
w_t=w_{t-1}-\eta m_t.
$$

从 $m_0=0$ 出发，前三步展开为 $m_3=(1-\beta)(g_3+\beta g_2+\beta^2g_1)$。越早的项乘上的 $\beta$ 越多。取 $\beta=0.5$，梯度依次为 $2,-2,2$，得到 $m_1=1,m_2=-0.5,m_3=0.75$。若三步全为 2，则第三步变成 1.75。交替项部分抵消，一致方向可逐渐积累。

另一个常见约定先算速度 $v_t=\beta v_{t-1}-\eta g_t$，再加到参数上。这里 $v_t$ 已经包含负号和步长，而且当前梯度前没有 $1-\beta$。在零初始化、恒定学习率下，要匹配上面的 EMA 轨迹，速度式中的学习率应取 $\eta_{\rm EMA}(1-\beta)$。对照框架时还要检查第一步的缓冲区如何初始化。

Nesterov 的直觉是预先看动量准备把你带到哪里，再在那里计算梯度。例如用速度约定，可先算 $\tilde w=w+\beta v$，取 $g=\nabla L(\tilde w)$，再按 $v\leftarrow\beta v-\eta g,\ w\leftarrow w+v$ 更新。代码中也常在变换后的变量上计算等价或相近的更新，比较前要固定约定。

## 怎样让不同坐标有不同尺度 {#moments}

若一个特征几乎每次都有很大的梯度，另一个特征偶尔才有小梯度，统一步长可能很难兼顾。AdaGrad 累加每个坐标的历史梯度平方，更新时除以累加量的平方根。它只增不减。RMSProp 改为移动平均，较早的大梯度会逐渐淡出。

Adam 同时跟踪方向和尺度。对一份形状为 $D\times K$ 的权重，$g,m,v$ 各自都是 $D\times K$。平方、开方、除法都是逐元素操作，不构造不同参数之间的相关矩阵。

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
$$
$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

一阶矩对应 $\mathbb E[g]$，二阶原点矩对应 $\mathbb E[g^2]$。方差为 $\mathbb E[g^2]-(\mathbb E[g])^2$。恒定为 2 的梯度没有波动，方差为 0，但二阶矩为 4。这是分母仍能提供尺度的原因。

## 偏差修正究竟在修什么 {#bias}

把 $m_0=0$ 代入递推。若前几步梯度的期望近似为同一个 $\mu$，就有

$$
\mathbb E[m_t]=(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}\mu
=(1-\beta_1^t)\mu.
$$

权重之和从零逐渐靠近 1。第二个移动平均也有同样的问题，于是先校正，再更新。

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
d_t=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

修正消除的是零初始化引入的权重缺口。训练中参数变化，梯度分布也会变，不能由此断言整个比值是某个固定真值的无偏估计。$\epsilon$ 放在根号外，防止分母为零。若放在根号内，对小梯度会产生不同数值。

## 加进损失的 L2 与独立权重衰减 {#decay}

把 $\lambda\|w\|^2/2$ 放进目标，梯度增加 $\lambda w$。对没有动量的普通 SGD，

$$
w-\eta(g+\lambda w)=(1-\eta\lambda)w-\eta g.
$$

在这个条件下两种写法一致。若把 $g+\lambda w$ 送进 Adam，$\lambda w$ 会同时进入两个历史统计量，再接受逐坐标缩放。AdamW 将收缩直接作用在旧参数上，把任务梯度留给两份矩。

$$
\boxed{w_t=(1-\eta_t\lambda)w_{t-1}-\eta_t d_t}.
$$

看一个反例。令 $w=2$、$\lambda=0.1$、$\eta=0.01$，任务梯度为一个明确的零张量，两份历史矩也为零。AdamW 只收缩，结果为 $1.998$。耦合 L2 的 Adam 首步收到 0.2，经偏差修正后方向约为 $0.2/0.2=1$，结果约为 $1.99$。若框架中 `grad is None`，该参数可能被整步跳过，这又与传入零张量不同。

## 拿网页题里的数走两步 {#steps}

取 $\beta_1=0.5,\beta_2=0.75,\epsilon=10^{-8}$，仍用 $\eta=0.01,\lambda=0.1$。初值 2，梯度先为 2，后为 $-2$。

| 步 | $m_t$ | $v_t$ | $\hat m_t$ | $\hat v_t$ | 参数 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 未定义 | 未定义 | 2 |
| 1 | 1 | 1 | 2 | 4 | 约 1.988 |
| 2 | $-0.5$ | 1.75 | $-2/3$ | 4 | 约 1.989345 |

第二步保留的是 $m_1=1,v_1=1$。更新为 $m_2=0.5(1)+0.5(-2)=-0.5$，$v_2=0.75(1)+0.25(4)=1.75$。修正后的方向约为 $-1/3$。权重收缩约 0.001988，梯度更新增加约 0.003333，合起来才是表中最后的值。

<!-- code:adam -->

`t` 代表该参数完成的更新序号，从 1 算起。只存 `m,v`，下一轮不能把带帽的修正量喂回递推。图中固定学习率为 0.18，动量系数 0.5，AdamW 的其余超参数与本例相同。图的 21 个坐标点可从练习包 `projects/illustrations/valley.json` 逐个核对。这个函数和参数选择不能用来给三种优化器做通用排名。

## 加练，NAdam 怎样组合两种想法 {#nadam}

如果希望一阶方向里同时体现当前梯度和预期动量，可以读 NAdam。不同实现的动量日程有差别。下面按 PyTorch 的 NAdam 定义取 `weight_decay=0`，把 Adam 的两份矩原样维护，额外记录系数的累计乘积 $P_0=1$，$\psi$ 是动量调度参数。

$$
\mu_t=\beta_1(1-0.5\cdot0.96^{t\psi}),\qquad P_t=P_{t-1}\mu_t,
$$
$$
\tilde m_t=\frac{\mu_{t+1}m_t}{1-P_t\mu_{t+1}}
+\frac{(1-\mu_t)g_t}{1-P_t}.
$$

每步计算 $\mu_t,\mu_{t+1}$，只把 $P_t$ 存到下一步。使用 $\tilde m_t$ 替代 $\hat m_t$，分母仍用 $\sqrt{\hat v_t}+\epsilon$。第二项显式保留新梯度的信息。不要在 AdamW 更新后再额外套一次普通动量，那会再次引入一层历史累计。

## 判断一次更新有没有走错方向 {#practice}

把第二步梯度改为 0，先算 $m_2,v_2$。它们应为 0.5 和 0.75。解释为什么即使这一批任务梯度为 0，参数仍可能因为旧动量和衰减一起变化。再考虑注册为冻结参数且梯度为 `None` 的情况。

<!-- widget:questions -->

网页题只写一个标量的更新，随后在 `labs/unit/adam.py` 写张量版本。运行 `python -m labs.check adam`，逐步对照框架的参数值和两份状态。下一节解释梯度过大时在哪一步裁剪，以及为什么学习率需要按真正发生的更新计数。

<!-- widget:actions -->

## 参考与阅读建议 {#sources}

- [Sutskever 等关于初始化和动量的研究](https://www.cs.toronto.edu/~hinton/absps/momentum.pdf) 与 [PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) 用于区分速度、动量缓冲和 Nesterov 约定。
- [Adam，算法 1](https://arxiv.org/pdf/1412.6980) 和 [Decoupled Weight Decay Regularization](https://arxiv.org/pdf/1711.05101) 提供偏差修正与解耦的依据。这里固定同一零任务梯度展示差异。
- [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 用于核对更新次序和稳定项位置。[PyTorch NAdam](https://docs.pytorch.org/docs/stable/generated/torch.optim.NAdam.html) 用于加练的动量日程与累计乘积。
