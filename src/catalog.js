// Stable IDs keep old #attention and #lora links and progress backups working.
const blocks=[
 ['数学与机器学习',[
  ['axes','矩阵、转置与广播',''],
  ['prob','概率、似然与 MAP','axes'],
  ['softmax','Softmax 与交叉熵','prob axes'],
  ['kl','熵、KL 与知识蒸馏','softmax'],
  ['metric','分类评估与数据泄漏','prob'],
  ['trees','从决策树到 GBDT','metric']
 ]],
 ['神经网络与训练',[
  ['activations','MLP 与激活函数','axes'],
  ['bp','反向传播与计算图','activations softmax'],
  ['adam','SGD 到 AdamW','bp'],
  ['schedule','调度、裁剪与正则化','adam'],
  ['norm','初始化与归一化','bp'],
  ['mlp','完整训练循环','metric adam norm']
 ]],
 ['空间与序列模型',[
  ['cnn','卷积、池化与残差','bp'],
  ['rnn','RNN 与时间反传','bp'],
  ['gates','LSTM 与 GRU','rnn']
 ]],
 ['构建 Transformer',[
  ['attention','Self-Attention','axes softmax'],
  ['heads','多头注意力','attention'],
  ['mask','因果与填充掩码','heads'],
  ['rope','位置编码与 RoPE','attention'],
  ['block','Transformer Block','heads mask rope norm'],
  ['flash','FlashAttention','attention mask']
 ]],
 ['语言模型与推理',[
  ['tokenizer','BPE 与对话模板','prob'],
  ['gpt','词嵌入与困惑度','tokenizer softmax'],
  ['decode','采样与束搜索','gpt'],
  ['cache','KV Cache 与 GQA','heads mask rope'],
  ['minigpt','从头训练 MiniGPT','block gpt cache'],
  ['moe','语言模型架构与 MoE','block']
 ]],
 ['微调与训练系统',[
  ['sft','SFT 与多轮标签','tokenizer gpt'],
  ['lora','LoRA','attention bp'],
  ['amp','混合精度训练','adam'],
  ['quant','量化、NF4 与 QLoRA','amp lora'],
  ['memory','显存预算与并行','amp cache quant']
 ]],
 ['强化学习基础',[
  ['mdp','MDP 与折扣回报','prob'],
  ['bellman','价值函数与动态规划','mdp'],
  ['td','从 MC、TD 到 DQN','bellman'],
  ['pg','策略梯度','mdp softmax'],
  ['gae','Actor-Critic 与 GAE','pg td']
 ]],
 ['后训练与对齐',[
  ['ppo','从 TRPO 到 PPO','gae kl'],
  ['rlhf','奖励模型与 RLHF','sft ppo'],
  ['dpo','DPO 与偏好数据','rlhf kl'],
  ['grpo','GRPO 与可验证奖励','ppo rlhf'],
  ['stability','Dr. GRPO 与 DAPO','grpo'],
  ['evaluation','数据与评测','metric grpo']
 ]],
 ['项目、诊断与面试',[
  ['design','算术推理项目','minigpt sft evaluation'],
  ['ablation','全参微调与 LoRA','design lora'],
  ['alignment','对比 DPO 与 GRPO','design dpo grpo'],
  ['debug','十种训练异常','alignment stability'],
  ['interview','面试追问与复盘','debug']
 ]]
]
export const catalog=blocks.flatMap(([group,units],g)=>units.map(([id,short,pre],i)=>({
  id,group,no:(g+1)+'.'+(i+1),short,pre:pre?pre.split(' '):[],file:'docs/chapters/'+id+'.md'
})))
export const guidePages=[
  ['guide','index','学习指南'],['notation','notation','符号与维度'],['setup','setup','环境与练习']
].map(([id,file,short])=>({id,file:'docs/guide/'+file+'.md',no:'00',group:'学习指南',short,pre:[]}))
export const index=Object.fromEntries([...catalog,...guidePages].map(c=>[c.id,c]))
