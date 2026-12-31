<script setup>
import {ref,computed} from 'vue'
defineProps({name:String})
const lines=[
 ['监督信号为空','target_count = 0 · loss = nan','第一步','逐条打印目标词和真实结束符。','empty'],
 ['损失低，生成差','token_acc = 0.99 · exact = 0.04','数据对齐','确认预测的首个回答词和动作位置。','shift'],
 ['非有限梯度','logits_max = inf · scale = 128','精度','寻找第一个非有限值出现的张量。','finite'],
 ['显存不断增长','live MiB = 740 → 921 → 1102','训练步骤','记录同形批次各阶段结束后的活跃内存。','oom'],
 ['批量与单条结果不同','batch_reward ≠ single_reward','填充策略','打印末有效位置，固定评估模式。','pad'],
 ['LoRA 几乎零分','dev 0 / 250 · loss 1.972','实测 · 314159','先看模板，再验证梯度是否到达目标层。','adapter'],
 ['偏好指标与全对率相反','m = 0.7593 · exact = 55.6%','实测 · 314159','逐题看两条对数概率是否一起下降。','drop'],
 ['首轮比值偏离 1','max |log r| = 2.4','概率对齐','用同一批动作、同一前缀、同一采样变换重放。','ratio'],
 ['同分组很多','flat = 74.375% · G = 4','实测 · 314159','分开统计全对、全错与相同部分分。','flat'],
 ['奖励升，答案重复','reward ↑ · entropy ↓ · exact →','评分规则','抽取高奖励低质量样本，再与独立判分比。','hack']
]
const trees=[
 ['自注意力','为什么点积需要除以根号 d？','如果查询键高度相关，方差推导哪一步变了？','只比较输出形状抓不住什么错误？','说清独立、零均值、单位方差假设，再把 V 设成单位矩阵，直接读取各位置权重。','attention'],
 ['监督微调','回答首词应该由哪一行预测？','结束与补位编号相同，如何保留结束监督？','多轮只训最后一轮，会删除早先上下文吗？','把词与分数各排一行，保留按位置生成的目标掩码，区分可见性与监督。','sft'],
 ['低秩适配','秩为 8 能省多少参数？','为什么 A 第一步任务梯度为零？','参数量减少 97% 为什么显存只省 40%？','列出每种投影的两个因子。将冻结权重、激活、优化器与临时区分项核算。','lora'],
 ['PPO','旧策略与参考策略是否相同？','负优势、比值 1.5，裁剪宽度 0.2，梯度会停吗？','若每轮旧概率都重算成新概率会怎样？','用 −2 的优势算出两个乘积。区分采样快照与跨轮固定的参考模型。','ppo'],
 ['DPO','为何同题的归一化常数能消掉？','两个概率都下降时，损失还能下降吗？','如何拿出没有混淆分母的项目证据？','先给概率反例，再区分 250 题验证统计和 600 题最终生成结果。','dpo'],
 ['GRPO','组内全对和全错有什么共同点？','一组 8 条比 4 条的同分率低，就一定更好吗？','怎样设计一个不混淆提示预算的第二组对照？','计算混合组概率与预期组数。再固定问题抽取数量，单列新增生成成本。','grpo'],
 ['项目复盘','最好的分支进步了多少？','同时退步了哪些题？','这份证据能支持什么泛化结论？','报清题目、种子和比较单位，给出改对与改错各一例，说明没有测长位数。','alignment']
]
const index=ref(0), stage=ref(1), reveal=ref(false)
const caseRow=computed(()=>lines[index.value])
const current=computed(()=>trees[index.value])
</script>
<template>
<figure v-if="name==='triage'" class="lesson-figure tfig">
 <figcaption><div>按观察到的现象定位</div>
   <select aria-label="选择异常" v-model.number="index" @change="reveal=false"><option v-for="(row,i) in lines" :key="i" :value="i">{{i+1}}　{{row[0]}}</option></select>
 </figcaption>
 <div class="case-body dotted">
   <small>{{caseRow[2].includes('实测')?caseRow[2]:'教学示例 · '+caseRow[2]}}</small>
   <b>{{caseRow[1]}}</b><span>{{reveal?caseRow[3]:'如果只允许打印一个额外信息，你会选什么？'}}</span>
 </div>
 <div class="tf-foot"><button class="mini" @click="reveal=!reveal">{{reveal?'收起提示':'查看第一项检查'}}</button><a :href="'#debug/'+caseRow[4]">看定位步骤 →</a></div>
</figure>
<figure v-else class="lesson-figure tfig">
 <figcaption><div>抽一组追问</div>
   <select aria-label="选择面试主题" v-model.number="index" @change="stage=1;reveal=false"><option v-for="(r,i) in trees" :key="i" :value="i">{{r[0]}}</option></select>
 </figcaption>
 <div class="case-body">
   <div class="tree-question" v-for="i in stage" :key="i"><b>{{i}}</b><span>{{current[i]}}</span></div>
   <div v-if="reveal" class="tree-key">{{current[4]}}</div>
 </div>
 <div class="tf-foot"><button class="mini" @click="stage=stage===3?1:stage+1;reveal=false">{{stage===3?'重新开始':'继续追问'}}</button><button class="mini" @click="reveal=!reveal">{{reveal?'收起提示':'核对要点'}}</button><a :href="'#'+current[5]">回到对应小节 →</a></div>
</figure>
</template>
