"""按章节用独立参照核对实现。测试输入都很小，不需要模型和语料。"""
from importlib import import_module
import math
import os
import unittest

import torch
from torch.nn import functional as F
from labs.test_handbook import Base, close

DT = torch.float64


def api(name):
    branch = "solutions" if os.environ.get("BOOK_SOLUTIONS") == "1" else "unit"
    return import_module("labs." + branch + "." + name)


def mat(data):
    return torch.tensor(data, dtype=DT)


def gradients(x, y, inputs, label):
    probe = torch.randn_like(x)
    a = torch.autograd.grad((x * probe).sum(), inputs, retain_graph=True)
    b = torch.autograd.grad((y * probe).sum(), inputs)
    for left, right in zip(a, b):
        close(left, right, label + " · 梯度")


class Course(Base):
    def test_heads(self):
        m = api('heads')
        x = torch.arange(24).reshape(2, 3, 4)
        correct = torch.stack([x[..., :2], x[..., 2:]], dim=1)
        close(m.split_heads(x, 2), correct, "头轴和位置轴的对应关系")
        close(m.join_heads(correct), x, "拼头顺序")
        with self.assertRaises(ValueError):
            m.split_heads(x, 3)
        args = [torch.randn(2, 3, 8, dtype=DT, requires_grad=True) for _ in range(3)]
        wo = torch.randn(8, 8, dtype=DT, requires_grad=True)
        y = m.multihead(*args, 2, wo)
        pieces = [F.scaled_dot_product_attention(*(a[..., h:h+4] for a in args))
                  for h in (0, 4)]
        ref = torch.cat(pieces, -1) @ wo
        close(y, ref, "单独计算两个头")
        gradients(y, ref, [*args,wo], "多头注意力")

    def test_mask(self):
        m = api('mask')
        valid = torch.tensor([[0, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
        keep = m.allowed(valid, 3)
        ref = torch.tensor([[[0,0,0],[0,1,0],[0,1,1]], [[1,0,0],[1,1,0],[0,0,0]],
                            [[0,0,0],[0,0,0],[0,0,0]]], dtype=torch.bool)[:, None]
        close(keep, ref, "别忘掉无效查询")
        close(m.allowed(valid, 2), ref[..., -2:, :], "缓存偏移")
        q,k,v=[torch.randn(3,2,3,4,dtype=DT,requires_grad=True) for _ in range(3)]
        y,p=m.masked_attention(q,k,v,keep)
        expected = F.scaled_dot_product_attention(q,k,v,attn_mask=ref)
        close(y,expected,"填充行和真词行都要正确")
        close(p.sum(-1),valid[:,None].expand(3,2,3).double(),"无可见键时权重和为 0")
        y.sum().backward()
        for a in (q,k,v):
            self.assertTrue(torch.isfinite(a.grad).all())
            self.assertEqual(a.grad[2].abs().max().item(),0.)

    def test_rope(self):
        m=api("rope")
        x,y=[torch.randn(2,3,4,6,dtype=DT,requires_grad=True) for _ in range(2)]
        a=m.rotary(x, 2, 1000.)
        z=torch.view_as_complex(x.reshape(2,3,4,3,2))
        theta=torch.arange(2,6)[:,None]*mat([1,.1,.01])
        ref=torch.view_as_real(z*torch.polar(torch.ones_like(theta),theta)).flatten(-2)
        close(a,ref,"配对、方向、频率")
        dots=lambda i,j: m.rotary(x,i)@m.rotary(y,j).transpose(-2,-1)
        close(dots(2,7),dots(21,26),"同时平移后相对位置不变")
        close(m.rotary(x,2)[...,2:,:],m.rotary(x[...,2:,:],4),"缓存的偏移量")
        gradients(a,ref,[x],"旋转")
        with self.assertRaises(ValueError):
            m.rotary(x[...,:5])

    def test_block(self):
        layer=api("block").Block(8,2,12).double()
        x=torch.randn(2,5,8,dtype=DT,requires_grad=True)
        out,cache=layer(x)
        self.assertEqual(cache[0].shape, (2,2,5,4))
        n=lambda z,g: F.rms_norm(z,(8,),g.gain,eps=1e-6)
        u=n(x,layer.n1)
        parts=[]
        for head in range(2):
            q,k,v=[f(u)[...,4*head:4*head+4] for f in (layer.q,layer.k,layer.v)]
            rot=api("rope").rotary
            parts.append(F.scaled_dot_product_attention(rot(q),rot(k),v,is_causal=True))
        mid=x+layer.o(torch.cat(parts,-1))
        z=n(mid,layer.n2)
        expected=mid+layer.down(layer.up(z)*F.silu(layer.gate(z)))
        close(out,expected,"第二个归一化的输入应是第一次残差之后的值")
        gradients(out,expected,[x,*layer.parameters()],"解码器块")
        out1,c=layer(x[:,:3])
        out2,_=layer(x[:,3:],c)
        close(torch.cat([out1,out2],1),out,"分块时要带着过去的键值和位置")

    def test_flash(self):
        fn=api("flash").online_attention
        q,k,v=[torch.randn(2,3,t,d,dtype=DT,requires_grad=True)
               for t,d in [(4,3),(7,3),(7,5)]]
        ref=F.scaled_dot_product_attention(q,k,v)
        for size in (1,3,7,12):
            out=fn(q,k,v,size)
            close(out,ref,"不同块大小必须得到相同的结果")
        gradients(fn(q,k,v,3),ref,[q,k,v],"分块更新")
        z=fn(mat([[1.]]),mat([[1000.],[1001.]]),mat([[2.],[4.]]),1)
        close(z,mat([[(2+4*math.e)/(1+math.e)]]),"最大值改变时要重标旧贡献")

# Chapter check
    def test_cache(self):
        fn=api("cache").cached_gqa
        q,k,v=[torch.randn(2,h,5,d,dtype=DT) for h,d in ((6,4),(2,4),(2,3))]
        rot=api("rope").rotary
        ref=F.scaled_dot_product_attention(rot(q),rot(k).repeat_interleave(3,1),
                                           v.repeat_interleave(3,1),is_causal=True)
        past=None
        out=[]
        for a,b in ((0,1),(1,4),(4,5)):
            y,past=fn(q[:,:,a:b],k[:,:,a:b],v[:,:,a:b],past)
            self.assertEqual(past[0].shape,(2,2,b,4))
            close(past[0],rot(k[:,:,:b]),"不重复旋转历史")
            out.append(y)
        close(torch.cat(out,2),ref,"分组头和增量位置应与整段一致")
        with self.assertRaises(ValueError):
            fn(q[:,:5],k,v)

    def test_minigpt(self):
        model=api('minigpt').MiniGPT(11,8,2,16,2).double()
        x=torch.tensor([[0,7,8,4],[1,5,3,5]])
        y,c=model(x)
        self.assertEqual(y.shape,(2,4,11))
        self.assertEqual(len(c),2)
        left,p=model(x[:,:2])
        right,_=model(x[:,2:],p)
        close(torch.cat([left,right],1),y,"多层缓存")
        close(model.greedy(x,4,True),model.greedy(x,4,False),"逐词生成")
        close(model.greedy(x,1)[:,-1],y[:,-1].argmax(-1),"应该读取最后一行")
        close(model.greedy(x,0),x,"空生成要保留提示")
        F.cross_entropy(y[:,:-1].reshape(-1,11),x[:,1:].flatten()).backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_sft(self):
        m=api('sft')
        ids=torch.tensor([[0,2,3,1,2],[1,4,2,0,0]])
        target=torch.tensor([[0,0,1,0,1],[0,1,1,0,0]],dtype=torch.bool)
        valid=torch.tensor([[0,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
        x=torch.randn(2,5,6,dtype=DT,requires_grad=True)
        val,n=m.response_loss(x,ids,target,valid)
        lp=x.log_softmax(-1)
        gold=torch.stack((lp[0,1,3]+lp[0,3,2],lp[1,0,4]+lp[1,1,2]))
        self.assertEqual(int(n),4)
        close(val,-gold.sum()/4,"只计回答的前一位置")
        close(m.sequence_logp(x,ids,target),gold,"逐回答求和")
        gradients(val,-gold.sum()/4,[x],"SFT")
        with self.assertRaises(ValueError):
            m.response_loss(x,ids,target & False,valid)
        same=torch.tensor([[4,1,0,0,0]])
        keep=torch.tensor([[0,0,1,0,0]],dtype=torch.bool)
        use=torch.tensor([[1,1,1,0,0]],dtype=torch.bool)
        l,c=m.response_loss(x[:1],same,keep,use)
        close(l,-lp[0,1,0],"结束词与补位编号相同，保留真正的结束词")
        self.assertEqual(int(c),1)
        shifted=target.clone()
        shifted[0,1]=True
        close(m.response_loss(x,ids,shifted,valid)[0],val,"左填充不能预测第一个词")

    def test_dpo(self):
        fn=api('dpo').dpo_loss
        p=mat([[-2,-6],[-1,-2]]).requires_grad_()
        r=mat([[-1,-3],[-1,-4]]).requires_grad_()
        loss,margin=fn(p,r,.5)
        close(margin,mat([1,-1]),"偏好方向和参照扣除")
        ref=(math.log(1+math.exp(-1))+math.log(1+math.e))/2
        close(loss,mat(ref),"DPO 平均")
        loss.backward()
        self.assertIsNone(r.grad)
        self.assertTrue((p.grad[:,0]<0).all() and (p.grad[:,1]>0).all())
        close(p.grad.sum(1),mat([0,0]),"每题分数差的两个偏导相反")
        close(fn(p,p.detach(),.2)[0],mat(math.log(2)),"相同策略起点")
        self.assertTrue(torch.isfinite(fn(mat([[-2000,0]]),mat([[0,0]]),1)[0]))

    def test_grpo(self):
        m=api('grpo')
        rewards=mat([[0,2],[4,4]]).requires_grad_()
        adv=m.group_advantage(rewards)
        close(adv,mat([[-1,1],[0,0]])/(1+1e-6),"总体标准差和组内中心化")
        self.assertFalse(adv.requires_grad)
        old=mat([[[-2,-2],[-2,-2]]]).requires_grad_()
        ref=old.detach().clone().requires_grad_()
        now=(old.detach()+mat([[[.5,1.7],[1.5,1.]]]).log()).requires_grad_()
        mask=torch.tensor([[[1,0],[1,1]]],dtype=torch.bool)
        a=mat([[-1,1]]).requires_grad_()
        val,kl,clip=m.grpo_loss(now,old,ref,mask,a,beta=0.)
        close(val,mat(-.15),"先按回答再按组平均")
        bytok=m.grpo_loss(now,old,ref,mask,a,beta=0.,token_mean=True)[0]
        close(bytok,mat(-1.4/3),"整批按词平均")
        self.assertAlmostEqual(float(clip),2/3,places=6)
        self.assertGreater(float(kl),0.)
        val.backward()
        close(now.grad,mat([[[0,0],[0,-.25]]]),"屏蔽与裁剪区的梯度")
        for v in [a,old,ref]:
            self.assertIsNone(v.grad)
        zero=m.grpo_loss(now,old,ref,mask,a.detach()*0,beta=.1)[0]
        self.assertGreater(float(zero.detach()),0)

# Chapter check
    def test_tokenizer(self):
        m=api('tokenizer')
        self.assertEqual(m.merge([1,1,1,1,1],(1,1),7),[7,7,1])
        self.assertEqual(m.learn(["a","b"],3),[])
        self.assertEqual(m.learn(["ba","ab"],1),[(97,98)])
        rules=m.learn(["abab","aba","猫","猫"],6)
        self.assertEqual(rules[0],(97,98))
        for text in ["abc", "猫喜欢鱼", "🤖+a", "", " a\n"]:
            self.assertEqual(m.decode(m.encode(text,rules),rules),text)
        self.assertEqual(m.encode("abc",[(98,99),(97,98)]),[97,256])

    def test_gpt(self):
        m=api('gpt')
        ids=torch.tensor([[2,1,2],[1,0,3]])
        w=torch.randn(4,5,dtype=DT,requires_grad=True)
        g=torch.randn(2,3,5,dtype=DT)
        (F.embedding(ids,w)*g).sum().backward()
        close(m.lookup_backward(ids,g,4),w.grad,"重复词元的梯度要累加")
        valid=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool)
        logits=torch.zeros(2,3,4,dtype=DT)
        a,b=[m.next_nll(z[None],x[None],v[None]) for z,x,v in zip(logits,ids,valid)]
        self.assertEqual((int(a[1]),int(b[1])),(2,1))
        close(m.perplexity([a,b]),mat(4.),"均匀词表")
        close(m.perplexity([(mat(0.),1),(mat(3*math.log(2)),3)]),mat(2**.75),"按词合并 NLL")
        with self.assertRaises(ValueError):
            m.perplexity([(mat(0.),0)])

    def test_decode(self):
        m=api('decode')
        x=mat([[.3,.6,.1],[.5,.25,.25]]).log()
        close(m.filtered(x,p=.8),mat([[1/3,2/3,0],[.5,.25,.25]]),"跨阈值词要保留")
        close(m.filtered(x,k=2),mat([[1/3,2/3,0],[2/3,1/3,0]]),"并列按编号")
        close(m.filtered(x,temperature=2),x.exp().sqrt()/x.exp().sqrt().sum(-1,keepdim=True),"温度")
        ix,word,lp=m.beam_step(mat([.6,.4]).log(),mat([[.51,.49],[.95,.05]]).log(),2)
        self.assertEqual(ix.tolist(),[1,0])
        self.assertEqual(word.tolist(),[0,0])
        close(lp,mat([.38,.306]).log(),"束应跨父节点统一排名")
        with self.assertRaises(ValueError):
            m.filtered(x,temperature=0)

    def test_moe(self):
        m=api('moe')
        experts=[lambda x,k=k:x*k for k in (1,2,5)]
        x=mat([[1,2],[3,4],[5,6]]).requires_grad_()
        logit=mat([[3,1,0],[0,3,1],[3,2,1]]).requires_grad_()
        out,count,prob=m.route(x,logit,experts,2)
        self.assertEqual(count.tolist(),[2,3,1])
        dense=logit.masked_fill(logit==logit.min(-1,keepdim=True).values,-torch.inf).softmax(-1)
        ref=(dense[...,None]*torch.stack([f(x) for f in experts],dim=1)).sum(1)
        close(out,ref,"两个专家结果相加")
        close(prob.sum(1),mat([1,1,1]),"入选专家权重")
        gradients(out,ref,[x,logit],"专家路由")
        y,c,_=m.route(x,torch.ones_like(logit),experts,1)
        self.assertEqual(c.tolist(),[3,0,0])
        close(y,x,"等分取小编号")

# Chapter check
    def test_amp(self):
        m = api('amp')
        raw = [mat([24.]), mat([[0., 32.]])]
        out = m.unscale_clip(raw, 8., 2.5)
        close(out[0], mat([1.5]), "先还原、全局裁剪")
        close(out[1], mat([[0., 2.]]), "第二组仍共用一个比例")
        self.assertEqual(raw[0].item(), 24)
        self.assertIsNone(m.unscale_clip([mat([float('inf')])], 16., 1.))
        close(m.unscale_clip([mat([0.])], 3., 1.)[0], mat([0.]), "零导数")
        losses = mat([4., 1.]).requires_grad_()
        avg = m.combine_means(losses, torch.tensor([1, 3]))
        close(avg, mat(1.75), "微批权重")
        close(torch.autograd.grad(avg, losses)[0], mat([.25, .75]), "有效标签数决定梯度系数")
        with self.assertRaises(ValueError):
            m.combine_means(losses, torch.tensor([0, 2]))

    def test_quant(self):
        m = api('quant')
        w = mat([0,0,0, 1, -4, 2.1, 7])
        t = mat([-1,-.5,0,.5,1])
        index, scale = m.encode_blocks(w,3,t)
        self.assertEqual(index.tolist(), [2,2,2, 2,0,3, 4])
        close(scale,mat([0,4,7]),"全零块与尾块")
        close(m.decode_blocks(index,scale,3,t),mat([0,0,0,0,-4,2,7]),"最近码字与并列")
        packed=m.pack4(torch.tensor([1,2,15,15,6]))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.tolist(),[33,255,6])
        with self.assertRaises(ValueError):
            m.pack4(torch.tensor([16]))

    def test_memory(self):
        m = api('memory')
        for mode,answer in [('qv',28),('qkvo',56),('all',128)]:
            self.assertEqual(m.adapter_size(2,4,2,8,1,mode),answer)
        for stage,expected in enumerate([(9,8,20),(9,8,7),(9,3,7),(3,3,7)]):
            self.assertEqual(tuple(m.sharded((9,8,20),3,stage)),expected)
        self.assertEqual(m.kv_bytes(2,32,1024,8,128,2),268435456)
        with self.assertRaises(ValueError):
            m.sharded((1,2,3),2,4)

# Chapter check
    def test_mdp(self):
        m = api("mdp")
        r = mat([[-.5,3.,7.],[2.,-1.,4.]])
        stop = torch.tensor([[0,1,1],[1,0,0]],dtype=torch.bool)
        out = m.returns(r,stop,.9,mat([99,10]))
        close(out,mat([[2.2,3.,7.],[2.,10.7,13.]]),"区分尾部续值与真正终止")
        close(m.returns(r,stop,0.,mat([5,4])),r,"零折扣只看当步")
        lp=m.path_logp(mat(.5),mat([.6,1]),mat([.75,1]))
        close(lp,mat(math.log(.225)),"路径上包含策略和环境概率")
        with self.assertRaises(ValueError):
            m.returns(r,stop,1.1,mat([5,4]))

    def test_bellman(self):
        m=api("bellman")
        p=mat([[[0,0,0],[0,.75,.25]],[[0,0,0]]*2,[[0,0,0]]*2])
        r=mat([[1,-.5],[3,3],[-1,-1]])
        pi=mat([[.4,.6],[1,0],[1,0]])
        v=mat([0,3,-1])
        q,s,g=m.backup(p,r,pi,v,.9)
        close(q,mat([[1,1.3],[3,3],[-1,-1]]),"对后继状态取条件期望")
        close(s,mat([1.18,3,-1]),"按策略加权")
        close(g,mat([1.3,3,-1]),"最大值须保留负数")
        close(m.evaluate(p,r,pi,.9),s,"线性方程的解")
        close(m.iterate(p,r,.9,1),mat([1,3,-1]),"同步一步")
        close(m.iterate(p,r,.9,2),g,"两轮价值迭代")
        close(m.evaluate(mat([[[1]]]),mat([[2]]),mat([[1]]),.8),mat([10]),"有环的方程")

    def test_td(self):
        m=api("td")
        r=mat([1.,3.,-.5])
        end=torch.tensor([0,1,0],dtype=torch.bool)
        fut=mat([[2,5],[100,200],[-4,-1]]).requires_grad_()
        y=m.target(r,end,fut,.9)
        close(y,mat([5.5,3,-1.4]),"真正终止不能自举")
        self.assertFalse(y.requires_grad)
        a=torch.tensor([0,1,1])
        close(m.target(r,end,fut,.9,a),mat([2.8,3,-1.4]),"SARSA 使用实际动作")
        q=mat([[3,4],[1,3.5],[-1,-1.4]]).requires_grad_()
        loss=m.dqn_loss(q,a,y.requires_grad_())
        close(loss,mat((2+.125)/3),"按样本做平滑 L1")
        loss.backward()
        close(q.grad,mat([[-1/3,0],[0,1/6],[0,0]]),"未选动作不直接回传")
        self.assertIsNone(y.grad)

    def test_pg(self):
        m=api("pg")
        x=mat([math.log(.4),math.log(.6)]).requires_grad_()
        y=mat([1.,1.3])
        value,deriv=m.exact_bandit(x,y)
        close(value,mat(1.18),"枚举验证期望")
        close(deriv,torch.autograd.grad((x.softmax(0)*y).sum(),x)[0],"策略梯度方向")
        z=mat([[[0,0],[0,0]],[[0,0],[0,0]]]).requires_grad_()
        a=torch.tensor([[0,1],[1,0]])
        g=mat([[3.,1.],[0.,4.]]).requires_grad_()
        b=mat([[2.,2.],[1.,1.]]).requires_grad_()
        obj=m.reinforce(z,a,g,b,.5)
        close(obj,mat(.5*math.log(2)),"批均值和时间求和")
        obj.backward()
        close(z.grad,mat([[[-.25,.25],[-.125,.125]],[[-.25,.25],[-.375,.375]]]),"正负优势、外层折扣")
        self.assertIsNone(g.grad)
        self.assertIsNone(b.grad)

    def test_gae(self):
        fn=api("gae").advantages
        r=mat([[-.5,3.,10.],[1.,1.,-2.]])
        v=mat([[1.,2.,0.],[2.,3.,1.]]).requires_grad_()
        next_v=mat([[2.,77.,0.],[3.,4.,0.]])
        done=torch.tensor([[0,1,1],[0,0,1]],dtype=torch.bool)
        trunc=torch.tensor([[0,0,0],[0,1,0]],dtype=torch.bool)
        a,ret=fn(r,v,next_v,done,trunc,.9,.5)
        close(a,mat([[.75,1.,10.],[2.42,1.6,-3.]]),"截断保留后继，不跨回合传递")
        close(ret,a+v.detach(),"价值目标")
        self.assertFalse(ret.requires_grad or a.requires_grad)
        close(fn(r,v,next_v,done,trunc,.9,0)[0],mat([[.3,1,10],[1.7,1.6,-3]]),"lambda 为零")

# Chapter check
    def test_ppo(self):
        m=api('ppo')
        ratio=mat([[1.5,1.5,.5,.5,1,50]])
        old=torch.full_like(ratio,-5.,requires_grad=True)
        new=(old.detach()+ratio.log()).requires_grad_()
        a=mat([[2,-2,2,-2,2,100]]).requires_grad_()
        valid=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
        loss,outside,active=m.clipped_loss(new,old,a,valid,.2)
        close(loss,mat(-.16),"先乘优势，再取较小者")
        self.assertAlmostEqual(float(outside),.8)
        self.assertAlmostEqual(float(active),.4)
        loss.backward()
        close(new.grad,mat([[0,.6,-.2,0,-.4,0]]),"正负优势导致不同的平坦区")
        self.assertIsNone(old.grad)
        self.assertIsNone(a.grad)
        p=mat([[.75,.75,.75,.25]])
        ref=mat([[.5,.5,.5,.5]])
        k=m.sampled_kl(p.log(),ref.log(),torch.ones_like(p,dtype=torch.bool))
        close(k,mat(.75*math.log(1.5)+.25*math.log(.5)),"当前分布下 KL 的方向")
        with self.assertRaises(ValueError):
            m.clipped_loss(new,old,a,valid & False,.2)

    def test_rlhf(self):
        m=api("rlhf")
        h=torch.arange(18,dtype=DT).reshape(3,3,2).requires_grad_()
        mask=torch.tensor([[0,1,1],[1,1,0],[1,0,1]],dtype=torch.bool)
        score=m.reward_head(h,mask,mat([1.,2.]),mat(-1.))
        close(score,mat([13.,25.,49.]),"每行真正的最后一个有效位置")
        score.sum().backward()
        self.assertEqual(torch.nonzero(h.grad[:,:,0]).tolist(),[[0,2],[1,1],[2,2]])
        with self.assertRaises(ValueError):
            m.reward_head(h,mask & False,mat([1,2]),mat(0))
        loss=m.pair_loss(mat([math.log(3),0]),mat([0.,0.]))
        close(loss,mat((math.log(4/3)+math.log(2))/2),"胜率 3/4 和 1/2")
        close(m.pair_loss(mat([-1000]),mat([0])),mat(1000.),"极端输入数值稳定")
        with self.assertRaises(ValueError):
            m.pair_loss(mat([[1]]),mat([0.]))

    def test_stability(self):
        m=api('stability')
        x=mat([[2,9,9,9],[-1,-1,-1,9]]).requires_grad_()
        v=torch.tensor([[1,0,0,0],[1,1,1,0]],dtype=torch.bool)
        for key,y in [('sequence',.5),('token',-.25),('constant',-.125)]:
            close(m.reduce_tokens(x,v,key,4),mat(y),"归约 "+key)
        m.reduce_tokens(x,v,'token',4).backward()
        close(x.grad,v.double()/4,"掩码和有效词总数")
        h=m.policy_entropy(torch.zeros(2,4,3,dtype=DT),v)
        close(h,mat(math.log(3)),"均匀三类的熵")
        with self.assertRaises(ValueError):
            m.reduce_tokens(x,v,'token',2)

    def test_evaluation(self):
        m=api("evaluation")
        for n,c,k in [(5,2,2),(5,4,2),(3,0,2),(500,1,420),(32,3,1)]:
            self.assertAlmostEqual(float(m.pass_at_k(n,c,k)),1-math.comb(n-c,k)/math.comb(n,k),places=10)
        with self.assertRaises(ValueError):
            m.pass_at_k(4,1,5)
        a=mat([0.,.25,.5])
        close(m.paired_interval(a,a+.25,100,42),mat([.25,.25,.25]),"配对重采样必须共用下标")
        result=m.paired_interval(a,mat([0.,0.,1.]),1000,42)
        close(result,m.paired_interval(a,mat([0.,0.,1.]),1000,42),"同种子可复核")
        self.assertAlmostEqual(float(result[0]),1/12)
        self.assertLess(float(result[1]),0)
        self.assertGreater(float(result[2]),0)

# Chapter check
    def test_design(self):
        m=api("design")
        self.assertEqual(m.key(37,28),(28,37))
        with self.assertRaises(ValueError):
            m.key(False,2)
        for a,b,text,gold in [(28,37,'5/1=065$',(1,1,1,1,1)),
                               (28,37,'5/0=065$',(1,0,1,0,.8)),
                               (6,8,'4/1=004$',(1,1,0,0,.3)),
                               (99,99,'8/1=198$',(1,1,1,1,1))]:
            close(mat(m.grade(a,b,text)),mat(gold),"独立评分")
        for text in ['5/1=065','5/1=065$\n','5/1=065$$','５/1=065$','5/2=065$']:
            self.assertEqual(sum(m.grade(28,37,text)),0.)

    def test_ablation(self):
        m=api("ablation")
        ans=m.contrasts(torch.tensor([[0,24,1,214],[10,30,15,32]]),250)
        close(ans,mat([[24,1,189],[20,5,-3]])/250,"配对的双因素差分")
        self.assertAlmostEqual(float(m.savings(5,6)),-.2)
        with self.assertRaises(ValueError):
            m.contrasts(mat([[0,1,3,5]]),4)

    def test_alignment(self):
        m=api("alignment")
        b=torch.tensor([[0,1,1,0],[1,1,0,0]],dtype=torch.bool)
        a=torch.tensor([[1,0,1,0],[0,0,1,1]],dtype=torch.bool)
        self.assertEqual(m.flips(b,a).tolist(),[[1,1,1,1],[2,2,0,0]])
        cur=mat([[-2,-5],[-1,-4],[-4,-5],[-4,-3]])
        old=mat([[-1,-2],[-1,-3],[-2,-3],[-2,-2]])
        gap,flag=m.collapse(cur,old,.2)
        close(gap,mat([.4,.2,0,-.2]),"同题偏好间隔")
        self.assertEqual(flag.tolist(),[True,False,False,False])

    def test_debug(self):
        m=api("debug")
        ids=torch.tensor([[2,2,0],[4,5,2],[1,2,1],[3,3,3]])
        mask=m.stop_mask(ids,2)
        self.assertEqual(mask.int().tolist(),[[1,0,0],[1,1,1],[1,1,0],[1,1,1]])
        p=torch.tensor([3,3,2,2])
        logits=mat([[-1,-2,-3]]*4)
        new=logits.clone()
        new[0,2]=float('nan')
        new[2,0]+=.125
        self.assertAlmostEqual(float(m.inspect_rollout(p,logits,new,mask,2)),.125)
        with self.assertRaises(ValueError):
            m.inspect_rollout(torch.tensor([3,2,3,2]),logits,new,mask,2)
        with self.assertRaises(ValueError):
            m.inspect_rollout(p,logits,new,~mask,2)
        with self.assertRaises(ValueError):
            m.inspect_rollout(p,logits,new,torch.ones_like(mask),2)

    def test_interview(self):
        m=api("interview")
        close(mat(m.mixed_groups(128,4,.5)),mat([32,.875,28]),"分组预算")
        close(mat(m.mixed_groups(17,8,1)),mat([2,0,0]),"只保留完整组")
        close(mat(m.seed_summary([1,2,3],4)),mat([.5,.25]),"训练种子的样本标准差")
        with self.assertRaises(ValueError):
            m.seed_summary([3],4)

# Chapter check
    def test_axes(self):
        m=api("axes")
        for shape in [(3,2),(2,3,2)]:
            x=torch.randn(*shape,dtype=DT,requires_grad=True)
            w=torch.randn(2,4,dtype=DT,requires_grad=True)
            b=mat([1,3,9,-1]).requires_grad_()
            z=m.affine(x,w,b)
            ref=F.linear(x,w.T,b)
            close(z,ref,"每个样本共享一份偏置")
            g=torch.randn_like(z)
            for a,c in zip(m.backward(x,w,g),torch.autograd.grad(ref,[x,w,b],g)):
                close(a,c,"反传的归约轴")
        with self.assertRaises(ValueError):
            m.affine(x,w,b.unsqueeze(0))
        close(m.standardize(mat([[1,3],[3,3]])),mat([[-1,0],[1,0]]),"总体标准差与常数列")

    def test_prob(self):
        m=api("prob")
        close(torch.stack(m.bernoulli(mat([1,1,0]))),mat([2/3,3/5,4/7]),"众数与均值")
        close(torch.stack(m.bernoulli(mat([0,0]),3,2)),mat([0,2/5,3/7]),"边界估计与非对称先验")
        with self.assertRaises(ValueError):
            m.bernoulli(mat([0,2]))
        pred=mat([[3,3],[7,3]])
        y=mat([3,4])
        ref=-torch.distributions.Normal(pred,1.2).log_prob(y).sum(1)
        close(m.gaussian_nll(y,pred,1.2),ref,"高斯似然的常数和方差")
        z=mat([-1000,0,1,1000]).requires_grad_()
        t=mat([0,1,0,0])
        val=m.binary_nll(z,t)
        close(val,F.binary_cross_entropy_with_logits(z,t),"稳定的二元似然")
        close(torch.autograd.grad(val,z)[0],(z.sigmoid()-t)/4,"分数的梯度")

    def test_softmax(self):
        m=api("softmax")
        z=mat([[1000.,0.,-1000.],[1.,1.,2.]]).requires_grad_()
        t=mat([[0.,0.,1.],[.8,.1,.1]])
        for temp in (.4,1.,2.):
            lp=m.log_prob(z,temp)
            close(lp,F.log_softmax(z/temp,dim=-1),"低概率项的对数也应有限")
            loss,g=m.ce(z,t,temp)
            ref=F.cross_entropy(z/temp,t)
            close(loss,ref,"分布标签的交叉熵")
            close(g,torch.autograd.grad(ref,z)[0],"温度和批平均系数")
            close(g.sum(1),mat([0,0]),"平移不变性")
        x=mat([math.log(2),0.,0.]).requires_grad_()
        jac=torch.autograd.functional.jacobian(lambda u:u.softmax(0),x)
        close(m.jacobian(x.softmax(0)),jac,"不能漏掉非对角项")
        h=1e-5
        f=lambda u:m.ce(u[None,:],t[1:])[0]
        grad=torch.stack([(f(x+h*v)-f(x-h*v))/(2*h) for v in torch.eye(3,dtype=DT)])
        close(grad,m.ce(x[None,:],t[1:])[1][0],"中心差分与手推")
        with self.assertRaises(ValueError):
            m.ce(z,t*2)

    def test_kl(self):
        m=api("kl")
        p,q=mat([.75,.25,0]),mat([.5,.25,.25])
        h,ce,d=m.information(p,q)
        close(d,mat(.75*math.log(1.5)),"KL 方向")
        close(ce,h+d,"熵的分解")
        self.assertTrue(torch.isposinf(m.information(q,p)[-1]))
        close(m.information(p,p)[-1],mat(0),"两个零相遇")
        s=mat([[1,2,-2],[2.,.4,.7]]).requires_grad_()
        t=mat([[0.,1,3],[4.,1.,-1.]]).requires_grad_()
        loss=m.distill(s,t,3.)
        ref=9*F.kl_div((s/3).log_softmax(-1),(t/3).softmax(-1),reduction='batchmean')
        close(loss,ref,"教师到学生，按样本平均")
        loss.backward()
        close(s.grad,1.5*((s/3).softmax(-1)-(t/3).softmax(-1)),"温度补偿后的梯度")
        self.assertIsNone(t.grad)

    def test_metric(self):
        m=api("metric")
        y=mat([1,1,0,0]); p=mat([.9,.4,.7,.4])
        close(mat(m.summary(y,p,.4)),mat([2,2,0,0,2/3]),"恰好达到阈值")
        close(m.pair_auc(y,p),mat(.625),"排序平局按半分")
        with self.assertRaises(ValueError):
            m.pair_auc(y[:2],p[:2])
        self.assertTrue(m.check_groups([1,1,2,3],[0,0,1,1]))
        with self.assertRaises(ValueError):
            m.check_groups([1,2,3,1],[0,0,1,1])
        self.assertEqual(m.summary(mat([0]),mat([.4]),.5)[-1],0)

    def test_trees(self):
        m=api("trees")
        y=mat([0,0,1,1])
        x=mat([1,2,3,4])
        close(torch.stack(m.stump(x,y)),mat([2.5,.5,0,1]),"完美分裂")
        close(torch.stack(m.stump(x,mat([0,1,1,0]))),mat([1.5,1/6,0,2/3]),"并列取较小切点")
        close(torch.stack(m.stump(mat([1,1,3,5]),mat([0,1,1,1]))),
              mat([2,.125,.5,1]),"重复特征值不能拆开")
        with self.assertRaises(ValueError):
            m.stump(x*0,y)
        z=mat([.1,.3,-.5,.2]).requires_grad_()
        r=F.binary_cross_entropy_with_logits(z,y,reduction="sum")
        close(m.residual(z,y),-torch.autograd.grad(r,z)[0],"拟合负梯度")

# Chapter check
    def test_activations(self):
        m = api("activations")
        x = mat([[0,0],[0,1],[1,0],[1,1]])
        close(m.xor(x),mat([0,1,1,0]),"异或真值表")
        a = mat([-3.,-1.,0.,.2,1.,4.]).requires_grad_()
        y = m.gelu(a)
        close(y,F.gelu(a),"精确 GELU")
        gradients(y,F.gelu(a),[a],"平滑区导数")
        x,g,u,d=[torch.randn(*shape,dtype=DT,requires_grad=True)
                 for shape in [(2,3,4),(4,6),(4,6),(6,4)]]
        ref=(F.silu(x@g)*(x@u))@d
        out=m.swiglu(x,g,u,d)
        close(out,ref,"门控次序")
        gradients(out,ref,[x,g,u,d],"门和内容都要有梯度")

    def test_bp(self):
        m = api("bp")
        for widths,n in [([3,4,5,4],5),([2,3,2,1,2],1),([2,2],3)]:
            x=torch.randn(n,widths[0],dtype=DT,requires_grad=True)
            ws=[torch.randn(a,b,dtype=DT,requires_grad=True)
                for a,b in zip(widths,widths[1:])]
            bs=[torch.randn(b,dtype=DT,requires_grad=True) for b in widths[1:]]
            t = torch.arange(n) % widths[-1]
            with torch.no_grad():
                loss,dx,dw,db=m.manual(x,ws,bs,t)
            h=x
            for i,(w,b) in enumerate(zip(ws,bs)):
                h=h@w+b
                if i<len(ws)-1:
                    h=h.relu()
            ref=F.cross_entropy(h,t)
            close(loss,ref,"交叉熵是平均还是求和")
            expected=torch.autograd.grad(ref,[x]+ws+bs)
            self.assertEqual((len(dw),len(db)),(len(ws),len(bs)))
            for j,(lhs,rhs) in enumerate(zip([dx]+list(dw)+list(db),expected)):
                close(lhs,rhs,"按输入、正序权重、正序偏置检查第 "+str(j)+" 份梯度")
        _,dx,dw,db=m.manual(mat([[0]]),[mat([[2]]),mat([[1,2]])],
                             [mat([0]),mat([0,0])],torch.tensor([0]))
        close(dx,mat([[0]]),"ReLU 在零点取零")
        for v in [-.3,0.,.7,1.]:
            x=mat(v).requires_grad_()
            s=x.square()+x.square().exp()
            ref=torch.autograd.grad(s.sqrt()+s.cos(),x)[0]
            for d in m.two_modes(x.detach()):
                close(d,ref,"同一中间量沿两条支路相加")
        self.assertEqual(len(m.two_modes(x.detach())),2)

    def test_adam(self):
        m=api("adam")
        w=mat([2.,-3.]); v=torch.zeros_like(w)
        a,b=m.momentum(w,mat([4.,-2.]),v,.1,.75)
        close(b,mat([1.,-.5]),"动量使用 EMA 约定")
        close(a,mat([1.9,-2.95]),"按动量方向下降")
        for betas in [(.5,.75),(.9,.999)]:
            w=mat([2.,-3.,.1]); ref=torch.nn.Parameter(w.clone())
            opt=torch.optim.AdamW([ref],lr=.01,betas=betas,weight_decay=.1,eps=1e-5,foreach=False)
            a=torch.zeros_like(w); b=torch.zeros_like(w)
            for t,g in enumerate([mat([0,1e-5,1]),mat([2,-2,0]),mat([-2.,.2,3.])],1):
                ref.grad=g
                opt.step()
                w,a,b=m.adamw(w,g,a,b,t,.01,betas,1e-5,.1)
                close(w,ref,"含零梯度、小梯度和旧动量的参数更新")
                close(a,opt.state[ref]["exp_avg"],"保存未修正一阶矩")
                close(b,opt.state[ref]["exp_avg_sq"],"保存未修正二阶矩")

    def test_schedule(self):
        m=api("schedule")
        for t,v in [(0,0),(1,.5),(2,1),(4,.8),(6,.4),(8,.2)]:
            self.assertAlmostEqual(m.lr_at(t,8,2,1.,.2),v)
        self.assertAlmostEqual(m.lr_at(0,8,0,1.,.2),1.)
        with self.assertRaises(ValueError):
            m.lr_at(2,5,5,1.,.2)
        a,b=mat([3.,0]),mat([[0.],[-4.]])
        norm,out=m.clip([a,b],2.)
        close(norm,mat(5),"全局范数")
        close(out[0],mat([1.2,0]),"保持方向")
        close(out[1],mat([[0],[-1.6]]),"两个张量共用一个系数")
        close(m.clip([mat([0.,0.])],1)[1][0],mat([0.,0.]),"零梯度")
        close(m.clip([a],10)[1][0],mat([3.,0]),"小梯度原样保留")
        with self.assertRaises(ValueError):
            m.clip([mat([float('inf')])],1)
        x = mat([1,2,-3,4]).requires_grad_()
        mask = torch.tensor([True,False,True,True])
        y = m.dropout(x,mask,.25,True)
        close(y,mat([4/3,0,-4,16/3]),"保留项放大")
        close(torch.autograd.grad(y.sum(),x)[0],mask.double()/.75,"同一张保留图反向复用")
        close(m.dropout(x,mask,.25,False),x,"评估时关闭丢弃")

    def test_norm(self):
        m=api("norm")
        x=torch.randn(2,3,4,dtype=DT,requires_grad=True)
        w,b,rm=[torch.randn(4,dtype=DT) for _ in range(3)]
        rv=b.square()+.5
        eps=2e-4
        old_m,old_v=rm.clone(),rv.clone()
        y,new_m,new_v=m.batch_train(x,w,b,rm,rv,.3,eps)
        ref=F.batch_norm(x.transpose(1,2),old_m,old_v,w,b,True,.3,eps).transpose(1,2)
        close(y,ref,"BN 前向用总体方差")
        close(new_m,old_m,"BN 历史均值")
        close(new_v,old_v,"BN 历史方差用无偏估计")
        gradients(y,ref,[x],"BN 组内耦合")
        for out,ref,name in [(m.layer(x,w,b,eps),F.layer_norm(x,(4,),w,b,eps),"LayerNorm"),
             (m.rms(x,w,eps),F.rms_norm(x,(4,),w,eps),"RMSNorm")]:
            close(out,ref,name)
            gradients(out,ref,[x],name)
        with self.assertRaises(ValueError):
            m.batch_train(x[:1,:1],w,b,rm,rv,.3,eps)
        self.assertAlmostEqual(m.stds(4,8)[0],math.sqrt(1/6))
        self.assertAlmostEqual(m.stds(4,8)[1],math.sqrt(.5))

    def test_mlp(self):
        from copy import deepcopy
        from torch import nn
        m=api("mlp")
        model=m.network(2,4,3,.35).double()
        self.assertEqual([type(v) for v in model.children()],[nn.Linear,nn.ReLU,nn.Dropout,nn.Linear])
        self.assertAlmostEqual(list(model.children())[2].p,.35)
        x=mat([[1,3],[1,0],[-.5,-3],[0,0],[.2,.1]])
        y=torch.tensor([2,1,1,0,0])
        data=[(x[:4],y[:4]),(x[4:],y[4:])]
        flags=[]
        handle=model.register_forward_hook(lambda mod,inputs,out:flags.append((mod.training,out.requires_grad)))
        loss,acc=m.epoch(model,data)
        handle.remove()
        self.assertEqual(flags,[(False,False)]*2)
        out=model(x)
        self.assertAlmostEqual(loss,F.cross_entropy(out,y).item())
        self.assertAlmostEqual(acc,(out.argmax(1)==y).double().mean().item())
        with self.assertRaises(ValueError):
            m.epoch(model,[])
        fresh=m.network(2,4,3,0.).double()
        copy=deepcopy(fresh)
        opt=torch.optim.SGD(fresh.parameters(),lr=.2)
        ref_opt=torch.optim.SGD(copy.parameters(),lr=.2)
        m.epoch(fresh,data,opt)
        for a,t in data:
            ref_opt.zero_grad()
            F.cross_entropy(copy(a),t).backward()
            ref_opt.step()
        for a,b in zip(fresh.parameters(),copy.parameters()):
            close(a,b,"每批清梯度后更新一次")
        def learner():
            layer=nn.Linear(1,2,bias=False,dtype=DT)
            nn.init.zeros_(layer.weight)
            return layer,torch.optim.SGD(layer.parameters(),lr=.25)
        model,opt=learner()
        tr=[(mat([[1.]]),torch.tensor([0]))]
        va=[(mat([[1.]]),torch.tensor([1]))]
        history,best=m.fit(model,tr,va,opt,8,2)
        self.assertEqual((len(history),best,model.training),(3,1,False))
        close(model.weight,mat([[.125],[-.125]]),"恢复第 1 轮独立快照")
        model,opt=learner()
        history,best=m.fit(model,tr,tr,opt,4,1)
        self.assertEqual((len(history),best),(4,4))

# Chapter check
    def test_cnn(self):
        m=api("cnn")
        for s,p in [(1,0),(2,1),(3,0)]:
            x=torch.randn(5,6,dtype=DT,requires_grad=True)
            k=mat([[1,0,-2],[0,2,-1]]).requires_grad_()
            y=m.corr2d(x,k,s,p)
            ref=F.conv2d(x[None,None],k[None,None],stride=s,padding=p)[0,0]
            close(y,ref,"核的方向、步幅和零填充")
            gradients(y,ref,[x,k],"共享核反向")
        for s in [1,2]:
            x=mat([[1,2,1,0],[0,9,3,4],[1,2,1,4],[1,0,4,4]]).requires_grad_()
            y=F.max_pool2d(x[None,None],2,s)[0,0]
            g=torch.arange(y.numel(),dtype=DT).reshape(y.shape)+1
            dx=torch.autograd.grad((y*g).sum(),x)[0]
            close(m.maxpool2_grad(x.detach(),g,s),dx,"池化重叠累加和并列顺序")
        x=torch.randn(3,2,dtype=DT,requires_grad=True)
        w=mat([[1,2],[-3,4]])
        g=torch.randn_like(x)
        dx=torch.autograd.grad(x+F.relu(x@w),x,g)[0]
        close(m.residual_grad(x.detach(),w,g),dx,"保留恒等路径")

    def test_rnn(self):
        m=api("rnn")
        for steps in [1,5]:
            x=torch.randn(2,steps,3,dtype=DT,requires_grad=True)
            h=torch.randn(2,4,dtype=DT,requires_grad=True)
            rnn=torch.nn.RNN(3,4,batch_first=True).double()
            u,w,b=rnn.weight_ih_l0.T,rnn.weight_hh_l0.T,rnn.bias_ih_l0+rnn.bias_hh_l0
            ref=rnn(x,h[None])[0]
            g=torch.randn_like(ref)
            out=m.forward(x,h,u,w,b)
            close(out,ref,"每步都输出更新后的状态")
            refs=torch.autograd.grad(ref,(x,h,rnn.weight_ih_l0,rnn.weight_hh_l0,rnn.bias_ih_l0),g)
            with torch.no_grad():
                grads=m.bptt(x,h,u,w,b,g)
            self.assertEqual(len(grads),5)
            for a,q,name in zip(grads,[refs[0],refs[1],refs[2].T,refs[3].T,refs[4]],
                                ["输入","初始状态","输入权重","循环权重","偏置"]):
                close(a,q,"BPTT "+name)

    def test_gates(self):
        m=api("gates")
        for klass in [torch.nn.LSTMCell,torch.nn.GRUCell]:
            cell=klass(3,4).double()
            x=torch.randn(2,3,dtype=DT,requires_grad=True)
            h=torch.randn(2,4,dtype=DT,requires_grad=True)
            args=[cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh]
            if klass==torch.nn.LSTMCell:
                c=torch.randn_like(h,requires_grad=True)
                expected=torch.cat(cell(x,(h,c)),1)
                actual=torch.cat(m.lstm(x,h,c,*args),1)
                items=[x,h,c,*args]
            else:
                expected=cell(x,h)
                actual=m.gru(x,h,*args)
                items=[x,h,*args]
            close(actual,expected,"对齐门顺序和偏置位置")
            gradients(actual,expected,items,klass.__name__)
        f=mat([[[.9,0],[.8,1],[.5,.3]],[[1,.2],[.7,.5],[1,.1]]])
        close(m.memory(f),mat([[.36,0],[.7,.01]]),"只乘直接路径上的遗忘门")
