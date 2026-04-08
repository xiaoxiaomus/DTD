import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.init import constant_
import random
import numpy as np
from .BaseModel import *

class DLKGE(BaseModel):
    def __init__(self, args, kg) -> None:
        super(DLKGE, self).__init__(args, kg)
        self.old_triples_weights = []
        self.num_old_triples = self.args.num_old_triples
        self.num_old_entities = 1000
        
        # HMB 相关数据结构
        self.hmb_buffer = []  # 存储 HMB 缓冲区三元组
        self.history_scores = {} # 存储历史快照记录的得分 S_hist，用于计算波动率
        self.degree_ent = {}
        self.degree_rel = {}

    def pre_snapshot(self):
        """ pre-process before snapshot """
        if self.args.using_mask_weight and self.args.snapshot:
            self.num_new_entity = self.kg.snapshots[self.args.snapshot].num_ent - self.kg.snapshots[self.args.snapshot - 1].num_ent
            self.entity_weight_linear = nn.Linear(self.num_new_entity, self.num_new_entity, bias=False)
            constant_(self.entity_weight_linear.weight, 1e-3)
            self.entity_weight_linear.cuda()

    def store_old_parameters(self):
        """ store last result as teacher model """
        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                value = param.data
                self.register_buffer(f'old_data_{name}', value.clone().detach())

    def store_previous_old_parameters(self):
        """ store previous results for multi-layer distillation """
        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                value = param.data
                self.register_buffer(
                    f'old_data_{self.args.snapshot}_{name}', value.clone().detach()
                )

    def reply(self):
        """ 
        HMB 缓冲区构建与维护
        逻辑：按照数据集比例保持 e, r, t 均匀分布，实现比例感知替换
        """
        print("Updating HMB buffer...")
        # 获取当前快照的新三元组
        new_triples = self.kg.snapshots[self.args.snapshot].train
        self.hmb_buffer.extend(list(new_triples))
        
        # 限制缓冲区容量 (依照论文设定，约为 10%-12%)
        max_capacity = self.args.num_old_triples 
        
        if len(self.hmb_buffer) > max_capacity:
            # 统计关系分布
            rel_counts = {}
            for tri in self.hmb_buffer:
                r = tri[1]
                rel_counts[r] = rel_counts.get(r, 0) + 1
            
            # 计算波动率参考值（如果有历史记录则使用，否则设为稳定）
            # 优先级：剔除 冗余关系中 波动率最小（最稳固）的三元组
            scored_triples = []
            for i, tri in enumerate(self.hmb_buffer):
                r_freq = rel_counts[tri[1]]
                # 波动率从 history_scores 中获取，初始默认极小值以优先剔除冗余稳定事实
                vol = self.history_scores.get(tuple(tri), 0.01)
                # 评分：关系频率越高且波动率越低，该得分越高，越优先剔除
                score = r_freq / (vol + 1e-6)
                scored_triples.append((i, score))
            
            scored_triples.sort(key=lambda x: x[1], reverse=True)
            num_to_remove = len(self.hmb_buffer) - max_capacity
            remove_indices = {x[0] for x in scored_triples[:num_to_remove]}
            
            self.hmb_buffer = [t for i, t in enumerate(self.hmb_buffer) if i not in remove_indices]
        
        self.old_triples_weights = self.hmb_buffer
        print(f"HMB capacity: {len(self.old_triples_weights)}")

    def switch_snapshot(self):
        if self.args.using_multi_embedding_distill == False:
            self.store_old_parameters() 
        else:
            self.store_previous_old_parameters() 
            
        ent_embeddings, rel_embeddings = self.expand_embedding_size()
        new_ent_embeddings = ent_embeddings.weight.data
        new_rel_embeddings = rel_embeddings.weight.data
        
        new_ent_embeddings[:self.kg.snapshots[self.args.snapshot].num_ent] = Parameter(
            self.ent_embeddings.weight.data
        )
        new_rel_embeddings[:self.kg.snapshots[self.args.snapshot].num_rel] = Parameter(
            self.rel_embeddings.weight.data
        )
        self.ent_embeddings.weight = Parameter(new_ent_embeddings)
        self.rel_embeddings.weight = Parameter(new_rel_embeddings)
        
        if self.args.using_structure_distill or self.args.using_score_distill or self.args.using_reply:
            self.reply()

    def embedding(self, stage=None):
        if not self.args.use_two_stage or self.args.epoch > self.args.two_stage_epoch_num:
            return self.ent_embeddings.weight, self.rel_embeddings.weight
        else:
            new_ent_embeddings = self.ent_embeddings.weight
            new_rel_embeddings = self.rel_embeddings.weight
            if self.args.snapshot > 0:
                old_ent_embeddings = self.old_data_ent_embeddings_weight
                old_rel_embeddings = self.old_data_rel_embeddings_weight
                old_ent_len = self.kg.snapshots[self.args.snapshot - 1].num_ent
                old_rel_len = self.kg.snapshots[self.args.snapshot - 1].num_rel
                ent_embeddings = torch.cat([old_ent_embeddings[:old_ent_len], new_ent_embeddings[old_ent_len:]])
                rel_embeddings = torch.cat([old_rel_embeddings[:old_rel_len], new_rel_embeddings[old_rel_len:]])
            else:
                ent_embeddings = new_ent_embeddings
                rel_embeddings = new_rel_embeddings
            return ent_embeddings, rel_embeddings

class TransE(DLKGE):
    def __init__(self, args, kg) -> None:
        super(TransE, self).__init__(args, kg)
        self.huber_loss = torch.nn.HuberLoss(reduction='sum')

    def get_dtd_temperature(self, head, relation, tail):
        """
        核心逻辑：计算表征波动率并映射为动态温度
        """
        with torch.no_grad():
            old_ent = getattr(self, 'old_data_ent_embeddings_weight')
            old_rel = getattr(self, 'old_data_rel_embeddings_weight')
            
            # 历史得分 S_hist
            old_h = old_ent[head]
            old_r = old_rel[relation]
            old_t = old_ent[tail]
            score_old = torch.norm(old_h + old_r - old_t, p=1, dim=1)
            
            # 当前得分 f_Mi
            new_h = self.ent_embeddings.weight[head]
            new_r = self.rel_embeddings.weight[relation]
            new_t = self.ent_embeddings.weight[tail]
            score_new = torch.norm(new_h + new_r - new_t, p=1, dim=1)
            
            # 波动率 Delta = |f_Mi - S_hist|
            volatility = torch.abs(score_new - score_old)
            
            # 更新 HMB 中的波动率记录供剔除策略参考
            for i, (h_idx, r_idx, t_idx) in enumerate(zip(head, relation, tail)):
                self.history_scores[(h_idx.item(), r_idx.item(), t_idx.item())] = volatility[i].item()
            
            # 归一化并映射到 [T_min, T_max] 区间，例如 [0.5, 2.0]
            v_norm = (volatility - volatility.min()) / (volatility.max() - volatility.min() + 1e-6)
            temperature = 0.5 + 1.5 * v_norm
            return temperature

    def get_dtd_score_distill_loss(self):
        """
        DTD 蒸馏损失实现：带温度调节的三元组粒度蒸馏
        """
        if self.args.snapshot == 0:
            return 0.0
            
        triples = self.old_triples_weights
        triples_tensor = torch.LongTensor(triples).to(self.args.device)
        head, relation, tail = triples_tensor[:, 0], triples_tensor[:, 1], triples_tensor[:, 2]
        
        # 获取自适应温度
        temps = self.get_dtd_temperature(head, relation, tail)
        
        # 计算当前得分与历史得分的对齐
        old_ent = getattr(self, 'old_data_ent_embeddings_weight')
        old_rel = getattr(self, 'old_data_rel_embeddings_weight')
        
        with torch.no_grad():
            old_score = torch.norm(old_ent[head] + old_rel[relation] - old_ent[tail], p=1, dim=1)
            # 通过温度调节分布
            target_dist = F.softmax(old_score / temps, dim=0)
            
        new_score = torch.norm(self.ent_embeddings.weight[head] + self.rel_embeddings.weight[relation] - self.ent_embeddings.weight[tail], p=1, dim=1)
        current_dist = F.log_softmax(new_score / temps, dim=0)
        
        # 使用 KL 散度进行分布对齐
        return F.kl_div(current_dist, target_dist, reduction='batchmean') * (temps.mean()**2)

    def get_structure_distill_loss(self):
        if self.args.snapshot == 0:
            return 0.0
        triples = self.old_triples_weights
        h = torch.LongTensor([x[0] for x in triples]).to(self.args.device)
        t = torch.LongTensor([x[2] for x in triples]).to(self.args.device)
        
        old_ent_embeddings = self.old_data_ent_embeddings_weight
        old_h, old_t = old_ent_embeddings[h], old_ent_embeddings[t]
        new_h, new_t = self.ent_embeddings.weight[h], self.ent_embeddings.weight[t]
        
        # 结构一致性：余弦相似度对齐
        loss = self.huber_loss(F.cosine_similarity(old_h, old_t), F.cosine_similarity(new_h, new_t))
        # 范数对齐
        old_norm = torch.norm(old_h, dim=1) / (torch.norm(old_t, dim=1) + 1e-6)
        new_norm = torch.norm(new_h, dim=1) / (torch.norm(new_t, dim=1) + 1e-6)
        loss += self.huber_loss(old_norm, new_norm)
        return loss

    def loss(self, head, relation, tail, label, entity_mask=None, relation_mask=None, entity_mask_weight=None):
        # 1. 计算基础 TransE 损失
        transE_loss = self.new_loss(head, relation, tail, label)
        total_loss = transE_loss
        
        if self.args.snapshot > 0:
            # 2. DTD 动态温度分数蒸馏损失
            if self.args.using_score_distill:
                dtd_loss = self.get_dtd_score_distill_loss()
                total_loss += dtd_loss * self.args.score_distill_weight
            
            # 3. 结构蒸馏损失
            if self.args.using_structure_distill:
                struct_loss = self.get_structure_distill_loss()
                total_loss += struct_loss * self.args.structure_distill_weight
        
        return total_loss