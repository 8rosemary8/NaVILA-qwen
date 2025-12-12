"""
诊断 Callback：检查训练过程中的 labels 分布
用于诊断为什么模型总是输出相同内容
"""
import logging
import torch
from transformers import TrainerCallback
from llava.constants import IGNORE_INDEX

logger = logging.getLogger(__name__)


class LabelDebugCallback(TrainerCallback):
    """诊断 labels 分布的 callback"""
    
    def __init__(self, log_steps=10, log_first_n_batches=3):
        """
        Args:
            log_steps: 每 N 步记录一次
            log_first_n_batches: 记录前 N 个 batch 的详细信息
        """
        self.log_steps = log_steps
        self.log_first_n_batches = log_first_n_batches
        self.batch_count = 0
        
    def on_step_end(self, args, state, control, model=None, **kwargs):
        """在每个训练步骤结束时调用"""
        # 只在特定步骤记录
        if state.global_step % self.log_steps != 0:
            return
        
        # 只在 rank 0 记录
        if args.local_rank != 0:
            return
        
        # 尝试从 kwargs 获取 inputs
        inputs = kwargs.get("inputs", {})
        if not inputs:
            # 如果 kwargs 中没有，尝试从其他位置获取
            # 注意：在某些情况下，inputs 可能不在 kwargs 中
            # 这种情况下我们跳过这次记录
            return
        
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")
        
        if labels is None or input_ids is None:
            # 不记录警告，因为某些步骤可能没有这些数据
            return
        
        # 获取 tokenizer
        tokenizer = None
        if hasattr(model, 'tokenizer'):
            tokenizer = model.tokenizer
        elif hasattr(model, 'module') and hasattr(model.module, 'tokenizer'):
            tokenizer = model.module.tokenizer
        
        # 分析 labels
        self._analyze_labels(labels, input_ids, state.global_step, tokenizer)
    
    def on_train_begin(self, args, state, control, **kwargs):
        """训练开始时调用"""
        if args.local_rank == 0:
            logger.info("=" * 80)
            logger.info("开始 Labels 诊断")
            logger.info(f"每 {self.log_steps} 步记录一次")
            logger.info("=" * 80)
    
    def _analyze_labels(self, labels, input_ids, step, tokenizer):
        """分析 labels 的分布"""
        if labels is None:
            return
        
        batch_size, seq_len = labels.shape
        total_tokens = batch_size * seq_len
        
        # 统计 IGNORE_INDEX 的数量
        ignore_mask = labels == IGNORE_INDEX
        num_ignored = ignore_mask.sum().item()
        num_valid = total_tokens - num_ignored
        valid_ratio = num_valid / total_tokens if total_tokens > 0 else 0.0
        
        # 检查每个样本的有效 token 数量
        valid_tokens_per_sample = (~ignore_mask).sum(dim=1)
        samples_with_no_valid = (valid_tokens_per_sample == 0).sum().item()
        
        logger.info(
            f"\n{'='*80}\n"
            f"[Step {step}] Labels 诊断报告\n"
            f"{'='*80}\n"
            f"Batch 信息:\n"
            f"  - Batch size: {batch_size}, Seq len: {seq_len}\n"
            f"  - 总 token 数: {total_tokens}\n"
            f"  - IGNORE_INDEX 数量: {num_ignored} ({num_ignored/total_tokens*100:.2f}%)\n"
            f"  - 有效学习 token 数: {num_valid} ({valid_ratio*100:.2f}%)\n"
            f"  - 每个样本的有效 token 数: min={valid_tokens_per_sample.min().item()}, "
            f"max={valid_tokens_per_sample.max().item()}, "
            f"mean={valid_tokens_per_sample.float().mean().item():.2f}\n"
        )
        
        if samples_with_no_valid > 0:
            logger.warning(f"  ⚠️  有 {samples_with_no_valid} 个样本完全没有有效学习 token！")
        
        if num_valid == 0:
            logger.error(f"  ❌ 严重问题：整个 batch 都没有有效学习 token！")
            return
        
        # 检查有效 token 的多样性
        valid_labels = labels[~ignore_mask]
        unique_tokens = valid_labels.unique()
        
        logger.info(
            f"有效 Token 多样性:\n"
            f"  - 唯一 token ID 数量: {len(unique_tokens)}\n"
        )
        
        if len(unique_tokens) == 1:
            logger.error(f"  ❌ 严重问题：所有有效 token 都是同一个 ID ({unique_tokens[0].item()})！")
        elif len(unique_tokens) < 10:
            logger.warning(f"  ⚠️  警告：有效 token 的多样性很低，只有 {len(unique_tokens)} 个不同的 token ID")
        
        # 检查前几个样本的详细信息
        if tokenizer is not None and self.batch_count < self.log_first_n_batches:
            logger.info(f"\n前 {min(3, batch_size)} 个样本的详细信息:")
            for i in range(min(3, batch_size)):
                sample_labels = labels[i]
                sample_input_ids = input_ids[i]
                valid_positions = (~ignore_mask[i]).nonzero(as_tuple=True)[0]
                
                if len(valid_positions) > 0:
                    valid_start = valid_positions[0].item()
                    valid_end = valid_positions[-1].item()
                    try:
                        valid_text = tokenizer.decode(
                            sample_input_ids[valid_start:valid_end+1], 
                            skip_special_tokens=False
                        )
                        logger.info(
                            f"  样本 {i}: 有效 token 位置 [{valid_start}:{valid_end+1}], "
                            f"长度={len(valid_positions)}, 文本: {valid_text[:150]}..."
                        )
                    except:
                        logger.info(
                            f"  样本 {i}: 有效 token 位置 [{valid_start}:{valid_end+1}], "
                            f"长度={len(valid_positions)}"
                        )
                else:
                    logger.warning(f"  样本 {i}: 没有有效 token！")
        
        self.batch_count += 1
        logger.info("=" * 80 + "\n")

