"""
诊断脚本：检查训练过程中的 labels 分布
用于诊断为什么模型总是输出相同内容
"""
import torch
import logging
from llava.constants import IGNORE_INDEX

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def analyze_labels(labels, input_ids, tokenizer, step=0, batch_idx=0):
    """
    分析 labels 的分布情况
    
    Args:
        labels: 标签张量 [batch_size, seq_len]
        input_ids: 输入 token IDs [batch_size, seq_len]
        tokenizer: tokenizer 对象
        step: 训练步数
        batch_idx: batch 索引
    """
    if labels is None:
        logger.warning(f"[Step {step}, Batch {batch_idx}] Labels is None!")
        return
    
    # 统计基本信息
    batch_size, seq_len = labels.shape
    total_tokens = batch_size * seq_len
    
    # 统计 IGNORE_INDEX 的数量
    ignore_mask = labels == IGNORE_INDEX
    num_ignored = ignore_mask.sum().item()
    num_valid = total_tokens - num_ignored
    
    # 计算有效 token 的比例
    valid_ratio = num_valid / total_tokens if total_tokens > 0 else 0.0
    
    logger.info(
        f"[Step {step}, Batch {batch_idx}] Labels 分析:\n"
        f"  - Batch size: {batch_size}, Seq len: {seq_len}\n"
        f"  - 总 token 数: {total_tokens}\n"
        f"  - IGNORE_INDEX 数量: {num_ignored} ({num_ignored/total_tokens*100:.2f}%)\n"
        f"  - 有效学习 token 数: {num_valid} ({valid_ratio*100:.2f}%)\n"
    )
    
    # 检查每个样本的有效 token 数量
    valid_tokens_per_sample = (~ignore_mask).sum(dim=1)
    logger.info(
        f"  - 每个样本的有效 token 数: min={valid_tokens_per_sample.min().item()}, "
        f"max={valid_tokens_per_sample.max().item()}, "
        f"mean={valid_tokens_per_sample.float().mean().item():.2f}"
    )
    
    # 检查是否有样本完全没有有效 token
    samples_with_no_valid = (valid_tokens_per_sample == 0).sum().item()
    if samples_with_no_valid > 0:
        logger.warning(
            f"  - ⚠️  有 {samples_with_no_valid} 个样本完全没有有效学习 token！"
        )
    
    # 检查有效 token 的分布位置（是否都在序列末尾）
    for i in range(min(3, batch_size)):  # 只检查前 3 个样本
        sample_labels = labels[i]
        sample_input_ids = input_ids[i]
        valid_positions = (~ignore_mask[i]).nonzero(as_tuple=True)[0]
        
        if len(valid_positions) > 0:
            valid_start = valid_positions[0].item()
            valid_end = valid_positions[-1].item()
            valid_text = tokenizer.decode(sample_input_ids[valid_start:valid_end+1], skip_special_tokens=False)
            logger.info(
                f"  - 样本 {i}: 有效 token 位置 [{valid_start}:{valid_end+1}], "
                f"长度={len(valid_positions)}, 文本片段: {valid_text[:100]}..."
            )
        else:
            logger.warning(f"  - 样本 {i}: 没有有效 token！")
    
    # 检查有效 token 的 token ID 分布（看是否都是相同的 token）
    if num_valid > 0:
        valid_labels = labels[~ignore_mask]
        unique_tokens = valid_labels.unique()
        logger.info(
            f"  - 有效 token 的唯一 ID 数量: {len(unique_tokens)}\n"
            f"  - 最常见的 10 个 token ID: {torch.bincount(valid_labels).topk(min(10, len(unique_tokens))).indices.tolist()}"
        )
        
        # 检查是否所有有效 token 都是同一个 ID
        if len(unique_tokens) == 1:
            logger.error(
                f"  - ❌ 严重问题：所有有效 token 都是同一个 ID ({unique_tokens[0].item()})！"
            )
        elif len(unique_tokens) < 10:
            logger.warning(
                f"  - ⚠️  警告：有效 token 的多样性很低，只有 {len(unique_tokens)} 个不同的 token ID"
            )


def analyze_loss_components(loss, labels, logits, step=0):
    """
    分析 loss 的组成部分
    """
    if loss is None:
        return
    
    # 计算每个位置的 loss（用于调试）
    ignore_mask = labels == IGNORE_INDEX
    valid_mask = ~ignore_mask
    
    if valid_mask.sum() > 0:
        # 计算每个有效位置的交叉熵
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_valid_mask = valid_mask[..., 1:].contiguous()
        
        # 只计算有效位置的 loss
        valid_logits = shift_logits[shift_valid_mask]
        valid_labels = shift_labels[shift_valid_mask]
        
        # 计算每个 token 的 loss
        per_token_loss = torch.nn.functional.cross_entropy(
            valid_logits.view(-1, valid_logits.size(-1)),
            valid_labels.view(-1),
            reduction='none'
        )
        
        logger.info(
            f"[Step {step}] Loss 分析:\n"
            f"  - 总 loss: {loss.item():.4f}\n"
            f"  - 有效 token 的平均 loss: {per_token_loss.mean().item():.4f}\n"
            f"  - 有效 token 的 loss 标准差: {per_token_loss.std().item():.4f}\n"
            f"  - 最小 loss: {per_token_loss.min().item():.4f}, 最大 loss: {per_token_loss.max().item():.4f}"
        )

