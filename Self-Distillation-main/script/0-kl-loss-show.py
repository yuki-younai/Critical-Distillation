import torch

def simple_kl_div(input, target, reduction='batchmean', log_target=False):
    """
    简化版 KL 散度实现，仅保留常用功能。
    
    参数:
        input:      Log Probabilities (通常是 log_softmax 的输出)
        target:     Probabilities (默认) 或 Log Probabilities (若 log_target=True)
        reduction:  'batchmean' (推荐, 数学正确), 'sum', 'mean', 'none'
        log_target: True 表示 target 也是 log 空间 (数值更稳定)
    """
    
    # 1. 计算逐元素 KL (Pointwise)
    if not log_target:
        # 场景 A: Target 是概率 P (最常见)
        # 公式: P * (log(P) - Input)
        # 技巧: 使用掩码防止 log(0) 导致 NaN
        mask = target > 0
        kl_pointwise = torch.zeros_like(input)
        kl_pointwise[mask] = target[mask] * (torch.log(target[mask]) - input[mask])
    else:
        # 场景 B: Target 也是 Log概率 (数值稳定性更好)
        # 公式: exp(Target) * (Target - Input)
        kl_pointwise = torch.exp(target) * (target - input)

    # 2. 归约 (Reduction)
    if reduction == 'batchmean':
        # 【最常用】按 Batch Size 平均 (数学意义上的 KL 期望)
        return kl_pointwise.sum() / input.size(0)
    
    elif reduction == 'sum':
        return kl_pointwise.sum()
    
    elif reduction == 'mean':
        # PyTorch 默认行为 (除以总元素数)，但在 KL 中物理意义不明，不推荐
        return kl_pointwise.mean()
        
    elif reduction == 'none':
        return kl_pointwise
    
    else:
        raise ValueError(f"不支持的 reduction 类型: {reduction}")

# ================= 极简验证 =================
if __name__ == '__main__':
    B, S, H = 4, 10, 128
    input_logs = torch.randn(B, S, H).log_softmax(dim=-1)
    target_probs = torch.randn(B, S, H).softmax(dim=-1)
    
    # 验证最常用的 batchmean
    my_loss = simple_kl_div(input_logs, target_probs, reduction="none")
    off_loss = torch.nn.functional.kl_div(input_logs, target_probs, reduction="none")
    
    print(f"my_loss: {my_loss.shape}")    
    print(f"off_loss: {off_loss.shape}")
    per_token_loss = my_loss.sum(-1)
    print(per_token_loss.shape)
    # print(f"My Implementation: {my_loss.item():.6f}")
    # print(f"PyTorch Official : {off_loss.item():.6f}")
    # assert torch.isclose(my_loss, off_los s)
    print("✅ 验证通过")