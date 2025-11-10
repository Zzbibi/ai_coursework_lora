from typing import Optional

import torch


def randomk(logits: torch.Tensor, k: Optional[int] = None):

    batch_size, seq_len, vocab_size = logits.shape

    # 生成随机索引 [batch, seq_len, k]
    indices = torch.randint(0, vocab_size, (batch_size, seq_len, k), dtype=torch.long, device=logits.device)

    indices_expanded = indices.unsqueeze(-1).to(logits.device)

    values = torch.gather(logits.unsqueeze(2).expand(-1, -1, k, -1), dim=3, index=indices_expanded)

    values = values.squeeze(-1)

    return values, indices