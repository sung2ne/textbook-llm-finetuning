"""instruction 마스킹 loss 계산 예시."""
import torch
from torch.nn import CrossEntropyLoss


def compute_masked_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """instruction 부분을 ignore_index로 마스킹한 loss 계산."""
    # labels에서 instruction 부분은 -100으로 설정 (무시)
    # logits: (batch, seq_len, vocab_size)
    # labels: (batch, seq_len) — instruction 부분은 -100
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    loss_fn = CrossEntropyLoss(ignore_index=ignore_index)
    loss = loss_fn(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    return loss
