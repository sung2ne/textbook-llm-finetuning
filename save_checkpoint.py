import os
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

def save_checkpoint(model: FSDP, optimizer, step: int, output_dir: str):
    """FSDP 모델 체크포인트를 저장합니다."""
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        state_dict = model.state_dict()

    if torch.distributed.get_rank() == 0:
        checkpoint = {
            "step": step,
            "model_state_dict": state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
        }
        path = os.path.join(output_dir, f"checkpoint_step{step}.pt")
        torch.save(checkpoint, path)
        print(f"체크포인트 저장: {path}")

    torch.distributed.barrier()  # 모든 rank가 완료될 때까지 대기
