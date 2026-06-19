import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
import functools

# ── 초기화 ───────────────────────────────────────────────────────────────────
torch.distributed.init_process_group(backend="nccl")
local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
torch.cuda.set_device(local_rank)

# ── 모델 로드 (CPU에서 시작) ──────────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-hf",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

# ── Mixed Precision 정책 ──────────────────────────────────────────────────────
bf16_policy = MixedPrecision(
    param_dtype=torch.bfloat16,      # 파라미터 정밀도
    reduce_dtype=torch.bfloat16,     # 그래디언트 reduce 정밀도
    buffer_dtype=torch.bfloat16,     # 버퍼 정밀도
)

# ── Transformer 레이어 자동 래핑 ──────────────────────────────────────────────
auto_wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={LlamaDecoderLayer},
)

# ── FSDP 적용 ────────────────────────────────────────────────────────────────
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    mixed_precision=bf16_policy,
    auto_wrap_policy=auto_wrap_policy,
    device_id=local_rank,
    use_orig_params=True,   # HuggingFace Trainer 호환을 위해 True 권장
)
