from tensorplay.nn.parallel.data_parallel import (
    DataParallel,
    data_parallel,
    gather,
    parallel_apply,
    scatter,
)
import tensorplay.distributed as _distributed

if _distributed.is_available():
    from tensorplay.nn.parallel.distributed import DistributedDataParallel
else:
    DistributedDataParallel = None

from tensorplay.nn.parallel.vocab_parallel import (
    VocabParallelHead,
    vocab_parallel_cross_entropy,
)
from tensorplay.nn.parallel.tensor_parallel import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    apply_tensor_parallel,
    tp_sharded_parameter_names,
)

__all__ = [
    "ColumnParallelLinear",
    "DataParallel",
    "DistributedDataParallel",
    "QKVParallelLinear",
    "RowParallelLinear",
    "VocabParallelEmbedding",
    "VocabParallelHead",
    "apply_tensor_parallel",
    "tp_sharded_parameter_names",
    "vocab_parallel_cross_entropy",
]
