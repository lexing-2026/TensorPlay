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

__all__ = [
    "DataParallel",
    "DistributedDataParallel",
    "VocabParallelHead",
    "vocab_parallel_cross_entropy",
]
