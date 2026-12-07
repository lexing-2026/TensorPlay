"""Declarative operator database and sample-input generators.

The package separates:

* :mod:`.core` — the data model (:class:`OpInfo`, :class:`SampleInput`).
* :mod:`.utils` — sample-input generators and reference checking.
* :mod:`.refs` — NumPy reference implementations.
* :mod:`.definitions` — the registry built from the public operator surface.
"""

from tensorplay.testing._internal.opinfo.core import (
    BinaryUfuncInfo,
    DecorateInfo,
    ErrorInput,
    OpInfo,
    ReductionInfo,
    ReductionOpInfo,
    SampleInput,
    UnaryUfuncInfo,
)
from tensorplay.testing._internal.opinfo.definitions import (
    get_binary_opinfo_list,
    get_opinfo,
    get_opinfo_list,
    get_reduction_opinfo_list,
    get_unary_opinfo_list,
)
from tensorplay.testing._internal.opinfo.utils import (
    check_reference,
    rand_in,
    sample_inputs_binary_int,
    sample_inputs_elementwise_binary,
    sample_inputs_elementwise_unary,
    sample_inputs_reduction,
)

__all__ = [
    "OpInfo",
    "UnaryUfuncInfo",
    "BinaryUfuncInfo",
    "ReductionInfo",
    "ReductionOpInfo",
    "ErrorInput",
    "DecorateInfo",
    "SampleInput",
    "get_opinfo_list",
    "get_opinfo",
    "get_unary_opinfo_list",
    "get_binary_opinfo_list",
    "get_reduction_opinfo_list",
    "rand_in",
    "sample_inputs_elementwise_unary",
    "sample_inputs_elementwise_binary",
    "sample_inputs_binary_int",
    "sample_inputs_reduction",
    "check_reference",
]
