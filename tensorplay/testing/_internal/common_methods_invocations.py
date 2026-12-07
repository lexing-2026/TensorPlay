"""The operator database (``op_db``) for the op-parameterized suite.

Each entry is an :class:`~tensorplay.testing._internal.opinfo.core.OpInfo`
pairing a tensorplay operator with its closed-form NumPy reference, the
dtypes it supports, and an input generator.  Unary elementwise operators come
first; binary, comparison, bitwise and reduction families extend the list.

The definitions live in :mod:`tensorplay.testing._internal.opinfo.definitions`;
this module is the stable import point used by test modules, matching the
conventional ``op_db`` name.
"""

from tensorplay.testing._internal.opinfo import (
    get_binary_opinfo_list,
    get_opinfo_list,
    get_reduction_opinfo_list,
    get_unary_opinfo_list,
)

__all__ = ["op_db", "unary_ufuncs", "binary_ufuncs", "reductions"]

op_db = get_opinfo_list()
unary_ufuncs = get_unary_opinfo_list()
binary_ufuncs = get_binary_opinfo_list()
reductions = get_reduction_opinfo_list()
