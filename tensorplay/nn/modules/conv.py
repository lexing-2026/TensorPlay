import math
from typing import Optional

from ..parameter import Parameter, UninitializedParameter, is_lazy
from ..parameter import is_lazy as _is_lazy_param
from .lazy import LazyModuleMixin
from .. import functional as F
from .. import init
from .module import Module
from .utils import _single, _pair, _triple
import tensorplay as tp


__all__ = [
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "DepthwiseConv2d",
    "LazyConv1d",
    "LazyConv2d",
    "LazyConv3d",
    "LazyConvTranspose1d",
    "LazyConvTranspose2d",
    "LazyConvTranspose3d",
]


class _ConvNd(Module):

    __constants__ = ['stride', 'padding', 'dilation', 'groups',
                     'padding_mode', 'output_padding', 'in_channels',
                     'out_channels', 'kernel_size']
    __annotations__ = {'bias': Optional[tp.Tensor], 'weight': tp.Tensor}

    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 padding, dilation, transposed, output_padding,
                 groups, bias, padding_mode, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
            
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.transposed = transposed
        self.output_padding = output_padding
        self.groups = groups
        self.padding_mode = padding_mode
        self._reversed_padding_repeated_twice = None
        
        if isinstance(self.padding[0], str):
            if self.transposed:
                raise ValueError("String padding not supported for Transposed Conv")
            
            if self.padding[0] == 'valid':
                self.padding = tuple(0 for _ in self.padding)
            elif self.padding[0] == 'same':
                if any(s != 1 for s in self.stride):
                    raise ValueError("padding='same' is not supported for strided convolutions")
                
                total_padding = []
                is_asymmetric = False
                for d in range(len(self.kernel_size)):
                    k = self.kernel_size[d]
                    dil = self.dilation[d]
                    total_pad = dil * (k - 1)
                    left_pad = total_pad // 2
                    right_pad = total_pad - left_pad
                    total_padding.append((left_pad, right_pad))
                    if left_pad != right_pad:
                        is_asymmetric = True
                
                if is_asymmetric:
                    if len(self.kernel_size) == 2 and self.padding_mode == 'zeros':
                        # Optimized path for Conv2d: pass asymmetric padding directly to kernel
                        # total_padding is [(top, bottom), (left, right)]
                        # We want (top, bottom, left, right)
                        flat_padding = []
                        for pads in total_padding:
                            flat_padding.extend(pads)
                        self.padding = tuple(flat_padding)
                    else:
                        # F.pad expects (last_dim_left, last_dim_right, 2nd_last_left, ...)
                        pad_arg = []
                        for pads in reversed(total_padding):
                            pad_arg.extend(pads)
                        self._reversed_padding_repeated_twice = tuple(pad_arg)
                        self.padding = tuple(0 for _ in self.padding)
                else:
                    self.padding = tuple(p[0] for p in total_padding)
            else:
                raise ValueError("Invalid padding string: {}. Only 'valid' and 'same' are supported.".format(self.padding[0]))

        if self.padding_mode not in ('zeros', 'reflect', 'replicate', 'circular'):
            raise ValueError(
                "padding_mode must be one of zeros/reflect/replicate/circular "
                f"(got '{self.padding_mode}')")
        if self.transposed and self.padding_mode != 'zeros':
            raise ValueError('Only "zeros" padding mode is supported for ConvTranspose')
        if self.padding_mode != 'zeros':
            # run the convolution itself unpadded.  The asymmetric-'same'
            # branch above may already have built the reversed padding list.
            if self._reversed_padding_repeated_twice is None:
                self._reversed_padding_repeated_twice = tuple(
                    x for p in reversed(self.padding) for x in (p, p))
            self.padding = tuple(0 for _ in self.padding)

        if transposed:
            self.weight = Parameter(tp.empty((in_channels, out_channels // groups, *kernel_size), **factory_kwargs))
        else:
            self.weight = Parameter(tp.empty((out_channels, in_channels // groups, *kernel_size), **factory_kwargs))
            
        if bias:
            self.bias = Parameter(tp.empty((out_channels,), **factory_kwargs))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()
        
    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                init.uniform_(self.bias, -bound, bound)
        
    def extra_repr(self):
        s = ('{in_channels}, {out_channels}, kernel_size={kernel_size}'
             ', stride={stride}')
        if self.padding != (0,) * len(self.padding):
            s += ', padding={padding}'
        if self.dilation != (1,) * len(self.dilation):
            s += ', dilation={dilation}'
        if self.output_padding != (0,) * len(self.output_padding):
            s += ', output_padding={output_padding}'
        if self.groups != 1:
            s += ', groups={groups}'
        if self.bias is None:
            s += ', bias=False'
        if self.padding_mode != 'zeros':
            s += ', padding_mode={padding_mode}'
        return s.format(**self.__dict__)

    def _output_padding(self, input, output_size, stride, padding, kernel_size, dilation):
        if output_size is None:
            return self.output_padding

        k = input.dim() - 2
        if len(output_size) == k + 2:
            output_size = output_size[2:]
        if len(output_size) != k:
            raise ValueError(
                "output_size must have {} or {} elements (got {})"
                .format(k, k + 2, len(output_size)))

        min_sizes = []
        max_sizes = []
        for d in range(k):
            dim_size = ((input.size(d + 2) - 1) * stride[d] -
                        2 * padding[d] +
                        dilation[d] * (kernel_size[d] - 1) + 1)
            min_sizes.append(dim_size)
            max_sizes.append(min_sizes[d] + stride[d] - 1)

        for i in range(len(output_size)):
            size = output_size[i]
            min_size = min_sizes[i]
            max_size = max_sizes[i]
            if size < min_size or size > max_size:
                raise ValueError(
                    "requested an output size of {}, but valid sizes range "
                    "from {} to {} (for an input of {})".format(
                        output_size, min_sizes, max_sizes, input.size()[2:]))

        res = []
        for d in range(k):
            res.append(output_size[d] - min_sizes[d])

        return tuple(res)

class Conv1d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = _single(padding)
        dilation = _single(dilation)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            False, _single(0), groups, bias, padding_mode, **factory_kwargs)
        
    def forward(self, input):
        if self.padding_mode != 'zeros':
            input = F.pad(input, list(self._reversed_padding_repeated_twice), mode=self.padding_mode)
        elif self._reversed_padding_repeated_twice is not None:
            input = F.pad(input, list(self._reversed_padding_repeated_twice))
        return F.conv1d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

class Conv2d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            False, _pair(0), groups, bias, padding_mode, **factory_kwargs)
        
    def forward(self, input):
        if self.padding_mode != 'zeros':
            input = F.pad(input, list(self._reversed_padding_repeated_twice), mode=self.padding_mode)
        elif self._reversed_padding_repeated_twice is not None:
            input = F.pad(input, list(self._reversed_padding_repeated_twice))
        return F.conv2d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

class Conv3d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _triple(kernel_size)
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            False, _triple(0), groups, bias, padding_mode, **factory_kwargs)
        
    def forward(self, input):
        if self.padding_mode != 'zeros':
            input = F.pad(input, list(self._reversed_padding_repeated_twice), mode=self.padding_mode)
        elif self._reversed_padding_repeated_twice is not None:
            input = F.pad(input, list(self._reversed_padding_repeated_twice))
        return F.conv3d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

class ConvTranspose1d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, output_padding=0, groups=1, bias=True,
                 dilation=1, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = _single(padding)
        dilation = _single(dilation)
        output_padding = _single(output_padding)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            True, output_padding, groups, bias, padding_mode, **factory_kwargs)

    def forward(self, input, output_size=None):
        output_padding = self._output_padding(
            input, output_size, self.stride, self.padding, self.kernel_size, self.dilation)

        return F.conv_transpose1d(input, self.weight, self.bias, self.stride, self.padding,
                                  output_padding, self.groups, self.dilation)

class ConvTranspose2d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, output_padding=0, groups=1, bias=True,
                 dilation=1, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        output_padding = _pair(output_padding)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            True, output_padding, groups, bias, padding_mode, **factory_kwargs)
        
    def forward(self, input, output_size=None):
        output_padding = self._output_padding(
            input, output_size, self.stride, self.padding, self.kernel_size, self.dilation)

        return F.conv_transpose2d(input, self.weight, self.bias, self.stride, self.padding, output_padding, self.groups, self.dilation)

class DepthwiseConv2d(Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        if out_channels % in_channels != 0:
            raise ValueError("out_channels must be divisible by in_channels for DepthwiseConv2d")
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups=in_channels, bias=bias, padding_mode=padding_mode, **factory_kwargs)

class ConvTranspose3d(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, output_padding=0, groups=1, bias=True,
                 dilation=1, padding_mode='zeros', device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        kernel_size = _triple(kernel_size)
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)
        output_padding = _triple(output_padding)
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            True, output_padding, groups, bias, padding_mode, **factory_kwargs)
        
    def forward(self, input, output_size=None):
        output_padding = self._output_padding(
            input, output_size, self.stride, self.padding, self.kernel_size, self.dilation)

        return F.conv_transpose3d(input, self.weight, self.bias, self.stride, self.padding, output_padding, self.groups, self.dilation)


class _LazyConvXdMixin(LazyModuleMixin):
    r"""
    created on the first forward pass from the input's channel dimension.
    """
    cls_to_become = None

    def __init__(self, in_channels=0, out_channels=0, bias=True,
                 device=None, dtype=None, **kwargs):
        # ``kwargs`` carries the concrete ``Conv*.``__init__ arguments verbatim
        # (kernel_size/stride/padding/...).  Routing through keywords avoids
        # the positional mismatch between _ConvNd's transposed/output_padding
        # slots and the public Conv classes' parameter order.
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__(in_channels, out_channels, bias=bias,
                         **kwargs, **factory_kwargs)
        if bias:
            self.bias = UninitializedParameter(**factory_kwargs)
        self.weight = UninitializedParameter(**factory_kwargs)
        self.out_channels = out_channels

    def reset_parameters(self):
        if not any(_is_lazy_param(p) for p in self.parameters()) and self.in_channels != 0:
            super().reset_parameters()

    def _get_in_channels(self, input):
        """Read the channel count from a batched or unbatched input."""
        spatial_dims = len(self.kernel_size)
        no_batch = spatial_dims + 1
        with_batch = no_batch + 1
        if input.dim() not in (no_batch, with_batch):
            raise RuntimeError(
                f"Expected {no_batch}D (unbatched) or {with_batch}D (batched) "
                f"input to {self.__class__.__name__}, but got input of size: "
                f"{tuple(input.shape)}"
            )
        return input.shape[1] if input.dim() == with_batch else input.shape[0]

    def initialize_parameters(self, input, *args, **kwargs) -> None:  # type: ignore[override]
        # The hook runs before the first forward only; a second call would
        # replace freshly trained weights.
        if not self.has_uninitialized_params():
            return
        self.in_channels = self._get_in_channels(input)
        if self.in_channels % self.groups != 0:
            raise ValueError("in_channels must be divisible by groups")
        if self.transposed:
            shape = (
                self.in_channels,
                self.out_channels // self.groups,
                *self.kernel_size,
            )
        else:
            shape = (
                self.out_channels,
                self.in_channels // self.groups,
                *self.kernel_size,
            )
        self.weight.materialize(shape)
        if self.bias is not None:
            self.bias.materialize((self.out_channels,))
        self.reset_parameters()


class LazyConv1d(_LazyConvXdMixin, Conv1d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_single(kernel_size), stride=_single(stride),
            padding=_single(padding), dilation=_single(dilation),
            groups=groups, padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = Conv1d


class LazyConv2d(_LazyConvXdMixin, Conv2d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_pair(kernel_size), stride=_pair(stride),
            padding=_pair(padding), dilation=_pair(dilation),
            groups=groups, padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = Conv2d


class LazyConv3d(_LazyConvXdMixin, Conv3d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode='zeros',
                 device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_triple(kernel_size), stride=_triple(stride),
            padding=_triple(padding), dilation=_triple(dilation),
            groups=groups, padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = Conv3d


class LazyConvTranspose1d(_LazyConvXdMixin, ConvTranspose1d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1,
                 padding_mode='zeros', device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_single(kernel_size), stride=_single(stride),
            padding=_single(padding), output_padding=_single(output_padding),
            groups=groups, dilation=_single(dilation),
            padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = ConvTranspose1d


class LazyConvTranspose2d(_LazyConvXdMixin, ConvTranspose2d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1,
                 padding_mode='zeros', device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_pair(kernel_size), stride=_pair(stride),
            padding=_pair(padding), output_padding=_pair(output_padding),
            groups=groups, dilation=_pair(dilation),
            padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = ConvTranspose2d


class LazyConvTranspose3d(_LazyConvXdMixin, ConvTranspose3d):
    def __init__(self, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1,
                 padding_mode='zeros', device=None, dtype=None):
        super().__init__(
            0, out_channels, bias=bias,
            kernel_size=_triple(kernel_size), stride=_triple(stride),
            padding=_triple(padding), output_padding=_triple(output_padding),
            groups=groups, dilation=_triple(dilation),
            padding_mode=padding_mode,
            device=device, dtype=dtype)

    cls_to_become = ConvTranspose3d
