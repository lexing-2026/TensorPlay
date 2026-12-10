"""Shape dynamism tracking over a batch of example inputs."""

import tensorplay as tp
from tensorplay.graph.experimental._dynamism import track_dynamism_across_examples


def _examples(count, build):
    return [build(index) for index in range(1, count + 1)]


def test_dynamic_tensor():
    examples = _examples(
        5,
        lambda index: {
            "x": index,
            "y": tp.ones(index, 1),
            "z": {0: tp.ones(index)},
        },
    )

    assert track_dynamism_across_examples(examples) == {
        "x": {"L['x']": (True,)},
        "y": {"L['y']": (True, False)},
        "z": {"L['z'][0]": (True,)},
    }


def test_dynamic_tensor_deeply_nested():
    examples = _examples(
        5,
        lambda index: {"z": {"z": {"z": {"z": {0: tp.ones(index)}}}}},
    )

    assert track_dynamism_across_examples(examples) == {
        "z": {"L['z']['z']['z']['z'][0]": (True,)},
    }


def test_mixed_dynamism():
    examples = _examples(
        5,
        lambda index: {
            "a": tp.ones(index, 2),
            "b": [tp.ones(index), index + 2],
            "c": {"d": 42},
        },
    )

    assert track_dynamism_across_examples(examples) == {
        "a": {"L['a']": (True, False)},
        "b": {"L['b'][0]": (True,), "L['b'][1]": (True,)},
        "c": {"L['c']['d']": (False,)},
    }


class _Inner(tp.nn.Module):
    def __init__(self, n_input, n_output):
        super().__init__()
        self.compress = tp.nn.Linear(n_input, n_output)
        self.x = n_input

    def forward(self, x):
        return self.compress(x) * self.x


class _Outer(tp.nn.Module):
    def __init__(self, n_input, n_output):
        super().__init__()
        self.n_input = n_input
        self.n_output = n_output
        self.y = _Inner(n_input, n_output)

    def forward(self, x):
        return self.y(x)


def test_nn_module():
    first, second = _Outer(3210, 30), _Outer(3211, 30)

    result = track_dynamism_across_examples([{"self": first}, {"self": second}])

    compress = "L['self']['_modules']['y']['_modules']['compress']"
    assert result == {
        "self": {
            f"{compress}['_parameters']['weight']": (False, True),
            f"{compress}['_parameters']['bias']": (False,),
            f"{compress}['bias']": (False,),
            f"{compress}['in_features']": (True,),
            f"{compress}['out_features']": (False,),
            f"{compress}['weight']": (False, True),
            "L['self']['_modules']['y']['x']": (True,),
            "L['self']['n_input']": (True,),
            "L['self']['n_output']": (False,),
        }
    }


def test_property_not_implemented():
    class _ModuleWithUnavailableProperty(tp.nn.Module):
        def __init__(self, x, y):
            super().__init__()
            self.linear = tp.nn.Linear(x, y)

        @property
        def not_implemented_property(self):
            raise NotImplementedError("This property is not implemented")

    result = track_dynamism_across_examples(
        [
            {"self": _ModuleWithUnavailableProperty(10, 10)},
            {"self": _ModuleWithUnavailableProperty(10, 10)},
        ]
    )

    linear = "L['self']['_modules']['linear']"
    assert result == {
        "self": {
            f"{linear}['_parameters']['weight']": (False, False),
            f"{linear}['_parameters']['bias']": (False,),
            f"{linear}['bias']": (False,),
            f"{linear}['in_features']": (False,),
            f"{linear}['out_features']": (False,),
            f"{linear}['weight']": (False, False),
        }
    }
