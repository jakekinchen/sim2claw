import hashlib
from pathlib import Path
from shutil import which

import numpy as np
import pytest

from sim2claw.offline_spiking_native import _SOURCE, spiking_native


@pytest.fixture(scope="module")
def native_factory():
    compiler = which("cc")
    if compiler is None:
        pytest.skip("the optional host C runtime requires cc")
    build_info = {}
    with spiking_native(build_info=build_info) as factory:
        assert build_info["compiler"] == compiler
        assert build_info["compiler_version"]
        assert "-ffp-contract=off" in build_info["compiler_flags"]
        assert build_info["source_sha256"] == hashlib.sha256(_SOURCE.encode()).hexdigest()
        yield factory


def test_spiking_kernel_threshold_reset_and_previous_spike_recurrence(native_factory):
    input_weights = np.array([[1], [0]], dtype=np.float32)
    recurrent_weights = np.array([[0, 2], [1.25, 0]], dtype=np.float32)
    readout_weights = np.array([[2, -3], [0.5, 1.25]], dtype=np.float32)

    def new_episode():
        return native_factory(
            input_weights,
            recurrent_weights,
            readout_weights,
            alpha=0.5,
            beta=0.5,
            threshold=1,
        )

    step = new_episode()
    trace = [step(np.array([value], dtype=np.float32)) for value in (1, 0.5, 0.125, 0, 0)]
    np.testing.assert_array_equal(
        [spikes for _, spikes in trace], [[0, 0], [1, 0], [0, 1], [1, 0], [1, 1]]
    )
    np.testing.assert_array_equal(
        [action for action, _ in trace], [[0, 0], [2, 0.5], [-3, 1.25], [2, 0.5], [-1, 1.75]]
    )
    fresh_action, fresh_spikes = new_episode()(np.array([0], dtype=np.float32))
    np.testing.assert_array_equal(fresh_action, [0, 0])
    np.testing.assert_array_equal(fresh_spikes, [0, 0])


def test_spiking_kernel_checks_input_dimensions_before_ffi(native_factory):
    weights = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="weight dimensions"):
        native_factory(weights, weights[:, :1], weights, alpha=0.5, beta=0.5, threshold=1)
    step = native_factory(weights, weights, weights, alpha=0.5, beta=0.5, threshold=1)
    with pytest.raises(ValueError, match="input must have shape"):
        step(np.zeros((2, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="finite values"):
        step(np.array([0, np.nan], dtype=np.float32))


def test_missing_native_compiler_has_explicit_error(monkeypatch):
    monkeypatch.setenv("PATH", str(Path("/nonexistent")))
    with pytest.raises(RuntimeError, match="requires a C99 compiler named cc"):
        with spiking_native():
            pytest.fail("missing compiler should fail before entering the context")
