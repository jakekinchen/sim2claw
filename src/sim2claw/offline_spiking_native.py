"""Host-only C99 execution of the experimental SO-101 spiking controller."""

from __future__ import annotations

import ctypes
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np


_SOURCE = """\
#include <math.h>
#include <stddef.h>

static size_t active_spikes(const float *spikes, size_t count, size_t *active) {
    size_t length = 0;
    for (size_t i = 0; i < count; ++i) {
        if (spikes[i] != 0.0f) {
            active[length++] = i;
        }
    }
    return length;
}

static float sum_active(const float *weights, const size_t *active, size_t count) {
    float sum = 0.0f;
    for (size_t j = 0; j < count; ++j) {
        sum += weights[active[j]];
    }
    return sum;
}

int spiking_step(
    size_t feature_count, size_t hidden_count, size_t action_count,
    const float *input_weights, const float *recurrent_weights,
    const float *readout_weights, float alpha, float beta, float threshold,
    const float *features, float *current, float *voltage, float *spikes,
    size_t *active, float *readout
) {
    const size_t previous_count = active_spikes(spikes, hidden_count, active);
    for (size_t i = 0; i < hidden_count; ++i) {
        const float *input_row = input_weights + i * feature_count;
        float input_drive = 0.0f;
        for (size_t j = 0; j < feature_count; ++j) {
            input_drive += input_row[j] * features[j];
        }
        const float recurrent_drive = sum_active(
            recurrent_weights + i * hidden_count, active, previous_count
        );
        const float next_current = alpha * current[i] + (input_drive + recurrent_drive);
        const float next_voltage = beta * voltage[i] + next_current;
        if (!isfinite(next_current) || !isfinite(next_voltage)) {
            return 0;
        }
        const int fired = next_voltage > threshold;
        current[i] = next_current;
        voltage[i] = fired ? 0.0f : next_voltage;
        spikes[i] = fired ? 1.0f : 0.0f;
    }

    const size_t current_count = active_spikes(spikes, hidden_count, active);
    for (size_t i = 0; i < action_count; ++i) {
        readout[i] = sum_active(readout_weights + i * hidden_count, active, current_count);
        if (!isfinite(readout[i])) {
            return 0;
        }
    }
    return 1;
}
"""


NativeSpikingStep = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class NativeSpikingFactory(Protocol):
    def __call__(
        self,
        input_weights: np.ndarray,
        recurrent_weights: np.ndarray,
        readout_weights: np.ndarray,
        *,
        alpha: float,
        beta: float,
        threshold: float,
    ) -> NativeSpikingStep: ...


@contextmanager
def spiking_native(
    *, build_info: dict[str, str | list[str]] | None = None
) -> Iterator[NativeSpikingFactory]:
    """Compile the kernel once and create independent zeroed runtimes per episode."""
    compiler = shutil.which("cc")
    if compiler is None:
        raise RuntimeError("host spiking runtime requires a C99 compiler named cc")

    with tempfile.TemporaryDirectory(prefix="sim2claw-spiking-") as temporary:
        directory = Path(temporary)
        source = directory / "spiking.c"
        source_bytes = _SOURCE.encode("utf-8")
        source.write_bytes(source_bytes)
        mac = sys.platform == "darwin"
        library_path = directory / ("spiking.dylib" if mac else "spiking.so")
        compiler_flags = [
            "-std=c99",
            "-O2",
            "-ffp-contract=off",
            "-fPIC",
            "-dynamiclib" if mac else "-shared",
        ]
        command = [compiler, *compiler_flags, str(source), "-o", str(library_path)]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"host spiking runtime compilation failed: {completed.stderr.strip()}"
            )

        library = ctypes.CDLL(str(library_path))
        kernel = library.spiking_step
        flags = ("C_CONTIGUOUS", "ALIGNED")
        float_vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=flags)
        float_matrix = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=flags)
        index_vector = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags=flags)
        kernel.argtypes = (
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            float_matrix, float_matrix, float_matrix,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            float_vector, float_vector, float_vector, float_vector,
            index_vector, float_vector,
        )
        kernel.restype = ctypes.c_int
        if build_info is not None:
            version = subprocess.run(
                [compiler, "--version"], capture_output=True, text=True, check=False
            )
            if version.returncode != 0 or not version.stdout.strip():
                raise RuntimeError(
                    f"could not identify host C compiler: {version.stderr.strip()}"
                )
            build_info.update(
                compiler=compiler,
                compiler_version=version.stdout.strip(),
                compiler_flags=compiler_flags,
                source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            )

        def new_episode(
            input_weights: np.ndarray,
            recurrent_weights: np.ndarray,
            readout_weights: np.ndarray,
            *,
            alpha: float,
            beta: float,
            threshold: float,
        ) -> NativeSpikingStep:
            weights = tuple(
                np.array(matrix, dtype=np.float32, order="C", copy=True)
                for matrix in (input_weights, recurrent_weights, readout_weights)
            )
            input_matrix, recurrent_matrix, readout_matrix = weights
            if any(
                matrix.ndim != 2 or not np.isfinite(matrix).all()
                for matrix in weights
            ):
                raise ValueError("spiking weights must be finite matrices")
            hidden_count, feature_count = input_matrix.shape
            action_count = readout_matrix.shape[0]
            if (
                min(hidden_count, feature_count, action_count) == 0
                or recurrent_matrix.shape != (hidden_count, hidden_count)
                or readout_matrix.shape[1] != hidden_count
            ):
                raise ValueError("spiking weight dimensions disagree")
            if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 1.0):
                raise ValueError("spiking current and voltage decays must be within [0, 1]")
            if not (
                math.isfinite(threshold) and 0.0 <= threshold <= np.finfo(np.float32).max
            ):
                raise ValueError("spiking threshold must be finite, nonnegative and fit float32")

            current = np.zeros(hidden_count, dtype=np.float32)
            voltage = np.zeros_like(current)
            spikes = np.zeros_like(current)
            active = np.empty(hidden_count, dtype=np.uintp)
            failed = False

            def step(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                nonlocal failed
                if failed:
                    raise RuntimeError("spiking episode state is invalid after numerical overflow")
                if np.shape(features) != (feature_count,):
                    raise ValueError(f"spiking input must have shape ({feature_count},)")
                x = np.require(features, dtype=np.float32, requirements=["C", "A"])
                if not np.isfinite(x).all():
                    raise ValueError("spiking input must contain only finite values")
                readout = np.empty(action_count, dtype=np.float32)
                ok = kernel(
                    feature_count, hidden_count, action_count,
                    input_matrix, recurrent_matrix, readout_matrix,
                    alpha, beta, threshold, x, current, voltage, spikes, active, readout,
                )
                if not ok:
                    failed = True
                    raise RuntimeError("host spiking runtime produced nonfinite state or readout")
                return readout, spikes.copy()

            return step

        yield new_episode
