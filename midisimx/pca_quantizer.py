"""Deterministic uniform scalar quantization for PCA-reduced MIDI embeddings.

``pca_quantizer`` is a self-contained module for the :mod:`midisimx` package.
It converts dense floating-point PCA embeddings (for example ``[N, 128]``
``float32`` arrays produced by the MIDISIMX pipeline) into compact integer
codes and back, using an independently calibrated uniform quantizer per
principal component.

The quantizer is fully deterministic: no randomness, no data-dependent
reordering, and round-half-to-even rounding.  Once fitted, ``encode`` and
``decode`` are pure functions of their inputs, which makes a fitted
quantizer safe to share across threads and processes.

Core features
-------------
- Per-component min/max calibration (:meth:`PCAQuantizer.fit`), streaming
  calibration over iterables (:meth:`PCAQuantizer.fit_batches`), incremental
  online calibration (:meth:`PCAQuantizer.partial_fit`) and one-call file
  calibration (:meth:`PCAQuantizer.fit_file`).
- Optional symmetric percentile clipping for robustness against outliers
  (``clip_percentile``).
- 1 to 16 bits per component: ``uint8`` codes up to 8 bits, ``uint16`` codes
  for 9-16 bits.
- Optional bit packing to sub-byte codes (:meth:`PCAQuantizer.pack`), e.g.
  4-bit 128-dimensional embeddings store in 64 bytes instead of 128.
- Chunked, memory-mapped file processing
  (:meth:`PCAQuantizer.encode_file`, :meth:`PCAQuantizer.decode_file`).
- Reconstruction quality metrics (MSE, RMSE, MAE, max error, cosine
  similarity, SQNR, R-squared) with optional per-dimension breakdown
  (:meth:`PCAQuantizer.evaluate`).
- Code usage analytics: per-dimension histograms, level utilization and
  information entropy (:meth:`PCAQuantizer.analyze_usage`).
- Code comparison helpers for nearest-neighbour style introspection
  (:meth:`PCAQuantizer.compare`, :meth:`PCAQuantizer.compare_codes`).
- Persistence: versioned ``.npz`` files (legacy ``MIDIPCAQuantizer`` files
  load transparently) plus JSON export for inspection
  (:meth:`PCAQuantizer.save_json`).
- A command line interface (see :func:`main`).

Quickstart
----------
>>> import numpy as np
>>> from pca_quantizer import PCAQuantizer
>>>
>>> embeddings = np.load("midisimx_embeddings.npy")       # [N, 128] float32
>>> quantizer = PCAQuantizer(dimensions=128, bits=8).fit(embeddings)
>>> codes = quantizer.encode(embeddings)                 # [N, 128] uint8
>>> reconstructed = quantizer.decode(codes)               # [N, 128] float32
>>> metrics = quantizer.evaluate(embeddings)
>>> quantizer.save("midisimx_quantizer.npz")

Large files are processed in bounded memory through memory maps::

    quantizer = PCAQuantizer().fit_file("embeddings.npy", batch_size=16384)
    quantizer.encode_file("embeddings.npy", "embeddings_codes.npy")
    quantizer.encode_file("embeddings.npy", "codes.npy", packed=True)   # 4-bit -> 64 B

Command line usage::

    python pca_quantizer.py fit data/*.npy -o quantizer.npz --bits 8 --clip 0.5
    python pca_quantizer.py encode -q quantizer.npz -i embeddings.npy --packed
    python pca_quantizer.py decode -q quantizer.npz -i embeddings_codes.npy --packed
    python pca_quantizer.py eval -q quantizer.npz -i embeddings.npy --json
    python pca_quantizer.py info quantizer.npz
    python pca_quantizer.py compare -q quantizer.npz -i embeddings.npy --index-a 0 --index-b 888

When installed inside the ``midisimx`` package the same commands run as
``python -m midisimx.pca_quantizer``.

Compatibility
-------------
``MIDIPCAQuantizer`` is kept as an alias of :class:`PCAQuantizer`, and
quantizer files saved by the original single-file script load
transparently.  The legacy constructor arguments ``dimensions``, ``bits``
and ``dtype`` keep their meaning; ``dtype`` is now restricted to
floating-point types so decoded values are never silently truncated.

Only ``numpy`` (1.17 or newer) is required.  PyTorch tensors (and other
objects exposing ``detach``/``numpy``) are accepted as inputs wherever
arrays are.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import operator
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

__all__ = ["PCAQuantizer", "MIDIPCAQuantizer", "main"]

__version__ = "2.0.0"

#: On-disk format version written by :meth:`PCAQuantizer.save`.
_FORMAT_VERSION = 2

#: Rows processed per chunk by default in the streaming file helpers.
_DEFAULT_BATCH_SIZE = 16384

logger = logging.getLogger("midisimx.pca_quantizer")
logger.addHandler(logging.NullHandler())


class PCAQuantizer:
    """Deterministic per-component uniform scalar quantizer.

    Each of the ``dimensions`` components of the input embeddings is
    quantized independently with a uniform scalar quantizer calibrated on
    observed data.  Component ``d`` maps the calibration interval
    ``[minimum[d], maximum[d]]`` onto the integer codes
    ``0 .. 2**bits - 1``:

    .. code-block:: text

        code    = round((x - minimum[d]) * scale[d])     # saturating
        x_hat   = code / scale[d] + minimum[d]           # scale = (levels-1) / span

    Values outside the calibrated interval saturate at the nearest code.
    Constant components (span == 0) always produce code 0 and reconstruct
    exactly to their constant value.

    Parameters
    ----------
    dimensions : int
        Number of components per embedding (``D``).  Default 128, matching
        the MIDISIMX PCA embedding width.
    bits : int
        Bits per component, 1 to 16.  Codes are ``uint8`` for
        ``bits <= 8`` and ``uint16`` for ``bits <= 16``.  Default 8.
    dtype : numpy floating dtype
        Working and storage dtype of decoded embeddings.  Default
        ``float32``.  Integer dtypes are rejected because decoded values
        are always approximate.
    clip_percentile : float
        Symmetric percentile clipping applied while fitting, in
        ``[0, 50)``.  ``clip_percentile=0.5`` calibrates each component on
        its ``[0.5%, 99.5%]`` percentile interval, which protects
        resolution against outliers at the cost of saturating extreme
        values.  ``0.0`` (default) uses the exact observed minima and
        maxima.

    Attributes
    ----------
    minimum, maximum, scale : np.ndarray or None
        Calibrated per-component bounds and scale (``float64``, shape
        ``[D]``); ``None`` until fitted.
    n_samples_seen : int
        Number of calibration samples accumulated so far.
    fitted : bool
        Whether calibration parameters are available.
    levels, max_code : int
        Number of quantization levels and the largest valid code.
    code_dtype : np.dtype
        ``uint8`` or ``uint16`` depending on ``bits``.

    Examples
    --------
    >>> q = PCAQuantizer(dimensions=128, bits=8).fit(train_embeddings)
    >>> codes = q.encode(train_embeddings)     # uint8, [N, 128]
    >>> back = q.decode(codes)                 # float32, [N, 128]
    """

    def __init__(
        self,
        dimensions: int = 128,
        bits: int = 8,
        dtype: Any = np.float32,
        clip_percentile: float = 0.0,
    ) -> None:
        try:
            dimensions = operator.index(dimensions)
        except TypeError as exc:
            raise TypeError(f"dimensions must be an integer, got {dimensions!r}") from exc
        try:
            bits = operator.index(bits)
        except TypeError as exc:
            raise TypeError(f"bits must be an integer, got {bits!r}") from exc

        if dimensions < 1:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        if not 1 <= bits <= 16:
            raise ValueError(f"bits must be between 1 and 16, got {bits}")

        dtype = np.dtype(dtype)
        if dtype.kind != "f":
            raise TypeError(
                "dtype must be a floating-point type "
                f"(float16/float32/float64), got {dtype}"
            )

        clip_percentile = float(clip_percentile)
        if not 0.0 <= clip_percentile < 50.0:
            raise ValueError(f"clip_percentile must be in [0, 50), got {clip_percentile}")

        self.dimensions: int = dimensions
        self.bits: int = bits
        self.levels: int = 1 << bits
        self.max_code: int = self.levels - 1
        self.dtype: np.dtype = dtype
        self.clip_percentile: float = clip_percentile
        self.code_dtype: np.dtype = np.dtype("uint8") if bits <= 8 else np.dtype("uint16")

        self.minimum: Optional[np.ndarray] = None
        self.maximum: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None
        self.n_samples_seen: int = 0
        self.fitted: bool = False

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    @property
    def bits_per_embedding(self) -> int:
        """Total code bits per embedding (``dimensions * bits``)."""
        return self.dimensions * self.bits

    @property
    def bytes_per_embedding(self) -> int:
        """Unpacked storage bytes per embedding (one integer per component)."""
        return self.dimensions * self.code_dtype.itemsize

    @property
    def packed_bytes_per_embedding(self) -> int:
        """Bit-packed storage bytes per embedding, ``ceil(dimensions*bits/8)``."""
        return -(-self.dimensions * self.bits // 8)

    @property
    def compression_ratio(self) -> float:
        """Compression versus storing raw ``float32`` embeddings.

        Computed as ``32 * dimensions`` bits divided by the packed size, so
        8-bit codes compress 4x, 4-bit codes compress 8x, and so on.
        """
        return (32.0 * self.dimensions) / (8.0 * self.packed_bytes_per_embedding)

    @property
    def constant_dimensions(self) -> Optional[int]:
        """Number of calibrated components with zero span, or None if unfitted."""
        if not self.fitted:
            return None
        return int(np.count_nonzero(self.scale == 0.0))

    def __repr__(self) -> str:
        clip = f", clip_percentile={self.clip_percentile}" if self.clip_percentile else ""
        if self.fitted:
            status = f"fitted, n_samples_seen={self.n_samples_seen}"
        else:
            status = "not fitted"
        return (
            f"{type(self).__name__}(dimensions={self.dimensions}, "
            f"bits={self.bits}, dtype={self.dtype.name}{clip}) [{status}]"
        )

    @staticmethod
    def _check_batch_size(batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

    # ------------------------------------------------------------------ #
    # Input validation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        """Convert arrays, tensors or nested sequences to :class:`numpy.ndarray`."""
        if hasattr(x, "detach"):        # PyTorch tensor
            x = x.detach().cpu().numpy()
        elif hasattr(x, "numpy"):       # TensorFlow / JAX eager tensor
            x = x.numpy()
        return np.asarray(x)

    def _validate(self, x: Any, name: str = "Input") -> np.ndarray:
        """Validate continuous embeddings and cast to the working dtype.

        Accepts ``[N, D]`` batches or a single ``[D]`` embedding (promoted
        to ``[1, D]``; a 1-D input is always interpreted as one embedding)
        and returns a two-dimensional floating-point array.
        """
        x = self._to_numpy(x)
        if x.ndim == 1:
            if x.shape[0] != self.dimensions:
                raise ValueError(
                    f"{name}: expected a single [{self.dimensions}] embedding or "
                    f"[N, {self.dimensions}] batch, got shape {x.shape}"
                )
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError(
                f"{name}: expected [N, {self.dimensions}], got shape {x.shape}"
            )
        if x.shape[1] != self.dimensions:
            raise ValueError(
                f"{name}: expected {self.dimensions} dimensions, got {x.shape[1]}"
            )
        if x.dtype.kind not in "fiu":
            raise TypeError(f"{name}: must be numeric, got dtype {x.dtype}")
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: contains NaN or infinite values")
        return x.astype(self.dtype, copy=False)

    def _validate_codes(self, codes: Any, name: str = "codes") -> np.ndarray:
        """Validate integer code batches; single ``[D]`` rows are promoted."""
        codes = self._to_numpy(codes)
        if codes.ndim == 1:
            if codes.shape[0] != self.dimensions:
                raise ValueError(
                    f"{name}: expected [{self.dimensions}] or "
                    f"[N, {self.dimensions}], got shape {codes.shape}"
                )
            codes = codes[None, :]
        if codes.ndim != 2:
            raise ValueError(
                f"{name}: expected [N, {self.dimensions}], got shape {codes.shape}"
            )
        if codes.shape[1] != self.dimensions:
            raise ValueError(
                f"{name}: expected {self.dimensions} code dimensions, "
                f"got {codes.shape[1]}"
            )
        if codes.dtype.kind not in "iu":
            raise TypeError(f"{name}: must be integers, got dtype {codes.dtype}")
        return codes

    def _check_code_range(self, codes: np.ndarray, name: str = "codes") -> None:
        """Raise ``ValueError`` if any code falls outside ``[0, max_code]``."""
        if codes.size == 0:
            return
        lo = int(codes.min())
        hi = int(codes.max())
        if lo < 0 or hi > self.max_code:
            raise ValueError(
                f"{name}: outside valid range [0, {self.max_code}] for "
                f"{self.bits} bits (observed [{lo}, {hi}])"
            )

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError(
                "Quantizer is not fitted; call fit(), fit_batches(), "
                "partial_fit(), or load() first"
            )

    # ------------------------------------------------------------------ #
    # Fitting / calibration
    # ------------------------------------------------------------------ #

    def _batch_bounds(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Per-component calibration bounds of one batch of validated data."""
        if self.clip_percentile > 0.0:
            lo = np.percentile(x, self.clip_percentile, axis=0).astype(np.float64)
            hi = np.percentile(x, 100.0 - self.clip_percentile, axis=0).astype(np.float64)
        else:
            lo = x.min(axis=0).astype(np.float64)
            hi = x.max(axis=0).astype(np.float64)
        return lo, hi

    def fit(self, embeddings: Any) -> "PCAQuantizer":
        """Calibrate per-component ranges from a batch of embeddings.

        Parameters
        ----------
        embeddings : array-like, ``[N, D]`` or ``[D]``
            Calibration samples.  PyTorch tensors are accepted.

        Returns
        -------
        PCAQuantizer
            ``self``, for chaining.
        """
        x = self._validate(embeddings, "embeddings")
        if len(x) == 0:
            raise ValueError("Cannot fit on empty data")
        self.minimum, self.maximum = self._batch_bounds(x)
        self.n_samples_seen = len(x)
        self._finalize_fit()
        logger.debug(
            "fit: %d samples, %d constant dimensions",
            len(x), self.constant_dimensions,
        )
        return self

    def partial_fit(self, embeddings: Any) -> "PCAQuantizer":
        """Incrementally merge calibration bounds with a new batch.

        With ``clip_percentile == 0`` the merged bounds are identical to a
        single :meth:`fit` over the union of all batches.  With percentile
        clipping the merged bounds are a streaming approximation: the
        per-batch percentiles of each call are combined with the running
        bounds.

        Empty batches are ignored, so a fresh quantizer fed only empty
        batches remains unfitted.
        """
        x = self._validate(embeddings, "embeddings")
        if len(x) == 0:
            return self
        lo, hi = self._batch_bounds(x)
        if self.minimum is None or self.maximum is None:
            self.minimum, self.maximum = lo, hi
        else:
            self.minimum = np.minimum(self.minimum, lo)
            self.maximum = np.maximum(self.maximum, hi)
        self.n_samples_seen += len(x)
        self._finalize_fit()
        return self

    def fit_batches(self, batches: Iterable[Any]) -> "PCAQuantizer":
        """Calibrate from an iterable of embedding batches (streaming).

        The calibration replaces any previous state, unlike
        :meth:`partial_fit`, which merges into it.  Batches may be NumPy
        arrays or PyTorch tensors of shape ``[N, D]``; empty batches are
        skipped, and the iterable is never materialized, so datasets much
        larger than RAM are supported.

        With ``clip_percentile > 0`` the percentiles are computed per batch
        and then combined, which approximates the exact global percentiles;
        use :meth:`fit` on the full dataset when exact clipping matters.
        """
        minimum: Optional[np.ndarray] = None
        maximum: Optional[np.ndarray] = None
        total = 0
        for batch in batches:
            x = self._validate(batch, "batch")
            if len(x) == 0:
                continue
            lo, hi = self._batch_bounds(x)
            if minimum is None:
                minimum, maximum = lo, hi
            else:
                minimum = np.minimum(minimum, lo)
                maximum = np.maximum(maximum, hi)
            total += len(x)
            logger.debug("fit_batches: accumulated %d samples", total)
        if total == 0:
            raise ValueError("No training samples found")
        self.minimum = minimum
        self.maximum = maximum
        self.n_samples_seen = total
        self._finalize_fit()
        return self

    def _finalize_fit(self) -> None:
        """Derive the per-component scale from the calibrated bounds."""
        span = self.maximum - self.minimum
        # Constant components (span == 0) always encode to code 0.
        self.scale = np.zeros_like(span, dtype=np.float64)
        valid = span > 0
        self.scale[valid] = self.max_code / span[valid]
        self.fitted = True

    def reset(self) -> "PCAQuantizer":
        """Drop calibration state and return to an unfitted quantizer."""
        self.minimum = None
        self.maximum = None
        self.scale = None
        self.n_samples_seen = 0
        self.fitted = False
        return self

    # ------------------------------------------------------------------ #
    # Encode / decode
    # ------------------------------------------------------------------ #

    def encode(self, embeddings: Any) -> np.ndarray:
        """Quantize continuous embeddings into integer codes.

        Parameters
        ----------
        embeddings : array-like, ``[N, D]`` or ``[D]``
            Values outside the calibrated range saturate at ``0`` or
            ``max_code``.

        Returns
        -------
        np.ndarray
            Codes in ``code_dtype`` (``uint8`` for ``bits <= 8``, otherwise
            ``uint16``), shape ``[N, D]``; a single ``[D]`` input returns
            ``[1, D]``.
        """
        self._check_fitted()
        x = self._validate(embeddings, "embeddings")
        # Shift to zero-based component coordinates, then quantize
        # independently per component in float64.
        shifted = x.astype(np.float64, copy=False) - self.minimum
        codes = np.rint(shifted * self.scale)
        np.clip(codes, 0.0, float(self.max_code), out=codes)
        return codes.astype(self.code_dtype)

    def decode(self, codes: Any) -> np.ndarray:
        """Reconstruct approximate continuous embeddings from codes.

        Parameters
        ----------
        codes : array-like, ``[N, D]`` or ``[D]``
            Integer codes in ``[0, max_code]``.

        Returns
        -------
        np.ndarray
            ``[N, D]`` array of ``dtype``.  Constant components reconstruct
            to their calibrated constant value exactly, regardless of the
            code supplied for them.
        """
        self._check_fitted()
        codes = self._validate_codes(codes)
        self._check_code_range(codes)
        out = np.empty(codes.shape, dtype=np.float64)
        valid = self.scale > 0
        if valid.any():
            out[:, valid] = codes[:, valid] / self.scale[valid] + self.minimum[valid]
        if not valid.all():
            out[:, ~valid] = self.minimum[~valid]
        return out.astype(self.dtype, copy=False)

    def encode_batches(self, batches: Iterable[Any]) -> Iterator[np.ndarray]:
        """Lazily encode an iterable of embedding batches."""
        for batch in batches:
            yield self.encode(batch)

    def decode_batches(self, batches: Iterable[Any]) -> Iterator[np.ndarray]:
        """Lazily decode an iterable of code batches."""
        for batch in batches:
            yield self.decode(batch)

    # ------------------------------------------------------------------ #
    # Bit packing
    # ------------------------------------------------------------------ #

    def pack(self, codes: Any, batch_size: int = 32768) -> np.ndarray:
        """Bit-pack integer codes into a dense ``uint8`` representation.

        Codes are stored row-major, most significant bit first, ``bits``
        bits per component, so one ``[N, D]`` code array becomes
        ``[N, ceil(D*bits/8)]`` bytes.  For example 128 components at 4
        bits pack into 64 bytes instead of 128.

        Works on unfitted quantizers because only ``dimensions`` and
        ``bits`` are used.  See :meth:`unpack` for the inverse and
        :meth:`encode_packed` / :meth:`decode_packed` for the combined
        operations.

        Parameters
        ----------
        codes : array-like, ``[N, D]`` or ``[D]``
            Integer codes in ``[0, max_code]``.
        batch_size : int
            Rows processed per internal chunk.
        """
        self._check_batch_size(batch_size)
        codes = self._validate_codes(codes)
        self._check_code_range(codes)
        n_rows = len(codes)
        packed_width = self.packed_bytes_per_embedding
        out = np.zeros((n_rows, packed_width), dtype=np.uint8)
        pad = (-self.dimensions * self.bits) % 8
        for start in range(0, n_rows, batch_size):
            chunk = codes[start:start + batch_size]
            flat = np.empty((len(chunk), self.dimensions * self.bits), dtype=np.uint8)
            for j in range(self.bits):
                # Bit j of every code, MSB first: j == 0 is the highest bit.
                flat[:, j::self.bits] = (chunk >> (self.bits - 1 - j)) & 1
            if pad:
                flat = np.concatenate(
                    [flat, np.zeros((len(chunk), pad), dtype=np.uint8)], axis=1
                )
            out[start:start + len(chunk)] = np.packbits(flat, axis=1, bitorder="big")
        return out

    def unpack(self, packed: Any, batch_size: int = 32768) -> np.ndarray:
        """Inverse of :meth:`pack`: recover ``[N, D]`` codes from packed bytes.

        Parameters
        ----------
        packed : array-like, ``[N, P]`` or ``[P]``
            Packed rows of ``packed_bytes_per_embedding`` bytes each.
        batch_size : int
            Rows processed per internal chunk.

        Returns
        -------
        np.ndarray
            Integer codes in ``code_dtype``, shape ``[N, D]``.
        """
        self._check_batch_size(batch_size)
        packed = self._validate_packed(self._to_numpy(packed))
        n_rows = len(packed)
        out = np.zeros((n_rows, self.dimensions), dtype=self.code_dtype)
        width = self.dimensions * self.bits
        for start in range(0, n_rows, batch_size):
            chunk = packed[start:start + batch_size]
            flat = np.unpackbits(chunk, axis=1, bitorder="big")[:, :width]
            codes = np.zeros((len(chunk), self.dimensions), dtype=np.uint32)
            for j in range(self.bits):
                codes |= flat[:, j::self.bits].astype(np.uint32) << (self.bits - 1 - j)
            out[start:start + len(chunk)] = codes.astype(self.code_dtype)
        return out

    def _validate_packed(self, packed: np.ndarray) -> np.ndarray:
        """Validate a packed ``[N, P]`` uint8 batch."""
        expected = self.packed_bytes_per_embedding
        if packed.ndim == 1:
            if packed.shape[0] != expected:
                raise ValueError(
                    f"packed: expected [{expected}] or [N, {expected}], "
                    f"got shape {packed.shape}"
                )
            packed = packed[None, :]
        if packed.ndim != 2:
            raise ValueError(f"packed: expected [N, {expected}], got shape {packed.shape}")
        if packed.shape[1] != expected:
            raise ValueError(
                f"packed: expected {expected} bytes per row, got {packed.shape[1]}"
            )
        if packed.dtype.kind not in "iu":
            raise TypeError(f"packed: must be integers, got dtype {packed.dtype}")
        if packed.size and (int(packed.min()) < 0 or int(packed.max()) > 255):
            raise ValueError("packed: byte values must be in [0, 255]")
        return packed.astype(np.uint8, copy=False)

    def encode_packed(self, embeddings: Any, batch_size: int = 32768) -> np.ndarray:
        """Encode and bit-pack in one pass: ``[N, D]`` floats to ``[N, P]`` uint8.

        Equivalent to ``pack(encode(embeddings))`` but chunked internally
        so peak memory stays bounded for large inputs.
        """
        self._check_batch_size(batch_size)
        self._check_fitted()
        x = self._validate(embeddings, "embeddings")
        n_rows = len(x)
        out = np.zeros((n_rows, self.packed_bytes_per_embedding), dtype=np.uint8)
        for start in range(0, n_rows, batch_size):
            chunk_codes = self.encode(x[start:start + batch_size])
            out[start:start + len(chunk_codes)] = self.pack(chunk_codes, batch_size)
        return out

    def decode_packed(self, packed: Any, batch_size: int = 32768) -> np.ndarray:
        """Unpack and decode in one pass: ``[N, P]`` uint8 to ``[N, D]`` floats.

        Equivalent to ``decode(unpack(packed))`` but chunked internally.
        """
        self._check_batch_size(batch_size)
        self._check_fitted()
        packed = self._validate_packed(self._to_numpy(packed))
        n_rows = len(packed)
        out = np.zeros((n_rows, self.dimensions), dtype=self.dtype)
        for start in range(0, n_rows, batch_size):
            chunk = packed[start:start + batch_size]
            out[start:start + len(chunk)] = self.decode(self.unpack(chunk, batch_size))
        return out

    # ------------------------------------------------------------------ #
    # Comparison helpers
    # ------------------------------------------------------------------ #

    def compare_codes(self, codes_a: Any, codes_b: Any, top: int = 10) -> Dict[str, Any]:
        """Compare two code batches (or two single code rows).

        This generalizes the "diff two encoded embeddings" snippet from
        the original script into a structured result.

        Parameters
        ----------
        codes_a, codes_b : array-like
            Code batches with identical shapes; single ``[D]`` rows are
            promoted to ``[1, D]``.
        top : int
            For single-row inputs, the number of largest differences to
            rank and return.

        Returns
        -------
        dict
            ``diff`` (signed, ``int32``), ``absolute_difference``,
            ``n_changed`` (per row), ``total_changed``, ``identical``,
            ``max_absolute_difference`` and ``mean_absolute_difference``.
            For single-row inputs also ``top_dimensions``,
            ``top_differences`` and ``top_absolute_differences``, sorted
            by descending absolute difference.
        """
        a = self._validate_codes(codes_a, "codes_a")
        b = self._validate_codes(codes_b, "codes_b")
        if a.shape != b.shape:
            raise ValueError(
                f"Code batches must have the same shape, got {a.shape} and {b.shape}"
            )
        self._check_code_range(a, "codes_a")
        self._check_code_range(b, "codes_b")

        diff = a.astype(np.int32) - b.astype(np.int32)
        abs_diff = np.abs(diff)
        changed = diff != 0
        n_changed = changed.sum(axis=1)
        result: Dict[str, Any] = {
            "shape": a.shape,
            "diff": diff,
            "absolute_difference": abs_diff,
            "n_changed": n_changed,
            "total_changed": int(changed.sum()),
            "identical": not bool(changed.any()),
            "max_absolute_difference": int(abs_diff.max()) if abs_diff.size else 0,
            "mean_absolute_difference": float(abs_diff.mean()) if abs_diff.size else 0.0,
        }
        if len(a) == 1 and a.size:
            order = np.argsort(-abs_diff[0], kind="stable")
            top_dims = order[: max(int(top), 0)]
            result["top_dimensions"] = top_dims
            result["top_differences"] = diff[0][top_dims]
            result["top_absolute_differences"] = abs_diff[0][top_dims]
        return result

    def compare(self, embedding_a: Any, embedding_b: Any, top: int = 10) -> Dict[str, Any]:
        """Encode two embeddings and compare their codes.

        Returns the :meth:`compare_codes` fields and, for single-row
        inputs, also ``original_l2_distance``,
        ``reconstructed_l2_distance`` and ``cosine_similarity`` of the
        original pair.

        Examples
        --------
        >>> result = quantizer.compare(embeddings[0], embeddings[888])
        >>> int(result["n_changed"][0]), result["top_dimensions"][:5]
        """
        self._check_fitted()
        xa = self._validate(embedding_a, "embedding_a")
        xb = self._validate(embedding_b, "embedding_b")
        if xa.shape != xb.shape:
            raise ValueError(
                f"Embedding batches must have the same shape, "
                f"got {xa.shape} and {xb.shape}"
            )
        result = self.compare_codes(self.encode(xa), self.encode(xb), top=top)
        if len(xa) == 1:
            a64 = xa.astype(np.float64).ravel()
            b64 = xb.astype(np.float64).ravel()
            rec_a = self.decode(self.encode(xa)).ravel()
            rec_b = self.decode(self.encode(xb)).ravel()
            denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
            cosine = float(np.dot(a64, b64) / denom) if denom > 0.0 else 1.0
            result["original_l2_distance"] = float(np.linalg.norm(a64 - b64))
            result["reconstructed_l2_distance"] = float(np.linalg.norm(rec_a - rec_b))
            result["cosine_similarity"] = cosine
        return result

    # ------------------------------------------------------------------ #
    # Usage analytics
    # ------------------------------------------------------------------ #

    def analyze_usage(
        self,
        codes: Any = None,
        embeddings: Any = None,
        batch_size: int = 16384,
    ) -> Dict[str, Any]:
        """Analyze how the available code levels are actually used.

        Provides, per component: a usage histogram over the ``levels``
        codes, the number of distinct levels used, the level utilization
        ratio, and the empirical Shannon entropy in bits, i.e. how much of
        the ``bits`` budget each component actually carries.  Low-entropy
        components are candidates for a smaller ``bits`` setting.

        Provide exactly one of ``codes`` or ``embeddings`` (the latter is
        encoded first).

        Returns
        -------
        dict
            ``histogram`` ``[D, levels]``, ``distinct_levels``,
            ``level_utilization`` and ``entropy_bits_per_dimension``
            (per-component arrays), plus scalar summaries
            ``mean_distinct_levels``, ``mean_level_utilization``,
            ``mean_entropy_bits``, ``min_entropy_bits``, ``max_entropy_bits``
            and ``effective_bits_per_embedding`` (sum of the per-component
            entropies).
        """
        self._check_batch_size(batch_size)
        if (codes is None) == (embeddings is None):
            raise ValueError("Provide exactly one of codes or embeddings")
        if codes is None:
            self._check_fitted()
            codes = self.encode(embeddings)
        else:
            codes = self._validate_codes(codes)
            self._check_code_range(codes)
        n = len(codes)
        if n == 0:
            raise ValueError("Cannot analyze empty codes")

        d, levels = self.dimensions, self.levels
        hist = np.zeros((d, levels), dtype=np.int64)
        offsets = np.arange(d, dtype=np.int64) * levels
        for start in range(0, n, batch_size):
            chunk = codes[start:start + batch_size].astype(np.int64)
            counts = np.bincount((chunk + offsets).ravel(), minlength=d * levels)
            hist += counts.reshape(d, levels)

        p = hist / n
        logs = np.zeros_like(p)
        nonzero = hist > 0
        logs[nonzero] = np.log2(p[nonzero])
        entropy = -(p * logs).sum(axis=1)
        distinct = nonzero.sum(axis=1)

        return {
            "samples": n,
            "levels": levels,
            "histogram": hist,
            "distinct_levels": distinct,
            "mean_distinct_levels": float(distinct.mean()),
            "level_utilization": distinct / levels,
            "mean_level_utilization": float((distinct / levels).mean()),
            "entropy_bits_per_dimension": entropy,
            "mean_entropy_bits": float(entropy.mean()),
            "min_entropy_bits": float(entropy.min()),
            "max_entropy_bits": float(entropy.max()),
            "effective_bits_per_embedding": float(entropy.sum()),
        }

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _new_metric_state(dimensions: int) -> Dict[str, Any]:
        z = np.zeros(dimensions, dtype=np.float64)
        return {
            "samples": 0,
            "sum_sq_error": 0.0,
            "sum_abs_error": 0.0,
            "max_abs_error": 0.0,
            "cosine_sum": 0.0,
            "cosine_min": 1.0,
            "sum_x": z.copy(),
            "sum_sq_x": z.copy(),
            "sq_error_dim": z.copy(),
            "max_err_dim": z.copy(),
        }

    def _accumulate_metrics(self, state: Dict[str, Any], batch: np.ndarray) -> None:
        if len(batch) == 0:
            return
        rec = self.decode(self.encode(batch))
        x64 = batch.astype(np.float64, copy=False)
        rec64 = rec.astype(np.float64, copy=False)
        err = x64 - rec64

        state["samples"] += len(batch)
        state["sum_sq_error"] += float(np.sum(err * err))
        state["sum_abs_error"] += float(np.sum(np.abs(err)))
        state["max_abs_error"] = max(state["max_abs_error"], float(np.max(np.abs(err))))
        state["sum_x"] += x64.sum(axis=0)
        state["sum_sq_x"] += np.sum(x64 * x64, axis=0)
        state["sq_error_dim"] += np.sum(err * err, axis=0)
        state["max_err_dim"] = np.maximum(state["max_err_dim"], np.max(np.abs(err), axis=0))

        x_norm = np.linalg.norm(x64, axis=1)
        r_norm = np.linalg.norm(rec64, axis=1)
        denom = x_norm * r_norm
        dots = np.sum(x64 * rec64, axis=1)
        cosine = np.ones(len(batch), dtype=np.float64)
        valid = denom > 0
        cosine[valid] = dots[valid] / denom[valid]
        # A one-sided zero vector has no defined direction: score it 0.
        one_sided = (~valid) & ((x_norm > 0) | (r_norm > 0))
        cosine[one_sided] = 0.0
        state["cosine_sum"] += float(cosine.sum())
        state["cosine_min"] = min(state["cosine_min"], float(cosine.min()))

    def _finish_metrics(self, state: Dict[str, Any], per_dimension: bool) -> Dict[str, Any]:
        n = state["samples"]
        elements = n * self.dimensions
        mse = state["sum_sq_error"] / elements
        mean_x = state["sum_x"] / n
        var_dim = state["sum_sq_x"] / n - mean_x * mean_x
        signal_variance = max(float(np.mean(var_dim)), 0.0)
        total_sq = float(np.sum(state["sum_sq_x"]))
        sst = max(float(np.sum(state["sum_sq_x"] - n * mean_x * mean_x)), 0.0)

        if total_sq > 0:
            relative_error = math.sqrt(state["sum_sq_error"] / total_sq)
        else:
            relative_error = 0.0 if state["sum_sq_error"] == 0.0 else float("inf")
        if sst > 0:
            r_squared = 1.0 - state["sum_sq_error"] / sst
        else:
            r_squared = 1.0 if state["sum_sq_error"] == 0.0 else 0.0
        if mse == 0.0:
            sqnr_db = float("inf")
        elif signal_variance > 0:
            sqnr_db = 10.0 * math.log10(signal_variance / mse)
        else:
            sqnr_db = float("-inf")

        metrics: Dict[str, Any] = {
            "samples": n,
            "dimensions": self.dimensions,
            "bits_per_dimension": self.bits,
            "levels": self.levels,
            "total_bits_per_embedding": self.bits_per_embedding,
            "storage_bytes_per_embedding": self.packed_bytes_per_embedding,
            "compression_ratio": self.compression_ratio,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": state["sum_abs_error"] / elements,
            "max_absolute_error": state["max_abs_error"],
            "mean_cosine_similarity": state["cosine_sum"] / n,
            "min_cosine_similarity": state["cosine_min"],
            "signal_variance": signal_variance,
            "sqnr_db": sqnr_db,
            "relative_error": relative_error,
            "r_squared": r_squared,
        }
        if per_dimension:
            metrics["mse_per_dimension"] = state["sq_error_dim"] / n
            metrics["max_absolute_error_per_dimension"] = state["max_err_dim"]
        return metrics

    def evaluate(
        self,
        embeddings: Any,
        batch_size: int = 4096,
        per_dimension: bool = False,
    ) -> Dict[str, Any]:
        """Measure reconstruction quality on a batch of embeddings.

        The data is processed internally in ``batch_size`` row slices; see
        :meth:`evaluate_batches` for the streaming variant.

        Returns
        -------
        dict
            ``samples``, ``dimensions``, ``bits_per_dimension``,
            ``levels``, ``total_bits_per_embedding``,
            ``storage_bytes_per_embedding`` (packed), ``compression_ratio``,
            ``mse``, ``rmse``, ``mae``, ``max_absolute_error``,
            ``mean_cosine_similarity``, ``min_cosine_similarity``,
            ``signal_variance``, ``sqnr_db`` (signal-to-quantization-noise
            ratio), ``relative_error`` (Frobenius) and ``r_squared``.
            With ``per_dimension=True`` also ``mse_per_dimension`` and
            ``max_absolute_error_per_dimension``.
        """
        self._check_batch_size(batch_size)
        self._check_fitted()
        x = self._validate(embeddings, "embeddings")
        if len(x) == 0:
            raise ValueError("Cannot evaluate empty data")
        state = self._new_metric_state(self.dimensions)
        for start in range(0, len(x), batch_size):
            self._accumulate_metrics(state, x[start:start + batch_size])
        return self._finish_metrics(state, per_dimension)

    def evaluate_batches(
        self, batches: Iterable[Any], per_dimension: bool = False
    ) -> Dict[str, Any]:
        """Streaming variant of :meth:`evaluate` over an iterable of batches.

        Aggregates the same metrics as :meth:`evaluate` without ever
        materializing the full dataset.
        """
        self._check_fitted()
        state = self._new_metric_state(self.dimensions)
        total = 0
        for batch in batches:
            x = self._validate(batch, "batch")
            if len(x) == 0:
                continue
            self._accumulate_metrics(state, x)
            total += len(x)
        if total == 0:
            raise ValueError("No evaluation samples found")
        return self._finish_metrics(state, per_dimension)

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def report(self, embeddings: Any = None, batch_size: int = 4096) -> str:
        """Human-readable summary of configuration and, optionally, quality.

        With ``embeddings`` the reconstruction metrics from
        :meth:`evaluate` are appended (requires a fitted quantizer).
        """
        lines = [
            f"{type(self).__name__}",
            f"  dimensions              : {self.dimensions}",
            f"  bits per dimension      : {self.bits}",
            f"  levels per dimension    : {self.levels}",
            f"  code dtype              : {self.code_dtype.name}",
            f"  embedding dtype         : {self.dtype.name}",
            f"  clip percentile         : {self.clip_percentile:g} %",
            f"  bits per embedding      : {self.bits_per_embedding}",
            f"  bytes per embedding     : {self.bytes_per_embedding} "
            f"(packed: {self.packed_bytes_per_embedding})",
            f"  compression vs float32  : {self.compression_ratio:.2f} x",
        ]
        if self.fitted:
            span = self.maximum - self.minimum
            lines.append(f"  calibration samples     : {self.n_samples_seen}")
            lines.append(f"  constant dimensions     : {self.constant_dimensions}")
            lines.append(
                f"  span min/median/max     : "
                f"{span.min():.6g} / {np.median(span):.6g} / {span.max():.6g}"
            )
        else:
            lines.append("  status                  : not fitted")
        if embeddings is not None:
            metrics = self.evaluate(embeddings, batch_size=batch_size)
            lines.append("  reconstruction quality  :")
            lines.append(f"    mse                   : {metrics['mse']:.6e}")
            lines.append(f"    rmse                  : {metrics['rmse']:.6e}")
            lines.append(f"    mae                   : {metrics['mae']:.6e}")
            lines.append(f"    max absolute error    : {metrics['max_absolute_error']:.6e}")
            lines.append(f"    mean cosine similarity: {metrics['mean_cosine_similarity']:.6f}")
            lines.append(f"    sqnr                  : {metrics['sqnr_db']:.2f} dB")
            lines.append(f"    relative error        : {metrics['relative_error']:.6e}")
            lines.append(f"    r squared             : {metrics['r_squared']:.6f}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    @staticmethod
    def _npz_path(path: Any) -> Path:
        """Normalize a quantizer path to end with ``.npz``."""
        p = Path(path).expanduser()
        if p.suffix == ".npz":
            return p
        return p.with_name(p.name + ".npz")

    def save(self, path: Any, compressed: bool = False) -> Path:
        """Save the fitted quantizer to a versioned ``.npz`` file.

        A ``.npz`` suffix is appended when missing (matching
        :func:`numpy.savez` behaviour), and the normalized path is returned
        so the caller always knows where the file landed.

        Parameters
        ----------
        path : str or Path
            Destination file.
        compressed : bool
            Write with :func:`numpy.savez_compressed` instead of
            :func:`numpy.savez`.

        Raises
        ------
        RuntimeError
            If the quantizer is not fitted.
        """
        self._check_fitted()
        path = self._npz_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "format_version": np.array(_FORMAT_VERSION),
            "module_version": np.array(__version__),
            "dimensions": np.array(self.dimensions),
            "bits": np.array(self.bits),
            "dtype": np.array(self.dtype.name),
            "clip_percentile": np.array(self.clip_percentile),
            "n_samples_seen": np.array(self.n_samples_seen),
            "minimum": self.minimum,
            "maximum": self.maximum,
            "scale": self.scale,
        }
        if compressed:
            np.savez_compressed(path, **arrays)
        else:
            np.savez(path, **arrays)
        logger.debug("save: wrote %s", path)
        return path

    @classmethod
    def load(cls, path: Any) -> "PCAQuantizer":
        """Load a fitted quantizer from an ``.npz`` file.

        Loads both the current versioned format and legacy
        ``MIDIPCAQuantizer`` files written by the original script.  A
        ``.npz`` suffix is appended when missing, mirroring :meth:`save`.
        """
        path = cls._npz_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Quantizer file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if "format_version" in keys:
                version = int(data["format_version"])
                if version > _FORMAT_VERSION:
                    raise ValueError(
                        f"{path} was written by a newer version "
                        f"(format {version} > supported {_FORMAT_VERSION}); "
                        "please upgrade midisimx."
                    )
                if not {"minimum", "maximum", "scale"} <= keys:
                    raise ValueError(
                        f"Corrupt quantizer file: missing calibration arrays in {path}"
                    )
                obj = cls(
                    dimensions=int(data["dimensions"]),
                    bits=int(data["bits"]),
                    dtype=str(data["dtype"]),
                    clip_percentile=(
                        float(data["clip_percentile"]) if "clip_percentile" in keys else 0.0
                    ),
                )
                obj.n_samples_seen = (
                    int(data["n_samples_seen"]) if "n_samples_seen" in keys else 0
                )
            else:
                legacy_required = {"dimensions", "bits", "dtype", "minimum", "maximum", "scale"}
                missing = legacy_required - keys
                if missing:
                    raise ValueError(
                        f"{path} is not a quantizer file (missing keys: {sorted(missing)})"
                    )
                logger.debug("load: legacy format detected in %s", path)
                obj = cls(
                    dimensions=int(data["dimensions"]),
                    bits=int(data["bits"]),
                    dtype=str(data["dtype"]),
                )
                obj.n_samples_seen = 0
            obj.minimum = np.asarray(data["minimum"], dtype=np.float64).copy()
            obj.maximum = np.asarray(data["maximum"], dtype=np.float64).copy()
            obj.scale = np.asarray(data["scale"], dtype=np.float64).copy()
        expected = (obj.dimensions,)
        for name in ("minimum", "maximum", "scale"):
            arr = getattr(obj, name)
            if arr.shape != expected:
                raise ValueError(
                    f"Corrupt quantizer file: '{name}' has shape {arr.shape}, "
                    f"expected {expected}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Corrupt quantizer file: '{name}' contains non-finite values")
        if np.any(obj.scale < 0):
            raise ValueError("Corrupt quantizer file: negative scale")
        obj.fitted = True
        return obj

    def to_dict(self) -> Dict[str, Any]:
        """Export configuration and calibration to plain Python types.

        The result is JSON-serializable and suitable for inspection,
        diffing or interop with other toolchains.  Calibration arrays are
        omitted while unfitted.
        """
        info: Dict[str, Any] = {
            "format_version": _FORMAT_VERSION,
            "module_version": __version__,
            "class": type(self).__name__,
            "dimensions": self.dimensions,
            "bits": self.bits,
            "levels": self.levels,
            "dtype": self.dtype.name,
            "clip_percentile": self.clip_percentile,
            "n_samples_seen": self.n_samples_seen,
            "fitted": self.fitted,
        }
        if self.fitted:
            info["minimum"] = self.minimum.tolist()
            info["maximum"] = self.maximum.tolist()
            info["scale"] = self.scale.tolist()
        return info

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PCAQuantizer":
        """Build a quantizer from a :meth:`to_dict` export.

        The scale is recomputed from ``minimum``/``maximum`` so exports
        whose derived fields were hand-edited remain consistent.
        """
        obj = cls(
            dimensions=data["dimensions"],
            bits=data["bits"],
            dtype=data.get("dtype", "float32"),
            clip_percentile=data.get("clip_percentile", 0.0),
        )
        obj.n_samples_seen = int(data.get("n_samples_seen", 0))
        if data.get("minimum") is not None:
            obj.minimum = np.asarray(data["minimum"], dtype=np.float64)
            obj.maximum = np.asarray(data["maximum"], dtype=np.float64)
            expected = (obj.dimensions,)
            if obj.minimum.shape != expected or obj.maximum.shape != expected:
                raise ValueError(
                    f"minimum/maximum must have shape {expected}, got "
                    f"{obj.minimum.shape} and {obj.maximum.shape}"
                )
            if np.any(obj.maximum < obj.minimum):
                raise ValueError("maximum must be >= minimum in every component")
            obj._finalize_fit()
        return obj

    def save_json(self, path: Any) -> Path:
        """Write the :meth:`to_dict` export to a JSON file."""
        path = Path(path).expanduser()
        if path.suffix != ".json":
            path = path.with_name(path.name + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Any) -> "PCAQuantizer":
        """Load a quantizer from a JSON file written by :meth:`save_json`."""
        path = Path(path).expanduser()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ #
    # Chunked .npy file processing (memory-mapped)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_npy(path: Any, name: str) -> np.ndarray:
        """Open a ``.npy`` file as a read-only memory map, with checks."""
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"{name} file not found: {p}")
        if p.suffix.lower() != ".npy":
            raise ValueError(f"{name} must be a .npy file, got {p}")
        arr = np.load(p, mmap_mode="r")
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"{name} must be a plain .npy array, got {p}")
        return arr

    @staticmethod
    def _as_batch_iterable(arr: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
        """Yield row slices of a (possibly memory-mapped) 2-D array."""
        n = arr.shape[0]
        for start in range(0, n, batch_size):
            yield arr[start:start + batch_size]

    def fit_file(self, path: Any, batch_size: int = _DEFAULT_BATCH_SIZE) -> "PCAQuantizer":
        """Calibrate from a ``[N, D]`` ``.npy`` file using bounded memory.

        Equivalent to :meth:`fit_batches` over memory-mapped row slices of
        the file.  A 1-D file of length ``dimensions`` is treated as a
        single embedding.
        """
        self._check_batch_size(batch_size)
        arr = self._load_npy(path, "embeddings")
        if arr.ndim == 1:
            if arr.shape[0] != self.dimensions:
                raise ValueError(
                    f"embeddings: expected [N, {self.dimensions}], got shape {arr.shape}"
                )
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dimensions:
            raise ValueError(
                f"embeddings: expected [N, {self.dimensions}], got shape {arr.shape}"
            )
        return self.fit_batches(self._as_batch_iterable(arr, batch_size))

    def encode_file(
        self,
        input_path: Any,
        output_path: Any = None,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        packed: bool = False,
        overwrite: bool = True,
    ) -> Path:
        """Encode a ``[N, D]`` float ``.npy`` file to integer codes on disk.

        Processes the file in ``batch_size`` row slices through memory
        maps, so datasets far larger than RAM are supported.
        ``packed=True`` writes bit-packed ``uint8`` rows (see
        :meth:`pack`), e.g. 64 bytes per row for 128 components at 4 bits.

        Parameters
        ----------
        input_path : str or Path
            Source ``.npy`` embeddings file.
        output_path : str or Path, optional
            Destination; defaults to ``<input>_codes.npy`` or
            ``<input>_codes_packed.npy`` next to the input.
        batch_size : int
            Rows per chunk.
        packed : bool
            Write bit-packed rows instead of one integer per component.
        overwrite : bool
            Whether an existing output file may be overwritten.

        Returns
        -------
        Path
            The output path.
        """
        self._check_batch_size(batch_size)
        self._check_fitted()
        arr = self._load_npy(input_path, "embeddings")
        if arr.ndim == 1 and arr.shape[0] == self.dimensions:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dimensions:
            raise ValueError(
                f"embeddings: expected [N, {self.dimensions}], got shape {arr.shape}"
            )
        n = arr.shape[0]

        if output_path is None:
            suffix = "_codes_packed.npy" if packed else "_codes.npy"
            in_path = Path(input_path).expanduser()
            out_path = in_path.with_name(in_path.stem + suffix)
        else:
            out_path = Path(output_path).expanduser()
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        width = self.packed_bytes_per_embedding if packed else self.dimensions
        out_dtype = np.uint8 if packed else self.code_dtype
        logger.info("encode_file: %s [%d, %d] -> %s", input_path, n, width, out_path)
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=out_dtype, shape=(n, width))
        try:
            for start in range(0, n, batch_size):
                chunk = arr[start:start + batch_size]
                if packed:
                    out[start:start + len(chunk)] = self.encode_packed(chunk, batch_size)
                else:
                    out[start:start + len(chunk)] = self.encode(chunk)
                logger.debug("encode_file: rows %d/%d", min(start + batch_size, n), n)
            out.flush()
        finally:
            del out
        return out_path

    def decode_file(
        self,
        input_path: Any,
        output_path: Any = None,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        packed: bool = False,
        overwrite: bool = True,
    ) -> Path:
        """Decode a codes ``.npy`` file to continuous embeddings on disk.

        ``packed=True`` interprets the input as bit-packed rows (see
        :meth:`decode_packed`).  The output defaults to
        ``<input>_decoded.npy`` and is written in the quantizer's
        ``dtype``.
        """
        self._check_batch_size(batch_size)
        self._check_fitted()
        arr = self._load_npy(input_path, "codes")
        expected_width = self.packed_bytes_per_embedding if packed else self.dimensions
        if arr.ndim == 1 and arr.shape[0] == expected_width:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != expected_width:
            raise ValueError(
                f"codes: expected [N, {expected_width}]"
                f"{' (packed)' if packed else ''}, got shape {arr.shape}"
            )
        if not packed and arr.dtype.kind not in "iu":
            raise TypeError(f"codes file must contain integers, got {arr.dtype}")
        n = arr.shape[0]

        if output_path is None:
            in_path = Path(input_path).expanduser()
            out_path = in_path.with_name(in_path.stem + "_decoded.npy")
        else:
            out_path = Path(output_path).expanduser()
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("decode_file: %s [%d, %d] -> %s", input_path, n, self.dimensions, out_path)
        out = np.lib.format.open_memmap(
            out_path, mode="w+", dtype=self.dtype, shape=(n, self.dimensions)
        )
        try:
            for start in range(0, n, batch_size):
                chunk = arr[start:start + batch_size]
                if packed:
                    out[start:start + len(chunk)] = self.decode_packed(chunk, batch_size)
                else:
                    out[start:start + len(chunk)] = self.decode(chunk)
                logger.debug("decode_file: rows %d/%d", min(start + batch_size, n), n)
            out.flush()
        finally:
            del out
        return out_path


# ---------------------------------------------------------------------- #
# Backwards compatibility
# ---------------------------------------------------------------------- #

#: The original script exposed this class name; it is kept as an alias.
MIDIPCAQuantizer = PCAQuantizer


# ---------------------------------------------------------------------- #
# Command line interface
# ---------------------------------------------------------------------- #

def _jsonify(value: Any) -> Any:
    """Convert metric values to strict-JSON-compatible Python types."""
    if isinstance(value, dict):
        return {k: _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _cli_fit(args: argparse.Namespace) -> int:
    quantizer = PCAQuantizer(
        dimensions=args.dimensions,
        bits=args.bits,
        dtype=args.dtype,
        clip_percentile=args.clip,
    )

    def batches() -> Iterator[np.ndarray]:
        for path in args.inputs:
            arr = PCAQuantizer._load_npy(path, "embeddings")
            if arr.ndim != 2 or arr.shape[1] != quantizer.dimensions:
                raise ValueError(
                    f"{path}: expected [N, {quantizer.dimensions}], got shape {arr.shape}"
                )
            yield from quantizer._as_batch_iterable(arr, args.batch_size)

    quantizer.fit_batches(batches())
    saved = quantizer.save(args.output)
    print(
        f"Fitted on {quantizer.n_samples_seen} sample(s) from "
        f"{len(args.inputs)} file(s); saved {saved}"
    )
    return 0


def _cli_encode(args: argparse.Namespace) -> int:
    quantizer = PCAQuantizer.load(args.quantizer)
    out = quantizer.encode_file(
        args.input, args.output, batch_size=args.batch_size, packed=args.packed
    )
    shape = list(np.load(out, mmap_mode="r").shape)
    print(f"Encoded {args.input} -> {out} {shape}")
    return 0


def _cli_decode(args: argparse.Namespace) -> int:
    quantizer = PCAQuantizer.load(args.quantizer)
    out = quantizer.decode_file(
        args.input, args.output, batch_size=args.batch_size, packed=args.packed
    )
    shape = list(np.load(out, mmap_mode="r").shape)
    print(f"Decoded {args.input} -> {out} {shape}")
    return 0


def _cli_eval(args: argparse.Namespace) -> int:
    quantizer = PCAQuantizer.load(args.quantizer)
    arr = quantizer._load_npy(args.input, "embeddings")
    metrics = quantizer.evaluate(
        arr, batch_size=args.batch_size, per_dimension=args.per_dimension
    )
    if args.json:
        print(json.dumps(_jsonify(metrics), indent=2))
    else:
        print(quantizer.report(arr, batch_size=args.batch_size))
    return 0


def _cli_info(args: argparse.Namespace) -> int:
    print(PCAQuantizer.load(args.quantizer).report())
    return 0


def _cli_compare(args: argparse.Namespace) -> int:
    quantizer = PCAQuantizer.load(args.quantizer)
    arr = quantizer._load_npy(args.input, "embeddings")
    if arr.ndim != 2 or arr.shape[1] != quantizer.dimensions:
        raise ValueError(
            f"{args.input}: expected [N, {quantizer.dimensions}], got shape {arr.shape}"
        )
    for label, idx in (("index-a", args.index_a), ("index-b", args.index_b)):
        if not 0 <= idx < arr.shape[0]:
            raise ValueError(f"--{label} {idx} out of range for {arr.shape[0]} rows")
    result = quantizer.compare(arr[args.index_a], arr[args.index_b], top=args.top)
    n_changed = int(result["n_changed"][0])
    print(f"Rows {args.index_a} vs {args.index_b}: "
          f"{n_changed}/{quantizer.dimensions} dimensions changed")
    print(f"identical codes       : {result['identical']}")
    print(f"max code difference   : {result['max_absolute_difference']}")
    if "original_l2_distance" in result:
        print(f"original L2 distance  : {result['original_l2_distance']:.6f}")
        print(f"quantized L2 distance : {result['reconstructed_l2_distance']:.6f}")
        print(f"cosine similarity     : {result['cosine_similarity']:.6f}")
    dims = result.get("top_dimensions")
    if dims is not None and len(dims):
        a = quantizer.encode(arr[args.index_a])[0]
        b = quantizer.encode(arr[args.index_b])[0]
        print(f"top {len(dims)} differing dimensions (dimension: code_a -> code_b, diff):")
        for dim, diff in zip(dims, result["top_differences"]):
            print(f"  dimension {int(dim):>6d}: {int(a[dim]):>5d} -> {int(b[dim]):>5d} ({int(diff):+d})")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pca_quantizer",
        description="Deterministic uniform quantization of PCA-reduced MIDI embeddings.",
        epilog=(
            "examples:\n"
            "  %(prog)s fit data/*.npy -o quantizer.npz --bits 8 --clip 0.5\n"
            "  %(prog)s encode -q quantizer.npz -i embeddings.npy --packed\n"
            "  %(prog)s decode -q quantizer.npz -i embeddings_codes_packed.npy --packed\n"
            "  %(prog)s eval -q quantizer.npz -i embeddings.npy --json\n"
            "  %(prog)s compare -q quantizer.npz -i embeddings.npy --index-a 0 --index-b 888\n"
            "\n"
            "Inside the midisimx package, run as:\n"
            "  python -m midisimx.pca_quantizer <command> ..."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("fit", help="calibrate a quantizer from .npy embedding files")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("inputs", nargs="+", metavar="EMBEDDINGS.npy",
                   help="one or more [N, D] .npy files")
    p.add_argument("-o", "--output", default="midisimx_quantizer.npz",
                   help="output .npz path (default: %(default)s)")
    p.add_argument("--dimensions", type=int, default=128,
                   help="components per embedding (default: %(default)s)")
    p.add_argument("--bits", type=int, default=8,
                   help="bits per component, 1-16 (default: %(default)s)")
    p.add_argument("--dtype", default="float32",
                   choices=("float16", "float32", "float64"),
                   help="embedding dtype (default: %(default)s)")
    p.add_argument("--clip", type=float, default=0.0,
                   help="symmetric percentile clipping, e.g. 0.5; percentiles are "
                        "computed per batch while streaming (default: 0 = exact min/max)")
    p.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE,
                   help="rows per chunk (default: %(default)s)")
    p.set_defaults(func=_cli_fit)

    p = sub.add_parser("encode", help="encode an .npy embeddings file to codes")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("-q", "--quantizer", required=True, help="fitted quantizer .npz")
    p.add_argument("-i", "--input", required=True, help="[N, D] embeddings .npy")
    p.add_argument("-o", "--output", default=None,
                   help="output codes .npy (default: <input>_codes.npy)")
    p.add_argument("--packed", action="store_true", help="write bit-packed uint8 rows")
    p.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE,
                   help="rows per chunk (default: %(default)s)")
    p.set_defaults(func=_cli_encode)

    p = sub.add_parser("decode", help="decode a codes .npy file to embeddings")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("-q", "--quantizer", required=True, help="fitted quantizer .npz")
    p.add_argument("-i", "--input", required=True,
                   help="codes .npy (bit-packed rows with --packed)")
    p.add_argument("-o", "--output", default=None,
                   help="output .npy (default: <input>_decoded.npy)")
    p.add_argument("--packed", action="store_true", help="input is bit-packed")
    p.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE,
                   help="rows per chunk (default: %(default)s)")
    p.set_defaults(func=_cli_decode)

    p = sub.add_parser("eval", help="report reconstruction quality on an .npy file")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("-q", "--quantizer", required=True, help="fitted quantizer .npz")
    p.add_argument("-i", "--input", required=True, help="[N, D] embeddings .npy")
    p.add_argument("--json", action="store_true", help="print metrics as JSON")
    p.add_argument("--per-dimension", action="store_true",
                   help="include per-dimension metrics (JSON mode)")
    p.add_argument("--batch-size", type=int, default=4096,
                   help="rows per chunk (default: %(default)s)")
    p.set_defaults(func=_cli_eval)

    p = sub.add_parser("info", help="show a saved quantizer's configuration")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("quantizer", help="quantizer .npz")
    p.set_defaults(func=_cli_info)

    p = sub.add_parser("compare", help="compare the codes of two rows of an .npy file")
    p.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    p.add_argument("-q", "--quantizer", required=True, help="fitted quantizer .npz")
    p.add_argument("-i", "--input", required=True, help="[N, D] embeddings .npy")
    p.add_argument("-a", "--index-a", type=int, required=True, help="first row index")
    p.add_argument("-b", "--index-b", type=int, required=True, help="second row index")
    p.add_argument("--top", type=int, default=10,
                   help="number of top differences to list (default: %(default)s)")
    p.set_defaults(func=_cli_compare)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry point (see the module docstring for examples).

    Returns
    -------
    int
        Process exit code: 0 on success, 1 on handled errors, 2 on usage
        errors.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args) or 0)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
