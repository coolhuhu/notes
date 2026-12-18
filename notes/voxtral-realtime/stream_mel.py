import math
from pathlib import Path
from typing import Optional
from functools import lru_cache
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@lru_cache(maxsize=None)
def mel_filters(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0,
    f_max: Optional[float] = None,
    norm: Optional[str] = None,
    mel_scale: str = "htk",
    precise: bool = False,
) -> mx.array:
    """Triangular mel filterbank as an mx.array of shape (n_mels, n_fft // 2 + 1).

    Args:
        precise: If True, compute the filterbank in float64 on the CPU stream
            and cast to float32 before returning. Default float32 path drifts
            ~5e-6 from a torchaudio float64 reference — enough to perturb the
            CTC decode in numerically sensitive models (e.g. granite_speech_nar).
            One-time cost at lru_cache miss; runtime use is unaffected.
    """

    def hz_to_mel(freq, mel_scale="htk"):
        if mel_scale == "htk":
            return 2595.0 * math.log10(1.0 + freq / 700.0)

        # slaney scale
        f_min, f_sp = 0.0, 200.0 / 3
        mels = (freq - f_min) / f_sp
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        if freq >= min_log_hz:
            mels = min_log_mel + math.log(freq / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels, mel_scale="htk"):
        if mel_scale == "htk":
            return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

        # slaney scale
        f_min, f_sp = 0.0, 200.0 / 3
        freqs = f_min + f_sp * mels
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = math.log(6.4) / 27.0
        freqs = mx.where(
            mels >= min_log_mel,
            min_log_hz * mx.exp(logstep * (mels - min_log_mel)),
            freqs,
        )
        return freqs

    f_max = f_max or sample_rate / 2

    def _build(dtype):
        # generate frequency points

        n_freqs = n_fft // 2 + 1
        all_freqs = mx.linspace(0, sample_rate // 2, n_freqs, dtype=dtype)

        # convert frequencies to mel and back to hz

        m_min = hz_to_mel(f_min, mel_scale)
        m_max = hz_to_mel(f_max, mel_scale)
        m_pts = mx.linspace(m_min, m_max, n_mels + 2, dtype=dtype)
        f_pts = mel_to_hz(m_pts, mel_scale)

        # compute slopes for filterbank

        f_diff = f_pts[1:] - f_pts[:-1]
        slopes = mx.expand_dims(f_pts, 0) - mx.expand_dims(all_freqs, 1)

        # calculate overlapping triangular filters

        down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
        up_slopes = slopes[:, 2:] / f_diff[1:]
        filterbank = mx.maximum(
            mx.zeros_like(down_slopes), mx.minimum(down_slopes, up_slopes)
        )

        if norm == "slaney":
            enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
            filterbank *= mx.expand_dims(enorm, 0)

        return filterbank.moveaxis(0, 1)

    if precise:
        # float64 isn't supported on the GPU stream — compute on CPU then cast.
        with mx.stream(mx.cpu):
            return _build(mx.float64).astype(mx.float32)
    return _build(mx.float32)


def compute_mel_filters(
    num_mel_bins: int = 128,
    window_size: int = 400,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Compute Slaney-normalized mel filter bank.

    Returns:
        np.ndarray: Filter bank of shape [num_frequency_bins, num_mel_bins]
    """
    fb = mel_filters(
        sample_rate=sample_rate,
        n_fft=window_size,
        n_mels=num_mel_bins,
        f_min=0,
        f_max=8000,
        norm="slaney",
        mel_scale="slaney",
    )
    return np.array(fb).T  # dsp returns [mel, freq], we need [freq, mel]


def compute_mel_spectrogram(
    audio: mx.array,
    mel_filters: mx.array,
    window_size: int = 400,
    hop_length: int = 160,
    global_log_mel_max: float = 1.5,
) -> mx.array:
    """Compute log-mel spectrogram matching vLLM voxtral computation.

    Args:
        audio: 1D audio waveform, float32
        mel_filters: Precomputed mel filter bank [freq_bins, mel_bins]
        window_size: STFT window size (n_fft)
        hop_length: STFT hop length
        global_log_mel_max: Fixed max for log clamping

    Returns:
        mx.array: Log-mel spectrogram [mel_bins, frames]
    """
    # Periodic Hann window (divide by N, not N-1)
    n = mx.arange(window_size, dtype=mx.float32)
    window = 0.5 * (1.0 - mx.cos(2.0 * math.pi * n / window_size))

    # Center padding (reflect)
    pad_size = window_size // 2
    audio_np = np.array(audio)
    audio_padded = np.pad(audio_np, (pad_size, pad_size), mode="reflect")
    audio = mx.array(audio_padded, dtype=mx.float32)

    # STFT
    n_samples = audio.shape[0]
    n_frames = 1 + (n_samples - window_size) // hop_length

    # Extract frames
    indices = (
        mx.arange(window_size)[None, :] + (mx.arange(n_frames) * hop_length)[:, None]
    )
    frames = audio[indices] * window[None, :]

    # Real FFT at exact n_fft size (MLX supports arbitrary sizes)
    spectrum = mx.fft.rfft(frames, n=window_size, axis=-1)

    # Power spectrum, drop last frame, transpose to [freq, frames]
    magnitudes = mx.abs(spectrum) ** 2
    magnitudes = magnitudes[:-1, :].T  # [n_freq, n_frames-1]

    # Apply mel filter bank: [mel_bins, freq] @ [freq, frames] -> [mel_bins, frames]
    mel_spec = mel_filters.T @ magnitudes

    # Log, clamp, scale
    log_spec = mx.log10(mx.maximum(mel_spec, 1e-10))
    min_val = global_log_mel_max - 8.0
    log_spec = mx.maximum(log_spec, min_val)
    log_spec = (log_spec + 4.0) / 4.0

    return log_spec  # [128, frames]


class StreamingMel:
    """Incrementally compute log-mel spectrogram frames.

    Parity contract with compute_mel_spectrogram(audio_all):
        Feed the same samples through .append (in any chunking),
        then .close(). Concatenating the returned per-call outputs
        yields the same [mel_bins, frames] spectrogram (up to fp
        rounding) as the batch call.
    """

    def __init__(
        self,
        mel_filters: mx.array,
        window_size: int = 400,
        hop_length: int = 160,
        global_log_mel_max: float = 1.5,
    ):
        self.window_size = window_size
        self.hop_length = hop_length
        self.pad_size = window_size // 2
        self.global_log_mel_max = global_log_mel_max
        self.mel_filters = mel_filters  # [freq_bins, mel_bins]

        n = mx.arange(window_size, dtype=mx.float32)
        self._window = 0.5 * (1.0 - mx.cos(2.0 * math.pi * n / window_size))
        mx.eval(self._window)

        # Raw audio ring: _buf[0] corresponds to raw index _buf_start
        self._buf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._buf_start: int = 0
        self._n_received: int = 0
        self._next_k: int = 0
        self._closed: bool = False

    def append(self, samples: np.ndarray) -> Optional[mx.array]:
        """Append samples; return [mel_bins, n_new_frames] or None if no frame ready."""
        if self._closed:
            raise RuntimeError("StreamingMel is closed")
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        if samples.ndim != 1:
            samples = samples.reshape(-1)
        self._buf = np.concatenate([self._buf, samples])
        self._n_received += len(samples)
        return self._drain(final=False)

    def close(self) -> Optional[mx.array]:
        """Close stream; flush trailing frames with right-reflect pad, apply drop-last."""
        if self._closed:
            return None
        self._closed = True
        return self._drain(final=True)

    def _extract_windows(self, k_start: int, k_end: int) -> Optional[np.ndarray]:
        """Vectorized window extraction for a contiguous range of frames.

        Builds ``[n_frames, window_size]`` directly with numpy advanced indexing
        — the previous per-frame Python loop over window_size (400) was 400
        iterations per mel frame, costing single-digit milliseconds per 80 ms
        realtime chunk and dominating the CPU side of the streaming pipeline.

        Returns None if any frame in the range can't be resolved yet (e.g. the
        right-reflect region isn't legal because we haven't closed).
        """
        N = self._n_received
        n_frames = k_end - k_start
        if n_frames <= 0:
            return None

        # Global raw indices for every (frame, sample) pair
        frame_starts = np.arange(k_start, k_end) * self.hop_length - self.pad_size
        offsets = np.arange(self.window_size)
        r = frame_starts[:, None] + offsets[None, :]  # [n_frames, window_size]

        # Reflect padding: left uses src = -r, right uses src = 2N-2-r
        left_mask = r < 0
        right_mask = r >= N

        if right_mask.any() and not self._closed:
            return None  # caller should wait for more audio / close()

        src = np.where(left_mask, -r, np.where(right_mask, 2 * N - 2 - r, r))

        # Any index still out of [0, N) signals a buffer gap (should not happen
        # in normal use, but matches the conservative behavior of the previous
        # scalar loop).
        if ((src < 0) | (src >= N)).any():
            return None

        buf_idx = src - self._buf_start
        if (buf_idx < 0).any() or (buf_idx >= len(self._buf)).any():
            return None

        return self._buf[buf_idx]  # [n_frames, window_size], float32 view/copy

    def _drain(self, *, final: bool) -> Optional[mx.array]:
        N = self._n_received
        if final:
            # Match batch: n_frames_raw = 1 + N//hop, then drop last -> N//hop frames.
            max_k_inclusive = N // self.hop_length - 1
        else:
            # No right-reflect allowed yet. Right-boundary rule:
            #   frame k needs raw[k*hop + pad - 1] in-range -> k*hop + pad <= N.
            max_k_inclusive = (N - self.pad_size) // self.hop_length

        if self._next_k > max_k_inclusive:
            return None

        frames_np = self._extract_windows(self._next_k, max_k_inclusive + 1)
        if frames_np is None:
            return None
        self._next_k = max_k_inclusive + 1
        frames_mx = mx.array(frames_np, dtype=mx.float32) * self._window[None, :]
        spectrum = mx.fft.rfft(frames_mx, n=self.window_size, axis=-1)
        magnitudes = mx.abs(spectrum) ** 2  # [n_new, freq_bins]
        # Drop-last (the batch path's magnitudes[:-1, :] over the TIME axis)
        # is applied globally via max_k_inclusive when final=True, not here.
        mel_spec = magnitudes @ self.mel_filters  # [n_new, mel_bins]
        log_spec = mx.log10(mx.maximum(mel_spec, 1e-10))
        min_val = self.global_log_mel_max - 8.0
        log_spec = mx.maximum(log_spec, min_val)
        log_spec = (log_spec + 4.0) / 4.0
        out = log_spec.T  # [mel_bins, n_new]
        mx.eval(out)
        return out

    def trim(self, keep_from_raw_idx: int) -> None:
        """Drop buffered samples with global index < keep_from_raw_idx.

        Call sparingly; streaming only needs roughly window_size samples of
        history at steady state, but right-reflect at close needs the tail.
        """
        keep_from_raw_idx = max(self._buf_start, keep_from_raw_idx)
        drop = keep_from_raw_idx - self._buf_start
        if drop > 0:
            self._buf = self._buf[drop:]
            self._buf_start += drop


@dataclass
class MelConfig:
    num_mel_bins: int = 128
    window_size: int = 400
    sampling_rate: int = 16000
    hop_length: int = 160
    global_log_mel_max: float = 1.5


def main():
    import sys

    if len(sys.argv) != 2:
        print("Usage: python stream_mel.py <audio_file.wav>")
        sys.exit(-1)

    audio_file = Path(str(sys.argv[1]))

    mel_config = MelConfig()
    filters_np = compute_mel_filters(
        num_mel_bins=mel_config.num_mel_bins,
        window_size=mel_config.window_size,
        sample_rate=mel_config.sampling_rate,
    )
    mel_filters = mx.array(filters_np, dtype=mx.float32)

    import soundfile as sf

    waveform, sr = sf.read(audio_file, dtype="float32")
    waveform_mx = mx.array(waveform, dtype=mx.float32)
    mel_features = compute_mel_spectrogram(
        waveform_mx,
        mel_filters,
        window_size=mel_config.window_size,
        hop_length=mel_config.hop_length,
        global_log_mel_max=mel_config.global_log_mel_max,
    )
    print(mel_features.shape)

    streaming_mel = StreamingMel(
        mel_filters,
        window_size=mel_config.window_size,
        hop_length=mel_config.hop_length,
        global_log_mel_max=mel_config.global_log_mel_max,
    )
    streaming_mel_features = []
    chunk_size = int(0.1 * mel_config.sampling_rate)  # 100 ms chunks
    for start in range(0, len(waveform), chunk_size):
        chunk_samples = waveform[start : start + chunk_size]
        streaming_mel_features.append(streaming_mel.append(chunk_samples))
    streaming_mel_features.append(streaming_mel.close())
    streaming_mel_features = mx.concatenate(streaming_mel_features, axis=1)
    print(streaming_mel_features.shape)

    result = mx.allclose(mel_features, streaming_mel_features, rtol=1e-5, atol=1e-8)
    print(result)
    
    mask = mx.isclose(mel_features, streaming_mel_features, rtol=1e-5, atol=1e-8)
    print(mask)  # 逐元素显示 True/False
    
    true_count = mx.sum(mask)
    print(f"Number of not matching elements: {mel_features.size - true_count} out of {mel_features.size}")


if __name__ == "__main__":
    """
    Usage: MLX_ENABLE_TF32=0 python stream_mel.py <audio_file.wav>
    """
    main()
