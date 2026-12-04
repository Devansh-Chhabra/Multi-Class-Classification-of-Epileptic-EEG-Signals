"""GPU-batched tensor builders: STFT / CWT / GASF images from 20-channel bipolar EEG windows."""
import cv2
import math
import numpy as np
import pywt
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.fft import next_fast_len as _next_fast_len
from config import DEVICE, GATE_IMG_SIZE, REGIONAL_CHAINS, STAGE2_IMG_SIZE


WAVELET_NAME = 'cmor1.5-1.0'
_GPU_CACHE = {}
_GPU_DTYPE = torch.float64

def _gpu_stft_cfg(sfreq, n):
    key = ('stft', float(sfreq), int(n))
    if key not in _GPU_CACHE:
        nperseg = int(sfreq * 0.25)
        if n < nperseg: nperseg = n
        noverlap = int(nperseg * 0.85)
        nfft = max(256, nperseg * 8)
        hop = nperseg - noverlap
        win = torch.as_tensor(signal.get_window('hann', nperseg), dtype=_GPU_DTYPE, device=DEVICE)
        f = np.fft.rfftfreq(nfft, 1.0 / sfreq)
        valid = torch.as_tensor(np.where((f >= 0.5) & (f <= 40.0))[0], device=DEVICE)
        _GPU_CACHE[key] = dict(nperseg=nperseg, hop=hop, nfft=nfft, win=win, valid=valid, scale=1.0 / float(win.sum()))
    return _GPU_CACHE[key]

def _gpu_stft_power(x, sfreq):
    c = _gpu_stft_cfg(sfreq, x.shape[-1])
    nperseg, hop = c['nperseg'], c['hop']
    x = F.pad(x, (nperseg // 2, nperseg // 2))
    nadd = (-(x.shape[-1] - nperseg) % hop) % nperseg
    if nadd: x = F.pad(x, (0, nadd))
    frames = x.unfold(-1, nperseg, hop) * c['win']
    Z = torch.fft.rfft(frames, n=c['nfft'], dim=-1) * c['scale']
    p = (Z.real ** 2 + Z.imag ** 2).transpose(1, 2)
    return p[:, c['valid'], :].flip(1)

def _gpu_cwt_bank(sfreq, n, num_scales=64):
    key = ('cwt', float(sfreq), int(n), num_scales)
    if key not in _GPU_CACHE:
        prec = 10
        scales = np.geomspace(sfreq / 40.0, sfreq / 0.5, num=num_scales)
        wav = pywt.ContinuousWavelet(WAVELET_NAME)
        int_psi, xs = pywt.integrate_wavelet(wav, precision=prec)
        int_psi = np.asarray(np.conj(int_psi) if wav.complex_cwt else int_psi, np.complex128)
        xs = np.asarray(xs, np.float64)
        step = xs[1] - xs[0]
        kernels, starts = [], []
        for s in scales:
            j = (np.arange(s * (xs[-1] - xs[0]) + 1) / (s * step)).astype(int)
            j = j[j < int_psi.size]
            k = int_psi[j][::-1]
            kernels.append(k)
            starts.append(math.floor((k.size - 2) / 2.0))
        nfft = _next_fast_len(n + max(k.size for k in kernels) - 1)
        kb = np.zeros((num_scales, nfft), np.complex128)
        for i, k in enumerate(kernels): kb[i, :k.size] = k
        _GPU_CACHE[key] = dict(
            nfft=nfft,
            kfft=torch.fft.fft(torch.as_tensor(kb, device=DEVICE), dim=-1),
            idx=torch.as_tensor(np.array(starts)[:, None] + np.arange(n + 1)[None, :], device=DEVICE),
            sqrt_s=torch.as_tensor(np.sqrt(scales), dtype=_GPU_DTYPE, device=DEVICE))
    return _GPU_CACHE[key]

def _gpu_cwt_power(x, sfreq, per_pass=16):
    b = _gpu_cwt_bank(sfreq, x.shape[-1])
    out = []
    for a in range(0, x.shape[0], per_pass):
        sig = x[a:a + per_pass]
        m = sig.shape[0]
        conv = torch.fft.ifft(torch.fft.fft(sig, n=b['nfft'], dim=-1)[:, None, :] * b['kfft'][None], dim=-1)
        g = torch.gather(conv, 2, b['idx'].unsqueeze(0).expand(m, -1, -1))
        coef = -b['sqrt_s'][None, :, None] * (g[..., 1:] - g[..., :-1])
        out.append(coef.real ** 2 + coef.imag ** 2)
    return torch.cat(out, 0)

def _gpu_gasf(x):
    lo = x.min(dim=1, keepdim=True)[0]
    rng = x.max(dim=1, keepdim=True)[0] - lo
    xs = torch.where(rng < 1e-12, torch.zeros_like(x), 2 * (x - lo) / torch.where(rng < 1e-12, torch.ones_like(rng), rng) - 1)
    xs = xs.clamp(-1.0, 1.0)
    sq = torch.sqrt((1 - xs ** 2).clamp_min(0))
    return xs[:, :, None] * xs[:, None, :] - sq[:, :, None] * sq[:, None, :]

def _gpu_to_uint8(tiles, clip_percentile):
    flat = tiles.reshape(tiles.shape[0], -1)
    q = torch.tensor([clip_percentile / 100.0, 1 - clip_percentile / 100.0], dtype=flat.dtype, device=flat.device)
    p = torch.quantile(flat, q, dim=1)
    lo, hi = p[0][:, None], p[1][:, None]
    rng = hi - lo
    out = (flat.clamp(min=lo, max=hi) - lo) / torch.where(rng == 0, torch.ones_like(rng), rng) * 255
    out = torch.where(rng == 0, torch.zeros_like(out), out)
    return out.to(torch.uint8).reshape(tiles.shape)

def _stack_resize_cpu(u8, size):
    a = u8.cpu().numpy()
    B, R, H, W = a.shape
    return np.stack([cv2.resize(a[i].reshape(R * H, W), (size, size), interpolation=cv2.INTER_LINEAR) for i in range(B)])

def _db_tiles(power):
    return 10 * torch.log10(power + 1e-10)

@torch.no_grad()
def build_gate_tensors_batch(segments, sfreq, size=GATE_IMG_SIZE):
    segments = np.asarray(segments)
    B = segments.shape[0]
    # Do not average raw waveforms (avoids phase cancellation).
    x = torch.as_tensor(np.ascontiguousarray(segments), dtype=_GPU_DTYPE, device=DEVICE) * 1e6
    x_flat = x.reshape(B * 20, -1)

    stft_out = _gpu_stft_power(x_flat, sfreq)
    stft_pow = stft_out.reshape(B, 20, stft_out.shape[-2], stft_out.shape[-1])

    # Average the POWER maps spatially to form regions
    reg_stft = torch.stack([stft_pow[:, ch].mean(dim=1) for ch in REGIONAL_CHAINS], dim=1)
    reg_flat = reg_stft.reshape(B * 5, reg_stft.shape[-2], reg_stft.shape[-1])

    u8 = _gpu_to_uint8(_db_tiles(reg_flat), 2.5)
    img = _stack_resize_cpu(u8.reshape(B, 5, *u8.shape[1:]), size)
    return (img.astype(np.float32) / 255.0)[:, None, :, :]

@torch.no_grad()
def build_stage2_tensors_batch(segments, sfreq, size=STAGE2_IMG_SIZE):
    segments = np.asarray(segments)
    B = segments.shape[0]
    x = torch.as_tensor(np.ascontiguousarray(segments), dtype=_GPU_DTYPE, device=DEVICE) * 1e6
    x_flat = x.reshape(B * 20, -1)

    # STFT
    stft_out = _gpu_stft_power(x_flat, sfreq)
    stft_pow = stft_out.reshape(B, 20, stft_out.shape[-2], stft_out.shape[-1])
    reg_stft = torch.stack([stft_pow[:, ch].mean(dim=1) for ch in REGIONAL_CHAINS], dim=1)
    reg_stft_flat = reg_stft.reshape(B * 5, reg_stft.shape[-2], reg_stft.shape[-1])
    r = _gpu_to_uint8(_db_tiles(reg_stft_flat), 2.5)

    # CWT
    cwt_out = _gpu_cwt_power(x_flat, sfreq)
    cwt_pow = cwt_out.reshape(B, 20, cwt_out.shape[-2], cwt_out.shape[-1])
    reg_cwt = torch.stack([cwt_pow[:, ch].mean(dim=1) for ch in REGIONAL_CHAINS], dim=1)
    reg_cwt_flat = reg_cwt.reshape(B * 5, reg_cwt.shape[-2], reg_cwt.shape[-1])
    g = _gpu_to_uint8(_db_tiles(reg_cwt_flat), 2.0)

    # GASF
    gasf_out = _gpu_gasf(x_flat)
    gasf_map = gasf_out.reshape(B, 20, gasf_out.shape[-2], gasf_out.shape[-1])
    reg_gasf = torch.stack([gasf_map[:, ch].mean(dim=1) for ch in REGIONAL_CHAINS], dim=1)
    reg_gasf_flat = reg_gasf.reshape(B * 5, reg_gasf.shape[-2], reg_gasf.shape[-1])
    b = _gpu_to_uint8(reg_gasf_flat, 1.0)

    chans = [_stack_resize_cpu(t.reshape(B, 5, *t.shape[1:]), size) for t in (r, g, b)]
    return np.stack(chans, axis=1).astype(np.float32) / 255.0

def batched(items, n):
    for i in range(0, len(items), n): yield items[i:i + n]
