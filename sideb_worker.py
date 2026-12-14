"""
sideb_worker.py  —  runs the per-track VTA/HTA analysis in a short-lived process.

The analysis code retains memory after each track (and Python does not hand it
back to the OS), so running it inside the Streamlit server makes every run
bigger than the last. app.py therefore starts this script for a couple of
tracks at a time; when it exits, all of its memory is returned.

REV3 -- adds an optional second HTA method for the lateral tracks: the time
lead of R over L (positive = R leads) measured from the L/R cross-spectrum.
The conversion to a tracking angle is done in app.py (so the contact width and
static offset can be changed without re-running the analysis).

Usage (internal):  python sideb_worker.py job.json result.pkl
"""
import gc
import importlib.util
import json
import pickle
import sys
import warnings

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.signal import resample_poly


def load_core(core_path):
    spec = importlib.util.spec_from_file_location("vta_analyzer_core", core_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ═════════════════════════════════════════════════════════════════════════════
#  L/R TIMING  (second HTA method, lateral tracks only)
#  Time lead of R over L from the cross-spectrum, positive = R leads.
#  Phase-slope estimator: maximum-likelihood weighted GCC for a coarse lag,
#  then a weighted least-squares fit of the residual phase vs frequency.
#  Works unchanged for a 400/200 Hz + 4 kHz tone pair.
# ═════════════════════════════════════════════════════════════════════════════
NPERSEG = 8192
UP = 16
TIMING_P = dict(fmin=100.0, fmax=10000.0, max_lag_us=100.0, amp_exp=1.0,
                max_sigma_us=1.0, min_match=0.2)


def _csd_block(l, r, fs):
    kw = dict(window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2)
    f, pxy = signal.csd(l, r, fs, **kw)
    _, pxx = signal.welch(l, fs, **kw)
    _, pyy = signal.welch(r, fs, **kw)
    return f, pxy, pxx, pyy


def estimate_lead(f, pxy, pxx, pyy, fs, n_seg, P):
    """Returns (lead_s, sigma_s, signal_match). Positive lead = R earlier."""
    m = (f >= P["fmin"]) & (f <= P["fmax"])
    g2 = np.clip(np.abs(pxy) ** 2 / np.maximum(pxx * pyy, 1e-30), 0.0, 0.9995)
    amp = (pxx * pyy) ** 0.5
    logA = np.log(np.maximum(amp, 1e-30))
    cs = np.concatenate([[0.0], np.cumsum(logA)])
    ii = np.arange(len(f))
    hh = np.maximum(3, (0.25 * ii).astype(int))
    lo_, hi_ = np.clip(ii - hh, 0, len(f) - 1), np.clip(ii + hh, 0, len(f) - 1)
    amp = np.exp(P.get("amp_exp", 1.0) * (logA - (cs[hi_ + 1] - cs[lo_]) / (hi_ - lo_ + 1)))
    ml = g2 / (1.0 - g2) * amp
    C = np.where(m, ml, 0.0) * pxy / np.maximum(np.abs(pxy), 1e-30)
    n = NPERSEG * UP
    spec = np.zeros(n // 2 + 1, dtype=complex)
    spec[: len(C)] = C
    cc = np.fft.irfft(spec, n=n)
    k = int(P["max_lag_us"] * 1e-6 * fs * UP)
    idx = np.arange(-k, k + 1)
    seg = cc[idx % n]
    i = int(np.argmax(seg * (1.0 - 0.02 * np.abs(idx) / max(k, 1))))
    off = 0.0
    if 0 < i < len(seg) - 1:
        a_, b_, c_ = seg[i - 1], seg[i], seg[i + 1]
        den = a_ - 2 * b_ + c_
        off = 0.5 * (a_ - c_) / den if den != 0 else 0.0
    tau0 = ((idx[i] + off) / (fs * UP)) * -1.0
    wi = 2.0 * 0.75 * n_seg * g2 / (1.0 - g2) * amp
    d = np.angle(pxy * np.exp(-2j * np.pi * f * tau0))
    den = np.sum(wi[m] * f[m] ** 2)
    if den <= 0:
        return np.nan, np.inf, 0.0
    lead = tau0 + float(np.sum(wi[m] * d[m] * f[m]) / (2 * np.pi * den))
    sigma = 1.0 / (2 * np.pi * np.sqrt(den))
    match = float(np.sum(pxx[m] * g2[m]) / max(np.sum(pxx[m]), 1e-30))
    return lead, float(sigma), match


def timing_lead(l, r, fs, chunk_s=10.0, P=None):
    """Median time lead (R over L) of one track, from ~10 s blocks.
    Returns a dict (all times in microseconds)."""
    P = {**TIMING_P, **(P or {})}
    n = int(chunk_s * fs)
    if len(l) < 4 * NPERSEG:
        return None
    if len(l) < 2 * n:
        n = len(l)
    leads, sigs, matches = [], [], []
    nb = max(1, len(l) // n)
    n_seg = 1 + (n - NPERSEG) // (NPERSEG // 2)
    for b in range(nb):
        sl = slice(b * n, (b + 1) * n)
        f, pxy, pxx, pyy = _csd_block(l[sl], r[sl], fs)
        lead, sigma, match = estimate_lead(f, pxy, pxx, pyy, fs, n_seg, P)
        if match >= P["min_match"] and np.isfinite(sigma) and sigma * 1e6 <= P["max_sigma_us"]:
            leads.append(lead * 1e6); sigs.append(sigma * 1e6); matches.append(match)
    if not leads:
        return {"lead_us": float("nan"), "scatter_us": float("nan"), "sigma_us": float("nan"),
                "match": float("nan"), "n_ok": 0, "n": nb}
    return {"lead_us": float(np.median(leads)),
            "scatter_us": float(np.std(leads)) if len(leads) > 1 else 0.0,
            "sigma_us": float(np.median(sigs)), "match": float(np.median(matches)),
            "n_ok": len(leads), "n": nb}


def analyse_one(tr, path, fs, core, margin_frac, ds_factor):
    """Analyse L and R of one track. Returns (ch_results, error_messages)."""
    fs_eff = fs / ds_factor
    margin = (tr["t_end"] - tr["t_start"]) * margin_frac
    s0 = int((tr["t_start"] + margin) * fs)
    s1 = int((tr["t_end"] - margin) * fs)
    with sf.SoundFile(path) as f:
        f.seek(s0)
        blk = f.read(s1 - s0, dtype="float32", always_2d=True)
    ch_results, errors, raw = {}, [], {}
    for ch_idx, ch in enumerate(["L", "R"]):
        audio = blk[:, ch_idx].astype(np.float64)
        if ds_factor > 1:
            audio = resample_poly(audio, 1, ds_factor)
        raw[ch] = audio.copy()          # un-normalised, for the L/R timing method
        if len(audio) < fs_eff * 2:
            continue
        pk = np.max(np.abs(audio))
        if pk < 1e-6:
            continue
        audio = audio / pk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ch_results[ch] = core.analyse(
                    audio, fs_eff, channel=ch,
                    f_low=float(tr["f_mod"]), f_high=4000.0,
                    R=tr["radius_m"], V_low=tr["velocity"],
                    theta_r=tr["theta_r"],
                    modulation="lateral" if tr["is_lateral"] else "vertical",
                    verbose=False, _demo=False)
            except Exception as exc:                       # noqa: BLE001
                errors.append(f"ch {ch} failed: {exc}")
        del audio
    timing = None
    if tr["is_lateral"] and "L" in raw and "R" in raw:
        try:
            timing = timing_lead(raw["L"], raw["R"], fs_eff)
        except Exception as exc:                           # noqa: BLE001
            errors.append(f"timing failed: {exc}")
    del blk, raw
    gc.collect()
    return ch_results, errors, timing


def main():
    job_path, out_path = sys.argv[1], sys.argv[2]
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    core = load_core(job["core_path"])
    core.TURNTABLE_RPM = float(job["rpm"])
    out = []
    for item in job["items"]:
        ch_results, errors, timing = analyse_one(item["track"], job["wav_path"], job["fs"], core,
                                                 job["margin_frac"], job["ds_factor"])
        out.append({"index": item["index"], "ch_results": ch_results, "errors": errors,
                    "timing": timing})
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    main()
