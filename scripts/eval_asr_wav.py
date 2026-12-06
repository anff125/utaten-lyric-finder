"""End-to-end 16kHz WAV offline ASR + LyricSyncEngine benchmark CLI.

Pairs recorded 16kHz mono WAV files in ``data/recordings/`` with matching
JSONL trace metadata/lyrics/playback timelines in ``data/traces/``, replays
configurable sliding windows through ``faster-whisper`` and ``LyricSyncEngine``,
and outputs comparison tables aligned with ``eval_matching.py``.

Examples:
    python scripts/eval_asr_wav.py data/recordings --limit 1
    python scripts/eval_asr_wav.py data/recordings --exp "l3_none:model=large-v3,prompt=none,temp=0.0,max_tokens=64,no_ts=true" --exp "turbo_none:model=turbo,prompt=none,temp=0.0,max_tokens=64,no_ts=true"
    python scripts/eval_asr_wav.py data/recordings --export-json data/eval.json --resume --export-md docs/benchmarks/report.md
"""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable
import wave

import numpy as np
from rapidfuzz import fuzz
from scipy.signal import resample_poly

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from utaten_finder.audio.cuda_loader import prepare_windows_cuda_dll_paths  # noqa: E402

prepare_windows_cuda_dll_paths(report_progress=False)

import eval_matching  # noqa: E402
from utaten_finder.audio import asr_worker  # noqa: E402
from utaten_finder.audio.process_loopback import (  # noqa: E402
    apply_vocal_bandpass,
    downmix_to_mono,
)
from utaten_finder.core import config  # noqa: E402
from utaten_finder.lyrics.matching import (  # noqa: E402
    LyricSyncEngine,
    filter_asr_segments,
)
from utaten_finder.lyrics.phonology import ContinuousLyricsTimeline  # noqa: E402
from utaten_finder.lyrics.trace import (  # noqa: E402
    MatchTraceRecorder,
    load_trace,
    sanitize_trace_slug,
)

PROMPT_MODES: tuple[str, ...] = ("none", "1line", "keywords", "4lines", "auto")

MODEL_ALIASES: dict[str, str] = {
    "turbo": "turbo",
    "large-v3": "large-v3",
    "large": "large-v3",
    "kotoba": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "kotoba-v2.0": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "kotoba-whisper-v2.0": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "kotoba-whisper-v2.0-faster": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "medium": "medium",
    "small": "small",
    "base": "base",
}

_FNAME_STAMP_RE = re.compile(r"^(\d{8}_\d{6})_(.+)$")
_TRAILING_DUP_SUFFIX_RE = re.compile(r"_\d+$")
_RT_TAG_RE = re.compile(r"<rt\b[^>]*>.*?</rt>", re.IGNORECASE | re.DOTALL)
_RP_TAG_RE = re.compile(r"<rp\b[^>]*>.*?</rp>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_RUBY_BLOCK_RE = re.compile(r"<ruby\b[^>]*>(.*?)</ruby>", re.IGNORECASE | re.DOTALL)
_KEYWORD_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf々ヶ]+"
    r"|[\u30a1-\u30faー]{2,}"
    r"|[A-Za-z][A-Za-z0-9'-]{1,}"
)


def resolve_model_alias(model_name: str) -> str:
    """Resolve short benchmark model aliases or UI labels to faster-whisper model IDs."""
    raw = (model_name or "").strip()
    if not raw:
        return config.ASR_MODEL_SIZE
    mapped = config.get_model_id_from_display(raw)
    return MODEL_ALIASES.get(mapped.lower(), mapped)


def _short_model_label(model_id: str) -> str:
    low = model_id.lower()
    if "kotoba" in low:
        return "kotoba-v2.0"
    if low == "mobiuslabsgmbh/faster-whisper-large-v3-turbo":
        return "turbo"
    return model_id


def _parse_bool(value: str) -> bool:
    norm = (value or "").strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"布林參數必須為 true/false，收到: {value!r}")


def parse_temperature_spec(
    raw: str | float | list[float] | tuple[float, ...] | None,
) -> float | tuple[float, ...] | None:
    """Parse ``default``/``none``, single float, or ``+``/``,`` separated fallback tuple."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, (list, tuple)):
        vals = tuple(float(v) for v in raw)
        return vals[0] if len(vals) == 1 else (vals or None)

    text = str(raw).strip()
    if not text or text.lower() in {"default", "none", "auto"}:
        return None

    sep = "+" if "+" in text else ","
    parts = [p.strip() for p in text.split(sep) if p.strip()]
    if not parts:
        return None
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"temperature 數值無效: {raw!r}") from exc
    return vals[0] if len(vals) == 1 else vals


def _format_temp_for_display(
    temp: float | tuple[float, ...] | list[float] | None,
) -> str:
    if temp is None:
        return "default"
    if isinstance(temp, (list, tuple)):
        return ",".join(f"{float(v):g}" for v in temp)
    return f"{float(temp):g}"


@dataclass(frozen=True)
class ExperimentConfig:
    """Full ASR + matcher configuration for one offline WAV evaluation run."""

    label: str
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "default"
    prompt_mode: str = "auto"
    prompt_max_chars: int = 0
    temperature: float | tuple[float, ...] | None = None
    max_new_tokens: int | None = None
    beam_size: int = 5
    best_of: int = 5
    without_timestamps: bool = False
    bandpass: bool = False
    block_seconds: float = 3.0
    step_seconds: float = 1.5
    strategy: str = "beam_pos_prior"
    asr_filter: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to JSON-friendly dict (excluding display label)."""
        temp_val: float | list[float] | None
        if isinstance(self.temperature, tuple):
            temp_val = [float(v) for v in self.temperature]
        elif self.temperature is not None:
            temp_val = float(self.temperature)
        else:
            temp_val = None
        return {
            "model": self.model,
            "device": self.device,
            "compute_type": self.compute_type,
            "prompt_mode": self.prompt_mode,
            "prompt_max_chars": int(self.prompt_max_chars),
            "temperature": temp_val,
            "max_new_tokens": (
                int(self.max_new_tokens) if self.max_new_tokens is not None else None
            ),
            "beam_size": int(self.beam_size),
            "best_of": int(self.best_of),
            "without_timestamps": bool(self.without_timestamps),
            "bandpass": bool(self.bandpass),
            "block_seconds": float(self.block_seconds),
            "step_seconds": float(self.step_seconds),
            "strategy": str(self.strategy),
            "asr_filter": bool(self.asr_filter),
        }


def _default_experiment_label(cfg: ExperimentConfig) -> str:
    temp_tag = (
        "tdef"
        if cfg.temperature is None
        else (
            f"t{cfg.temperature:g}"
            if isinstance(cfg.temperature, (int, float))
            else "t" + "+".join(f"{v:g}" for v in cfg.temperature)
        )
    )
    parts = [_short_model_label(cfg.model), cfg.prompt_mode, temp_tag]
    if cfg.max_new_tokens is not None:
        parts.append(f"tok{cfg.max_new_tokens}")
    if cfg.beam_size != 5:
        parts.append(f"b{cfg.beam_size}")
    if cfg.without_timestamps:
        parts.append("nots")
    if cfg.bandpass:
        parts.append("bp")
    if abs(cfg.block_seconds - 3.0) > 1e-6 or abs(cfg.step_seconds - 1.5) > 1e-6:
        parts.append(f"w{cfg.block_seconds:g}/{cfg.step_seconds:g}")
    return "_".join(parts)


def parse_experiment_spec(
    raw_spec: str, defaults: ExperimentConfig
) -> ExperimentConfig:
    """Parse ``[label:]key=value,...`` experiment overrides on top of ``defaults``."""
    spec_text = (raw_spec or "").strip()
    if not spec_text:
        raise ValueError("實驗規格不可為空")

    custom_label = ""
    kv_str = spec_text
    if ":" in spec_text:
        head, tail = spec_text.split(":", 1)
        if "=" not in head:
            custom_label = head.strip()
            kv_str = tail.strip()

    updates: dict[str, Any] = {}
    if kv_str:
        for pair in kv_str.split(","):
            item = pair.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"實驗參數格式錯誤 '{item}'，應為 key=value")
            key_raw, val_raw = item.split("=", 1)
            key = key_raw.strip().lower()
            val = val_raw.strip()

            if key == "model":
                updates["model"] = resolve_model_alias(val)
            elif key == "device":
                updates["device"] = val.lower()
            elif key in {"compute", "compute_type"}:
                updates["compute_type"] = val.lower()
            elif key in {"prompt", "prompt_mode"}:
                pm = val.lower()
                if pm not in PROMPT_MODES:
                    raise ValueError(
                        f"prompt_mode 必須為 {', '.join(PROMPT_MODES)}，收到: {val!r}"
                    )
                updates["prompt_mode"] = pm
            elif key in {"prompt_chars", "prompt_max_chars"}:
                updates["prompt_max_chars"] = max(0, int(val))
            elif key in {"temp", "temperature"}:
                updates["temperature"] = parse_temperature_spec(val)
            elif key in {"max_tokens", "max_new_tokens"}:
                updates["max_new_tokens"] = (
                    None
                    if val.lower() in {"none", "default", "0", ""}
                    else max(1, int(val))
                )
            elif key in {"beam", "beam_size"}:
                updates["beam_size"] = max(1, int(val))
            elif key == "best_of":
                updates["best_of"] = max(1, int(val))
            elif key in {"no_ts", "without_timestamps"}:
                updates["without_timestamps"] = _parse_bool(val)
            elif key == "bandpass":
                updates["bandpass"] = _parse_bool(val)
            elif key in {"block", "block_seconds"}:
                bval = float(val)
                if bval <= 0:
                    raise ValueError(f"block_seconds 必須 > 0，收到: {val!r}")
                updates["block_seconds"] = bval
            elif key in {"step", "step_seconds"}:
                sval = float(val)
                if sval <= 0:
                    raise ValueError(f"step_seconds 必須 > 0，收到: {val!r}")
                updates["step_seconds"] = sval
            elif key == "strategy":
                eval_matching.parse_strategy_spec(val)
                updates["strategy"] = val
            elif key == "asr_filter":
                updates["asr_filter"] = _parse_bool(val)
            else:
                raise ValueError(f"不支援的實驗參數 '{key}'")

    merged = replace(defaults, **updates)
    label = custom_label or _default_experiment_label(merged)
    return replace(merged, label=label)


@dataclass(frozen=True)
class WavTracePair:
    """Resolved pairing between one 16kHz WAV file and its companion trace."""

    wav_path: Path
    trace_path: Path
    slug: str
    dt_sec: float | None
    wav_duration_sec: float
    sample_rate: int
    playback_aligned: bool


def parse_recording_filename(path: Path) -> tuple[datetime | None, str, str]:
    """Extract ``(timestamp, raw_slug, base_slug)`` from a recording or trace stem."""
    stem = path.stem
    m = _FNAME_STAMP_RE.match(stem)
    if not m:
        base = _TRAILING_DUP_SUFFIX_RE.sub("", stem) or stem
        return None, stem, base
    try:
        ts = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        ts = None
    raw_slug = m.group(2)
    base_slug = _TRAILING_DUP_SUFFIX_RE.sub("", raw_slug) or raw_slug
    return ts, raw_slug, base_slug


def _read_wav_header_info(wav_path: Path) -> tuple[int, float]:
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = int(wf.getframerate())
        nframes = int(wf.getnframes())
    duration = (nframes / sample_rate) if sample_rate > 0 else 0.0
    return sample_rate, round(duration, 3)


def _resolve_wav_paths(raw_paths: list[str], name_filter: str = "") -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    flt = name_filter.strip().lower()

    for raw in raw_paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"找不到錄音路徑: {path}")
        if path.is_dir():
            candidates = sorted(path.rglob("*.wav"), key=lambda p: p.name)
        else:
            candidates = [path]
        for cand in candidates:
            norm = cand.resolve()
            if norm in seen:
                continue
            if flt and flt not in cand.name.lower():
                continue
            seen.add(norm)
            resolved.append(cand)

    if not resolved:
        raise FileNotFoundError("指定的路徑下找不到任何 .wav 錄音檔")
    return resolved


def _extract_trace_track_slug(trace_path: Path) -> str:
    try:
        with open(trace_path, "r", encoding="utf-8") as fp:
            first_line = fp.readline().strip()
        if not first_line:
            return ""
        header = json.loads(first_line)
        track = header.get("track") or {}
        artist = str(track.get("artist_name") or track.get("artist") or "").strip()
        title = str(track.get("song_name") or track.get("title") or "").strip()
        if artist and title:
            return sanitize_trace_slug(f"{artist}_{title}")
        if title or artist:
            return sanitize_trace_slug(title or artist)
    except Exception:
        return ""
    return ""


def pair_recordings_with_traces(
    recording_paths: list[str] | list[Path],
    traces_dir: Path | str,
    *,
    explicit_trace: Path | str | None = None,
    max_aligned_diff_sec: float = 120.0,
    strict_pairing: bool = False,
    name_filter: str = "",
) -> tuple[list[WavTracePair], list[Path]]:
    """Pair WAV recordings with JSONL traces using slug and timestamp proximity."""
    wav_paths = _resolve_wav_paths(
        [str(p) for p in recording_paths], name_filter=name_filter
    )

    if explicit_trace is not None:
        trace_path = Path(explicit_trace)
        if not trace_path.is_file():
            raise FileNotFoundError(f"找不到指定的 Trace 檔案: {trace_path}")
        if len(wav_paths) != 1:
            raise ValueError(
                f"指定 --trace 時僅能評測單一 WAV 檔案，目前共 {len(wav_paths)} 個"
            )
        wav_path = wav_paths[0]
        wav_ts, raw_slug, _ = parse_recording_filename(wav_path)
        trace_ts, _, _ = parse_recording_filename(trace_path)
        dt_sec = (
            (wav_ts - trace_ts).total_seconds()
            if (wav_ts is not None and trace_ts is not None)
            else None
        )
        aligned = dt_sec is None or abs(dt_sec) <= max_aligned_diff_sec
        if strict_pairing and not aligned:
            return [], [wav_path]
        sr, dur = _read_wav_header_info(wav_path)
        return (
            [
                WavTracePair(
                    wav_path=wav_path,
                    trace_path=trace_path,
                    slug=raw_slug,
                    dt_sec=dt_sec,
                    wav_duration_sec=dur,
                    sample_rate=sr,
                    playback_aligned=aligned,
                )
            ],
            [],
        )

    t_dir = Path(traces_dir)
    if not t_dir.is_dir():
        raise FileNotFoundError(f"找不到 Trace 目錄: {t_dir}")

    trace_index: list[tuple[Path, datetime | None, str, str]] = []
    for tp in sorted(t_dir.rglob("*.jsonl"), key=lambda p: p.name):
        tts, traw, tbase = parse_recording_filename(tp)
        trace_index.append((tp, tts, traw, tbase))

    if not trace_index:
        raise FileNotFoundError(f"Trace 目錄下沒有 .jsonl 檔案: {t_dir}")

    paired: list[WavTracePair] = []
    unpaired: list[Path] = []
    header_slug_cache: dict[Path, str] | None = None

    for wav_path in wav_paths:
        wav_ts, w_raw, w_base = parse_recording_filename(wav_path)

        cands = [item for item in trace_index if item[2] == w_raw]
        if not cands:
            cands = [item for item in trace_index if item[3] == w_base]
        if not cands:
            if header_slug_cache is None:
                header_slug_cache = {
                    tp: _extract_trace_track_slug(tp)
                    for tp, _, _, _ in trace_index
                }
            cands = [
                item
                for item in trace_index
                if header_slug_cache.get(item[0]) in {w_raw, w_base}
            ]

        if not cands:
            unpaired.append(wav_path)
            continue

        def _rank(item: tuple[Path, datetime | None, str, str]) -> tuple[int, float, str]:
            tp, tts, _, _ = item
            if wav_ts is None or tts is None:
                return (2, float("inf"), tp.name)
            dt = (wav_ts - tts).total_seconds()
            in_expected_window = 0 if (-10.0 <= dt <= 60.0) else 1
            return (in_expected_window, abs(dt), tp.name)

        best_tp, best_tts, _, _ = min(cands, key=_rank)
        dt_sec = (
            (wav_ts - best_tts).total_seconds()
            if (wav_ts is not None and best_tts is not None)
            else None
        )
        aligned = dt_sec is not None and abs(dt_sec) <= max_aligned_diff_sec
        if strict_pairing and not aligned:
            unpaired.append(wav_path)
            continue

        sr, dur = _read_wav_header_info(wav_path)
        paired.append(
            WavTracePair(
                wav_path=wav_path,
                trace_path=best_tp,
                slug=w_raw,
                dt_sec=dt_sec,
                wav_duration_sec=dur,
                sample_rate=sr,
                playback_aligned=aligned,
            )
        )

    return paired, unpaired


def load_wav_mono_float32(
    wav_path: Path, target_sample_rate: int = 16000
) -> np.ndarray:
    """Decode PCM WAV (8/16/32-bit, mono/stereo) into mono float32 in ``[-1, 1]``."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        framerate = int(wf.getframerate())
        nframes = int(wf.getnframes())
        raw_bytes = wf.readframes(nframes)

    if not raw_bytes or framerate <= 0:
        return np.empty(0, dtype=np.float32)

    if sampwidth == 1:
        pcm = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支援的 WAV 取樣位元寬度: {sampwidth} bytes ({wav_path})")

    if channels > 1:
        pcm = downmix_to_mono(pcm, channels)

    if framerate != target_sample_rate and pcm.size > 0:
        gcd_val = math.gcd(framerate, target_sample_rate)
        up = target_sample_rate // gcd_val
        down = framerate // gcd_val
        pcm = resample_poly(pcm, up, down).astype(np.float32)

    return np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False)


def iter_sliding_windows(
    samples: np.ndarray,
    sample_rate: int,
    block_seconds: float,
    step_seconds: float,
) -> list[tuple[int, float, np.ndarray]]:
    """Slice mono float32 samples into sliding windows ``(idx, end_sec, chunk)``."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return []

    block_frames = max(1, int(round(block_seconds * sample_rate)))
    step_frames = max(1, int(round(step_seconds * sample_rate)))

    if arr.size < block_frames:
        padded = np.zeros(block_frames, dtype=np.float32)
        padded[: arr.size] = arr
        return [(0, arr.size / float(sample_rate), padded)]

    windows: list[tuple[int, float, np.ndarray]] = []
    start = 0
    idx = 0
    while start + block_frames <= arr.size:
        end = start + block_frames
        windows.append((idx, end / float(sample_rate), arr[start:end].copy()))
        idx += 1
        start += step_frames

    last_end = start - step_frames + block_frames
    trailing = arr.size - last_end
    if trailing >= max(1, int(round(step_frames * 0.5))):
        windows.append(
            (idx, arr.size / float(sample_rate), arr[-block_frames:].copy())
        )

    return windows


def build_playback_timeline(trace_data: dict[str, Any]) -> dict[str, Any]:
    """Extract clean primary-track playback steps from a paired JSONL trace."""
    events_list = trace_data.get("events") or []
    asr_steps = [ev for ev in events_list if ev.get("type") == "asr_step"]
    if not asr_steps:
        return {"primary_duration_ms": None, "steps": []}

    dur_counts: Counter[int] = Counter()
    for ev in asr_steps:
        pb = ev.get("playback") or {}
        dur = pb.get("duration_ms")
        if dur is not None and int(dur) > 0:
            dur_counts[int(dur)] += 1

    primary_duration_ms = dur_counts.most_common(1)[0][0] if dur_counts else None

    clean_steps: list[dict[str, Any]] = []
    for ev in asr_steps:
        pb = ev.get("playback") or {}
        dur = pb.get("duration_ms")
        if (
            primary_duration_ms is not None
            and dur is not None
            and int(dur) > 0
            and int(dur) != primary_duration_ms
        ):
            continue
        est_ms = pb.get("estimated_progress_ms")
        sp_ms = pb.get("spotify_progress_ms")
        if est_ms is None and sp_ms is None and dur is None:
            continue
        clean_steps.append(
            {
                "elapsed_sec": float(ev.get("elapsed_sec") or 0.0),
                "spotify_progress_ms": int(sp_ms) if sp_ms is not None else None,
                "estimated_progress_ms": (
                    int(est_ms)
                    if est_ms is not None
                    else (int(sp_ms) if sp_ms is not None else None)
                ),
                "duration_ms": int(dur) if dur is not None else primary_duration_ms,
                "is_playing": bool(pb.get("is_playing", True)),
            }
        )

    return {
        "primary_duration_ms": primary_duration_ms,
        "steps": clean_steps,
    }


def interpolate_playback_and_clock(
    timeline: dict[str, Any],
    wav_end_sec: float,
    wav_duration_sec: float,
    *,
    playback_aligned: bool,
) -> tuple[float, dict[str, Any]]:
    """Map current WAV window timestamp onto recorded clock and playback progress."""
    steps = timeline.get("steps") or []
    if not playback_aligned or not steps:
        return float(wav_end_sec), {}

    n = len(steps)
    frac = (
        min(1.0, max(0.0, float(wav_end_sec) / float(wav_duration_sec)))
        if wav_duration_sec > 0.0
        else 0.0
    )
    if n == 1:
        pos = 0.0
    else:
        pos = min(float(n - 1), max(0.0, frac * float(n) - 1.0))

    lo = int(math.floor(pos))
    hi = min(n - 1, int(math.ceil(pos)))
    alpha = pos - float(lo)

    s_lo = steps[lo]
    s_hi = steps[hi]
    elapsed_sec = s_lo["elapsed_sec"] + alpha * (
        s_hi["elapsed_sec"] - s_lo["elapsed_sec"]
    )

    est_lo = s_lo.get("estimated_progress_ms")
    est_hi = s_hi.get("estimated_progress_ms")
    if est_lo is not None and est_hi is not None:
        est_ms: int | None = int(round(est_lo + alpha * (est_hi - est_lo)))
    else:
        est_ms = est_lo if est_lo is not None else est_hi

    dur_ms = s_lo.get("duration_ms") or timeline.get("primary_duration_ms")
    if est_ms is not None and dur_ms is not None and dur_ms > 0:
        est_ms = max(0, min(int(dur_ms), est_ms))

    playback = {
        "spotify_progress_ms": s_lo.get("spotify_progress_ms"),
        "estimated_progress_ms": est_ms,
        "duration_ms": dur_ms,
        "is_playing": bool(s_lo.get("is_playing", True)),
    }
    return round(elapsed_sec, 4), playback


def extract_keywords_prompt(
    lyrics: list[dict[str, Any]],
    start_idx: int,
    *,
    max_lines: int = 4,
    max_chars: int = 32,
    max_keywords: int = 6,
) -> str:
    """Extract concise kanji/katakana/English vocabulary hints without comma-joined lines."""
    if not lyrics or max_lines <= 0 or max_chars <= 0 or max_keywords <= 0:
        return ""

    start = max(0, int(start_idx))
    keywords: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    def _try_add(tok: str) -> bool:
        nonlocal total_chars
        cleaned = tok.strip()
        if not cleaned:
            return False
        low = cleaned.lower()
        if low in seen:
            return False
        sep = 1 if keywords else 0
        if (total_chars + sep + len(cleaned)) > max_chars:
            return False
        seen.add(low)
        keywords.append(cleaned)
        total_chars += sep + len(cleaned)
        return len(keywords) >= max_keywords

    for line in lyrics[start : start + max_lines]:
        ruby_html = str(line.get("ruby_html") or "")
        orig = str(line.get("original") or "").strip()

        if ruby_html:
            for block in _RUBY_BLOCK_RE.findall(ruby_html):
                base_only = _RP_TAG_RE.sub("", _RT_TAG_RE.sub("", block))
                base_only = _HTML_TAG_RE.sub("", base_only).strip()
                if base_only and not re.fullmatch(r"[\u3041-\u3096ー]+", base_only):
                    if _try_add(base_only):
                        return " ".join(keywords)

        for tok in _KEYWORD_TOKEN_RE.findall(orig):
            if len(tok) < 2:
                continue
            if _try_add(tok):
                return " ".join(keywords)

    return " ".join(keywords)


def build_experiment_prompt(
    engine: LyricSyncEngine,
    lyrics: list[dict[str, Any]],
    exp: ExperimentConfig,
) -> str:
    """Construct the ``initial_prompt`` string for the given experiment mode."""
    mode = exp.prompt_mode
    if mode == "auto":
        mode = "none" if config.is_distilled_asr_model(exp.model) else "1line"

    if mode == "none":
        return ""
    if mode == "4lines":
        max_chars = exp.prompt_max_chars if exp.prompt_max_chars > 0 else 120
        return engine.get_upcoming_prompt(max_lines=4, max_chars=max_chars)
    if mode == "1line":
        max_chars = exp.prompt_max_chars if exp.prompt_max_chars > 0 else 25
        return engine.get_upcoming_prompt(max_lines=1, max_chars=max_chars)
    if mode == "keywords":
        max_chars = exp.prompt_max_chars if exp.prompt_max_chars > 0 else 32
        start_idx = max(0, engine.get_current_index() + 1)
        return extract_keywords_prompt(
            lyrics, start_idx, max_lines=4, max_chars=max_chars
        )
    return ""


def build_experiment_transcribe_kwargs(
    exp: ExperimentConfig, initial_prompt: str
) -> dict[str, Any]:
    """Construct ``WhisperModel.transcribe`` keyword arguments for one experiment."""
    kwargs: dict[str, Any] = {
        "language": config.ASR_LANGUAGE,
        "vad_filter": False,
        "beam_size": max(1, int(exp.beam_size)),
        "best_of": max(1, int(exp.best_of)),
        "condition_on_previous_text": False,
        "without_timestamps": bool(exp.without_timestamps),
    }
    if exp.temperature is not None:
        kwargs["temperature"] = exp.temperature
    if exp.max_new_tokens is not None:
        kwargs["max_new_tokens"] = int(exp.max_new_tokens)
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    return kwargs


def _extract_segment_details(segments: Any) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for segment in segments:
        if segment is None:
            continue
        details.append(
            {
                "text": str(getattr(segment, "text", "") or ""),
                "start": asr_worker._safe_float(getattr(segment, "start", None), 3),
                "end": asr_worker._safe_float(getattr(segment, "end", None), 3),
                "avg_logprob": asr_worker._safe_float(
                    getattr(segment, "avg_logprob", None), 4
                ),
                "no_speech_prob": asr_worker._safe_float(
                    getattr(segment, "no_speech_prob", None), 4
                ),
                "compression_ratio": asr_worker._safe_float(
                    getattr(segment, "compression_ratio", None), 4
                ),
            }
        )
    return details


class WhisperModelManager:
    """Lazy single-active-model cache with CUDA->CPU fallback and VRAM cleanup."""

    def __init__(self) -> None:
        self._active_key: tuple[str, str, str] | None = None
        self._active_model: Any = None
        self._active_device_mode: str = ""

    def release(self) -> None:
        if self._active_model is not None:
            self._active_model = None
            self._active_key = None
            self._active_device_mode = ""
            gc.collect()

    def get_transcriber(
        self, model_id: str, device: str = "auto", compute_type: str = "default"
    ) -> tuple[Callable[[np.ndarray, dict[str, Any]], tuple[list[dict[str, Any]], float]], str]:
        resolved_id = resolve_model_alias(model_id)
        key = (resolved_id, device, compute_type)
        if self._active_key != key or self._active_model is None:
            self.release()
            from faster_whisper import WhisperModel
            import faster_whisper.utils

            model_path = asr_worker.resolve_whisper_model_path(
                resolved_id,
                download_fn=faster_whisper.utils.download_model,
            )
            print(
                f"🔄 [Model] 載入 Whisper 模型: {resolved_id} "
                f"(device={device}, compute_type={compute_type})...",
                flush=True,
            )
            try:
                model = WhisperModel(
                    model_size_or_path=model_path,
                    device=device,
                    compute_type=compute_type,
                )
                dummy = np.zeros(16000, dtype=np.float32)
                warm_segs, _ = model.transcribe(dummy, language=config.ASR_LANGUAGE)
                _ = list(warm_segs)
                active_device = asr_worker._resolve_model_device(model)
            except Exception as exc:
                err_low = str(exc).lower()
                if device != "cpu" and any(
                    tok in err_low
                    for tok in ("cublas", "cudnn", "cuda", "loadlibrary", "cannot be loaded")
                ):
                    print(f"⚠️ [Model] GPU 載入/暖身失敗，自動切換 CPU (int8): {exc}")
                    model = WhisperModel(
                        model_size_or_path=model_path,
                        device="cpu",
                        compute_type="int8",
                    )
                    dummy = np.zeros(16000, dtype=np.float32)
                    warm_segs, _ = model.transcribe(dummy, language=config.ASR_LANGUAGE)
                    _ = list(warm_segs)
                    active_device = "cpu"
                else:
                    raise

            self._active_model = model
            self._active_key = key
            self._active_device_mode = active_device
            print(f"✅ [Model] {resolved_id} 已就緒 ({active_device})", flush=True)

        active_model = self._active_model
        active_mode = self._active_device_mode

        def _transcribe(
            audio_chunk: np.ndarray, transcribe_kwargs: dict[str, Any]
        ) -> tuple[list[dict[str, Any]], float]:
            t0 = time.perf_counter()
            segments, _ = active_model.transcribe(audio_chunk, **transcribe_kwargs)
            details = _extract_segment_details(segments)
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return details, infer_ms

        return _transcribe, active_mode


def _build_lyrics_corpus(lyrics: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for line in lyrics:
        for key in ("original", "normalized", "reading"):
            val = str(line.get(key) or "").strip()
            if val:
                parts.append(val.lower())
                norm = re.sub(r"[\s\u3000、。,.!！?？『』「」\\ー〜~…-]", "", val.lower())
                if norm:
                    parts.append(norm)
    return "\n".join(parts)


def _is_prompt_echo(result_text: str, initial_prompt: str) -> bool:
    if not result_text or not initial_prompt:
        return False
    text = result_text.strip()
    if len(text) < 15:
        return False
    if len(text) < 35 and "、" not in text:
        return False
    return float(fuzz.partial_ratio(text, initial_prompt)) >= 85.0


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def evaluate_pair(
    pair: WavTracePair,
    trace_data: dict[str, Any],
    exp: ExperimentConfig,
    transcriber: Callable[[np.ndarray, dict[str, Any]], tuple[list[dict[str, Any]], float]],
    *,
    device_mode: str = "",
    export_trace_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay one paired WAV + Trace through Whisper and ``LyricSyncEngine``."""
    session_start = trace_data["session_start"]
    track_meta = dict(session_start.get("track") or {})
    lyrics = list(session_start.get("lyrics") or [])
    playback_tl = build_playback_timeline(trace_data)

    spec = eval_matching.parse_strategy_spec(exp.strategy)
    eval_spec = eval_matching.StrategySpec(
        raw=spec.raw,
        name=spec.name,
        params={**spec.params, "asr_segment_filter": False},
    )
    strategy = eval_matching.STRATEGIES[eval_spec.name](eval_spec)

    clock = eval_matching.VirtualClock(0.0)
    synthetic_session = {
        "track": track_meta,
        "asr_config": {
            "model": exp.model,
            "block_seconds": exp.block_seconds,
            "step_seconds": exp.step_seconds,
        },
        "matcher_config": {},
        "initial_state": {
            "lazy_opened": False,
            "current_index": -1,
            "buffer": "",
            "last_success_normalized": "",
            "last_success_recognized": "",
        },
    }
    strategy.reset(lyrics, synthetic_session, clock)
    engine = strategy.engine if isinstance(strategy, eval_matching.BaselineStrategy) else None
    if engine is None:
        raise RuntimeError(f"策略 '{exp.strategy}' 無法取得 LyricSyncEngine 實例")

    match_keys = [
        engine._to_match_key(str(line.get("normalized") or ""))
        for line in engine._lyrics
    ]
    timeline_map = ContinuousLyricsTimeline(match_keys)
    lyrics_corpus = _build_lyrics_corpus(engine._lyrics)

    trace_recorder: MatchTraceRecorder | None = None
    if export_trace_dir is not None:
        trace_recorder = MatchTraceRecorder(
            traces_dir=export_trace_dir,
            is_enabled_fn=lambda: True,
            clock=clock,
            max_files=0,
        )
        trace_recorder.start_session(
            track_meta,
            engine._lyrics,
            asr_config={
                "model": exp.model,
                "device": device_mode or exp.device,
                "block_seconds": exp.block_seconds,
                "step_seconds": exp.step_seconds,
                "prompt_mode": exp.prompt_mode,
                "temperature": exp.temperature,
                "max_new_tokens": exp.max_new_tokens,
                "beam_size": exp.beam_size,
                "best_of": exp.best_of,
                "without_timestamps": exp.without_timestamps,
                "vocal_bandpass_enabled": exp.bandpass,
            },
            matcher_config=engine.get_matcher_config(),
            event_time=0.0,
        )

    samples = load_wav_mono_float32(pair.wav_path, target_sample_rate=config.ASR_SAMPLE_RATE)
    windows = iter_sliding_windows(
        samples,
        config.ASR_SAMPLE_RATE,
        exp.block_seconds,
        exp.step_seconds,
    )

    step_budget_ms = float(exp.step_seconds) * 1000.0
    matched_unique_lines: set[int] = set()
    match_scores: list[float] = []
    infer_ms_values: list[float] = []
    ahead_drifts: list[float] = []

    asr_steps = 0
    non_empty_steps = 0
    silent_windows_skipped = 0
    filtered_empty_steps = 0
    matches_p1 = 0
    matches_p2 = 0
    matches_p3 = 0
    sequential_advances = 0
    jump_advances = 0
    jump_4plus_count = 0
    max_jump = 0
    rewind_advances = 0
    severe_ahead_count = 0
    infer_over_2s_count = 0
    infer_over_budget_count = 0
    prompt_echo_steps = 0
    prev_matched_index: int | None = None
    last_match_elapsed_sec: float | None = None
    last_event_elapsed_sec: float = 0.0
    trailing_non_empty_steps = 0
    max_playback_ratio: float | None = None

    timeline_rows: list[dict[str, Any]] = []

    for _, wav_end_sec, chunk in windows:
        audio_data = np.clip(chunk, -1.0, 1.0).astype(np.float32)
        if exp.bandpass:
            audio_data = apply_vocal_bandpass(
                audio_data,
                sample_rate=config.ASR_SAMPLE_RATE,
                lowcut_hz=float(getattr(config, "ASR_VOCAL_BANDPASS_LOW_HZ", 80.0)),
                highcut_hz=float(getattr(config, "ASR_VOCAL_BANDPASS_HIGH_HZ", 7600.0)),
            )

        if float(np.mean(np.abs(audio_data))) < 0.0001:
            silent_windows_skipped += 1
            continue

        audio_rms, audio_peak, _ = asr_worker.compute_audio_level(audio_data)
        clock_sec, playback = interpolate_playback_and_clock(
            playback_tl,
            wav_end_sec,
            pair.wav_duration_sec,
            playback_aligned=pair.playback_aligned,
        )
        clock.now = clock_sec
        strategy.update_playback_progress(playback)

        initial_prompt = build_experiment_prompt(engine, engine._lyrics, exp)
        transcribe_kwargs = build_experiment_transcribe_kwargs(exp, initial_prompt)
        segment_details, infer_ms = transcriber(audio_data, transcribe_kwargs)

        logprobs = [
            s["avg_logprob"] for s in segment_details if s["avg_logprob"] is not None
        ]
        no_speeches = [
            s["no_speech_prob"] for s in segment_details if s["no_speech_prob"] is not None
        ]
        comp_ratios = [
            s["compression_ratio"]
            for s in segment_details
            if s["compression_ratio"] is not None
        ]

        if exp.asr_filter:
            prompt_lines_for_filter = (
                [initial_prompt]
                if (
                    exp.prompt_mode == "1line"
                    or (
                        exp.prompt_mode == "auto"
                        and not config.is_distilled_asr_model(exp.model)
                    )
                )
                else None
            )
            filter_res = filter_asr_segments(
                segment_details,
                lyrics_corpus=lyrics_corpus,
                min_avg_logprob=float(getattr(config, "ASR_MIN_AVG_LOGPROB", -0.90)),
                max_no_speech_prob=float(getattr(config, "ASR_MAX_NO_SPEECH_PROB", 0.60)),
                max_compression_ratio=float(
                    getattr(config, "ASR_MAX_COMPRESSION_RATIO", 2.0)
                ),
                initial_prompt=initial_prompt,
                prompt_lines=prompt_lines_for_filter,
                filter_prompt_echo=bool(
                    getattr(config, "ASR_PROMPT_ECHO_FILTER_ENABLED", True)
                ),
                prompt_echo_max_chars=int(
                    getattr(config, "ASR_PROMPT_ECHO_MAX_CHARS", 35)
                ),
                prompt_echo_similarity=float(
                    getattr(config, "ASR_PROMPT_ECHO_SIMILARITY", 0.85)
                ),
                prompt_echo_min_clauses=int(
                    getattr(config, "ASR_PROMPT_ECHO_MIN_CLAUSES", 2)
                ),
            )
            result_text = filter_res["text"]
            raw_before = filter_res["raw_text_before_filter"]
            hallucinations_removed = filter_res["hallucinations_removed"]
            filtered_segments = filter_res["filtered_segments"]
        else:
            raw_before = "".join(str(s.get("text") or "") for s in segment_details).strip()
            result_text = raw_before
            hallucinations_removed = []
            filtered_segments = []

        asr_meta: dict[str, Any] = {
            "text": result_text,
            "raw_text_before_filter": raw_before,
            "hallucinations_removed": hallucinations_removed,
            "filtered_segments": filtered_segments,
            "segment_filtered": bool(exp.asr_filter),
            "initial_prompt": initial_prompt,
            "infer_ms": infer_ms,
            "audio_rms": round(audio_rms, 4),
            "audio_peak": round(audio_peak, 4),
            "device_mode": device_mode or exp.device,
            "model": exp.model,
            "segments": segment_details,
            "avg_logprob_mean": round(sum(logprobs) / len(logprobs), 4)
            if logprobs
            else None,
            "no_speech_prob_max": round(max(no_speeches), 4) if no_speeches else None,
            "compression_ratio_max": round(max(comp_ratios), 4)
            if comp_ratios
            else None,
        }

        asr_steps += 1
        infer_ms_values.append(float(infer_ms))
        if infer_ms > 2000.0:
            infer_over_2s_count += 1
        if infer_ms > step_budget_ms:
            infer_over_budget_count += 1

        if result_text.strip():
            non_empty_steps += 1
        elif raw_before.strip():
            filtered_empty_steps += 1

        if _is_prompt_echo(result_text, initial_prompt):
            prompt_echo_steps += 1

        match_payload, step_trace = strategy.step(result_text, asr_meta)
        if trace_recorder is not None:
            trace_recorder.record_asr_step(step_trace, event_time=clock_sec)

        decision = str(step_trace.get("decision") or "")
        matched_idx = step_trace.get("matched_index")
        display_idx = step_trace.get("display_index")

        last_event_elapsed_sec = clock_sec
        pb_ratio: float | None = None
        if playback:
            est_ms = playback.get("estimated_progress_ms")
            dur_ms = playback.get("duration_ms")
            if est_ms is not None and dur_ms is not None and dur_ms > 0:
                pb_ratio = min(1.0, max(0.0, float(est_ms) / float(dur_ms)))
                max_playback_ratio = (
                    pb_ratio
                    if max_playback_ratio is None
                    else max(max_playback_ratio, pb_ratio)
                )

        step_ahead_drift: float | None = None
        if match_payload is not None and matched_idx is not None:
            last_match_elapsed_sec = clock_sec
            trailing_non_empty_steps = 0
            m_idx = int(matched_idx)
            matched_unique_lines.add(m_idx)
            match_scores.append(float(match_payload["score"]))

            if decision == "matched_phase3_reanchor":
                matches_p3 += 1
            elif decision == "matched_phase2_recovery":
                matches_p2 += 1
            else:
                matches_p1 += 1

            if prev_matched_index is not None:
                delta = m_idx - prev_matched_index
                if delta == 1:
                    sequential_advances += 1
                elif delta >= 2:
                    jump_advances += 1
                    max_jump = max(max_jump, delta)
                    if delta >= 4:
                        jump_4plus_count += 1
                elif delta < 0:
                    rewind_advances += 1
            prev_matched_index = m_idx

            if pb_ratio is not None and timeline_map.line_count > 0:
                line_ratio = timeline_map.line_center_ratio(m_idx)
                step_ahead_drift = max(0.0, round(line_ratio - pb_ratio, 4))
                ahead_drifts.append(step_ahead_drift)
                if step_ahead_drift > 0.25:
                    severe_ahead_count += 1
        elif result_text.strip():
            trailing_non_empty_steps += 1

        timeline_rows.append(
            {
                "seq": asr_steps,
                "wav_end_sec": round(wav_end_sec, 2),
                "elapsed_sec": clock_sec,
                "playback": playback,
                "asr": asr_meta,
                "raw_text": result_text,
                "buffer_after_trim": step_trace.get("buffer_after_trim", ""),
                "candidates": list(step_trace.get("candidates") or []),
                "decision": decision,
                "matched_index": matched_idx,
                "display_index": display_idx,
                "best_score": step_trace.get("best_score"),
                "ahead_drift": step_ahead_drift,
            }
        )

    if trace_recorder is not None:
        trace_recorder.close_session("eval_completed", event_time=clock.now)

    total_lines = len(lyrics)
    total_matches = matches_p1 + matches_p2 + matches_p3
    total_transitions = sequential_advances + jump_advances
    total_infer_sec = round(sum(infer_ms_values) / 1000.0, 2)
    rtf = (
        round(total_infer_sec / pair.wav_duration_sec, 4)
        if pair.wav_duration_sec > 0
        else None
    )
    stalled = eval_matching.detect_track_stall(
        total_lines=total_lines,
        matched_unique_lines=matched_unique_lines,
        last_match_elapsed_sec=last_match_elapsed_sec,
        last_event_elapsed_sec=last_event_elapsed_sec,
        trailing_non_empty_steps=trailing_non_empty_steps,
        max_playback_ratio=max_playback_ratio,
    )
    line_type_coverage = eval_matching.compute_line_type_coverage(
        lyrics, matched_unique_lines
    )

    summary = {
        "experiment": exp.label,
        "wav_path": str(pair.wav_path),
        "trace_path": str(pair.trace_path),
        "track": track_meta,
        "playback_aligned": pair.playback_aligned,
        "wav_duration_sec": pair.wav_duration_sec,
        "total_lines": total_lines,
        "asr_steps": asr_steps,
        "non_empty_steps": non_empty_steps,
        "silent_windows_skipped": silent_windows_skipped,
        "filtered_empty_steps": filtered_empty_steps,
        "prompt_echo_steps": prompt_echo_steps,
        "matches_p1": matches_p1,
        "matches_p2": matches_p2,
        "matches_p3": matches_p3,
        "total_matches": total_matches,
        "unique_lines_matched": len(matched_unique_lines),
        "line_coverage": round(len(matched_unique_lines) / total_lines, 4)
        if total_lines > 0
        else 0.0,
        "stalled": stalled,
        "line_type_coverage": line_type_coverage,
        "sequential_advances": sequential_advances,
        "jump_advances": jump_advances,
        "jump_4plus_count": jump_4plus_count,
        "sequential_rate": round(sequential_advances / total_transitions, 4)
        if total_transitions > 0
        else None,
        "max_jump": max_jump,
        "rewind_advances": rewind_advances,
        "max_ahead_drift": round(max(ahead_drifts), 4) if ahead_drifts else None,
        "avg_max_ahead_drift": round(max(ahead_drifts), 4) if ahead_drifts else None,
        "severe_ahead_count": severe_ahead_count,
        "mean_match_score": round(sum(match_scores) / len(match_scores), 4)
        if match_scores
        else None,
        "avg_infer_ms": round(sum(infer_ms_values) / len(infer_ms_values), 1)
        if infer_ms_values
        else None,
        "p95_infer_ms": (
            round(p95, 1)
            if (p95 := _percentile(infer_ms_values, 95.0)) is not None
            else None
        ),
        "max_infer_ms": round(max(infer_ms_values), 1) if infer_ms_values else None,
        "infer_over_2s_count": infer_over_2s_count,
        "infer_over_budget_count": infer_over_budget_count,
        "total_infer_sec": total_infer_sec,
        "rtf": rtf,
        "_score_sum": sum(match_scores),
        "_score_count": len(match_scores),
        "_infer_values": infer_ms_values,
    }
    return {"summary": summary, "timeline": timeline_rows}


def aggregate_experiment_summaries(
    runs: list[dict[str, Any]], exp: ExperimentConfig
) -> dict[str, Any]:
    """Aggregate per-WAV evaluation summaries into one experiment-level row."""
    summaries = [r["summary"] for r in runs]
    total_lines = sum(s["total_lines"] for s in summaries)
    unique_matched = sum(s["unique_lines_matched"] for s in summaries)
    asr_steps = sum(s["asr_steps"] for s in summaries)
    non_empty_steps = sum(s["non_empty_steps"] for s in summaries)
    matches_p1 = sum(s["matches_p1"] for s in summaries)
    matches_p2 = sum(s["matches_p2"] for s in summaries)
    matches_p3 = sum(s.get("matches_p3", 0) for s in summaries)
    seq_adv = sum(s["sequential_advances"] for s in summaries)
    jmp_adv = sum(s["jump_advances"] for s in summaries)
    total_transitions = seq_adv + jmp_adv
    score_sum = sum(s["_score_sum"] for s in summaries)
    score_count = sum(s["_score_count"] for s in summaries)

    all_infer: list[float] = []
    for s in summaries:
        if "_infer_values" in s:
            all_infer.extend(float(v) for v in s["_infer_values"])
        elif s.get("avg_infer_ms") is not None and s.get("asr_steps", 0) > 0:
            all_infer.extend([float(s["avg_infer_ms"])] * int(s["asr_steps"]))

    song_max_drifts = [
        float(s["max_ahead_drift"])
        for s in summaries
        if s.get("max_ahead_drift") is not None
    ]
    total_wav_sec = sum(float(s.get("wav_duration_sec") or 0.0) for s in summaries)
    total_infer_sec = sum(float(s.get("total_infer_sec") or 0.0) for s in summaries)
    p95 = _percentile(all_infer, 95.0)

    return {
        "songs_count": len(summaries),
        "experiment": exp.label,
        "config": exp.to_dict(),
        "total_lines": total_lines,
        "asr_steps": asr_steps,
        "non_empty_steps": non_empty_steps,
        "silent_windows_skipped": sum(
            s.get("silent_windows_skipped", 0) for s in summaries
        ),
        "filtered_empty_steps": sum(
            s.get("filtered_empty_steps", 0) for s in summaries
        ),
        "prompt_echo_steps": sum(s.get("prompt_echo_steps", 0) for s in summaries),
        "matches_p1": matches_p1,
        "matches_p2": matches_p2,
        "matches_p3": matches_p3,
        "total_matches": matches_p1 + matches_p2 + matches_p3,
        "unique_lines_matched": unique_matched,
        "line_coverage": round(unique_matched / total_lines, 4)
        if total_lines > 0
        else 0.0,
        "stalled_count": sum(1 for s in summaries if s.get("stalled")),
        "line_type_coverage": eval_matching.aggregate_line_type_coverage(summaries),
        "sequential_advances": seq_adv,
        "jump_advances": jmp_adv,
        "jump_4plus_count": sum(s.get("jump_4plus_count", 0) for s in summaries),
        "sequential_rate": round(seq_adv / total_transitions, 4)
        if total_transitions > 0
        else None,
        "max_jump": max((s["max_jump"] for s in summaries), default=0),
        "rewind_advances": sum(s.get("rewind_advances", 0) for s in summaries),
        "max_ahead_drift": round(max(song_max_drifts), 4) if song_max_drifts else None,
        "avg_max_ahead_drift": (
            round(sum(song_max_drifts) / len(song_max_drifts), 4)
            if song_max_drifts
            else None
        ),
        "severe_ahead_count": sum(s.get("severe_ahead_count", 0) for s in summaries),
        "mean_match_score": round(score_sum / score_count, 4)
        if score_count > 0
        else None,
        "avg_infer_ms": round(sum(all_infer) / len(all_infer), 1)
        if all_infer
        else None,
        "p95_infer_ms": round(p95, 1) if p95 is not None else None,
        "max_infer_ms": round(max(all_infer), 1) if all_infer else None,
        "infer_over_2s_count": sum(s.get("infer_over_2s_count", 0) for s in summaries),
        "infer_over_budget_count": sum(
            s.get("infer_over_budget_count", 0) for s in summaries
        ),
        "total_infer_sec": round(total_infer_sec, 2),
        "total_wav_sec": round(total_wav_sec, 2),
        "rtf": round(total_infer_sec / total_wav_sec, 4)
        if total_wav_sec > 0
        else None,
    }


def _strip_internal_fields(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


def _fmt_pct(val: float | None, *, none_text: str = "-") -> str:
    return f"{val * 100:.1f}%" if val is not None else none_text


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "-"


def _fmt_drift(row: dict[str, Any], *, is_overall: bool) -> str:
    max_d = row.get("max_ahead_drift")
    avg_d = row.get("avg_max_ahead_drift")
    if max_d is None:
        return "-"
    if is_overall and avg_d is not None:
        return f"+{max_d:.2f} (avg +{avg_d:.2f})"
    return f"+{max_d:.2f}"


def format_comparison_table(
    rows: list[dict[str, Any]], *, is_overall: bool = False
) -> str:
    """Render an aligned plain-text comparison table."""
    headers = [
        "Experiment",
        "Steps(NonEmpty)",
        "P1+P2+P3",
        "LineCov",
        "Stalled",
        "JP",
        "EN-Mix",
        "Short<=5",
        "Paren",
        "Seq%",
        "Jump(>=4)",
        "MaxJ",
        "MaxAheadDrift",
        "Score",
        "Infer(Avg/Max/Over2s)",
    ]
    table_rows: list[list[str]] = []
    for row in rows:
        infer_str = (
            f"{_fmt_num(row['avg_infer_ms'], 0)}/{_fmt_num(row['max_infer_ms'], 0)}ms"
            f" ({row['infer_over_2s_count']})"
            if row.get("avg_infer_ms") is not None
            else "-"
        )
        jmp4 = row.get("jump_4plus_count", 0)
        jmp_str = f"{row['jump_advances']} ({jmp4})"
        table_rows.append(
            [
                str(row["experiment"]),
                f"{row['asr_steps']} ({row['non_empty_steps']})",
                f"{row['matches_p1']}+{row['matches_p2']}+{row.get('matches_p3', 0)}",
                f"{row['unique_lines_matched']}/{row['total_lines']} ({_fmt_pct(row['line_coverage'])})",
                eval_matching.format_stalled_cell(row, count_key="songs_count"),
                *eval_matching.format_line_type_cells(row),
                _fmt_pct(row["sequential_rate"]),
                jmp_str,
                str(row["max_jump"]),
                _fmt_drift(row, is_overall=is_overall),
                _fmt_num(row.get("mean_match_score"), 3),
                infer_str,
            ]
        )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in table_rows))
        for i in range(len(headers))
    ]
    sep = " | "
    out = [
        sep.join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        "-+-".join("-" * widths[i] for i in range(len(headers))),
    ]
    for r in table_rows:
        out.append(sep.join(r[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(out)


def format_comparison_markdown(
    rows: list[dict[str, Any]], *, is_overall: bool = False
) -> str:
    """Render GitHub-flavored Markdown comparison table."""
    headers = [
        "Experiment",
        "Steps (NonEmpty)",
        "Matches (P1+P2+P3)",
        "LineCov",
        "Stalled",
        "JP",
        "EN-Mix",
        "Short<=5",
        "Paren",
        "Seq%",
        "Jump (>=4)",
        "MaxJ",
        "MaxAheadDrift",
        "Mean Score",
        "Infer (Avg/Max/Over2s)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for row in rows:
        infer_str = (
            f"{_fmt_num(row['avg_infer_ms'], 0)}/{_fmt_num(row['max_infer_ms'], 0)}ms "
            f"({row['infer_over_2s_count']})"
            if row.get("avg_infer_ms") is not None
            else "-"
        )
        jmp4 = row.get("jump_4plus_count", 0)
        cols = [
            f"`{row['experiment']}`",
            f"{row['asr_steps']} ({row['non_empty_steps']})",
            f"{row['total_matches']} ({row['matches_p1']}+{row['matches_p2']}+{row.get('matches_p3', 0)})",
            f"{row['unique_lines_matched']}/{row['total_lines']} ({_fmt_pct(row['line_coverage'])})",
            eval_matching.format_stalled_cell(row, count_key="songs_count"),
            *eval_matching.format_line_type_cells(row),
            _fmt_pct(row["sequential_rate"]),
            f"{row['jump_advances']} ({jmp4})",
            str(row["max_jump"]),
            _fmt_drift(row, is_overall=is_overall),
            _fmt_num(row.get("mean_match_score"), 3),
            infer_str,
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def format_experiment_config_markdown(experiments: list[ExperimentConfig]) -> str:
    """Render experiment hyperparameter configuration table in Markdown."""
    headers = [
        "Experiment",
        "Model",
        "Prompt",
        "Temp",
        "MaxTokens",
        "Beam/BestOf",
        "NoTS",
        "Bandpass",
        "Window",
        "Strategy",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |",
    ]
    for exp in experiments:
        cols = [
            f"`{exp.label}`",
            f"`{_short_model_label(exp.model)}`",
            f"`{exp.prompt_mode}`",
            f"`{_format_temp_for_display(exp.temperature)}`",
            str(exp.max_new_tokens) if exp.max_new_tokens is not None else "default",
            f"{exp.beam_size}/{exp.best_of}",
            "true" if exp.without_timestamps else "false",
            "on" if exp.bandpass else "off",
            f"{exp.block_seconds:g}s / {exp.step_seconds:g}s",
            f"`{exp.strategy}`",
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def format_timeline(run: dict[str, Any]) -> str:
    """Format a step-by-step WAV evaluation timeline."""
    summary = run["summary"]
    track = summary["track"]
    title = track.get("title") or track.get("song_name") or Path(summary["wav_path"]).name
    artist = track.get("artist") or track.get("artist_name") or ""
    lines = [
        f"--- WAV Timeline: {artist} - {title} [{summary['experiment']}] ---"
    ]
    for item in run["timeline"]:
        asr = item.get("asr") or {}
        pb = item.get("playback") or {}
        sp_str = eval_matching.format_ms(pb.get("estimated_progress_ms"))
        infer = asr.get("infer_ms")
        logp = asr.get("avg_logprob_mean")
        nsp = asr.get("no_speech_prob_max")
        meta = []
        if infer is not None:
            meta.append(f"infer={infer:.0f}ms")
        if nsp is not None:
            meta.append(f"nsp={nsp:.2f}")
        if logp is not None:
            meta.append(f"logp={logp:.2f}")
        meta_str = " ".join(meta)
        if item["matched_index"] is not None:
            drift = item.get("ahead_drift")
            drift_s = f" drift=+{drift:.2f}" if drift is not None else ""
            dec_str = (
                f"{item['decision']}->L{int(item['matched_index']) + 1} "
                f"(disp=L{int(item['display_index']) + 1}, "
                f"score={item['best_score']:.2f}{drift_s})"
            )
        else:
            best = (
                f"{item['best_score']:.2f}"
                if item.get("best_score") is not None
                else "-"
            )
            dec_str = f"{item['decision']} (best={best})"
        lines.append(
            f"  #{item['seq']:<3} wav={item['wav_end_sec']:6.2f}s [SP {sp_str}] "
            f"ASR='{item['raw_text']}' | buf='{item['buffer_after_trim']}' | "
            f"{meta_str} | {dec_str}"
        )
    return "\n".join(lines)


def _write_json_checkpoint(
    json_path: Path,
    pairs: list[WavTracePair],
    experiments: list[ExperimentConfig],
    completed_runs: dict[str, list[dict[str, Any]]],
    *,
    unpaired: list[Path],
) -> None:
    ordered_overall: list[dict[str, Any]] = []
    ordered_exps: list[dict[str, Any]] = []
    for exp in experiments:
        runs = completed_runs.get(exp.label)
        if runs is None:
            continue
        overall = aggregate_experiment_summaries(runs, exp)
        ordered_overall.append(overall)
        ordered_exps.append(
            {
                "experiment": exp.label,
                "config": exp.to_dict(),
                "overall": overall,
                "songs": [_strip_internal_fields(r["summary"]) for r in runs],
            }
        )

    payload = {
        "schema_version": 1,
        "wav_keys": [p.wav_path.name for p in pairs],
        "pairs_count": len(pairs),
        "unpaired_wavs": [str(p) for p in unpaired],
        "overall": ordered_overall,
        "experiments": ordered_exps,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_resumable_runs(
    json_path: Path,
    pairs: list[WavTracePair],
    experiments: list[ExperimentConfig],
) -> dict[str, list[dict[str, Any]]]:
    if not json_path.is_file():
        return {}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    expected_keys = [p.wav_path.name for p in pairs]
    if data.get("wav_keys") != expected_keys:
        return {}

    exp_by_label = {exp.label: exp for exp in experiments}
    resumed: dict[str, list[dict[str, Any]]] = {}
    for item in data.get("experiments") or []:
        label = str(item.get("experiment") or "")
        exp = exp_by_label.get(label)
        if exp is None:
            continue
        if item.get("config") != exp.to_dict():
            continue
        songs = item.get("songs") or []
        if len(songs) != len(pairs):
            continue
        resumed[label] = [
            {
                "summary": {
                    **song,
                    "_score_sum": float(song.get("mean_match_score") or 0.0)
                    * int(song.get("total_matches") or 0),
                    "_score_count": int(song.get("total_matches") or 0),
                },
                "timeline": [],
            }
            for song in songs
        ]
    return resumed


def build_markdown_report(
    pairs: list[WavTracePair],
    experiments: list[ExperimentConfig],
    aggregated_rows: list[dict[str, Any]],
    runs_by_exp: dict[str, list[dict[str, Any]]],
    *,
    unpaired: list[Path] | None = None,
) -> str:
    """Build complete Markdown benchmark report covering configs, overall, and per-song tables."""
    md_sections = [
        "# End-to-End 16kHz WAV ASR & Matching Benchmark Report",
        "",
        f"- Recordings evaluated: {len(pairs)}",
        f"- Unpaired skipped: {len(unpaired or [])}",
        f"- Experiments: {len(experiments)}",
        "",
        "## Experiment Configurations",
        "",
        format_experiment_config_markdown(experiments),
        "",
        "## Overall Comparison",
        "",
        format_comparison_markdown(aggregated_rows, is_overall=True),
    ]

    if len(pairs) > 1:
        md_sections.extend(["", "## Per-Song Results"])
        for song_idx, pair in enumerate(pairs):
            song_rows = [
                _strip_internal_fields(runs_by_exp[exp.label][song_idx]["summary"])
                for exp in experiments
            ]
            first_track = song_rows[0].get("track") or {}
            title = (
                first_track.get("title")
                or first_track.get("song_name")
                or pair.wav_path.name
            )
            artist = (
                first_track.get("artist")
                or first_track.get("artist_name")
                or ""
            )
            heading = f"{artist} - {title}" if artist else title
            md_sections.extend(
                [
                    "",
                    f"### {heading} (`{pair.wav_path.name}`, {pair.wav_duration_sec:.1f}s)",
                    "",
                    format_comparison_markdown(song_rows, is_overall=False),
                ]
            )

    return "\n".join(md_sections) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end 16kHz WAV offline ASR + LyricSyncEngine benchmark CLI."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["data/recordings"],
        help="WAV files or directories containing 16kHz WAV recordings (default: data/recordings).",
    )
    parser.add_argument(
        "--traces-dir",
        type=str,
        default="data/traces",
        help="Directory containing companion JSONL trace files (default: data/traces).",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default="",
        help="Explicit single JSONL trace file (only valid when evaluating 1 WAV file).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3",
        help="Default Whisper model ID or alias (large-v3, turbo, kotoba-v2.0, medium, small, base).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for WhisperModel (auto, cuda, cpu).",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="default",
        help="CTranslate2 compute_type (default, float16, int8_float16, int8).",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="auto",
        help="Upcoming-lyric initial_prompt strategy (default: auto).",
    )
    parser.add_argument(
        "--prompt-max-chars",
        type=int,
        default=0,
        help="Override prompt max chars (0 = mode default: 120 for 4lines, 25 for 1line, 32 for keywords).",
    )
    parser.add_argument(
        "--temperature",
        type=str,
        default="default",
        help="Decoding temperature (e.g. '0.0', '0.0+0.2', or 'default').",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="Optional max_new_tokens cap per window (0 = faster-whisper default).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Whisper beam_size (default: 5).",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=5,
        help="Whisper best_of (default: 5).",
    )
    parser.add_argument(
        "--without-timestamps",
        action="store_true",
        help="Pass without_timestamps=True to faster-whisper.",
    )
    parser.add_argument(
        "--bandpass",
        action="store_true",
        help="Enable vocal bandpass filter before transcription.",
    )
    parser.add_argument(
        "--block-seconds",
        type=float,
        default=3.0,
        help="Sliding window block duration in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=1.5,
        help="Sliding window step duration in seconds (default: 1.5).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="beam_pos_prior",
        help="Matcher strategy spec from eval_matching.py (default: beam_pos_prior).",
    )
    parser.add_argument(
        "--no-asr-filter",
        action="store_true",
        help="Disable filter_asr_segments post-filtering.",
    )
    parser.add_argument(
        "--exp",
        action="append",
        dest="experiments",
        default=[],
        help=(
            "Repeatable experiment spec '[label:]key=value,...' overriding defaults "
            "(keys: model, device, compute_type, prompt, prompt_chars, temp, max_tokens, "
            "beam, best_of, no_ts, bandpass, block, step, strategy, asr_filter)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N paired recordings (0 = all).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Only evaluate WAV filenames containing this case-insensitive substring.",
    )
    parser.add_argument(
        "--strict-pairing",
        action="store_true",
        help="Skip WAVs whose paired trace timestamp differs by more than 120s.",
    )
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="Print per-step evaluation timeline for each WAV and experiment.",
    )
    parser.add_argument(
        "--export-md",
        type=str,
        default="",
        help="Write Markdown comparison report to the specified file path.",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default="",
        help="Write structured JSON benchmark report (and per-experiment checkpoints).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed experiment entries already saved in --export-json.",
    )
    parser.add_argument(
        "--export-traces-dir",
        type=str,
        default="",
        help="Optional directory to write generated schema-v1 JSONL traces per experiment.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-song progress and per-song tables; print overall summary only.",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    model_manager: WhisperModelManager | None = None,
) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        eval_matching.parse_strategy_spec(args.strategy)
        defaults = ExperimentConfig(
            label="",
            model=resolve_model_alias(args.model),
            device=args.device.strip().lower(),
            compute_type=args.compute_type.strip().lower(),
            prompt_mode=args.prompt_mode,
            prompt_max_chars=max(0, int(args.prompt_max_chars)),
            temperature=parse_temperature_spec(args.temperature),
            max_new_tokens=(
                int(args.max_new_tokens) if int(args.max_new_tokens) > 0 else None
            ),
            beam_size=max(1, int(args.beam_size)),
            best_of=max(1, int(args.best_of)),
            without_timestamps=bool(args.without_timestamps),
            bandpass=bool(args.bandpass),
            block_seconds=float(args.block_seconds),
            step_seconds=float(args.step_seconds),
            strategy=args.strategy,
            asr_filter=not bool(args.no_asr_filter),
        )
        if defaults.block_seconds <= 0 or defaults.step_seconds <= 0:
            raise ValueError("block_seconds 與 step_seconds 必須大於 0")

        if args.experiments:
            experiments = [
                parse_experiment_spec(raw, defaults) for raw in args.experiments
            ]
        else:
            experiments = [replace(defaults, label=_default_experiment_label(defaults))]

        seen_labels: dict[str, int] = {}
        deduped_exps: list[ExperimentConfig] = []
        for exp in experiments:
            count = seen_labels.get(exp.label, 0) + 1
            seen_labels[exp.label] = count
            if count > 1:
                deduped_exps.append(replace(exp, label=f"{exp.label}_{count}"))
            else:
                deduped_exps.append(exp)
        experiments = deduped_exps

        pairs, unpaired = pair_recordings_with_traces(
            args.paths,
            args.traces_dir,
            explicit_trace=args.trace or None,
            strict_pairing=bool(args.strict_pairing),
            name_filter=args.filter,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if unpaired:
        for missing_wav in unpaired:
            print(
                f"[WARN] 找不到配對 Trace 或時間差過大，已略過: {missing_wav}",
                file=sys.stderr,
            )

    if args.limit and args.limit > 0:
        pairs = pairs[: int(args.limit)]

    if not pairs:
        print("[ERROR] 沒有可評測的 WAV + Trace 配對", file=sys.stderr)
        return 2

    loaded_traces: list[dict[str, Any]] = []
    valid_pairs: list[WavTracePair] = []
    for pair in pairs:
        try:
            loaded_traces.append(load_trace(pair.trace_path))
            valid_pairs.append(pair)
        except (ValueError, OSError) as exc:
            print(
                f"[WARN] 無法讀取配對 Trace ({pair.trace_path}): {exc}",
                file=sys.stderr,
            )

    pairs = valid_pairs
    if not pairs:
        print("[ERROR] 所有配對的 Trace 均無法讀取", file=sys.stderr)
        return 2

    if not args.quiet:
        print(
            f"📂 已配對 {len(pairs)} 份 WAV 錄音與 Trace（將執行 {len(experiments)} 組實驗）"
        )
        for pair in pairs:
            dt_str = f"{pair.dt_sec:+.0f}s" if pair.dt_sec is not None else "n/a"
            align_str = "aligned" if pair.playback_aligned else "lyrics-only"
            print(
                f"   - {pair.wav_path.name} <-> {pair.trace_path.name} "
                f"(dt={dt_str}, {pair.wav_duration_sec:.1f}s, {align_str})"
            )

    json_path = Path(args.export_json) if args.export_json else None
    runs_by_exp: dict[str, list[dict[str, Any]]] = {}
    if args.resume and json_path is not None:
        runs_by_exp = _load_resumable_runs(json_path, pairs, experiments)
        if runs_by_exp and not args.quiet:
            print(
                f"♻️ [Resume] 已從 {json_path} 載入 {len(runs_by_exp)} 組已完成實驗: "
                f"{', '.join(runs_by_exp)}"
            )

    # Group pending experiments by (model, device, compute_type) so each model loads once.
    grouped_order: list[tuple[str, str, str]] = []
    grouped_exps: dict[tuple[str, str, str], list[ExperimentConfig]] = {}
    for exp in experiments:
        if exp.label in runs_by_exp:
            continue
        mkey = (exp.model, exp.device, exp.compute_type)
        if mkey not in grouped_exps:
            grouped_order.append(mkey)
            grouped_exps[mkey] = []
        grouped_exps[mkey].append(exp)

    owns_manager = model_manager is None
    manager = model_manager if model_manager is not None else WhisperModelManager()
    total_exps = len(experiments)
    exp_order_idx = {exp.label: i + 1 for i, exp in enumerate(experiments)}

    try:
        for mkey in grouped_order:
            model_id, device, compute_type = mkey
            transcriber, active_device = manager.get_transcriber(
                model_id, device=device, compute_type=compute_type
            )
            for exp in grouped_exps[mkey]:
                e_idx = exp_order_idx[exp.label]
                exp_trace_dir = (
                    Path(args.export_traces_dir) / sanitize_trace_slug(exp.label)
                    if args.export_traces_dir
                    else None
                )
                exp_runs: list[dict[str, Any]] = []
                for s_idx, (pair, trace_data) in enumerate(
                    zip(pairs, loaded_traces), start=1
                ):
                    run = evaluate_pair(
                        pair,
                        trace_data,
                        exp,
                        transcriber,
                        device_mode=active_device,
                        export_trace_dir=exp_trace_dir,
                    )
                    exp_runs.append(run)
                    if not args.quiet:
                        sm = run["summary"]
                        drift_txt = (
                            f"+{sm['max_ahead_drift']:.2f}"
                            if sm["max_ahead_drift"] is not None
                            else "-"
                        )
                        print(
                            f"[{e_idx}/{total_exps} {exp.label} | {s_idx}/{len(pairs)}] "
                            f"{pair.wav_path.name} | LineCov={_fmt_pct(sm['line_coverage'])} "
                            f"Seq={_fmt_pct(sm['sequential_rate'])} Jump={sm['jump_advances']} "
                            f"MaxDrift={drift_txt} Infer={_fmt_num(sm['avg_infer_ms'], 0)}/"
                            f"{_fmt_num(sm['max_infer_ms'], 0)}ms ({sm['infer_over_2s_count']})",
                            flush=True,
                        )
                runs_by_exp[exp.label] = exp_runs
                if json_path is not None:
                    _write_json_checkpoint(
                        json_path,
                        pairs,
                        experiments,
                        runs_by_exp,
                        unpaired=unpaired,
                    )
    finally:
        if owns_manager:
            manager.release()

    if not args.quiet:
        for song_idx, (pair, trace_data) in enumerate(zip(pairs, loaded_traces)):
            track = trace_data["session_start"].get("track") or {}
            title = track.get("title") or track.get("song_name") or pair.wav_path.name
            artist = track.get("artist") or track.get("artist_name") or "Unknown"
            song_rows = [
                _strip_internal_fields(runs_by_exp[exp.label][song_idx]["summary"])
                for exp in experiments
            ]
            print(
                f"\n=== WAV: {artist} - {title} ({pair.wav_path.name}, "
                f"{pair.wav_duration_sec:.1f}s) ==="
            )
            print(format_comparison_table(song_rows, is_overall=False))
            if args.timeline:
                for exp in experiments:
                    run = runs_by_exp[exp.label][song_idx]
                    if run.get("timeline"):
                        print()
                        print(format_timeline(run))

    aggregated_rows = [
        aggregate_experiment_summaries(runs_by_exp[exp.label], exp)
        for exp in experiments
    ]
    print(f"\n=== Overall Summary ({len(pairs)} WAV recordings) ===")
    print(format_comparison_table(aggregated_rows, is_overall=True))

    if json_path is not None:
        _write_json_checkpoint(
            json_path, pairs, experiments, runs_by_exp, unpaired=unpaired
        )
        print(f"\n[OK] 已匯出 JSON 報表: {json_path}")

    if args.export_md:
        md_content = build_markdown_report(
            pairs,
            experiments,
            aggregated_rows,
            runs_by_exp,
            unpaired=unpaired,
        )
        md_path = Path(args.export_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_content, encoding="utf-8")
        print(f"[OK] 已匯出 Markdown 報表: {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
