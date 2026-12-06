"""Unit tests for scripts/eval_asr_wav.py (pairing, audio windows, prompts, and CLI)."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import eval_asr_wav  # noqa: E402
import eval_matching  # noqa: E402
from utaten_finder.core import config  # noqa: E402
from utaten_finder.lyrics.matching import LyricSyncEngine  # noqa: E402
from utaten_finder.lyrics.trace import TRACE_SCHEMA_VERSION, load_trace  # noqa: E402


def _write_pcm_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
            wf.writeframes(pcm.tobytes())
        elif sampwidth == 1:
            pcm = np.round((np.clip(arr, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
            wf.writeframes(pcm.tobytes())
        else:
            raise ValueError(f"Unsupported sampwidth in test helper: {sampwidth}")


def _sample_lyrics() -> list[dict]:
    return [
        {
            "index": 0,
            "original": "夜空に咲く花火を見上げて",
            "normalized": "よぞらにさくはなびをみあげて",
            "ruby_html": "<ruby>夜空<rt>よぞら</rt></ruby>に<ruby>咲<rt>さ</rt></ruby>く<ruby>花火<rt>はなび</rt></ruby>を<ruby>見上<rt>みあ</rt></ruby>げて",
            "stanza_break": False,
        },
        {
            "index": 1,
            "original": "君の手を強く握りしめた",
            "normalized": "きみのてをつよくにぎりしめた",
            "ruby_html": "<ruby>君<rt>きみ</rt></ruby>の<ruby>手<rt>て</rt></ruby>を<ruby>強<rt>つよ</rt></ruby>く<ruby>握<rt>にぎ</rt></ruby>りしめた",
            "stanza_break": False,
        },
        {
            "index": 2,
            "original": "サマータイムの約束を",
            "normalized": "さまーたいむのやくそくを",
            "ruby_html": "サマータイムの<ruby>約束<rt>やくそく</rt></ruby>を",
            "stanza_break": False,
        },
        {
            "index": 3,
            "original": "Last Danceまで忘れないで",
            "normalized": "らすとだんすまでわすれないで",
            "ruby_html": "Last Danceまで<ruby>忘<rt>わす</rt></ruby>れないで",
            "stanza_break": True,
        },
    ]


def _write_synthetic_trace(
    path: Path,
    *,
    artist: str = "TestArtist",
    title: str = "TestSong",
    lyrics: list[dict] | None = None,
    steps: list[dict] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "session_start",
        "schema_version": TRACE_SCHEMA_VERSION,
        "ts_utc": "2026-11-22T06:00:00.000Z",
        "track": {
            "song_id": "sp-test",
            "song_name": title,
            "artist_name": artist,
            "title": title,
            "artist": artist,
        },
        "asr_config": {"model": "large-v3", "block_seconds": 4, "step_seconds": 2.0},
        "matcher_config": {"asr_segment_filter": False, "asr_min_avg_logprob": -0.8},
        "initial_state": {"lazy_opened": True, "current_index": 2, "buffer": "stale"},
        "lyrics": lyrics if lyrics is not None else _sample_lyrics(),
    }
    records = [header]
    for i, step in enumerate(steps or [], start=1):
        records.append({"type": "asr_step", "seq": i, **step})
    records.append({"type": "session_end", "elapsed_sec": 10.0, "reason": "done"})
    path.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
        encoding="utf-8",
    )


class _FakeModelManager:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.load_calls: list[tuple[str, str, str]] = []

    def get_transcriber(self, model_id: str, device: str = "auto", compute_type: str = "default"):
        self.load_calls.append((model_id, device, compute_type))
        return self._handler, "cuda"

    def release(self) -> None:
        pass


class TestWavTracePairing(unittest.TestCase):
    def test_pairing_disambiguates_duplicate_slugs_and_checks_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rec_dir = tmp / "recordings"
            tr_dir = tmp / "traces"
            samples = np.full(16000 * 6, 0.05, dtype=np.float32)

            w_early = rec_dir / "20261122_144045_ヨルシカ_修羅.wav"
            w_late = rec_dir / "20261122_153211_ヨルシカ_修羅.wav"
            w_old_only = rec_dir / "20261122_160000_OldSong.wav"
            w_missing = rec_dir / "20261122_160500_UnpairedSong.wav"
            for wp in (w_early, w_late, w_old_only, w_missing):
                _write_pcm_wav(wp, samples)

            t_early = tr_dir / "20261122_144044_ヨルシカ_修羅.jsonl"
            t_late = tr_dir / "20261122_153210_ヨルシカ_修羅.jsonl"
            t_old = tr_dir / "20261119_100000_OldSong.jsonl"
            for tp in (t_early, t_late, t_old):
                _write_synthetic_trace(tp)

            paired, unpaired = eval_asr_wav.pair_recordings_with_traces(
                [rec_dir], tr_dir, strict_pairing=False
            )
            by_name = {p.wav_path.name: p for p in paired}

            self.assertEqual(len(paired), 3)
            self.assertEqual([u.name for u in unpaired], [w_missing.name])
            self.assertEqual(by_name[w_early.name].trace_path.name, t_early.name)
            self.assertEqual(by_name[w_early.name].dt_sec, 1.0)
            self.assertTrue(by_name[w_early.name].playback_aligned)

            self.assertEqual(by_name[w_late.name].trace_path.name, t_late.name)
            self.assertEqual(by_name[w_late.name].dt_sec, 1.0)
            self.assertTrue(by_name[w_late.name].playback_aligned)

            self.assertEqual(by_name[w_old_only.name].trace_path.name, t_old.name)
            self.assertFalse(by_name[w_old_only.name].playback_aligned)

            strict_paired, strict_unpaired = eval_asr_wav.pair_recordings_with_traces(
                [rec_dir], tr_dir, strict_pairing=True
            )
            self.assertEqual(len(strict_paired), 2)
            self.assertEqual(
                {p.name for p in strict_unpaired},
                {w_old_only.name, w_missing.name},
            )

    def test_explicit_trace_pairing_rejects_multiple_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            samples = np.full(16000 * 4, 0.05, dtype=np.float32)
            w1 = tmp / "20261122_140000_A.wav"
            w2 = tmp / "20261122_140500_B.wav"
            t1 = tmp / "manual.jsonl"
            _write_pcm_wav(w1, samples)
            _write_pcm_wav(w2, samples)
            _write_synthetic_trace(t1)

            paired, unpaired = eval_asr_wav.pair_recordings_with_traces(
                [w1], tmp, explicit_trace=t1
            )
            self.assertEqual(len(paired), 1)
            self.assertEqual(paired[0].trace_path, t1)
            self.assertTrue(paired[0].playback_aligned)
            self.assertEqual(unpaired, [])

            with self.assertRaises(ValueError):
                eval_asr_wav.pair_recordings_with_traces(
                    [w1, w2], tmp, explicit_trace=t1
                )


class TestAudioAndTimelineHelpers(unittest.TestCase):
    def test_wav_load_stereo_resample_and_sliding_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            t = np.linspace(0.0, 5.0, 48000 * 5, endpoint=False, dtype=np.float32)
            tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
            stereo = np.stack([tone, tone], axis=1).reshape(-1)
            wav_48k = tmp / "stereo48k.wav"
            _write_pcm_wav(wav_48k, stereo, sample_rate=48000, channels=2)

            mono_16k = eval_asr_wav.load_wav_mono_float32(wav_48k, target_sample_rate=16000)
            self.assertEqual(mono_16k.dtype, np.float32)
            self.assertEqual(mono_16k.size, 16000 * 5)

            win_4_2 = eval_asr_wav.iter_sliding_windows(mono_16k, 16000, 4.0, 2.0)
            self.assertEqual(len(win_4_2), 2)
            self.assertAlmostEqual(win_4_2[0][1], 4.0)
            self.assertAlmostEqual(win_4_2[1][1], 5.0)
            self.assertEqual(win_4_2[0][2].size, 16000 * 4)

            win_3_15 = eval_asr_wav.iter_sliding_windows(mono_16k, 16000, 3.0, 1.5)
            self.assertEqual(len(win_3_15), 2)
            self.assertAlmostEqual(win_3_15[0][1], 3.0)
            self.assertAlmostEqual(win_3_15[1][1], 4.5)
            self.assertEqual(win_3_15[0][2].size, 16000 * 3)

            short_pad = eval_asr_wav.iter_sliding_windows(
                mono_16k[: 16000 * 2], 16000, 4.0, 2.0
            )
            self.assertEqual(len(short_pad), 1)
            self.assertEqual(short_pad[0][2].size, 16000 * 4)

    def test_playback_timeline_filters_next_track_bleed_and_interpolates(self) -> None:
        trace_data = {
            "events": [
                {
                    "type": "asr_step",
                    "elapsed_sec": 2.0,
                    "playback": {
                        "spotify_progress_ms": 10000,
                        "estimated_progress_ms": 10000,
                        "duration_ms": 200000,
                        "is_playing": True,
                    },
                },
                {
                    "type": "asr_step",
                    "elapsed_sec": 4.0,
                    "playback": {
                        "spotify_progress_ms": 12000,
                        "estimated_progress_ms": 12000,
                        "duration_ms": 200000,
                        "is_playing": True,
                    },
                },
                {
                    "type": "asr_step",
                    "elapsed_sec": 6.0,
                    "playback": {
                        "spotify_progress_ms": 14000,
                        "estimated_progress_ms": 14000,
                        "duration_ms": 200000,
                        "is_playing": True,
                    },
                },
                # Next-track bleed with different duration_ms should be ignored.
                {
                    "type": "asr_step",
                    "elapsed_sec": 8.0,
                    "playback": {
                        "spotify_progress_ms": 1000,
                        "estimated_progress_ms": 1000,
                        "duration_ms": 265000,
                        "is_playing": True,
                    },
                },
            ]
        }
        tl = eval_asr_wav.build_playback_timeline(trace_data)
        self.assertEqual(tl["primary_duration_ms"], 200000)
        self.assertEqual(len(tl["steps"]), 3)

        clk_mid, pb_mid = eval_asr_wav.interpolate_playback_and_clock(
            tl, 4.0, 6.0, playback_aligned=True
        )
        self.assertAlmostEqual(clk_mid, 4.0, places=2)
        self.assertEqual(pb_mid["estimated_progress_ms"], 12000)
        self.assertEqual(pb_mid["duration_ms"], 200000)

        clk_unaligned, pb_unaligned = eval_asr_wav.interpolate_playback_and_clock(
            tl, 4.0, 6.0, playback_aligned=False
        )
        self.assertEqual(clk_unaligned, 4.0)
        self.assertEqual(pb_unaligned, {})


class TestPromptAndConfigSpecs(unittest.TestCase):
    def test_prompt_modes_and_distilled_auto_handling(self) -> None:
        lyrics = _sample_lyrics()
        engine = LyricSyncEngine(emit_events=False)
        engine.reset_with_lyrics(lyrics)

        p_none = eval_asr_wav.build_experiment_prompt(
            engine, lyrics, eval_asr_wav.ExperimentConfig(label="x", model="large-v3", prompt_mode="none")
        )
        self.assertEqual(p_none, "")

        p_1line = eval_asr_wav.build_experiment_prompt(
            engine, lyrics, eval_asr_wav.ExperimentConfig(label="x", model="large-v3", prompt_mode="1line")
        )
        self.assertLessEqual(len(p_1line), 25)
        self.assertTrue(lyrics[0]["original"].startswith(p_1line))

        p_4lines = eval_asr_wav.build_experiment_prompt(
            engine, lyrics, eval_asr_wav.ExperimentConfig(label="x", model="large-v3", prompt_mode="4lines")
        )
        self.assertIn("、", p_4lines)

        p_kw = eval_asr_wav.build_experiment_prompt(
            engine, lyrics, eval_asr_wav.ExperimentConfig(label="x", model="large-v3", prompt_mode="keywords")
        )
        self.assertNotIn("、", p_kw)
        self.assertIn("夜空", p_kw)
        self.assertLessEqual(len(p_kw), 32)

        p_auto_kotoba = eval_asr_wav.build_experiment_prompt(
            engine,
            lyrics,
            eval_asr_wav.ExperimentConfig(
                label="x",
                model="kotoba-tech/kotoba-whisper-v2.0-faster",
                prompt_mode="auto",
            ),
        )
        self.assertEqual(p_auto_kotoba, "")

        for std_model in ("large-v3", "turbo"):
            p_auto_std = eval_asr_wav.build_experiment_prompt(
                engine,
                lyrics,
                eval_asr_wav.ExperimentConfig(
                    label="x",
                    model=std_model,
                    prompt_mode="auto",
                ),
            )
            self.assertEqual(p_auto_std, p_1line)
            self.assertLessEqual(len(p_auto_std), 25)

    def test_parse_experiment_spec_and_transcribe_kwargs(self) -> None:
        defaults = eval_asr_wav.ExperimentConfig(label="default")
        self.assertEqual(defaults.block_seconds, 3.0)
        self.assertEqual(defaults.step_seconds, 1.5)
        exp = eval_asr_wav.parse_experiment_spec(
            "turbo_fast:model=turbo,prompt=1line,temp=0.0,max_tokens=64,beam=3,no_ts=true,bandpass=true,block=4,step=2",
            defaults,
        )
        self.assertEqual(exp.label, "turbo_fast")
        self.assertEqual(exp.model, "turbo")
        self.assertEqual(exp.prompt_mode, "1line")
        self.assertEqual(exp.temperature, 0.0)
        self.assertEqual(exp.max_new_tokens, 64)
        self.assertEqual(exp.beam_size, 3)
        self.assertTrue(exp.without_timestamps)
        self.assertTrue(exp.bandpass)
        self.assertEqual(exp.block_seconds, 4.0)
        self.assertEqual(exp.step_seconds, 2.0)

        kwargs = eval_asr_wav.build_experiment_transcribe_kwargs(exp, "夜空に咲く")
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["max_new_tokens"], 64)
        self.assertEqual(kwargs["beam_size"], 3)
        self.assertTrue(kwargs["without_timestamps"])
        self.assertEqual(kwargs["initial_prompt"], "夜空に咲く")
        self.assertFalse(kwargs["condition_on_previous_text"])

        exp_kotoba = eval_asr_wav.parse_experiment_spec("model=kotoba-v2.0,temp=default", defaults)
        self.assertEqual(exp_kotoba.model, "kotoba-tech/kotoba-whisper-v2.0-faster")
        self.assertIsNone(exp_kotoba.temperature)
        kw_default = eval_asr_wav.build_experiment_transcribe_kwargs(exp_kotoba, "")
        self.assertNotIn("temperature", kw_default)
        self.assertNotIn("max_new_tokens", kw_default)
        self.assertNotIn("initial_prompt", kw_default)


class TestEndToEndCliWithMockedWhisper(unittest.TestCase):
    def test_cli_exports_reports_traces_and_supports_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rec_dir = tmp / "recordings"
            tr_dir = tmp / "traces"
            export_tr_dir = tmp / "out_traces"
            md_path = tmp / "report.md"
            json_path = tmp / "report.json"

            # 10s non-silent mono 16kHz WAV -> 4 sliding windows at 4s/2s: 4s, 6s, 8s, 10s.
            t = np.linspace(0.0, 10.0, 16000 * 10, endpoint=False, dtype=np.float32)
            wave_data = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
            wav_path = rec_dir / "20261122_120000_TestArtist_TestSong.wav"
            _write_pcm_wav(wav_path, wave_data, sample_rate=16000, channels=1)

            steps = [
                {
                    "elapsed_sec": 2.0,
                    "playback": {
                        "spotify_progress_ms": 5000,
                        "estimated_progress_ms": 5000,
                        "duration_ms": 100000,
                        "is_playing": True,
                    },
                },
                {
                    "elapsed_sec": 4.0,
                    "playback": {
                        "spotify_progress_ms": 7000,
                        "estimated_progress_ms": 7000,
                        "duration_ms": 100000,
                        "is_playing": True,
                    },
                },
                {
                    "elapsed_sec": 6.0,
                    "playback": {
                        "spotify_progress_ms": 9000,
                        "estimated_progress_ms": 9000,
                        "duration_ms": 100000,
                        "is_playing": True,
                    },
                },
                {
                    "elapsed_sec": 8.0,
                    "playback": {
                        "spotify_progress_ms": 11000,
                        "estimated_progress_ms": 11000,
                        "duration_ms": 100000,
                        "is_playing": True,
                    },
                },
            ]
            trace_path = tr_dir / "20261122_120000_TestArtist_TestSong.jsonl"
            _write_synthetic_trace(trace_path, steps=steps)

            utterances = [
                ("夜空に咲く花火を見上げて", 250.0, -0.20),
                ("君の手を強く握りしめた", 2200.0, -0.22),
                ("サマータイムの約束を", 300.0, -0.18),
                ("Last Danceまで忘れないで", 280.0, -0.25),
            ]
            call_counter = {"n": 0}

            def _fake_transcribe(_audio: np.ndarray, kwargs: dict):
                idx = min(call_counter["n"] % len(utterances), len(utterances) - 1)
                call_counter["n"] += 1
                text, infer_ms, avg_lp = utterances[idx]
                if not kwargs.get("initial_prompt") and idx == 2:
                    # Differentiate prompt=none vs prompt=1line on line 2.
                    text = "サマータイムの約束を"
                return (
                    [
                        {
                            "text": text,
                            "start": 0.0,
                            "end": 3.8,
                            "avg_logprob": avg_lp,
                            "no_speech_prob": 0.05,
                            "compression_ratio": 0.9,
                        }
                    ],
                    infer_ms,
                )

            fake_mgr = _FakeModelManager(_fake_transcribe)
            buf = io.StringIO()
            with (
                contextlib.redirect_stdout(buf),
                patch.object(config, "ASR_MIN_AVG_LOGPROB", -0.90),
            ):
                rc = eval_asr_wav.main(
                    [
                        str(rec_dir),
                        "--traces-dir",
                        str(tr_dir),
                        "--exp",
                        "exp_none:model=large-v3,prompt=none,temp=0.0,max_tokens=64,no_ts=true,block=4,step=2",
                        "--exp",
                        "exp_1line:model=large-v3,prompt=1line,temp=0.0,max_tokens=64,no_ts=true,bandpass=true,block=4,step=2",
                        "--export-md",
                        str(md_path),
                        "--export-json",
                        str(json_path),
                        "--export-traces-dir",
                        str(export_tr_dir),
                    ],
                    model_manager=fake_mgr,  # type: ignore[arg-type]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(fake_mgr.load_calls), 1)
            self.assertTrue(md_path.is_file())
            self.assertTrue(json_path.is_file())

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("`exp_none`", md_text)
            self.assertIn("`exp_1line`", md_text)
            self.assertIn("MaxAheadDrift", md_text)

            json_data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(json_data["overall"]), 2)
            ov0 = json_data["overall"][0]
            self.assertEqual(ov0["asr_steps"], 4)
            self.assertEqual(ov0["unique_lines_matched"], 4)
            self.assertEqual(ov0["line_coverage"], 1.0)
            self.assertEqual(ov0["infer_over_2s_count"], 1)
            self.assertIsNotNone(ov0["max_ahead_drift"])

            # Verify exported trace can be loaded and replayed by eval_matching.py.
            exported_files = list((export_tr_dir / "exp_none").glob("*.jsonl"))
            self.assertEqual(len(exported_files), 1)
            loaded_exported = load_trace(exported_files[0])
            replayed = eval_matching.replay_trace(
                loaded_exported,
                eval_matching.parse_strategy_spec("beam_pos_prior"),
                anchor_mode="eval",
            )
            self.assertEqual(replayed["summary"]["unique_lines_matched"], 4)

            # Verify --resume skips completed experiments without invoking transcriber.
            fake_mgr_resume = _FakeModelManager(
                lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not transcribe"))
            )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = eval_asr_wav.main(
                    [
                        str(rec_dir),
                        "--traces-dir",
                        str(tr_dir),
                        "--exp",
                        "exp_none:model=large-v3,prompt=none,temp=0.0,max_tokens=64,no_ts=true,block=4,step=2",
                        "--exp",
                        "exp_1line:model=large-v3,prompt=1line,temp=0.0,max_tokens=64,no_ts=true,bandpass=true,block=4,step=2",
                        "--export-json",
                        str(json_path),
                        "--resume",
                    ],
                    model_manager=fake_mgr_resume,  # type: ignore[arg-type]
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(fake_mgr_resume.load_calls, [])


class TestEvalMetricsStallAndLineTypes(unittest.TestCase):
    def test_classify_and_compute_line_type_coverage(self) -> None:
        lyrics = [
            {"original": "夜空に咲く花火を見上げて", "normalized": "よぞらにさくはなびをみあげて"},
            {"original": "Last Danceまで忘れないで", "normalized": "らすとだんすまでわすれないで"},
            {"original": "全部", "normalized": "ぜんぶ"},
            {"original": "(ここにいるよ)", "normalized": "ここにいるよ"},
            {"original": "(You're my hero)", "normalized": "ゆあまいひーろー"},
        ]
        self.assertEqual(
            eval_matching.classify_lyric_line(lyrics[0]),
            {"jp": True, "en_mix": False, "short": False, "paren": False},
        )
        self.assertEqual(
            eval_matching.classify_lyric_line(lyrics[1]),
            {"jp": False, "en_mix": True, "short": False, "paren": False},
        )
        self.assertEqual(
            eval_matching.classify_lyric_line(lyrics[2]),
            {"jp": False, "en_mix": False, "short": True, "paren": False},
        )
        self.assertEqual(
            eval_matching.classify_lyric_line(lyrics[3]),
            {"jp": False, "en_mix": False, "short": False, "paren": True},
        )
        self.assertEqual(
            eval_matching.classify_lyric_line(lyrics[4]),
            {"jp": False, "en_mix": True, "short": False, "paren": True},
        )

        ltc = eval_matching.compute_line_type_coverage(lyrics, {0, 2, 4})
        self.assertEqual(ltc["jp"], {"matched": 1, "total": 1, "rate": 1.0})
        self.assertEqual(ltc["en_mix"], {"matched": 1, "total": 2, "rate": 0.5})
        self.assertEqual(ltc["short"], {"matched": 1, "total": 1, "rate": 1.0})
        self.assertEqual(ltc["paren"], {"matched": 1, "total": 2, "rate": 0.5})

        agg_ltc = eval_matching.aggregate_line_type_coverage(
            [{"line_type_coverage": ltc}, {"line_type_coverage": ltc}]
        )
        self.assertEqual(agg_ltc["en_mix"], {"matched": 2, "total": 4, "rate": 0.5})

    def test_detect_track_stall_cases(self) -> None:
        # Mid-song stall with >=8 remaining lines, >=25s trailing, >=5 non-empty steps, >=0.15 pb lag
        self.assertTrue(
            eval_matching.detect_track_stall(
                total_lines=40,
                matched_unique_lines={0, 1, 2, 3, 4},
                last_match_elapsed_sec=20.0,
                last_event_elapsed_sec=110.0,
                trailing_non_empty_steps=12,
                max_playback_ratio=0.95,
            )
        )
        # Completed song near the end is not stalled even with outro instrumental/steps
        self.assertFalse(
            eval_matching.detect_track_stall(
                total_lines=40,
                matched_unique_lines=set(range(36)),
                last_match_elapsed_sec=170.0,
                last_event_elapsed_sec=205.0,
                trailing_non_empty_steps=8,
                max_playback_ratio=0.99,
            )
        )
        # Early-truncated recording (stopped at pb_ratio=0.20 when lyrics at 5/40=0.125) is not stalled
        self.assertFalse(
            eval_matching.detect_track_stall(
                total_lines=40,
                matched_unique_lines={0, 1, 2, 3, 4},
                last_match_elapsed_sec=15.0,
                last_event_elapsed_sec=45.0,
                trailing_non_empty_steps=6,
                max_playback_ratio=0.20,
            )
        )

    def test_tables_include_stalled_and_line_type_columns(self) -> None:
        ltc = {
            "jp": {"matched": 8, "total": 10, "rate": 0.8},
            "en_mix": {"matched": 1, "total": 2, "rate": 0.5},
            "short": {"matched": 2, "total": 4, "rate": 0.5},
            "paren": {"matched": 0, "total": 1, "rate": 0.0},
        }
        matching_agg = {
            "traces_count": 2,
            "strategy": "beam_pos_prior",
            "asr_steps": 20,
            "non_empty_steps": 18,
            "matches_p1": 10,
            "matches_p2": 1,
            "matches_p3": 1,
            "total_matches": 12,
            "unique_lines_matched": 11,
            "total_lines": 17,
            "line_coverage": 11 / 17,
            "stalled_count": 1,
            "line_type_coverage": ltc,
            "sequential_rate": 0.9,
            "jump_advances": 1,
            "max_jump": 2,
            "mean_match_score": 0.91,
            "tails_retained": 2,
            "early_display_holds": 1,
            "anchors_total": 0,
            "anchor_exact": 0,
            "anchor_within_1": 0,
            "anchor_mae": None,
            "avg_infer_ms": 300.0,
            "max_infer_ms": 600.0,
            "infer_over_budget_count": 0,
            "live_parity_rate": None,
        }
        for rendered in (
            eval_matching.format_comparison_table([matching_agg]),
            eval_matching.format_comparison_markdown([matching_agg]),
        ):
            for col in ("Stalled", "JP", "EN-Mix", "Short<=5", "Paren", "1/2", "80.0%", "50.0%", "0.0%"):
                self.assertIn(col, rendered)

        wav_agg = {
            "songs_count": 2,
            "experiment": "l3_auto",
            "asr_steps": 20,
            "non_empty_steps": 18,
            "matches_p1": 10,
            "matches_p2": 1,
            "matches_p3": 1,
            "total_matches": 12,
            "unique_lines_matched": 11,
            "total_lines": 17,
            "line_coverage": 11 / 17,
            "stalled_count": 1,
            "line_type_coverage": ltc,
            "sequential_rate": 0.9,
            "jump_advances": 1,
            "jump_4plus_count": 0,
            "max_jump": 2,
            "max_ahead_drift": 0.05,
            "avg_max_ahead_drift": 0.03,
            "mean_match_score": 0.91,
            "avg_infer_ms": 300.0,
            "max_infer_ms": 600.0,
            "infer_over_2s_count": 0,
        }
        for rendered in (
            eval_asr_wav.format_comparison_table([wav_agg], is_overall=True),
            eval_asr_wav.format_comparison_markdown([wav_agg], is_overall=True),
        ):
            for col in ("Stalled", "JP", "EN-Mix", "Short<=5", "Paren", "1/2", "80.0%", "50.0%", "0.0%"):
                self.assertIn(col, rendered)


if __name__ == "__main__":
    unittest.main()
