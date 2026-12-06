"""Unit tests for Phase 3 audio VU meter, logging capture, CLI entry, and portable manifest."""

import ast
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch
import wave

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import app  # noqa: E402
from utaten_finder.audio import asr_worker  # noqa: E402
from utaten_finder.audio.process_loopback import (  # noqa: E402
    apply_vocal_bandpass,
    downmix_to_mono,
)
from utaten_finder.core import config, events  # noqa: E402
from utaten_finder.ui.webview_app import AppController  # noqa: E402


class TestAudioLevelComputationAndEmitter(unittest.TestCase):
    def test_compute_audio_level_edge_cases(self) -> None:
        self.assertEqual(asr_worker.compute_audio_level([]), (0.0, 0.0, True))
        self.assertEqual(
            asr_worker.compute_audio_level(np.zeros(256, dtype=np.float32)),
            (0.0, 0.0, True),
        )

        rms, peak, silent = asr_worker.compute_audio_level(
            np.full(128, 0.5, dtype=np.float32)
        )
        self.assertAlmostEqual(rms, 0.5, places=4)
        self.assertAlmostEqual(peak, 0.5, places=4)
        self.assertFalse(silent)

        clipped = np.array([2.5, -3.0, 0.5], dtype=np.float32)
        c_rms, c_peak, c_silent = asr_worker.compute_audio_level(clipped)
        self.assertAlmostEqual(c_peak, 1.0, places=4)
        self.assertTrue(0.0 <= c_rms <= 1.0)
        self.assertFalse(c_silent)

        non_finite = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32)
        nf_rms, nf_peak, nf_silent = asr_worker.compute_audio_level(non_finite)
        self.assertFalse(math.isnan(nf_rms))
        self.assertFalse(math.isnan(nf_peak))
        self.assertTrue(0.0 <= nf_rms <= 1.0)
        self.assertTrue(0.0 <= nf_peak <= 1.0)
        self.assertFalse(nf_silent)

    @patch("utaten_finder.audio.asr_worker.time.monotonic")
    def test_audio_level_emitter_throttles_and_allows_source_or_force(
        self, mock_monotonic
    ) -> None:
        received: list[dict] = []
        events.bus.subscribe("audio_level", received.append)
        self.addCleanup(events.bus.unsubscribe, "audio_level", received.append)

        emitter = asr_worker.AudioLevelEmitter(min_interval=0.08)
        mock_monotonic.side_effect = [1.00, 1.02, 1.09, 1.10, 1.11]

        self.assertTrue(
            emitter.emit_samples(np.full(32, 0.25, dtype=np.float32), "Spotify.exe")
        )
        # Within min_interval for same source -> throttled.
        self.assertFalse(
            emitter.emit_samples(np.full(32, 0.30, dtype=np.float32), "Spotify.exe")
        )
        # Past min_interval -> emitted.
        self.assertTrue(
            emitter.emit_samples(np.full(32, 0.40, dtype=np.float32), "Spotify.exe")
        )
        # Source change bypasses throttle.
        self.assertTrue(
            emitter.emit_samples(np.zeros(32, dtype=np.float32), "Default Speakers")
        )
        # force=True bypasses throttle.
        self.assertTrue(
            emitter.emit_values(
                0.1, 0.2, False, "Default Speakers", force=True
            )
        )

        self.assertEqual(len(received), 4)
        self.assertEqual(received[0]["source_name"], "Spotify.exe")
        self.assertFalse(received[0]["silent"])
        self.assertEqual(received[2]["source_name"], "Default Speakers")
        self.assertTrue(received[2]["silent"])
        self.assertEqual(received[3], {"rms": 0.1, "peak": 0.2, "silent": False, "source_name": "Default Speakers"})


class TestEventBusAndLoggingCapture(unittest.TestCase):
    def test_has_subscribers_and_startup_progress_stage_under_bus_listener(self) -> None:
        received: list[dict] = []
        self.assertFalse(events.bus.has_subscribers("startup_progress"))

        events.bus.subscribe("startup_progress", received.append)
        try:
            self.assertTrue(events.bus.has_subscribers("startup_progress"))
            orig_active = config.STARTUP_PROGRESS_ACTIVE
            orig_cb = config._startup_progress_callback
            config.STARTUP_PROGRESS_ACTIVE = False
            config._startup_progress_callback = None
            try:
                with config.startup_progress_stage(0.1, 0.5, "測試階段"):
                    pass
            finally:
                config.STARTUP_PROGRESS_ACTIVE = orig_active
                config._startup_progress_callback = orig_cb
        finally:
            events.bus.unsubscribe("startup_progress", received.append)

        self.assertFalse(events.bus.has_subscribers("startup_progress"))
        self.assertGreaterEqual(len(received), 1)
        self.assertEqual(received[0]["message"], "測試階段")
        self.assertAlmostEqual(received[0]["fraction"], 0.1, places=4)

    def test_logging_capture_and_pythonw_none_streams(self) -> None:
        orig_stdout = sys.stdout
        orig_stderr = sys.stderr
        orig_flag = events._capture_installed
        test_logger = logging.getLogger("utaten_finder.test_phase3")
        orig_level = test_logger.level

        events.clear_recent_logs()
        events._capture_installed = False

        try:
            # Simulate pythonw.exe where stdout/stderr start as None.
            sys.stdout = None  # type: ignore[assignment]
            sys.stderr = None  # type: ignore[assignment]
            events.install_console_log_capture()

            test_logger.setLevel(logging.DEBUG)
            test_logger.debug("debug line")
            test_logger.info("info line")
            test_logger.warning("warn line")
            test_logger.error("error line")
            print("stdout line under pythonw")

            entries = events.get_recent_logs()
            matched = {
                entry["message"]: entry["level"]
                for entry in entries
                if "line" in entry["message"]
            }
            self.assertEqual(
                matched,
                {
                    "[utaten_finder.test_phase3] debug line": "debug",
                    "[utaten_finder.test_phase3] info line": "info",
                    "[utaten_finder.test_phase3] warn line": "warn",
                    "[utaten_finder.test_phase3] error line": "error",
                    "stdout line under pythonw": "info",
                },
            )
            # Ensure no duplicate emission from logging -> stderr -> EventBus.
            self.assertEqual(
                sum(1 for e in entries if "info line" in e["message"]),
                1,
            )
        finally:
            test_logger.setLevel(orig_level)
            if not orig_flag:
                events._uninstall_console_log_capture_handler()
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            events._capture_installed = orig_flag
            events.clear_recent_logs()


class TestAppEntryAndPortableManifest(unittest.TestCase):
    def test_app_cli_routing(self) -> None:
        with patch("utaten_finder.core.orchestrator.main") as mock_orch:
            rc = app.main(["--cli"])
            self.assertEqual(rc, 0)
            mock_orch.assert_called_once_with(open_external_browser=True)

        with (
            patch("utaten_finder.core.events.install_console_log_capture") as mock_cap,
            patch("utaten_finder.ui.webview_app.main") as mock_webview,
        ):
            rc_default = app.main([])
            self.assertEqual(rc_default, 0)
            mock_cap.assert_called_once()
            mock_webview.assert_called_once_with(debug=False)

        with (
            patch("utaten_finder.core.events.install_console_log_capture"),
            patch("utaten_finder.ui.webview_app.main") as mock_webview,
        ):
            rc_debug = app.main(["--debug"])
            self.assertEqual(rc_debug, 0)
            mock_webview.assert_called_once_with(debug=True)

        with self.assertRaises(SystemExit) as ctx:
            app.main(["--legacy-ui"])
        self.assertEqual(ctx.exception.code, 2)

    def test_portable_update_manifest_matches_repo_sources(self) -> None:
        ps1_text = (_REPO_ROOT / "scripts" / "build_portable.ps1").read_text(
            encoding="utf-8-sig"
        )
        list_lines = re.findall(
            r'>> "%TEMP_PY%" echo\s+(.*)',
            ps1_text,
        )
        py_snippet = "\n".join(line.rstrip() for line in list_lines)
        match = re.search(r"files\s*=\s*(\[.*?\])", py_snippet, flags=re.DOTALL)
        self.assertIsNotNone(match)
        assert match is not None
        manifest_files = set(ast.literal_eval(match.group(1)))

        expected_files = {"app.py"}
        for py_path in (_REPO_ROOT / "src" / "utaten_finder").rglob("*.py"):
            if "__pycache__" not in py_path.parts:
                expected_files.add(py_path.relative_to(_REPO_ROOT).as_posix())
        for web_path in (_REPO_ROOT / "assets" / "web").iterdir():
            if web_path.is_file():
                expected_files.add(web_path.relative_to(_REPO_ROOT).as_posix())

        self.assertEqual(manifest_files, expected_files)
        self.assertNotIn("src/utaten_finder/ui/legacy_gui.py", manifest_files)
        self.assertNotIn("src/utaten_finder/lyrics/browser_sync.py", manifest_files)


class TestAudioPreprocessingAndWavRecorder(unittest.TestCase):
    def test_downmix_to_mono_preserves_mid_and_cancels_out_of_phase_sides(
        self,
    ) -> None:
        self.assertEqual(downmix_to_mono([], channels=2).size, 0)
        mono_in = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        np.testing.assert_allclose(
            downmix_to_mono(mono_in, channels=1), mono_in, atol=1e-6
        )

        # Interleaved stereo: center vocal=0.5, side guitar=+0.3/-0.3 -> Mid=(L+R)/2 == 0.5
        interleaved = np.array(
            [0.8, 0.2, 0.2, 0.8, 0.5, 0.5], dtype=np.float32
        )
        np.testing.assert_allclose(
            downmix_to_mono(interleaved, channels=2),
            np.array([0.5, 0.5, 0.5], dtype=np.float32),
            atol=1e-6,
        )

        # Odd trailing sample with channels=2 drops only trailing incomplete frame.
        odd_interleaved = np.array([0.6, 0.4, 0.9], dtype=np.float32)
        np.testing.assert_allclose(
            downmix_to_mono(odd_interleaved, channels=2),
            np.array([0.5], dtype=np.float32),
            atol=1e-6,
        )

        # 2D stereo & multi-channel (4ch) use (ch0 + ch1) / 2.
        stereo_2d = np.array([[0.4, 0.0], [-0.2, 0.6]], dtype=np.float32)
        np.testing.assert_allclose(
            downmix_to_mono(stereo_2d),
            np.array([0.2, 0.2], dtype=np.float32),
            atol=1e-6,
        )
        quad_2d = np.array(
            [[0.8, 0.4, 0.1, -0.1], [0.2, 0.6, 0.0, 0.0]], dtype=np.float32
        )
        np.testing.assert_allclose(
            downmix_to_mono(quad_2d, channels=4),
            np.array([0.6, 0.4], dtype=np.float32),
            atol=1e-6,
        )

    def test_apply_vocal_bandpass_attenuates_sub_bass_and_keeps_vocals(
        self,
    ) -> None:
        short = np.array([2.0, -2.0, 0.5], dtype=np.float32)
        np.testing.assert_allclose(
            apply_vocal_bandpass(short, sample_rate=16000),
            np.array([1.0, -1.0, 0.5], dtype=np.float32),
            atol=1e-6,
        )

        t = np.arange(16000, dtype=np.float32) / 16000.0
        sub_bass = 0.5 * np.sin(2.0 * math.pi * 20.0 * t)
        vocal_tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * t)

        filtered_bass = apply_vocal_bandpass(sub_bass, sample_rate=16000)
        filtered_vocal = apply_vocal_bandpass(vocal_tone, sample_rate=16000)

        bass_rms = float(np.sqrt(np.mean(np.square(filtered_bass))))
        vocal_rms = float(np.sqrt(np.mean(np.square(filtered_vocal))))
        self.assertLess(bass_rms, 0.02)
        self.assertGreater(vocal_rms, 0.30)

    def test_asr_wav_recorder_writes_rotates_prunes_and_closes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rec_dir = Path(tmpdir)
            recorder = asr_worker.AsrWavRecorder(
                recordings_dir=rec_dir, sample_rate=16000, max_files=2
            )
            samples = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)

            # Disabled write is a clean no-op.
            self.assertFalse(
                recorder.write_step(
                    samples, track_slug="Yorushika_Track1", enabled=False
                )
            )
            self.assertEqual(list(rec_dir.glob("*.wav")), [])

            # Enabled writes 16kHz mono 16-bit PCM WAV.
            self.assertTrue(
                recorder.write_step(
                    samples, track_slug="Yorushika_Track1", enabled=True
                )
            )
            p1 = recorder.current_path
            self.assertIsNotNone(p1)
            assert p1 is not None
            self.assertIn("Yorushika_Track1", p1.name)
            self.assertTrue(recorder.is_recording)

            # Rotating track slug opens a new WAV file and closes the old one.
            self.assertTrue(
                recorder.write_step(
                    samples, track_slug="Yorushika_Track2", enabled=True
                )
            )
            p2 = recorder.current_path
            self.assertIsNotNone(p2)
            assert p2 is not None
            self.assertNotEqual(p1, p2)

            # Distinct older mtimes ensure deterministic pruning when Track3 opens.
            os.utime(p1, (1000.0, 1000.0))
            os.utime(p2, (2000.0, 2000.0))

            self.assertTrue(
                recorder.write_step(
                    samples, track_slug="Yorushika_Track3", enabled=True
                )
            )
            p3 = recorder.current_path
            self.assertIsNotNone(p3)
            assert p3 is not None

            recorder.close("done")
            self.assertFalse(recorder.is_recording)

            remaining = sorted(p.name for p in rec_dir.glob("*.wav"))
            self.assertEqual(len(remaining), 2)
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())
            self.assertTrue(p3.exists())

            with wave.open(str(p3), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 4)
                pcm = np.frombuffer(wf.readframes(4), dtype="<i2")
                self.assertEqual(pcm[0], 0)
                self.assertGreater(pcm[1], 16000)
                self.assertLess(pcm[2], -16000)

    @patch("utaten_finder.ui.webview_app.has_valid_cached_token", return_value=False)
    def test_config_and_app_controller_persist_wav_recording_setting(
        self, _mock_token
    ) -> None:
        orig_file = config.RUNTIME_SETTINGS_FILE
        orig_wav = config.ASR_RECORD_WAV_ENABLED
        orig_asr = config.ASR_ENABLED
        self.addCleanup(setattr, config, "RUNTIME_SETTINGS_FILE", orig_file)
        self.addCleanup(setattr, config, "ASR_RECORD_WAV_ENABLED", orig_wav)
        self.addCleanup(setattr, config, "ASR_ENABLED", orig_asr)

        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "runtime_settings.json"
            config.RUNTIME_SETTINGS_FILE = settings_path
            config.set_asr_record_wav_enabled(False, persist=False)
            config.set_asr_enabled(True, persist=False)

            controller = AppController()
            self.addCleanup(controller.shutdown)

            initial = controller.get_initial_state()
            self.assertFalse(initial["settings"]["asr_record_wav_enabled"])

            res_on = controller.save_settings({"asr_record_wav_enabled": True})
            self.assertTrue(res_on["ok"])
            self.assertTrue(config.ASR_RECORD_WAV_ENABLED)

            with patch.object(
                asr_worker, "close_asr_wav_recording"
            ) as mock_close:
                res_off = controller.save_settings(
                    {"asr_record_wav_enabled": False}
                )
            self.assertTrue(res_off["ok"])
            self.assertFalse(config.ASR_RECORD_WAV_ENABLED)
            mock_close.assert_called_once_with("disabled")

            with patch.object(
                asr_worker, "close_asr_wav_recording"
            ) as mock_close_asr:
                res_asr_off = controller.save_settings({"asr_enabled": False})
            self.assertTrue(res_asr_off["ok"])
            self.assertFalse(config.ASR_ENABLED)
            mock_close_asr.assert_called_once_with("asr_disabled")


class TestDistilledInitialPromptAndCacheIntegrity(unittest.TestCase):
    def test_distilled_vs_standard_model_initial_prompt_and_logprob_threshold(
        self,
    ) -> None:
        self.assertAlmostEqual(config.ASR_MIN_AVG_LOGPROB, -0.90, places=4)
        self.assertEqual(config.ASR_INITIAL_PROMPT_LINES, 1)
        self.assertEqual(config.ASR_INITIAL_PROMPT_MAX_CHARS, 25)
        self.assertTrue(config.ASR_PROMPT_ECHO_FILTER_ENABLED)
        self.assertEqual(config.ASR_PROMPT_ECHO_MAX_CHARS, 35)
        self.assertAlmostEqual(config.ASR_PROMPT_ECHO_SIMILARITY, 0.85, places=4)

        for distilled_name in (
            "kotoba-tech/kotoba-whisper-v2.0-faster",
            "kotoba-whisper-v2.0 (日語專用強化 | VRAM >= 3GB)",
            "KOTOBA-WHISPER-V2.0",
            "distil-large-v3",
            "Systran/faster-distil-whisper-large-v3",
        ):
            self.assertTrue(
                config.is_distilled_asr_model(distilled_name),
                f"Expected distilled=True for {distilled_name}",
            )
            self.assertFalse(
                config.is_initial_prompt_active(distilled_name),
                f"Expected initial_prompt_active=False for {distilled_name}",
            )
            kwargs, prompt = asr_worker.build_transcribe_kwargs(
                {"initial_prompt": "雲を抜け風下へ私だけ、だから僕は音楽を辞めた"},
                device_mode="cuda",
                model_name=distilled_name,
            )
            self.assertEqual(prompt, "")
            self.assertNotIn("initial_prompt", kwargs)

        for standard_name in ("turbo", "large-v3", "medium", "small", "base"):
            self.assertFalse(
                config.is_distilled_asr_model(standard_name),
                f"Expected distilled=False for {standard_name}",
            )
            self.assertTrue(
                config.is_initial_prompt_active(standard_name),
                f"Expected initial_prompt_active=True for {standard_name}",
            )
            kwargs, prompt = asr_worker.build_transcribe_kwargs(
                {"initial_prompt": "雲を抜け風下へ私だけ、だから僕は音楽を辞めた"},
                device_mode="cuda",
                model_name=standard_name,
            )
            self.assertEqual(prompt, "雲を抜け風下へ私だけ、だから僕は音楽を辞めた")
            self.assertEqual(
                kwargs.get("initial_prompt"),
                "雲を抜け風下へ私だけ、だから僕は音楽を辞めた",
            )

        # Long initial_prompt is truncated to ASR_INITIAL_PROMPT_MAX_CHARS (25) by default.
        long_prompt = "雲を抜け風下へ私だけだから僕は音楽を辞めた花に亡霊の夏が来る"
        self.assertEqual(
            asr_worker.build_asr_initial_prompt(
                {"initial_prompt": long_prompt},
                model_name="large-v3",
            ),
            long_prompt[:25],
        )

        # Raw brackets / PUA chars passed to build_asr_initial_prompt are stripped safely.
        self.assertEqual(
            asr_worker.build_asr_initial_prompt(
                {"initial_prompt": "(子供みたいに戯れあってさ)\ue000"},
                model_name="large-v3",
            ),
            "子供みたいに戯れあってさ",
        )

        # CPU mode caps beam_size and best_of at 2 while keeping initial_prompt behavior.
        cpu_kwargs, cpu_prompt = asr_worker.build_transcribe_kwargs(
            {"initial_prompt": "春泥棒が風を運ぶ"},
            device_mode="cpu",
            model_name="turbo",
        )
        self.assertEqual(cpu_prompt, "春泥棒が風を運ぶ")
        self.assertEqual(cpu_kwargs["beam_size"], 2)
        self.assertEqual(cpu_kwargs["best_of"], 2)

        # Global ASR_INITIAL_PROMPT_ENABLED=False disables prompt even on standard models.
        orig_enabled = config.ASR_INITIAL_PROMPT_ENABLED
        self.addCleanup(
            setattr, config, "ASR_INITIAL_PROMPT_ENABLED", orig_enabled
        )
        config.ASR_INITIAL_PROMPT_ENABLED = False
        self.assertFalse(config.is_initial_prompt_active("turbo"))
        disabled_kwargs, disabled_prompt = asr_worker.build_transcribe_kwargs(
            {"initial_prompt": "春泥棒が風を運ぶ"},
            device_mode="cuda",
            model_name="turbo",
        )
        self.assertEqual(disabled_prompt, "")
        self.assertNotIn("initial_prompt", disabled_kwargs)

    def test_asr_worker_loop_populates_or_suppresses_initial_prompt_in_asr_meta(
        self,
    ) -> None:
        class _FakeSegment:
            def __init__(self, text: str, avg_logprob: float = -0.84) -> None:
                self.text = text
                self.start = 0.0
                self.end = 2.0
                self.avg_logprob = avg_logprob
                self.no_speech_prob = 0.03
                self.compression_ratio = 0.85

        class _FakeCapture:
            def __init__(self, target_sample_rate: int = 16000) -> None:
                self._steps = 0

            def is_target_alive(self) -> bool:
                return not asr_worker._asr_stop_event.is_set()

            def start(self, pid: int) -> bool:
                return True

            def stop(self) -> None:
                return None

            def read_audio_step(
                self,
                step_frames: int,
                timeout_ms: int = 1000,
                on_packet=None,
                stop_event=None,
            ):
                self._steps += 1
                if self._steps >= 2 and stop_event is not None:
                    stop_event.wait(0.05)
                if self._steps >= 20 and stop_event is not None:
                    stop_event.set()
                return np.full(step_frames, 0.25, dtype=np.float32)

        orig_model_size = config.ASR_MODEL_SIZE
        orig_mode = config.AUDIO_SOURCE_MODE
        orig_proc_only = config.CAPTURE_SPOTIFY_PROCESS_ONLY
        orig_asr_enabled = config.ASR_ENABLED
        orig_wav_enabled = config.ASR_RECORD_WAV_ENABLED
        self.addCleanup(setattr, config, "ASR_MODEL_SIZE", orig_model_size)
        self.addCleanup(setattr, config, "AUDIO_SOURCE_MODE", orig_mode)
        self.addCleanup(
            setattr, config, "CAPTURE_SPOTIFY_PROCESS_ONLY", orig_proc_only
        )
        self.addCleanup(setattr, config, "ASR_ENABLED", orig_asr_enabled)
        self.addCleanup(
            setattr, config, "ASR_RECORD_WAV_ENABLED", orig_wav_enabled
        )
        self.addCleanup(asr_worker.set_asr_context_provider, None)
        self.addCleanup(asr_worker._asr_stop_event.clear)

        config.AUDIO_SOURCE_MODE = "spotify"
        config.CAPTURE_SPOTIFY_PROCESS_ONLY = True
        config.ASR_ENABLED = True
        config.ASR_RECORD_WAV_ENABLED = False
        asr_worker.set_asr_context_provider(
            lambda: {
                "initial_prompt": "雲を抜け風下へ私だけ、だから僕は音楽を辞めた",
                "lyrics_corpus": "くもをぬけかざしもへわたしだけ",
                "track_slug": "ヨルシカ_テスト",
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            (model_dir / "model.bin").write_bytes(b"FAKE_CT2_WEIGHTS")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            for model_id, mutate_to, expected_prompt in (
                ("kotoba-tech/kotoba-whisper-v2.0-faster", "turbo", ""),
                (
                    "turbo",
                    "kotoba-tech/kotoba-whisper-v2.0-faster",
                    "雲を抜け風下へ私だけ、だから僕は音楽を辞めた",
                ),
            ):
                config.ASR_MODEL_SIZE = model_id
                transcribe_calls: list[dict] = []
                callback_results: list[tuple[str, dict]] = []

                class _FakeWhisperModel:
                    def __init__(self, *args, **kwargs) -> None:
                        self.model = type("Inner", (), {"device": "cuda"})()
                        # Simulate user changing config.ASR_MODEL_SIZE in settings drawer while running
                        config.ASR_MODEL_SIZE = mutate_to

                    def transcribe(self, audio, **kwargs):
                        transcribe_calls.append(dict(kwargs))
                        if len(transcribe_calls) == 1:
                            return ([], None)
                        return ([_FakeSegment("雲を抜け風下へ私だけ", -0.84)], None)

                def _on_recognized(text: str, meta: dict) -> None:
                    callback_results.append((text, dict(meta)))
                    asr_worker._asr_stop_event.set()

                asr_worker._asr_stop_event.clear()
                asr_worker._asr_listening_active = True
                asr_worker._asr_callback = None

                with (
                    patch.object(
                        asr_worker, "PROCESS_LOOPBACK_AVAILABLE", True
                    ),
                    patch.object(
                        asr_worker,
                        "SpotifyProcessAudioCapture",
                        _FakeCapture,
                    ),
                    patch.object(
                        asr_worker, "find_spotify_process_id", return_value=1234
                    ),
                    patch.object(
                        asr_worker,
                        "resolve_whisper_model_path",
                        return_value=str(model_dir),
                    ),
                    patch.object(
                        asr_worker, "WhisperModel", _FakeWhisperModel
                    ),
                ):
                    asr_worker._asr_worker_loop(_on_recognized)

                # First call is warmup; second call is real audio chunk inference.
                self.assertGreaterEqual(len(transcribe_calls), 2)
                infer_kwargs = transcribe_calls[1]
                self.assertEqual(infer_kwargs.get("temperature"), 0.0)
                self.assertEqual(infer_kwargs.get("max_new_tokens"), 64)
                self.assertTrue(infer_kwargs.get("without_timestamps"))
                if expected_prompt:
                    self.assertEqual(
                        infer_kwargs.get("initial_prompt"), expected_prompt
                    )
                else:
                    self.assertNotIn("initial_prompt", infer_kwargs)

                self.assertEqual(len(callback_results), 1)
                rec_text, rec_meta = callback_results[0]
                # Segment with avg_logprob=-0.84 is preserved by ASR_MIN_AVG_LOGPROB=-0.90!
                self.assertEqual(rec_text, "雲を抜け風下へ私だけ")
                self.assertEqual(rec_meta["initial_prompt"], expected_prompt)
                self.assertEqual(rec_meta["model"], model_id)

    def test_asr_worker_loop_filters_overlength_prompt_echo_segment(
        self,
    ) -> None:
        class _FakeSegment:
            def __init__(self, text: str) -> None:
                self.text = text
                self.start = 0.0
                self.end = 3.5
                self.avg_logprob = -0.14
                self.no_speech_prob = 0.04
                self.compression_ratio = 1.05

        class _FakeCapture:
            def __init__(self, target_sample_rate: int = 16000) -> None:
                self._steps = 0

            def is_target_alive(self) -> bool:
                return not asr_worker._asr_stop_event.is_set()

            def start(self, pid: int) -> bool:
                return True

            def stop(self) -> None:
                return None

            def read_audio_step(
                self,
                step_frames: int,
                timeout_ms: int = 1000,
                on_packet=None,
                stop_event=None,
            ):
                self._steps += 1
                if self._steps >= 2 and stop_event is not None:
                    stop_event.wait(0.05)
                if self._steps >= 20 and stop_event is not None:
                    stop_event.set()
                return np.full(step_frames, 0.25, dtype=np.float32)

        orig_model_size = config.ASR_MODEL_SIZE
        orig_mode = config.AUDIO_SOURCE_MODE
        orig_proc_only = config.CAPTURE_SPOTIFY_PROCESS_ONLY
        orig_asr_enabled = config.ASR_ENABLED
        orig_wav_enabled = config.ASR_RECORD_WAV_ENABLED
        orig_max_chars = config.ASR_INITIAL_PROMPT_MAX_CHARS
        orig_trace = config.MATCH_TRACE_ENABLED
        self.addCleanup(setattr, config, "ASR_MODEL_SIZE", orig_model_size)
        self.addCleanup(setattr, config, "AUDIO_SOURCE_MODE", orig_mode)
        self.addCleanup(
            setattr, config, "CAPTURE_SPOTIFY_PROCESS_ONLY", orig_proc_only
        )
        self.addCleanup(setattr, config, "ASR_ENABLED", orig_asr_enabled)
        self.addCleanup(
            setattr, config, "ASR_RECORD_WAV_ENABLED", orig_wav_enabled
        )
        self.addCleanup(
            setattr, config, "ASR_INITIAL_PROMPT_MAX_CHARS", orig_max_chars
        )
        self.addCleanup(setattr, config, "MATCH_TRACE_ENABLED", orig_trace)
        self.addCleanup(asr_worker.set_asr_context_provider, None)
        self.addCleanup(asr_worker._asr_stop_event.clear)

        config.AUDIO_SOURCE_MODE = "spotify"
        config.CAPTURE_SPOTIFY_PROCESS_ONLY = True
        config.ASR_ENABLED = True
        config.ASR_RECORD_WAV_ENABLED = False
        config.ASR_MODEL_SIZE = "large-v3"
        config.ASR_INITIAL_PROMPT_MAX_CHARS = 80
        config.MATCH_TRACE_ENABLED = True

        echo_prompt = (
            "どこにいるの、いまもどこかで、あの日の声が聞こえる、ふたりで歩いた帰り道"
        )
        asr_worker.set_asr_context_provider(
            lambda: {
                "initial_prompt": echo_prompt,
                "initial_prompt_lines": [
                    "どこにいるの",
                    "いまもどこかで",
                    "あの日の声が聞こえる",
                    "ふたりで歩いた帰り道",
                ],
                "lyrics_corpus": echo_prompt,
                "track_slug": "EchoWorkerTest",
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            (model_dir / "model.bin").write_bytes(b"FAKE_CT2_WEIGHTS")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            calls = {"n": 0}
            callback_results: list[tuple[str, dict]] = []

            class _FakeWhisperModel:
                def __init__(self, *args, **kwargs) -> None:
                    self.model = type("Inner", (), {"device": "cuda"})()

                def transcribe(self, audio, **kwargs):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return ([], None)
                    return ([_FakeSegment(echo_prompt)], None)

            def _on_recognized(text: str, meta: dict) -> None:
                callback_results.append((text, dict(meta)))
                asr_worker._asr_stop_event.set()

            asr_worker._asr_stop_event.clear()
            asr_worker._asr_listening_active = True
            asr_worker._asr_callback = None

            with (
                patch.object(asr_worker, "PROCESS_LOOPBACK_AVAILABLE", True),
                patch.object(
                    asr_worker, "SpotifyProcessAudioCapture", _FakeCapture
                ),
                patch.object(
                    asr_worker, "find_spotify_process_id", return_value=1234
                ),
                patch.object(
                    asr_worker,
                    "resolve_whisper_model_path",
                    return_value=str(model_dir),
                ),
                patch.object(asr_worker, "WhisperModel", _FakeWhisperModel),
            ):
                asr_worker._asr_worker_loop(_on_recognized)

            self.assertEqual(len(callback_results), 1)
            rec_text, rec_meta = callback_results[0]
            self.assertEqual(rec_text, "")
            self.assertEqual(
                rec_meta["filtered_segments"][0]["reason"],
                "prompt_echo_overlength",
            )

    def test_whisper_cache_completeness_verification_and_repair_fallback(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            incomplete_dir = root / "incomplete_snapshot"
            incomplete_dir.mkdir()
            (incomplete_dir / "config.json").write_text("{}", encoding="utf-8")
            # Missing model.bin -> incomplete!
            self.assertEqual(
                asr_worker.find_missing_whisper_model_files(incomplete_dir),
                ["model.bin"],
            )
            self.assertFalse(
                asr_worker.is_whisper_model_dir_complete(incomplete_dir)
            )

            # Empty (0-byte) model.bin -> still incomplete!
            (incomplete_dir / "model.bin").write_bytes(b"")
            self.assertEqual(
                asr_worker.find_missing_whisper_model_files(incomplete_dir),
                ["model.bin"],
            )
            self.assertFalse(
                asr_worker.is_whisper_model_dir_complete(incomplete_dir)
            )

            complete_dir = root / "complete_snapshot"
            complete_dir.mkdir()
            (complete_dir / "model.bin").write_bytes(b"VALID_MODEL_BIN")
            (complete_dir / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                asr_worker.find_missing_whisper_model_files(complete_dir), []
            )
            self.assertTrue(
                asr_worker.is_whisper_model_dir_complete(complete_dir)
            )

            # 1. Complete cache: local_files_only=True succeeds without network fallback.
            calls_complete: list[bool] = []

            def _download_complete(
                model_size: str, *, local_files_only: bool = False
            ) -> str:
                calls_complete.append(local_files_only)
                return str(complete_dir)

            resolved_ok = asr_worker.resolve_whisper_model_path(
                "kotoba-tech/kotoba-whisper-v2.0-faster",
                download_fn=_download_complete,
            )
            self.assertEqual(resolved_ok, str(complete_dir))
            self.assertEqual(calls_complete, [True])

            # 2. Incomplete cache: local_files_only=True returns directory missing model.bin,
            #    so resolve_whisper_model_path automatically falls back to local_files_only=False.
            calls_repair: list[bool] = []

            def _download_repair(
                model_size: str, *, local_files_only: bool = False
            ) -> str:
                calls_repair.append(local_files_only)
                return (
                    str(incomplete_dir)
                    if local_files_only
                    else str(complete_dir)
                )

            resolved_repaired = asr_worker.resolve_whisper_model_path(
                "kotoba-tech/kotoba-whisper-v2.0-faster",
                download_fn=_download_repair,
            )
            self.assertEqual(resolved_repaired, str(complete_dir))
            self.assertEqual(calls_repair, [True, False])

            # 3. Repair download fails (e.g., HF rate limit) -> raises RuntimeError with HF_TOKEN guidance.
            def _download_fail(
                model_size: str, *, local_files_only: bool = False
            ) -> str:
                if local_files_only:
                    return str(incomplete_dir)
                raise RuntimeError("429 Too Many Requests")

            with self.assertRaises(RuntimeError) as ctx:
                asr_worker.resolve_whisper_model_path(
                    "kotoba-tech/kotoba-whisper-v2.0-faster",
                    download_fn=_download_fail,
                )
            err_msg = str(ctx.exception)
            self.assertIn("429 Too Many Requests", err_msg)
            self.assertIn("HF_TOKEN", err_msg)
            self.assertIn("https://huggingface.co/settings/tokens", err_msg)

            # 4. Repair download returns a directory that is still incomplete -> raises RuntimeError.
            with self.assertRaises(RuntimeError) as ctx_still_incomplete:
                asr_worker.resolve_whisper_model_path(
                    "turbo",
                    download_fn=lambda _m, *, local_files_only=False: str(
                        incomplete_dir
                    ),
                )
            self.assertIn("model.bin", str(ctx_still_incomplete.exception))
            self.assertIn("HF_TOKEN", str(ctx_still_incomplete.exception))

            # 5. Direct local directory path: complete_dir returns directly without calling download_fn;
            #    incomplete_dir raises RuntimeError with missing file and HF_TOKEN hint.
            self.assertEqual(
                asr_worker.resolve_whisper_model_path(
                    str(complete_dir),
                    download_fn=lambda *_a, **_kw: (_ for _ in ()).throw(
                        AssertionError("download_fn must not be called")
                    ),
                ),
                str(complete_dir),
            )
            with self.assertRaises(RuntimeError) as ctx_local_incomplete:
                asr_worker.resolve_whisper_model_path(str(incomplete_dir))
            self.assertIn("model.bin", str(ctx_local_incomplete.exception))
            self.assertIn("HF_TOKEN", str(ctx_local_incomplete.exception))


class TestAsrDecodingAndDecoupling(unittest.TestCase):
    def test_locked_short_window_decoding_kwargs(self) -> None:
        self.assertEqual(config.ASR_TEMPERATURE, 0.0)
        self.assertEqual(config.ASR_MAX_NEW_TOKENS, 64)
        self.assertTrue(config.ASR_WITHOUT_TIMESTAMPS)
        self.assertEqual(config.ASR_BEAM_SIZE, 5)
        self.assertEqual(config.ASR_BEST_OF, 5)

        cuda_kwargs, prompt = asr_worker.build_transcribe_kwargs(
            {"initial_prompt": "夜空に咲く花火を見上げて"},
            device_mode="cuda",
            model_name="turbo",
        )
        self.assertEqual(prompt, "夜空に咲く花火を見上げて")
        self.assertEqual(cuda_kwargs["temperature"], 0.0)
        self.assertEqual(cuda_kwargs["max_new_tokens"], 64)
        self.assertTrue(cuda_kwargs["without_timestamps"])
        self.assertEqual(cuda_kwargs["beam_size"], 5)
        self.assertEqual(cuda_kwargs["best_of"], 5)
        self.assertFalse(cuda_kwargs["condition_on_previous_text"])

        cpu_kwargs, _ = asr_worker.build_transcribe_kwargs(
            {"initial_prompt": "夜空に咲く花火を見上げて"},
            device_mode="cpu",
            model_name="turbo",
        )
        self.assertEqual(cpu_kwargs["temperature"], 0.0)
        self.assertEqual(cpu_kwargs["max_new_tokens"], 64)
        self.assertTrue(cpu_kwargs["without_timestamps"])
        self.assertEqual(cpu_kwargs["beam_size"], 2)
        self.assertEqual(cpu_kwargs["best_of"], 2)

        with (
            patch.object(config, "ASR_TEMPERATURE", None),
            patch.object(config, "ASR_MAX_NEW_TOKENS", None),
            patch.object(config, "ASR_WITHOUT_TIMESTAMPS", False),
        ):
            custom_kwargs, _ = asr_worker.build_transcribe_kwargs(
                {}, device_mode="cuda", model_name="large-v3"
            )
        self.assertNotIn("temperature", custom_kwargs)
        self.assertNotIn("max_new_tokens", custom_kwargs)
        self.assertFalse(custom_kwargs["without_timestamps"])

        with patch.object(config, "ASR_TEMPERATURE", [0.0, 0.2]):
            tuple_kwargs, _ = asr_worker.build_transcribe_kwargs(
                {}, device_mode="cuda", model_name="large-v3"
            )
        self.assertEqual(tuple_kwargs["temperature"], (0.0, 0.2))

    def test_latest_window_inference_dispatcher_overwrites_stale_windows(
        self,
    ) -> None:
        started_first = threading.Event()
        release_first = threading.Event()
        processed_second = threading.Event()
        handled: list[tuple[str, int]] = []

        def _handler(item: str, dropped: int) -> None:
            handled.append((item, dropped))
            if len(handled) == 1:
                started_first.set()
                self.assertTrue(release_first.wait(timeout=2.0))
            else:
                processed_second.set()

        dispatcher = asr_worker.LatestWindowInferenceDispatcher(
            _handler, name="test-asr-dispatcher"
        )
        dispatcher.start()
        self.addCleanup(dispatcher.stop)

        self.assertTrue(dispatcher.submit("w1"))
        self.assertTrue(started_first.wait(timeout=1.0))

        # Submit three newer windows while w1 is still running; only w4 survives.
        self.assertTrue(dispatcher.submit("w2"))
        self.assertTrue(dispatcher.submit("w3"))
        self.assertTrue(dispatcher.submit("w4"))

        release_first.set()
        self.assertTrue(processed_second.wait(timeout=2.0))
        dispatcher.stop(timeout=2.0)

        self.assertEqual(handled, [("w1", 0), ("w4", 2)])
        self.assertEqual(
            dispatcher.stats(),
            {"submitted": 4, "processed": 2, "dropped": 2},
        )
        self.assertFalse(dispatcher.submit("after_stop"))

        # Verify clear() discards unstarted item without affecting stats.
        clear_disp = asr_worker.LatestWindowInferenceDispatcher(
            lambda *_a: None, name="test-clear-dispatcher"
        )
        self.assertTrue(clear_disp.submit("pending"))
        self.assertEqual(clear_disp.clear(), 1)
        self.assertEqual(clear_disp.clear(), 0)
        clear_disp.stop(timeout=1.0)

    def test_asr_worker_loop_decouples_capture_vu_and_wav_from_slow_inference(
        self,
    ) -> None:
        class _FakeSegment:
            def __init__(self, text: str) -> None:
                self.text = text
                self.start = 0.0
                self.end = 2.0
                self.avg_logprob = -0.20
                self.no_speech_prob = 0.02
                self.compression_ratio = 0.90

        infer1_started = threading.Event()
        release_infer1 = threading.Event()
        capture_holder: list[Any] = []

        class _ContinuousFakeCapture:
            def __init__(self, target_sample_rate: int = 16000) -> None:
                self.steps = 0
                capture_holder.append(self)

            def is_target_alive(self) -> bool:
                return not asr_worker._asr_stop_event.is_set()

            def start(self, pid: int) -> bool:
                return True

            def stop(self) -> None:
                return None

            def read_audio_step(
                self,
                step_frames: int,
                timeout_ms: int = 1000,
                on_packet=None,
                stop_event=None,
            ):
                self.steps += 1
                if on_packet is not None:
                    on_packet(np.full(512, 0.2, dtype=np.float32))
                if stop_event is not None and self.steps >= 2:
                    stop_event.wait(0.005)
                if self.steps >= 120 and stop_event is not None:
                    stop_event.set()
                amp = min(0.8, 0.1 + 0.02 * self.steps)
                return np.full(step_frames, amp, dtype=np.float32)

        orig_model_size = config.ASR_MODEL_SIZE
        orig_mode = config.AUDIO_SOURCE_MODE
        orig_proc_only = config.CAPTURE_SPOTIFY_PROCESS_ONLY
        orig_asr_enabled = config.ASR_ENABLED
        orig_wav_enabled = config.ASR_RECORD_WAV_ENABLED
        orig_rec_dir = config.RECORDINGS_DIR
        self.addCleanup(setattr, config, "ASR_MODEL_SIZE", orig_model_size)
        self.addCleanup(setattr, config, "AUDIO_SOURCE_MODE", orig_mode)
        self.addCleanup(
            setattr, config, "CAPTURE_SPOTIFY_PROCESS_ONLY", orig_proc_only
        )
        self.addCleanup(setattr, config, "ASR_ENABLED", orig_asr_enabled)
        self.addCleanup(
            setattr, config, "ASR_RECORD_WAV_ENABLED", orig_wav_enabled
        )
        self.addCleanup(setattr, config, "RECORDINGS_DIR", orig_rec_dir)
        self.addCleanup(asr_worker.set_asr_context_provider, None)
        self.addCleanup(asr_worker._asr_stop_event.clear)
        self.addCleanup(asr_worker.close_asr_wav_recording, "test_cleanup")

        audio_events: list[dict] = []
        events.bus.subscribe("audio_level", audio_events.append)
        self.addCleanup(
            events.bus.unsubscribe, "audio_level", audio_events.append
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(b"FAKE_CT2_WEIGHTS")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            rec_dir = tmp / "recordings"

            config.AUDIO_SOURCE_MODE = "spotify"
            config.CAPTURE_SPOTIFY_PROCESS_ONLY = True
            config.ASR_ENABLED = True
            config.ASR_RECORD_WAV_ENABLED = True
            config.ASR_MODEL_SIZE = "turbo"
            config.RECORDINGS_DIR = rec_dir
            asr_worker.set_asr_context_provider(
                lambda: {
                    "initial_prompt": "夜空に咲く花火を見上げて",
                    "lyrics_corpus": "よぞらにさくはなびをみあげてきみのてをつよくにぎりしめた",
                    "track_slug": "DecoupleTest",
                }
            )

            transcribe_calls = {"n": 0}
            callback_results: list[tuple[str, dict]] = []

            class _SlowFakeWhisperModel:
                def __init__(self, *args, **kwargs) -> None:
                    self.model = type("Inner", (), {"device": "cuda"})()

                def transcribe(self, audio, **kwargs):
                    transcribe_calls["n"] += 1
                    idx = transcribe_calls["n"]
                    if idx == 1:
                        return ([], None)
                    if idx == 2:
                        infer1_started.set()
                        release_infer1.wait(timeout=3.0)
                        return ([_FakeSegment("夜空に咲く花火を見上げて")], None)
                    return ([_FakeSegment("君の手を強く握りしめた")], None)

            def _on_recognized(text: str, meta: dict) -> None:
                callback_results.append((text, dict(meta)))
                if len(callback_results) >= 2:
                    asr_worker._asr_stop_event.set()

            asr_worker._asr_stop_event.clear()
            asr_worker._asr_listening_active = True
            asr_worker._asr_callback = None

            with (
                patch.object(asr_worker, "PROCESS_LOOPBACK_AVAILABLE", True),
                patch.object(
                    asr_worker,
                    "SpotifyProcessAudioCapture",
                    _ContinuousFakeCapture,
                ),
                patch.object(
                    asr_worker, "find_spotify_process_id", return_value=1234
                ),
                patch.object(
                    asr_worker,
                    "resolve_whisper_model_path",
                    return_value=str(model_dir),
                ),
                patch.object(
                    asr_worker, "WhisperModel", _SlowFakeWhisperModel
                ),
            ):
                worker = threading.Thread(
                    target=asr_worker._asr_worker_loop,
                    args=(_on_recognized,),
                    daemon=True,
                )
                worker.start()

                self.assertTrue(infer1_started.wait(timeout=3.0))

                # While inference #1 is still blocked, capture must keep advancing steps & emitting VU events.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if (
                        capture_holder
                        and capture_holder[0].steps >= 6
                        and len(audio_events) >= 2
                    ):
                        break
                    time.sleep(0.01)

                steps_while_blocked = (
                    capture_holder[0].steps if capture_holder else 0
                )
                self.assertGreaterEqual(steps_while_blocked, 6)
                self.assertGreaterEqual(len(audio_events), 2)
                self.assertEqual(len(callback_results), 0)

                release_infer1.set()
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())

            self.assertGreaterEqual(len(callback_results), 2)
            self.assertEqual(callback_results[0][1]["dropped_windows"], 0)
            self.assertGreaterEqual(callback_results[1][1]["dropped_windows"], 1)

            wav_files = list(rec_dir.glob("*.wav"))
            self.assertEqual(len(wav_files), 1)
            with wave.open(str(wav_files[0]), "rb") as wf:
                # 6+ steps * step_seconds * 16000Hz -> uninterrupted WAV recording far exceeding 2 steps.
                min_expected_frames = 6 * int(
                    (config.ASR_BLOCK_SECONDS / 2) * config.ASR_SAMPLE_RATE
                )
                self.assertGreaterEqual(wf.getnframes(), min_expected_frames)


if __name__ == "__main__":
    unittest.main()
