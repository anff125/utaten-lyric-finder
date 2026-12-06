"""Unit tests for RapidFuzz matching, tail retention, short-line guard, smart duplicate TTL, and display timing."""

from pathlib import Path
import sys
import tempfile
import unittest

from rapidfuzz import fuzz

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import eval_matching  # noqa: E402
from utaten_finder.lyrics.matching import (  # noqa: E402
    LyricsAgent,
    LyricSyncEngine,
    _BeamHypothesis,
    calculate_similarity_normalized,
    filter_asr_segments,
    has_repetitive_token_loop,
    is_non_jp_en_noise_segment,
    is_prompt_echo_hallucination,
    normalize_match_text,
    normalize_to_hiragana,
    sanitize_prompt_line,
    score_similarity_detailed,
    strip_unconditional_hallucinations,
)
from utaten_finder.lyrics.phonology import (  # noqa: E402
    ContinuousLyricsTimeline,
    collapse_japanese_long_vowels,
    english_to_hiragana_approx,
    normalize_japanese_numbers,
    normalize_singing_phonology,
    score_similarity_weighted_detailed,
    weighted_indel_ratio,
    weighted_partial_ratio_alignment,
)
from utaten_finder.lyrics.trace import MatchTraceRecorder, load_trace  # noqa: E402


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now


def _line(index: int, text: str, ruby_html: str = "") -> dict:
    return {
        "index": index,
        "original": text,
        "normalized": normalize_match_text(normalize_to_hiragana(text)),
        "ruby_html": ruby_html or text,
        "stanza_break": False,
    }


class TestRapidFuzzAndTailRetention(unittest.TestCase):
    def test_score_similarity_detailed_alignment_and_parity(self) -> None:
        empty = score_similarity_detailed("", "abc")
        self.assertEqual(empty["final_score"], 0.0)
        self.assertEqual(empty["src_end"], 0)
        self.assertEqual(empty["dest_end"], 0)

        buf = "やさしいうそをついてくれよげんじつは"
        target = "やさしいうそをついてくれよ"
        detailed = score_similarity_detailed(buf, target, min_coverage_ratio=0.4)
        self.assertEqual(
            detailed["final_score"],
            calculate_similarity_normalized(buf, target, min_coverage_ratio=0.4),
        )
        self.assertEqual(detailed["src_start"], 0)
        self.assertEqual(detailed["src_end"], len(target))
        self.assertEqual(detailed["dest_start"], 0)
        self.assertEqual(detailed["dest_end"], len(target))
        self.assertEqual(buf[detailed["src_end"] :], "げんじつは")

        agent = LyricsAgent()
        agent.asr_buffer = buf
        self.assertEqual(agent.consume_prefix(detailed["src_end"]), "げんじつは")
        self.assertEqual(agent.consume_prefix(0), "")
        agent.asr_buffer = "abc"
        self.assertEqual(agent.consume_prefix(3), "")

    def test_retain_tail_carries_next_line_prefix_across_match_boundary(self) -> None:
        lyrics = [
            _line(0, "やさしいうそをついてくれよ"),
            _line(1, "げんじつはざんこくだものだね"),
        ]

        clock_keep = _FakeClock(0.0)
        eng_keep = LyricSyncEngine(
            clock=clock_keep,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            retain_tail=True,
            short_line_guard=True,
            smart_duplicate_ttl=True,
            display_mode="adaptive",
        )
        eng_keep.reset_with_lyrics(lyrics)

        clock_keep.now = 2.0
        m0_keep, t0_keep = eng_keep.evaluate_recognized_text("やさしいうそをついてくれよげんじつは")
        self.assertIsNotNone(m0_keep)
        assert m0_keep is not None
        self.assertEqual(m0_keep["matched_index"], 0)
        self.assertEqual(t0_keep["retained_tail"], "げんじつは")
        self.assertEqual(eng_keep.get_buffer_length(), len("げんじつは"))

        clock_keep.now = 4.2
        m1_keep, _ = eng_keep.evaluate_recognized_text("ざんこ")
        self.assertIsNotNone(m1_keep)
        assert m1_keep is not None
        self.assertEqual(m1_keep["matched_index"], 1)

        # Without retain_tail, "げんじつは" is wiped and short "ざんこ" falls below coverage/threshold.
        clock_drop = _FakeClock(0.0)
        eng_drop = LyricSyncEngine(
            clock=clock_drop,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            retain_tail=False,
            short_line_guard=True,
            smart_duplicate_ttl=True,
            display_mode="next",
        )
        eng_drop.reset_with_lyrics(lyrics)

        clock_drop.now = 2.0
        m0_drop, t0_drop = eng_drop.evaluate_recognized_text("やさしいうそをついてくれよげんじつは")
        self.assertIsNotNone(m0_drop)
        self.assertEqual(t0_drop["retained_tail"], "")
        self.assertEqual(eng_drop.get_buffer_length(), 0)

        clock_drop.now = 4.2
        m1_drop, _ = eng_drop.evaluate_recognized_text("ざんこ")
        self.assertIsNone(m1_drop)


class TestShortLineGuard(unittest.TestCase):
    def test_two_char_target_blocked_in_unrelated_buffer_but_allowed_when_exact(self) -> None:
        lyrics = [
            _line(0, "あいうえおかきくけこ"),
            _line(1, "ほしぞらをみあげてる"),
            _line(2, "あか"),
        ]

        # Guard off: random "あか" inside longer unrelated sentence false-matches via partial_ratio=1.0.
        clock_unprot = _FakeClock(0.0)
        eng_unprotected = LyricSyncEngine(
            clock=clock_unprot,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=False,
        )
        eng_unprotected.reset_with_lyrics(lyrics)
        eng_unprotected.apply_manual_jump(0)
        eng_unprotected.process_recognized_text("お")
        clock_unprot.now = 4.0  # expands phase1 lookahead to cover L2 ("あか")
        self.assertIsNotNone(
            eng_unprotected.process_recognized_text("きょうもあかるいそら")
        )

        # Guard on: rejected in unrelated long buffer, accepted when spoken cleanly.
        clock_guard = _FakeClock(0.0)
        eng_guarded = LyricSyncEngine(
            clock=clock_guard,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=True,
        )
        eng_guarded.reset_with_lyrics(lyrics)
        eng_guarded.apply_manual_jump(0)
        eng_guarded.process_recognized_text("お")
        clock_guard.now = 4.0
        self.assertIsNone(
            eng_guarded.process_recognized_text("きょうもあかるいそら")
        )

        eng_guarded.apply_manual_jump(1)
        exact_match = eng_guarded.process_recognized_text("あか")
        self.assertIsNotNone(exact_match)
        assert exact_match is not None
        self.assertEqual(exact_match["matched_index"], 2)

    def test_three_to_four_char_guard_blocks_noise_and_keeps_valid_tail_and_longer_winner(
        self,
    ) -> None:
        # 1. 4-char 1-char substitution (0.75 < 0.90) is rejected while exact 4-char passes.
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=True,
        )
        eng.reset_with_lyrics([_line(0, "さようなら"), _line(1, "かわくよ")])
        eng.apply_manual_jump(0)
        self.assertIsNone(eng.process_recognized_text("かわるよ"))
        eng.apply_manual_jump(0)
        ok = eng.process_recognized_text("かわくよ")
        self.assertIsNotNone(ok)

        # 2. Skipping ahead: fresh tail match ("かぜなびく") passes, stale early match blocked.
        lyrics_skip = [
            _line(0, "くさをぬけ"),
            _line(1, "だれもいないみちをずっとあるきつづけるよ"),
            _line(2, "だれもいないみち"),
            _line(3, "なびく"),
        ]
        clock2 = _FakeClock(0.0)
        eng2 = LyricSyncEngine(
            clock=clock2,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=True,
        )
        eng2.reset_with_lyrics(lyrics_skip)
        eng2.apply_manual_jump(0)

        # Prime buffer timestamp at t=0.0, then advance to t=10.0 so lookahead covers L3.
        eng2.process_recognized_text("あ")
        clock2.now = 10.0
        # Stale "なびく" buried early before unrelated tail -> blocked on skip.
        self.assertIsNone(eng2.process_recognized_text("なびくぜんぜんちがうことば"))

        eng2.apply_manual_jump(0)
        clock2.now = 10.0
        eng2.process_recognized_text("お")
        clock2.now = 20.0
        fresh_tail = eng2.process_recognized_text("わたしをおいかぜなびく")
        self.assertIsNotNone(fresh_tail)
        assert fresh_tail is not None
        self.assertEqual(fresh_tail["matched_index"], 3)

        # 3. Longer passing candidate wins even if short candidate has raw score 0.75 > 0.0 (fails 0.90).
        lyrics_comp = [
            _line(0, "いちぎょうめ"),
            _line(1, "かわくよ"),
            _line(2, "きょうもはれわたるあおぞら"),
        ]
        clock3 = _FakeClock(0.0)
        eng3 = LyricSyncEngine(
            clock=clock3,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=True,
        )
        eng3.reset_with_lyrics(lyrics_comp)
        eng3.apply_manual_jump(0)
        clock3.now = 2.0
        # Buffer contains 1-char typo "かわるよ" (0.75 vs L1, fails 0.90) + L2 match (~0.80, passes 0.75).
        comp_match = eng3.process_recognized_text("かわるよきょうもはれわたるあおぞ")
        self.assertIsNotNone(comp_match)
        assert comp_match is not None
        self.assertEqual(comp_match["matched_index"], 2)

        # 4. Phase 2 recovery also enforces short-line guard.
        lyrics_p2 = [_line(i, f"ながいおなじ歌詞の行その{i}だよ") for i in range(6)] + [
            _line(6, "かわくよ")
        ]
        clock4 = _FakeClock(0.0)
        eng4 = LyricSyncEngine(
            clock=clock4,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            short_line_guard=True,
        )
        eng4.reset_with_lyrics(lyrics_p2)
        eng4.apply_manual_jump(0)
        clock4.now = 0.0
        eng4.process_recognized_text("あ")
        clock4.now = 10.0
        # 3/4 = 0.75 >= recovery_threshold (0.60), but short-line guard requires 0.90.
        self.assertIsNone(eng4.process_recognized_text("かわるよ"))


class TestSmartDuplicateTTL(unittest.TestCase):
    def test_consecutive_identical_and_prefix_repeated_lines_not_swallowed(self) -> None:
        lyrics = [
            _line(0, "間違ってないよな"),
            _line(1, "間違ってないよな"),
            _line(2, "だから僕は音楽を辞めた"),
            _line(3, "だから僕は"),
        ]

        # Legacy duplicate_ttl swallows L1 ("まちがってないよな") at dt=2.2s.
        clock_legacy = _FakeClock(0.0)
        eng_legacy = LyricSyncEngine(
            clock=clock_legacy,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            smart_duplicate_ttl=False,
            duplicate_ttl=4.0,
        )
        eng_legacy.reset_with_lyrics(lyrics)
        clock_legacy.now = 2.0
        self.assertEqual(eng_legacy.process_recognized_text("まちがってないよな")["matched_index"], 0)
        clock_legacy.now = 4.2
        _, trace_leg = eng_legacy.evaluate_recognized_text("まちがってないよな")
        self.assertEqual(trace_leg["decision"], "skipped_duplicate_ttl")

        # Smart duplicate_ttl debounces rapid (<1.5s) echoes but allows consecutive repeat at 2.2s.
        clock_smart = _FakeClock(0.0)
        eng_smart = LyricSyncEngine(
            clock=clock_smart,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            smart_duplicate_ttl=True,
            duplicate_ttl=4.0,
        )
        eng_smart.reset_with_lyrics(lyrics)
        clock_smart.now = 2.0
        self.assertEqual(eng_smart.process_recognized_text("まちがってないよな")["matched_index"], 0)
        clock_smart.now = 2.8  # dt = 0.8s <= 1.5s -> rapid echo still suppressed
        _, rapid = eng_smart.evaluate_recognized_text("まちがってないよな")
        self.assertEqual(rapid["decision"], "skipped_duplicate_ttl")

        clock_smart.now = 4.2  # dt = 2.2s > 1.5s -> second identical line matches L1!
        m1, _ = eng_smart.evaluate_recognized_text("まちがってないよな")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        # Prefix-repeated pair: L2 ("だから僕は音楽を辞めた") -> L3 ("だから僕は") at dt=2.2s.
        clock_smart.now = 7.0
        m2 = eng_smart.process_recognized_text("だから僕は音楽を辞めた")
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["matched_index"], 2)

        clock_smart.now = 9.2
        m3 = eng_smart.process_recognized_text("だから僕は")
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual(m3["matched_index"], 3)

    def test_asr_echo_and_typo_remnant_suppressed_on_non_repeated_progression(self) -> None:
        lyrics = [
            _line(0, "どうでもいいんだ"),
            _line(1, "間違ってないだろ"),
            _line(2, "忘れないように色褪せないように"),
            _line(3, "形に残るものが全てじゃないように"),
        ]
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            smart_duplicate_ttl=True,
            duplicate_ttl=4.0,
        )
        eng.reset_with_lyrics(lyrics)

        clock.now = 2.0
        # Recognized text has extra trailing "う" so it is not a substring of target "まちがってないだろ".
        m1 = eng.process_recognized_text("間違ってないだろう")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        # Exact ASR echo at dt=2.2s -> suppressed by _last_success_recognized!
        clock.now = 4.2
        m_echo, t_echo = eng.evaluate_recognized_text("間違ってないだろう")
        self.assertIsNone(m_echo)
        self.assertEqual(t_echo["decision"], "skipped_duplicate_ttl")

        # Match L2, then feed 1-char-typo remnant ("いろあせないように" vs "いろせないように").
        clock.now = 9.0
        m2 = eng.process_recognized_text("忘れないように色褪せないように")
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["matched_index"], 2)

        clock.now = 11.2
        m_remnant, t_remnant = eng.evaluate_recognized_text("いろせないように")
        self.assertIsNone(m_remnant)
        self.assertEqual(t_remnant["decision"], "skipped_duplicate_ttl")


class TestAdaptiveDisplayModeAndAnchorMAE(unittest.TestCase):
    def test_adaptive_display_holds_on_early_prefix_and_minimizes_anchor_mae(self) -> None:
        lyrics = [
            _line(0, "なつのこかげにすわったままひょうかをくちにほうりこんでかぜをまっていた"),
            _line(1, "もうわすれてしまったかなよのなかのぜんぶうそだらけ"),
            _line(2, "ほんとうのかちをふたりでさがしにいこうとわらったこと"),
        ]

        # Record a synthetic trace with manual_jump ground-truth checkpoints:
        # - At t=2.5s (singer is still midway through line 0 after matching early prefix) -> ground truth L0 (index 0)
        # - At t=7.0s (singer finished line 1) -> ground truth L2 (index 2)
        with tempfile.TemporaryDirectory() as tmpdir:
            clock = _FakeClock(0.0)
            recorder = MatchTraceRecorder(
                traces_dir=Path(tmpdir),
                is_enabled_fn=lambda: True,
                clock=clock,
            )
            eng = LyricSyncEngine(
                trace_recorder=recorder,
                clock=clock,
                emit_events=False,
                retain_tail=True,
                short_line_guard=True,
                smart_duplicate_ttl=True,
                display_mode="adaptive",
            )
            eng.reset_with_lyrics(lyrics, track_meta={"song_name": "AnchorTest"})

            clock.now = 2.0
            m0, t0 = eng.evaluate_recognized_text("夏の木陰に座ったまま")
            self.assertIsNotNone(m0)
            assert m0 is not None
            self.assertTrue(m0["early_display_hold"])
            self.assertEqual(m0["display_index"], 0)
            self.assertTrue(t0["early_display_hold"])

            clock.now = 2.5
            eng.apply_manual_jump(0)

            clock.now = 6.5
            m1, t1 = eng.evaluate_recognized_text("もう忘れてしまったかな世の中の全部嘘だらけ")
            self.assertIsNotNone(m1)
            assert m1 is not None
            self.assertFalse(m1["early_display_hold"])
            self.assertEqual(m1["display_index"], 2)
            self.assertFalse(t1["early_display_hold"])

            clock.now = 7.0
            eng.apply_manual_jump(2)

            trace_path = recorder.current_trace_path
            assert trace_path is not None
            eng.close_trace_session("done", clear_pending=True)

            loaded = load_trace(trace_path)
            run_baseline = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("baseline"),
                anchor_mode="eval",
            )
            run_next = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("smart_sync:display_mode=next"),
                anchor_mode="eval",
            )
            run_adaptive = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("smart_sync"),
                anchor_mode="eval",
            )
            run_current = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("smart_sync:display_mode=current"),
                anchor_mode="eval",
            )

            self.assertEqual(run_baseline["summary"]["live_parity_rate"], None)
            # In apply mode, baseline replays matcher_config from the recorded trace -> 100% live parity.
            run_apply = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("baseline"),
                anchor_mode="apply",
            )
            self.assertEqual(run_apply["summary"]["live_parity_rate"], 1.0)

            # Adaptive achieves exact 0.0 MAE on both mid-line and post-line checkpoints.
            self.assertEqual(run_adaptive["summary"]["anchor_mae"], 0.0)
            self.assertEqual(run_adaptive["summary"]["anchor_exact"], 2)
            self.assertEqual(run_next["summary"]["anchor_mae"], 0.5)
            self.assertEqual(run_current["summary"]["anchor_mae"], 0.5)

    def test_eval_matching_parses_issue3_strategies_and_rejects_invalid_params(self) -> None:
        spec = eval_matching.parse_strategy_spec(
            "rt_smart_sync:retain_tail=true,short_guard=true,smart_dup=true,display_mode=adaptive"
        )
        self.assertEqual(spec.name, "rt_smart_sync")
        self.assertTrue(spec.params["retain_tail"])
        self.assertTrue(spec.params["short_line_guard"])
        self.assertTrue(spec.params["smart_duplicate_ttl"])
        self.assertEqual(spec.params["display_mode"], "adaptive")

        spec_plain = eval_matching.parse_strategy_spec("smart_sync")
        self.assertEqual(spec_plain.name, "smart_sync")

        with self.assertRaises(ValueError):
            eval_matching.parse_strategy_spec("smart_sync:retain_tail=maybe")
        with self.assertRaises(ValueError):
            eval_matching.parse_strategy_spec("smart_sync:display_mode=invalid")
        with self.assertRaises(ValueError):
            eval_matching.parse_strategy_spec("beam_align:align_mode=invalid")
        with self.assertRaises(ValueError):
            LyricSyncEngine(display_mode="invalid")
        with self.assertRaises(ValueError):
            LyricSyncEngine(alignment_mode="invalid")


class TestSingingPhonologyAndWeightedDistance(unittest.TestCase):
    def test_singing_phonology_normalization_rules_and_ascii_passthrough(self) -> None:
        # Particles は/わ, へ/え, を/お + yotsugana じ/ぢ, ず/づ
        self.assertEqual(
            normalize_singing_phonology("わたしはそらへゆめをぢづゐゑ"),
            "わたしわそらえゆめおじずいえ",
        )
        # Small vowels + long vowels + sokuon
        self.assertEqual(normalize_singing_phonology("ねぇさぁとうとうまちぼうけ"), "ねさととまちぼけ")
        self.assertEqual(normalize_singing_phonology("とっとがらんどう"), "ととがらんど")
        # Middle dots & decorative punctuation stripped, ASCII preserved
        self.assertEqual(
            normalize_singing_phonology(normalize_match_text("はいうぇい・すたー♪")),
            "わいうえいすた",
        )
        self.assertEqual(normalize_singing_phonology("hyper star"), "hyper star")
        # Optional ei collapse
        self.assertEqual(
            collapse_japanese_long_vowels("せいしゅん", include_ei=False),
            "せいしゅん",
        )
        self.assertEqual(
            collapse_japanese_long_vowels("せいしゅん", include_ei=True),
            "せしゅん",
        )
        # Standalone を symmetry in o-column long vowel collapsing
        self.assertEqual(collapse_japanese_long_vowels("をうおを"), "を")

    def test_normalize_japanese_numbers_and_counters(self) -> None:
        self.assertEqual(normalize_japanese_numbers("１９万も"), "じゅうきゅう万も")
        self.assertEqual(normalize_japanese_numbers("38℃の体温"), "さんじゅうはちどの体温")
        self.assertEqual(normalize_japanese_numbers("1人の貴方"), "ひとりの貴方")
        self.assertEqual(normalize_japanese_numbers("2人でちぎった"), "ふたりでちぎった")
        self.assertEqual(normalize_japanese_numbers("2ひとだろうか"), "ふたりだろうか")
        self.assertEqual(normalize_japanese_numbers("2にんで"), "ふたりで")
        self.assertEqual(normalize_japanese_numbers("ラット１つを"), "ラットひとつを")
        self.assertEqual(normalize_japanese_numbers("4時44分"), "よじよんじゅうよん分")
        self.assertEqual(normalize_japanese_numbers("9時前"), "くじ前")
        self.assertEqual(normalize_japanese_numbers("1回言った"), "いっかい言った")
        self.assertEqual(normalize_japanese_numbers("1ヶ月"), "いっかげつ")
        self.assertEqual(normalize_japanese_numbers("1000年"), "せん年")
        self.assertEqual(normalize_japanese_numbers("60000円"), "ろくまん円")
        self.assertEqual(normalize_japanese_numbers("12345"), "いちにさんよんご")

    def test_english_to_hiragana_approx_and_mixed_engine_matching(self) -> None:
        # Lexicon & contractions
        self.assertEqual(
            english_to_hiragana_approx('"Why don\'t you come back to me?"'),
            '"ほわい どんと ゆー かむ ばっく とぅ みー?"',
        )
        # Concatenated English tokens
        self.assertEqual(
            english_to_hiragana_approx("Until morning"),
            "あんてぃる もーにんぐ",
        )
        self.assertEqual(
            english_to_hiragana_approx("untilmorning"),
            "あんてぃるもーにんぐ",
        )
        # Pure Japanese Romaji
        self.assertEqual(
            english_to_hiragana_approx("Tokimekiで光る魔法"),
            "ときめきで光る魔法",
        )
        # Vocalizations preserved so short-line guards and vowel collapse stay safe
        self.assertEqual(english_to_hiragana_approx("HU HU HU"), "hu hu hu")
        self.assertEqual(english_to_hiragana_approx("Oh Oh Oh"), "oh oh oh")
        # Unknown word grapheme fallback (pure hiragana, no leftover ASCII)
        fallback_hira = english_to_hiragana_approx("superfast")
        self.assertTrue(fallback_hira)
        self.assertRegex(fallback_hira, r"^[\u3041-\u309fー]+$")

        # End-to-end LyricSyncEngine matching: katakana ASR vs English/numeric lyrics
        clock = _FakeClock(100.0)
        engine = LyricSyncEngine(clock=clock, emit_events=False)
        engine.reset_with_lyrics(
            [
                {
                    "index": 0,
                    "original": "Until morningまだ醒めないで",
                    "reading": "Until morningまださめないで",
                    "normalized": "untilmorningまださめないで",
                    "ruby_html": "Until morningまだ<ruby>醒<rt>さ</rt></ruby>めないで",
                    "stanza_break": False,
                },
                {
                    "index": 1,
                    "original": "４時４４分まわったら",
                    "reading": "4じ44ふんまわったら",
                    "normalized": "4じ44ふんまわったら",
                    "ruby_html": "4時44分まわったら",
                    "stanza_break": False,
                },
                {
                    "index": 2,
                    "original": "僕たちはまだ2人だろうか",
                    "reading": "ぼくたちはまだ2ひとだろうか",
                    "normalized": "ぼくたちはまだ2ひとだろうか",
                    "ruby_html": "僕たちはまだ2人だろうか",
                    "stanza_break": False,
                },
            ]
        )

        m0 = engine.process_recognized_text("アンティルモーニングまだ覚めないで")
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)

        clock.now += 3.0
        m1 = engine.process_recognized_text("4時44分まわったら")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        clock.now += 3.0
        m2 = engine.process_recognized_text("僕たちはまだ二人だろうか")
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["matched_index"], 2)

    def test_weighted_indel_calibration_and_dakuten_tolerance(self) -> None:
        pairs = [
            ("やさしいうそをついてくれよ", "やさしいうそをついてくれよ"),
            ("げんじつわさんこくだもの", "げんじつはざんこくだもの"),
            ("しろくさをぬけとっとがらんどいく", "とうとうがらんどう"),
            ("いきもわすれてまたたきさえを", "またたきさえおっくう"),
        ]
        for a, b in pairs:
            self.assertAlmostEqual(
                weighted_indel_ratio(a, b, dakuten_cost=1.0),
                fuzz.ratio(a, b) / 100.0,
                places=6,
            )
            w_sc, _, _, _, _ = weighted_partial_ratio_alignment(
                a, b, dakuten_cost=1.0
            )
            rf_al = fuzz.partial_ratio_alignment(a, b)
            assert rf_al is not None
            self.assertAlmostEqual(w_sc, rf_al.score / 100.0, places=6)

        # Voiced/unvoiced pairs score significantly higher than unweighted ratio (0.30)
        # and unrelated substitutions, while exact match stays highest at 1.0.
        exact = weighted_indel_ratio("かぜがかたくはばたく", "かぜがかたくはばたく", dakuten_cost=0.35)
        dakuten_var = weighted_indel_ratio("かせかかたぐぱはだぐ", "かぜがかたくはばたく", dakuten_cost=0.35)
        unweighted = fuzz.ratio("かせかかたぐぱはだぐ", "かぜがかたくはばたく") / 100.0
        unrelated = weighted_indel_ratio("ませまなだぐらまらぐ", "かぜがかたくはばたく", dakuten_cost=0.35)
        self.assertEqual(exact, 1.0)
        self.assertGreater(dakuten_var, 0.70)
        self.assertGreater(dakuten_var, unweighted + 0.30)
        self.assertGreater(dakuten_var, unrelated)

        det = score_similarity_weighted_detailed("かせかかたぐ", "かぜがかたく", dakuten_cost=0.35)
        self.assertGreater(det["final_score"], 0.80)


class TestAdjacentPairMatching(unittest.TestCase):
    def test_cross_line_pair_advances_sequentially_and_blocks_single_line_jump(self) -> None:
        lyrics = [
            _line(0, "いきもわすれて"),
            _line(1, "またたきさえおっくう"),
            _line(2, "きょうさえあしたかこにかわる"),
        ]

        # Pure single-line fails when ASR only captures half of L0 + half of L1.
        clock_single = _FakeClock(0.0)
        eng_single = LyricSyncEngine(
            clock=clock_single,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            adjacent_pair=False,
        )
        eng_single.reset_with_lyrics(lyrics)
        clock_single.now = 2.0
        self.assertIsNone(eng_single.process_recognized_text("わすれてまたたき"))

        # Adjacent pair matches L0+L1! Because L1 entry < 0.70, it emits L0 (display=L1)
        # and keeps L1 prefix "またたき" so the rest of L1 matches +1 sequentially.
        clock_pair = _FakeClock(0.0)
        eng_pair = LyricSyncEngine(
            clock=clock_pair,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            adjacent_pair=True,
            retain_tail=True,
        )
        eng_pair.reset_with_lyrics(lyrics)
        clock_pair.now = 2.0
        m0 = eng_pair.process_recognized_text("わすれてまたたき")
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)
        self.assertEqual(m0["display_index"], 1)

        clock_pair.now = 4.2
        m1 = eng_pair.process_recognized_text("きさえおっくう")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        # Single-line-only buffer ("いきもわすれて") must NOT falsely jump via pair to L1.
        clock_guard = _FakeClock(0.0)
        eng_guard = LyricSyncEngine(
            clock=clock_guard,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            adjacent_pair=True,
        )
        eng_guard.reset_with_lyrics(lyrics)
        clock_guard.now = 2.0
        m_only0 = eng_guard.process_recognized_text("いきもわすれて")
        self.assertIsNotNone(m_only0)
        assert m_only0 is not None
        self.assertEqual(m_only0["matched_index"], 0)

    def test_bridge_pair_matches_prev_tail_plus_next_prefix(self) -> None:
        lyrics = [
            _line(0, "とおくのそらをながめながら"),
            _line(1, "あしたをまってゆめをみた"),
        ]
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            adjacent_pair=True,
            fuzzy_next_line_threshold=0.75,
        )
        eng.reset_with_lyrics(lyrics)
        clock.now = 2.0
        self.assertEqual(eng.process_recognized_text("とおくのそらをながめ")["matched_index"], 0)

        # ASR carries tail of L0 + early prefix of L1 (only 5 chars of L1, < 0.75 alone).
        clock.now = 4.2
        m_bridge = eng.process_recognized_text("めながらあしたを")
        self.assertIsNotNone(m_bridge)
        assert m_bridge is not None
        self.assertEqual(m_bridge["matched_index"], 1)


class TestContinuousBeamAlignment(unittest.TestCase):
    def test_default_engine_uses_beam_and_phono_and_handles_cross_line_variations(self) -> None:
        eng = LyricSyncEngine(emit_events=False)
        cfg = eng.get_matcher_config()
        self.assertEqual(cfg["alignment_mode"], "beam")
        self.assertTrue(cfg["phonological_norm"])

        lyrics = [
            _line(0, "とうとうがらんどう"),
            _line(1, "行く風下、私だけ"),
            _line(2, "茶化してくれハイウェイ・スター"),
            _line(3, "瞬きさえ億劫"),
        ]
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(clock=clock, emit_events=False)
        eng.reset_with_lyrics(lyrics)

        # L0+L1 cross-line + long-vowel/sokuon/particle variations ("とっとがらんどいくわたしだけ")
        clock.now = 2.0
        m0 = eng.process_recognized_text("とっとがらんどいく")
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)
        self.assertEqual(m0["target_normalized"], "とうとうがらんどう")  # canonical preserved!

        clock.now = 4.0
        m1 = eng.process_recognized_text("ゆくかざしもわたしだけ")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        # Middle-dot + dakuten variation ("ちゃかしてくれハイウェイスだ")
        clock.now = 6.2
        m2 = eng.process_recognized_text("ちゃかしてくれハイウェイスだ")
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["matched_index"], 2)

        # Long vowel + wo/o particle ("瞬きさえを")
        clock.now = 8.4
        m3 = eng.process_recognized_text("瞬きさえを")
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual(m3["matched_index"], 3)

    def test_beam_freshness_guard_blocks_noise_and_boundary_spill_clamp(self) -> None:
        lyrics = [
            _line(0, "風が吹いた正午"),
            _line(1, "これからどうなるんだろうね"),
            _line(2, "進め方教わらないんだよ"),
        ]
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(clock=clock, emit_events=False)
        eng.reset_with_lyrics(lyrics)

        # Match L0 cleanly, leaving 1 char spill of L1 ("こ") -> must NOT prematurely claim L1!
        clock.now = 2.0
        m0 = eng.process_recognized_text("かぜがふいたしょうごこ")
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)
        self.assertEqual(eng.get_current_index(), 0)

        # Pure Whisper hallucinations must NEVER match even with non-empty rolling buffer.
        for idx, noise in enumerate(("ごめん", "me", "うん", "バラバラバラバラ")):
            clock.now = 4.5 + idx * 2.2
            self.assertIsNone(eng.process_recognized_text(noise))
        self.assertEqual(eng.get_current_index(), 0)

    def test_beam_short_line_guard_repeats_chorus_safety_and_recovery(self) -> None:
        # 1. Short-line guard (2-char & 4-char)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(clock=clock, emit_events=False)
        eng.reset_with_lyrics(
            [
                _line(0, "ほしぞらをみあげてる"),
                _line(1, "あか"),
                _line(2, "かわくよ"),
            ]
        )
        eng.apply_manual_jump(0)
        clock.now = 2.0
        self.assertIsNone(eng.process_recognized_text("きょうもあかるいそら"))
        m1 = eng.process_recognized_text("あか")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)

        clock.now = 4.2
        self.assertIsNone(eng.process_recognized_text("かわるよ"))
        clock.now = 6.4
        eng.apply_manual_jump(1)
        m2 = eng.process_recognized_text("かわくよ")
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["matched_index"], 2)

        # 2. Consecutive repeats, echo suppression, & repeated-chorus non-jump safety
        chorus = [
            _line(0, "間違ってないよな"),
            _line(1, "間違ってないよな"),
            _line(2, "だから僕は音楽を辞めた"),
            _line(3, "だから僕は"),
            _line(4, "知らない道へ歩いていく"),
            _line(5, "間違ってないよな"),
            _line(6, "間違ってないよな"),
            _line(7, "忘れられない言葉を抱いて"),
        ]
        clock2 = _FakeClock(0.0)
        eng2 = LyricSyncEngine(clock=clock2, emit_events=False, duplicate_ttl=4.0)
        eng2.reset_with_lyrics(chorus)

        clock2.now = 2.0
        self.assertEqual(eng2.process_recognized_text("間違ってないよな")["matched_index"], 0)
        clock2.now = 4.2
        self.assertEqual(eng2.process_recognized_text("間違ってないよな")["matched_index"], 1)
        clock2.now = 6.5
        self.assertEqual(eng2.process_recognized_text("だから僕は音楽を辞めた")["matched_index"], 2)
        clock2.now = 8.7
        self.assertEqual(eng2.process_recognized_text("だから僕は")["matched_index"], 3)
        # Repeating exact ASR echo quickly after non-repeat is suppressed
        clock2.now = 10.0
        _, echo_tr = eng2.evaluate_recognized_text("だから僕は")
        self.assertEqual(echo_tr["decision"], "skipped_duplicate_ttl")

        # Repeated chorus safety: jumping to L4 and hearing L5 must stay at L5, not skip to L6.
        eng2.apply_manual_jump(4)
        clock2.now = 15.0
        m5 = eng2.process_recognized_text("間違ってないよな")
        self.assertIsNotNone(m5)
        assert m5 is not None
        self.assertEqual(m5["matched_index"], 5)

        # Phase 2 recovery in beam mode
        eng2.apply_manual_jump(0)
        clock2.now = 20.0
        eng2.process_recognized_text("あ")
        clock2.now = 30.0
        m_rec, tr_rec = eng2.evaluate_recognized_text("忘れられない言葉を抱いて")
        self.assertIsNotNone(m_rec)
        assert m_rec is not None
        self.assertEqual(m_rec["matched_index"], 7)
        self.assertEqual(tr_rec["decision"], "matched_phase2_recovery")

    def test_beam_adaptive_display_lazy_parity_and_eval_presets(self) -> None:
        lyrics = [
            _line(0, "なつのこかげにすわったままひょうかをくちにほうりこんでかぜをまっていた"),
            _line(1, "もうわすれてしまったかなよのなかのぜんぶうそだらけ"),
            _line(2, "ほんとうのかちをふたりでさがしにいこうとわらったこと"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            enabled = False
            clock = _FakeClock(0.0)
            recorder = MatchTraceRecorder(
                traces_dir=Path(tmpdir),
                is_enabled_fn=lambda: enabled,
                clock=clock,
            )
            eng = LyricSyncEngine(
                trace_recorder=recorder,
                clock=clock,
                emit_events=False,
                display_mode="adaptive",
            )
            try:
                eng.reset_with_lyrics(lyrics, track_meta={"song_name": "BeamAnchor"})

                # Pre-trace match + buffer before lazy open
                clock.now = 2.0
                m0 = eng.process_recognized_text("夏の木陰に座ったまま")
                self.assertIsNotNone(m0)
                assert m0 is not None
                self.assertTrue(m0["early_display_hold"])
                self.assertEqual(m0["display_index"], 0)

                clock.now = 2.5
                eng.apply_manual_jump(0)

                clock.now = 4.0
                self.assertIsNone(eng.process_recognized_text("もうわ"))

                # Enable trace mid-song -> lazy open captures beam & short_buf state!
                enabled = True
                clock.now = 6.5
                m1 = eng.process_recognized_text("すれてしまったかな世の中の全部嘘だらけ")
                self.assertIsNotNone(m1)
                assert m1 is not None
                self.assertEqual(m1["matched_index"], 1)
                self.assertEqual(m1["display_index"], 2)

                clock.now = 7.0
                eng.apply_manual_jump(2)

                trace_path = recorder.current_trace_path
            finally:
                eng.close_trace_session("done", clear_pending=True)

            assert trace_path is not None
            loaded = load_trace(trace_path)
            run_apply = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("baseline"),
                anchor_mode="apply",
            )
            self.assertEqual(run_apply["summary"]["live_parity_rate"], 1.0)

            run_beam = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("beam_align"),
                anchor_mode="eval",
            )
            run_beam_next = eval_matching.replay_trace(
                loaded,
                eval_matching.parse_strategy_spec("beam_align:display_mode=next"),
                anchor_mode="eval",
            )
            self.assertEqual(run_beam["summary"]["anchor_mae"], 0.0)
            self.assertEqual(run_beam_next["summary"]["anchor_mae"], 0.0)

        for preset in (
            "phono_sync",
            "phono_weighted",
            "pair_sync",
            "phono_pair_sync",
            "beam_align",
        ):
            spec = eval_matching.parse_strategy_spec(preset)
            self.assertEqual(spec.name, preset)

        spec_custom = eval_matching.parse_strategy_spec(
            "beam_align:align_mode=beam,phono=true,beam_width=5,beam_min_sim=0.75,"
            "beam_line_pen=1.5,beam_max_jump_pen=7.0,beam_rec_pen=5.5,"
            "beam_decay=0.8,beam_back_slack=12,beam_buf_chars=40,beam_stale_sec=5.0"
        )
        self.assertEqual(spec_custom.params["alignment_mode"], "beam")
        self.assertTrue(spec_custom.params["phonological_norm"])
        self.assertEqual(spec_custom.params["beam_width"], 5)
        self.assertEqual(spec_custom.params["beam_min_sim"], 0.75)
        self.assertEqual(spec_custom.params["beam_jump_penalty_per_line"], 1.5)
        self.assertEqual(spec_custom.params["beam_max_jump_penalty"], 7.0)
        self.assertEqual(spec_custom.params["beam_recovery_penalty"], 5.5)
        self.assertEqual(spec_custom.params["beam_decay"], 0.8)
        self.assertEqual(spec_custom.params["beam_back_slack"], 12)
        self.assertEqual(spec_custom.params["beam_max_buffer_chars"], 40)
        self.assertEqual(spec_custom.params["beam_buffer_stale_seconds"], 5.0)

    def test_beam_partial_next_line_clamp_rewinds_beam_and_advances_sequentially(
        self,
    ) -> None:
        lyrics = [
            _line(0, "あいうえおかきくけこ"),
            _line(1, "さしすせそたちつてとなにぬねの"),
            _line(2, "まみむめもやゆよらりるれろ"),
        ]
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(clock=clock, emit_events=False)
        eng.reset_with_lyrics(lyrics)

        # Match L0 + 4 chars of L1 (4/15 = 0.267 < 0.35): must clamp to L0,
        # retain the 4-char spill, and rewind _beam[0] back to L0 end (pos=10, line=0).
        clock.now = 2.0
        m0, t0 = eng.evaluate_recognized_text("あいうえおかきくけこさしすせ")
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)
        self.assertEqual(t0["retained_tail"], "さしすせ")
        self.assertEqual(eng._beam[0].pos, len("あいうえおかきくけこ"))
        self.assertEqual(eng._beam[0].last_line, 0)

        # Next ASR step brings only 2 more chars of L1 ("そた"): combined with retained spill
        # ("さしすせそた"), beam cleanly advances +1 to L1.
        clock.now = 4.0
        m1 = eng.process_recognized_text("そた")
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["matched_index"], 1)


class TestAsrSegmentFilterAndInitialPrompt(unittest.TestCase):
    def test_repetitive_loop_and_segment_confidence_hallucination_filter(
        self,
    ) -> None:
        self.assertTrue(has_repetitive_token_loop("バラバラバラバラ"))
        self.assertTrue(has_repetitive_token_loop("あいうあいうあいう"))
        self.assertFalse(has_repetitive_token_loop("とうとうがらんどう"))
        self.assertFalse(has_repetitive_token_loop("ここは"))

        corpus_without_fillers = "おわりのはじまり\nremember the night\nやさしいうそ"
        segments = [
            {"text": "ご視聴ありがとうございました", "avg_logprob": -0.20, "no_speech_prob": 0.05, "compression_ratio": 0.9},
            {"text": "ごめん", "avg_logprob": -0.45, "no_speech_prob": 0.08, "compression_ratio": 0.53},
            {"text": "me", "avg_logprob": -0.50, "no_speech_prob": 0.08, "compression_ratio": 0.20},
            {"text": "お", "avg_logprob": -0.42, "no_speech_prob": 0.06, "compression_ratio": 0.27},
            {"text": "おー", "avg_logprob": -0.60, "no_speech_prob": 0.09, "compression_ratio": 0.43},
            {"text": "バラバラバラバラ", "avg_logprob": -0.35, "no_speech_prob": 0.08, "compression_ratio": 2.15},
            {"text": "おうけ", "avg_logprob": -0.92, "no_speech_prob": 0.05, "compression_ratio": 0.53},
            {"text": "ねむい", "avg_logprob": -0.30, "no_speech_prob": 0.72, "compression_ratio": 0.60},
            {"text": "やさしい", "avg_logprob": -0.85, "no_speech_prob": 0.04, "compression_ratio": 0.72},
            {"text": "うそ", "avg_logprob": -0.22, "no_speech_prob": 0.04, "compression_ratio": 0.75},
        ]
        res = filter_asr_segments(segments, lyrics_corpus=corpus_without_fillers)
        self.assertEqual(res["text"], "やさしいうそ")
        reasons = {
            f.get("text"): f.get("reason") for f in res["filtered_segments"]
        }
        self.assertEqual(reasons.get("ごめん"), "interlude_filler")
        self.assertEqual(reasons.get("me"), "interlude_filler")
        self.assertEqual(reasons.get("お"), "interlude_filler")
        self.assertEqual(reasons.get("おー"), "interlude_filler")
        self.assertEqual(reasons.get("バラバラバラバラ"), "high_compression_ratio")
        self.assertEqual(reasons.get("おうけ"), "low_avg_logprob")
        self.assertEqual(reasons.get("ねむい"), "high_no_speech_prob")
        self.assertIn("ご視聴ありがとうございました", res["hallucinations_removed"])

        # Same segment text with lower compression_ratio triggers repetitive_loop.
        loop_res = filter_asr_segments(
            [{"text": "バラバラバラバラ", "avg_logprob": -0.30, "no_speech_prob": 0.05, "compression_ratio": 1.1}],
            lyrics_corpus=corpus_without_fillers,
        )
        self.assertEqual(loop_res["text"], "")
        self.assertEqual(loop_res["filtered_segments"][0]["reason"], "repetitive_loop")

        # Valid lyric occurrences of "ごめん" / "me" are preserved when present in lyrics_corpus!
        corpus_with_fillers = "ごめんねと言えなくて\nkiss me now"
        kept_res = filter_asr_segments(
            [
                {"text": "ごめん", "avg_logprob": -0.30, "no_speech_prob": 0.05, "compression_ratio": 0.53},
                {"text": "me", "avg_logprob": -0.30, "no_speech_prob": 0.05, "compression_ratio": 0.40},
            ],
            lyrics_corpus=corpus_with_fillers,
        )
        self.assertEqual(kept_res["text"], "ごめんme")
        self.assertEqual(kept_res["filtered_segments"], [])

        # Repetitive kana/ASCII choruses present in lyrics_corpus (even across kana scripts) are preserved.
        chorus_corpus = "らららら\noh la la la tonight"
        chorus_res = filter_asr_segments(
            [
                {"text": "ララララ", "avg_logprob": -0.25, "no_speech_prob": 0.04, "compression_ratio": 1.15},
                {"text": "la la la", "avg_logprob": -0.25, "no_speech_prob": 0.04, "compression_ratio": 1.10},
            ],
            lyrics_corpus=chorus_corpus,
        )
        self.assertEqual(chorus_res["text"], "ララララla la la")
        self.assertEqual(chorus_res["filtered_segments"], [])

    def test_upcoming_prompt_and_asr_context_follow_progress(self) -> None:
        eng = LyricSyncEngine(emit_events=False)
        self.assertEqual(eng.get_upcoming_prompt(), "")

        lyrics = [
            _line(0, "雲を抜け風下へ私だけ"),
            _line(1, "だから僕は音楽を辞めた"),
            _line(2, "花に亡霊の夏が来る"),
            _line(3, "春泥棒が風を運ぶ"),
            _line(4, "最後の行のメロディ"),
        ]
        eng.reset_with_lyrics(
            lyrics,
            track_meta={"artist_name": "ヨルシカ", "song_name": "テスト曲"},
        )

        # Default upcoming prompt is converged to 1 line <= 25 chars.
        default_prompt = eng.get_upcoming_prompt()
        self.assertEqual(default_prompt, "雲を抜け風下へ私だけ")
        self.assertNotIn("、", default_prompt)
        self.assertLessEqual(len(default_prompt), 25)
        default_ctx = eng.get_asr_context()
        self.assertEqual(default_ctx["initial_prompt"], "雲を抜け風下へ私だけ")
        self.assertEqual(default_ctx["initial_prompt_lines"], ["雲を抜け風下へ私だけ"])

        prompt_start = eng.get_upcoming_prompt(max_lines=3, max_chars=120)
        self.assertEqual(
            prompt_start,
            "雲を抜け風下へ私だけ、だから僕は音楽を辞めた、花に亡霊の夏が来る",
        )
        # Respects max_chars truncation at line boundary.
        self.assertEqual(
            eng.get_upcoming_prompt(max_lines=4, max_chars=22),
            "雲を抜け風下へ私だけ、だから僕は音楽を辞めた",
        )

        # Long single line is truncated to <= 25 chars by default.
        long_line_eng = LyricSyncEngine(emit_events=False)
        long_line_eng.reset_with_lyrics(
            [_line(0, "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほ")]
        )
        self.assertEqual(len(long_line_eng.get_upcoming_prompt()), 25)

        eng.apply_manual_jump(2)
        ctx = eng.get_asr_context(max_lines=4, max_chars=120)
        self.assertEqual(
            ctx["initial_prompt"],
            "春泥棒が風を運ぶ、最後の行のメロディ",
        )
        self.assertEqual(
            ctx["initial_prompt_lines"],
            ["春泥棒が風を運ぶ", "最後の行のメロディ"],
        )
        self.assertEqual(ctx["track_slug"], "ヨルシカ_テスト曲")
        self.assertEqual(ctx["current_index"], 2)
        self.assertIn("くもをぬけ", ctx["lyrics_corpus"])

        eng.apply_manual_jump(4)
        self.assertEqual(eng.get_upcoming_prompt(), "")

    def test_prompt_echo_and_speech_rate_hallucination_guard(self) -> None:
        # 1. Multi-line prompt echo in a single segment & split across multiple segments.
        prompt_4 = "雲を抜け風下へ私だけ、だから僕は音楽を辞めた、花に亡霊の夏が来る、春泥棒が風を運ぶ"
        prompt_4_lines = [
            "雲を抜け風下へ私だけ",
            "だから僕は音楽を辞めた",
            "花に亡霊の夏が来る",
            "春泥棒が風を運ぶ",
        ]
        is_echo_single, reason_single = is_prompt_echo_hallucination(
            "雲を抜け風下へ私だけ、だから僕は音楽を辞めた",
            prompt_4,
            prompt_lines=prompt_4_lines,
        )
        self.assertTrue(is_echo_single)
        self.assertEqual(reason_single, "prompt_echo_multiline")

        split_res = filter_asr_segments(
            [
                {"text": "雲を抜け風下へ私だけ、", "avg_logprob": -0.15, "no_speech_prob": 0.05, "compression_ratio": 0.9},
                {"text": "だから僕は音楽を辞めた", "avg_logprob": -0.18, "no_speech_prob": 0.06, "compression_ratio": 0.9},
            ],
            initial_prompt=prompt_4,
            prompt_lines=prompt_4_lines,
        )
        self.assertEqual(split_res["text"], "")
        self.assertEqual(len(split_res["filtered_segments"]), 2)
        self.assertTrue(
            all(
                seg.get("reason") == "prompt_echo_multiline"
                for seg in split_res["filtered_segments"]
            )
        )

        # 2. Over-length prompt echo (> 35 chars, sim >= 0.85, e.g. JANE DOE 73-char echo).
        jane_prompt = (
            "どこにいるの、いまもどこかで、あの日の声が聞こえる、ふたりで歩いた帰り道、もう戻れないのかな"
        )
        jane_echo = (
            "どこにいるの、いまもどこかで、あの日の声が聞こえる、ふたりで歩いた帰り道"
        )
        self.assertGreater(len(jane_echo), 35)
        over_res = filter_asr_segments(
            [
                {
                    "text": jane_echo,
                    "avg_logprob": -0.13,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 1.05,
                }
            ],
            initial_prompt=jane_prompt,
        )
        self.assertEqual(over_res["text"], "")
        self.assertEqual(
            over_res["filtered_segments"][0]["reason"],
            "prompt_echo_overlength",
        )

        # 3. Single-line prompt containing a comma '、' when sung genuinely must NOT be dropped.
        comma_line = "せっかくだからそうね、肩でも揉んでダーリン"
        comma_corpus = f"{comma_line}\nせつかくだからそうねかたでももんでだーりん"
        comma_res_with_lines = filter_asr_segments(
            [
                {
                    "text": comma_line,
                    "avg_logprob": -0.22,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.95,
                }
            ],
            lyrics_corpus=comma_corpus,
            initial_prompt=comma_line,
            prompt_lines=[comma_line],
        )
        self.assertEqual(comma_res_with_lines["text"], comma_line)
        self.assertEqual(comma_res_with_lines["filtered_segments"], [])

        comma_res_legacy = filter_asr_segments(
            [
                {
                    "text": comma_line,
                    "avg_logprob": -0.22,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.95,
                }
            ],
            lyrics_corpus=comma_corpus,
            initial_prompt=comma_line,
        )
        self.assertEqual(comma_res_legacy["text"], comma_line)
        self.assertEqual(comma_res_legacy["filtered_segments"], [])

        # 4. Normal 1-line singing matching 1-line initial_prompt (<= 25 chars) must NOT be dropped.
        short_prompt = "雲を抜け風下へ私だけ"
        normal_res = filter_asr_segments(
            [
                {
                    "text": "雲を抜け風下へ私だけ",
                    "avg_logprob": -0.20,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.88,
                }
            ],
            lyrics_corpus="雲を抜け風下へ私だけ",
            initial_prompt=short_prompt,
            prompt_lines=[short_prompt],
        )
        self.assertEqual(normal_res["text"], "雲を抜け風下へ私だけ")
        self.assertEqual(normal_res["filtered_segments"], [])

        # 5. Trace replay via eval_matching filters a 4-line prompt-echo step & blocks +4 jump.
        replay_lyrics = [
            _line(0, "はじまりのうた"),
            _line(1, "あしたのそら"),
            _line(2, "みどりのかぜ"),
            _line(3, "しろいくもが"),
            _line(4, "ながれてゆく"),
            _line(5, "おわりのメロディ"),
        ]
        echo_step_prompt = "あしたのそら、みどりのかぜ、しろいくもが、ながれてゆく"
        echo_trace = {
            "path": "synthetic_prompt_echo_jump.jsonl",
            "session_start": {
                "type": "session_start",
                "schema_version": 1,
                "track": {"song_name": "EchoTest", "artist_name": "Tester"},
                "asr_config": {"block_seconds": 4.0, "step_seconds": 2.0},
                "matcher_config": {"alignment_mode": "beam", "phonological_norm": True},
                "initial_state": {"lazy_opened": False, "current_index": -1},
                "lyrics": replay_lyrics,
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 2.0,
                    "asr": {
                        "text": "はじまりのうた",
                        "initial_prompt": "はじまりのうた",
                        "segments": [
                            {"text": "はじまりのうた", "avg_logprob": -0.18, "no_speech_prob": 0.03, "compression_ratio": 0.85}
                        ],
                    },
                    "playback": {},
                    "decision": "matched_phase1",
                    "matched_index": 0,
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 8.0,
                    "asr": {
                        "text": echo_step_prompt,
                        "initial_prompt": echo_step_prompt,
                        "segments": [
                            {"text": echo_step_prompt, "avg_logprob": -0.14, "no_speech_prob": 0.05, "compression_ratio": 1.15}
                        ],
                    },
                    "playback": {},
                    "decision": "matched_phase1",
                    "matched_index": 4,
                },
                {
                    "type": "asr_step",
                    "seq": 3,
                    "elapsed_sec": 10.0,
                    "asr": {
                        "text": "あしたのそら",
                        "initial_prompt": "あしたのそら",
                        "segments": [
                            {"text": "あしたのそら", "avg_logprob": -0.20, "no_speech_prob": 0.04, "compression_ratio": 0.85}
                        ],
                    },
                    "playback": {},
                    "decision": "matched_phase1",
                    "matched_index": 1,
                },
            ],
        }
        run_unfiltered = eval_matching.replay_trace(
            echo_trace,
            eval_matching.parse_strategy_spec(
                "beam_pos_prior:asr_filter=true,prompt_echo_filter=false"
            ),
            anchor_mode="eval",
        )
        run_filtered = eval_matching.replay_trace(
            echo_trace,
            eval_matching.parse_strategy_spec("beam_pos_prior:asr_filter=true"),
            anchor_mode="eval",
        )
        self.assertEqual(run_unfiltered["timeline"][1]["decision"], "matched_phase1")
        self.assertEqual(run_unfiltered["timeline"][1]["matched_index"], 1)
        self.assertNotEqual(run_unfiltered["timeline"][2]["matched_index"], 1)
        self.assertEqual(run_filtered["timeline"][1]["decision"], "asr_empty_or_filtered")
        self.assertEqual(run_filtered["timeline"][2]["matched_index"], 1)
        self.assertEqual(run_filtered["summary"]["max_jump"], 0)
        self.assertEqual(run_filtered["summary"]["jump_advances"], 0)

    def test_expanded_large_v3_hallucinations_and_kana_normalized_stripping(
        self,
    ) -> None:
        leaked_phrases = [
            "作詞・作曲・編曲 初音ミク",
            "作詞・作曲・編曲・編曲 初音ミク",
            "作詞・作曲・編曲 初音ミク映像 初音ミク",
            "サブタイトル キミノミヤ",
            "キミノミヤ",
            "サブタイトル キヨヒヨ",
            "キヨヒヨ",
            "チャンネル登録をお願いいたします。",
            "をお願いいたします",
            "ご視聴有難う御座いました。",
            "最後までご視聴頂き有難うございました。",
        ]
        for phrase in leaked_phrases:
            res = filter_asr_segments(
                [
                    {
                        "text": phrase,
                        "avg_logprob": -0.20,
                        "no_speech_prob": 0.05,
                        "compression_ratio": 1.0,
                    }
                ],
                lyrics_corpus="やさしいうそ\nおわりのはじまり",
            )
            self.assertEqual(res["text"], "", f"Expected {phrase!r} to be stripped")
            self.assertTrue(res["hallucinations_removed"])

        mixed_cleaned, mixed_removed = strip_unconditional_hallucinations(
            "やさしいうそ ご視聴有難う御座いました。"
        )
        self.assertEqual(mixed_cleaned.strip(), "やさしいうそ")
        self.assertTrue(mixed_removed)

        # Hallucination appearing BEFORE non-punctuation lyric text must not hang and must strip cleanly.
        leading_exact, leading_exact_removed = strip_unconditional_hallucinations(
            "ご視聴ありがとうございました やさしいうそ"
        )
        self.assertEqual(leading_exact.strip(), "やさしいうそ")
        self.assertTrue(leading_exact_removed)

        leading_kanji, leading_kanji_removed = strip_unconditional_hallucinations(
            "ご視聴有難う御座いました。やさしいうそ"
        )
        self.assertEqual(leading_kanji.strip(), "やさしいうそ")
        self.assertTrue(leading_kanji_removed)

        # Prefix kana repetitions right before kanji-variant outro still preserve prefix or strip outro cleanly.
        mixed_res = filter_asr_segments(
            [
                {
                    "text": "やさしいうそ ご視聴有難う御座いました。",
                    "avg_logprob": -0.22,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.95,
                }
            ],
            lyrics_corpus="やさしいうそ",
        )
        self.assertEqual(mixed_res["text"], "やさしいうそ")
        self.assertTrue(mixed_res["hallucinations_removed"])

    def test_non_jp_en_script_and_emoji_noise_filter(self) -> None:
        jp_corpus = "やさしいうそ\n雲を抜け風下へ私だけ\ncaféで待つ"
        noise_cases = [
            "🐯 Sound Hodori 사운드 호돌이 サウンドゥ ホドリInstagram & Twitter バイ ホドリ",
            "🐯 Sound Hodori 사운드 호돌이 サウンド ホドリ",
            "🐬",
            "사운드 호돌이",
        ]
        for text in noise_cases:
            self.assertTrue(
                is_non_jp_en_noise_segment(text, lyrics_corpus_lower=jp_corpus),
                f"Expected {text!r} to be flagged as non-JP/EN noise",
            )
            res = filter_asr_segments(
                [
                    {
                        "text": text,
                        "avg_logprob": -0.25,
                        "no_speech_prob": 0.05,
                        "compression_ratio": 0.95,
                    }
                ],
                lyrics_corpus=jp_corpus,
            )
            self.assertEqual(res["text"], "")
            self.assertEqual(res["filtered_segments"][0]["reason"], "non_jp_en_noise")

        # Benign lyric symbols & Latin accents must be preserved.
        benign_res = filter_asr_segments(
            [
                {
                    "text": "♪ やさしいうそ ♡",
                    "avg_logprob": -0.22,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.90,
                },
                {
                    "text": "caféで待つ",
                    "avg_logprob": -0.22,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 0.90,
                },
            ],
            lyrics_corpus=jp_corpus,
        )
        self.assertEqual(benign_res["text"], "♪ やさしいうそ ♡caféで待つ")
        self.assertEqual(benign_res["filtered_segments"], [])

        # Hangul lyrics in a Korean/bilingual song corpus are NOT dropped.
        kr_corpus = "사랑해요\nsound hodori\nやさしいうそ"
        kr_res = filter_asr_segments(
            [
                {
                    "text": "사랑해요",
                    "avg_logprob": -0.20,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 0.90,
                }
            ],
            lyrics_corpus=kr_corpus,
        )
        self.assertEqual(kr_res["text"], "사랑해요")
        self.assertEqual(kr_res["filtered_segments"], [])

    def test_recalibrated_compression_ratio_and_lyrics_corpus_protection(
        self,
    ) -> None:
        chorus_corpus = (
            "shining shining shining bright\n"
            "hu hu hu ya ya\n"
            "oh oh oh\n"
            "生きてるだけでも苦しいし、どこかもわからないし、歌詞とか適当でもいいよ"
        )
        # 1. Valid long lines & repeated choruses in [1.35, 2.0] are preserved under default 2.0.
        valid_segments = [
            {
                "text": "Shining Shining",
                "avg_logprob": -0.30,
                "no_speech_prob": 0.05,
                "compression_ratio": 1.55,
            },
            {
                "text": "Hu Hu Hu Ya Ya",
                "avg_logprob": -0.35,
                "no_speech_prob": 0.06,
                "compression_ratio": 1.65,
            },
            {
                "text": "Oh Oh Oh",
                "avg_logprob": -0.38,
                "no_speech_prob": 0.06,
                "compression_ratio": 1.48,
            },
            {
                "text": "生きてるだけでも苦しいし、どこかもわからないし、歌詞とか適当でもいいよ",
                "avg_logprob": -0.15,
                "no_speech_prob": 0.12,
                "compression_ratio": 1.42,
            },
        ]
        kept_res = filter_asr_segments(valid_segments, lyrics_corpus=chorus_corpus)
        self.assertEqual(kept_res["filtered_segments"], [])
        self.assertIn("Shining Shining", kept_res["text"])
        self.assertIn("Hu Hu Hu Ya Ya", kept_res["text"])
        self.assertIn("Oh Oh Oh", kept_res["text"])

        # 2. Valid repeated chorus in lyrics_corpus with cr=2.35 (> 2.0, <= 3.0) is protected.
        protected_res = filter_asr_segments(
            [
                {
                    "text": "Shining Shining",
                    "avg_logprob": -0.28,
                    "no_speech_prob": 0.04,
                    "compression_ratio": 2.35,
                }
            ],
            lyrics_corpus=chorus_corpus,
        )
        self.assertEqual(protected_res["text"], "Shining Shining")
        self.assertEqual(protected_res["filtered_segments"], [])

        # 3. Non-lyric segment with cr > 2.0 is still dropped.
        dropped_non_lyric = filter_asr_segments(
            [
                {
                    "text": "デタラメな繰り返し",
                    "avg_logprob": -0.30,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 2.15,
                }
            ],
            lyrics_corpus=chorus_corpus,
        )
        self.assertEqual(dropped_non_lyric["text"], "")
        self.assertEqual(
            dropped_non_lyric["filtered_segments"][0]["reason"],
            "high_compression_ratio",
        )

        # 4. Extreme Whisper collapse loop (> 3.0) is dropped even if substring matches corpus.
        extreme_loop = filter_asr_segments(
            [
                {
                    "text": "Oh Oh Oh",
                    "avg_logprob": -0.10,
                    "no_speech_prob": 0.05,
                    "compression_ratio": 3.50,
                }
            ],
            lyrics_corpus=chorus_corpus,
        )
        self.assertEqual(extreme_loop["text"], "")
        self.assertEqual(
            extreme_loop["filtered_segments"][0]["reason"],
            "high_compression_ratio",
        )

    def test_engine_asr_segment_filter_and_eval_beam_asr_opt_strategy(
        self,
    ) -> None:
        lyrics = [
            _line(0, "雲を抜け風下へ私だけ"),
            _line(1, "だから僕は音楽を辞めた"),
        ]
        trace_data = {
            "path": "synthetic_asr_opt.jsonl",
            "session_start": {
                "type": "session_start",
                "schema_version": 1,
                "track": {"song_name": "OptTest", "artist_name": "Tester"},
                "asr_config": {"block_seconds": 4.0, "step_seconds": 2.0},
                "matcher_config": {},
                "initial_state": {"lazy_opened": False, "current_index": -1},
                "lyrics": lyrics,
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 2.0,
                    "asr": {
                        "text": "ごめん",
                        "segments": [
                            {"text": "ごめん", "avg_logprob": -0.48, "no_speech_prob": 0.08, "compression_ratio": 0.53}
                        ],
                    },
                    "playback": {},
                    "decision": "no_match",
                    "matched_index": None,
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 4.0,
                    "asr": {
                        "text": "雲を抜け風下へ私だけ",
                        "segments": [
                            {"text": "雲を抜け風下へ私だけ", "avg_logprob": -0.18, "no_speech_prob": 0.03, "compression_ratio": 0.80}
                        ],
                    },
                    "playback": {},
                    "decision": "no_match",
                    "matched_index": None,
                },
            ],
        }

        spec = eval_matching.parse_strategy_spec("beam_asr_opt")
        self.assertEqual(spec.name, "beam_asr_opt")
        custom_spec = eval_matching.parse_strategy_spec(
            "beam_align:asr_filter=true,min_logprob=-0.75,max_no_speech=0.5,max_comp_ratio=1.3"
        )
        self.assertTrue(custom_spec.params["asr_segment_filter"])
        self.assertEqual(custom_spec.params["asr_min_avg_logprob"], -0.75)
        self.assertEqual(custom_spec.params["asr_max_no_speech_prob"], 0.5)
        self.assertEqual(custom_spec.params["asr_max_compression_ratio"], 1.3)

        run_plain = eval_matching.replay_trace(
            trace_data, eval_matching.parse_strategy_spec("beam_align"), anchor_mode="eval"
        )
        run_opt = eval_matching.replay_trace(trace_data, spec, anchor_mode="eval")

        # Without filter, 'ごめん' pollutes buffer on step 1; with beam_asr_opt, step 1 is filtered cleanly.
        self.assertEqual(run_plain["timeline"][0]["buffer_after_trim"], "ごめん")
        self.assertEqual(run_opt["timeline"][0]["decision"], "asr_empty_or_filtered")
        self.assertEqual(run_opt["timeline"][0]["buffer_after_trim"], "")
        self.assertEqual(run_opt["timeline"][1]["matched_index"], 0)

    def test_post_pr11_trace_refilters_and_reconstructs_for_ab_eval(
        self,
    ) -> None:
        lyrics = [
            _line(0, "雲を抜け風下へ私だけ"),
            _line(1, "だから僕は音楽を辞めた"),
        ]
        # Verify session_start asr_config records decode/preprocess settings (including distilled model initial_prompt auto-disable).
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_model = eval_matching.config.ASR_MODEL_SIZE
            self.addCleanup(setattr, eval_matching.config, "ASR_MODEL_SIZE", orig_model)

            eval_matching.config.ASR_MODEL_SIZE = "turbo"
            rec = MatchTraceRecorder(
                traces_dir=Path(tmpdir), is_enabled_fn=lambda: True
            )
            eng = LyricSyncEngine(trace_recorder=rec, emit_events=False)
            eng.reset_with_lyrics(lyrics, track_meta={"song_name": "CfgTest"})
            tpath = rec.current_trace_path
            eng.close_trace_session("done")
            assert tpath is not None
            loaded_cfg = load_trace(tpath)["session_start"]["asr_config"]
            self.assertIn("beam_size", loaded_cfg)
            self.assertIn("condition_on_previous_text", loaded_cfg)
            self.assertIn("initial_prompt_enabled", loaded_cfg)
            self.assertTrue(loaded_cfg["initial_prompt_enabled"])
            self.assertIn("vocal_bandpass_enabled", loaded_cfg)

            eval_matching.config.ASR_MODEL_SIZE = (
                "kotoba-tech/kotoba-whisper-v2.0-faster"
            )
            eng.reset_with_lyrics(
                lyrics, track_meta={"song_name": "CfgDistilledTest"}
            )
            tpath_distil = rec.current_trace_path
            eng.close_trace_session("done")
            assert tpath_distil is not None
            loaded_distil_cfg = load_trace(tpath_distil)["session_start"][
                "asr_config"
            ]
            self.assertFalse(loaded_distil_cfg["initial_prompt_enabled"])

        post_pr11_trace = {
            "path": "synthetic_post_pr11.jsonl",
            "session_start": {
                "type": "session_start",
                "schema_version": 1,
                "track": {"song_name": "PostPR11", "artist_name": "Tester"},
                "asr_config": {"block_seconds": 4.0, "step_seconds": 2.0},
                "matcher_config": {"alignment_mode": "beam", "phonological_norm": True},
                "initial_state": {"lazy_opened": False, "current_index": -1},
                "lyrics": lyrics,
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 2.0,
                    "asr": {
                        "text": "",
                        "raw_text_before_filter": "ごめん",
                        "segment_filtered": True,
                        "segments": [
                            {"text": "ごめん", "avg_logprob": -0.45, "no_speech_prob": 0.08, "compression_ratio": 0.53}
                        ],
                    },
                    "playback": {},
                    "decision": "asr_empty_or_filtered",
                    "matched_index": None,
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 4.0,
                    "asr": {
                        "text": "雲を抜け風下へ私だけ",
                        "raw_text_before_filter": "雲を抜け風下へ私だけ",
                        "segment_filtered": True,
                        "segments": [
                            {"text": "雲を抜け風下へ私だけ", "avg_logprob": -0.65, "no_speech_prob": 0.04, "compression_ratio": 0.80}
                        ],
                    },
                    "playback": {},
                    "decision": "matched_phase1",
                    "matched_index": 0,
                },
            ],
        }

        run_base = eval_matching.replay_trace(
            post_pr11_trace, eval_matching.parse_strategy_spec("baseline"), anchor_mode="eval"
        )
        run_unfiltered = eval_matching.replay_trace(
            post_pr11_trace, eval_matching.parse_strategy_spec("beam_align"), anchor_mode="eval"
        )
        run_strict = eval_matching.replay_trace(
            post_pr11_trace,
            eval_matching.parse_strategy_spec("beam_asr_opt:min_logprob=-0.50"),
            anchor_mode="eval",
        )

        self.assertEqual(run_base["summary"]["live_parity_rate"], 1.0)
        self.assertEqual(run_unfiltered["timeline"][0]["buffer_after_trim"], "ごめん")
        self.assertEqual(run_strict["timeline"][0]["decision"], "asr_empty_or_filtered")
        self.assertEqual(run_strict["timeline"][1]["decision"], "asr_empty_or_filtered")
        self.assertEqual(run_strict["summary"]["total_matches"], 0)


class TestSpotifyPositionPriorAndSeekDetection(unittest.TestCase):
    @staticmethod
    def _build_multi_chorus_lyrics() -> list[dict]:
        texts = [
            "つめたいよるのしずくがまどをたたいた",       # 0: Verse 1
            "あおいライトがゆれてとけいをみた",         # 1
            "しずかなまちでひとりあるきだした",         # 2
            "しろいページにゆめをかいていた",           # 3
            "とおいかねのねいろがきこえてくる",         # 4
            "きみとすごしたあのひのことをおもう",       # 5
            "ひかりのかけらをてのひらにあつめて",       # 6: Chorus 1
            "きえないおもいをそらにとばした",           # 7
            "はるかなみらいへこえをひびかせて",         # 8
            "みしらぬえきでとまったでんしゃ",           # 9: Verse 2
            "かばんのなかにはふるいしゃしん",           # 10
            "ゆめのつづきはまだおわらない",             # 11
            "ごごのかふぇでほんをひらいて",             # 12
            "あめあがりのみちにみずたまり",             # 13
            "ゆうぐれのこうえんでたちどまる",           # 14
            "よるがふけてほしがみえてきた",             # 15: Bridge
            "ながいよるをこえてあさがくるまで",         # 16
            "なみだをふいてつよくまえをむいて",         # 17
            "ひかりのかけらをてのひらにあつめてよ",     # 18: Final Chorus (extra particle よ)
            "きえないおもいをそらにとばしたよ",         # 19
            "いつかまたあえるそのひまで",               # 20: Outro
        ]
        return [_line(i, t) for i, t in enumerate(texts)]

    @staticmethod
    def _build_long_multi_chorus_lyrics() -> list[dict]:
        texts = [
            "あさやけのほどうをあるきだした",           # 0: Verse 1
            "しろいいきがそらにきえてゆく",             # 1
            "とおいでんしゃのおとがきこえた",           # 2
            "きみのなまえをなんどもよんだ",             # 3: Chorus 1
            "わすられないひびをおいかけて",             # 4
            "かぜがやさしくほおをなでた",               # 5
            "ごごのカフェでほんをひらいて",             # 6: Verse 2
            "とおいむかしのことをおもいだす",           # 7
            "あめあがりのみちにみずたまり",             # 8
            "ゆうぐれのこうえんでたちどまる",           # 9
            "きみのなまえをなんどもよんだ",             # 10: Chorus 2
            "わすられないひびをおいかけて",             # 11
            "かぜがやさしくほおをなでた",               # 12
            "よるがふけてほしがみえてきた",             # 13: Bridge
            "もういちどだけあいたいとねがう",           # 14
            "とまったとけいがうごきだす",               # 15
            "ちいさなてがみをポケットにいれて",         # 16
            "あしたのひかりをしんじてあるく",           # 17
            "さよならのかわりにえがおをみせて",         # 18
            "とおいほしぞらにてをのばした",             # 19
            "ながれるくもをじっとみつめてた",           # 20
            "きみのなまえをなんどもよんだ",             # 21: Final Chorus
            "わすられないひびをおいかけて",             # 22
            "かぜがやさしくほおをなでた",               # 23
            "いつかまたあえるそのひまで",               # 24: Outro
        ]
        return [_line(i, t) for i, t in enumerate(texts)]

    def test_timeline_character_ratio_helpers(self) -> None:
        empty = ContinuousLyricsTimeline([])
        self.assertEqual(empty.total_chars, 0)
        self.assertEqual(empty.char_ratio(0), 0.0)
        self.assertEqual(empty.line_center_ratio(0), 0.0)
        self.assertEqual(empty.line_for_ratio(0.5), 0)

        tl = ContinuousLyricsTimeline(["aaaa", "bbbbbbbb", "cccc"])
        self.assertEqual(tl.total_chars, 16)
        self.assertAlmostEqual(tl.char_ratio(0), 0.0)
        self.assertAlmostEqual(tl.char_ratio(-5), 0.0)
        self.assertAlmostEqual(tl.char_ratio(8), 0.5)
        self.assertAlmostEqual(tl.char_ratio(99), 1.0)
        self.assertAlmostEqual(tl.line_center_ratio(0), 2.0 / 16.0)
        self.assertAlmostEqual(tl.line_center_ratio(1), 8.0 / 16.0)
        self.assertAlmostEqual(tl.line_center_ratio(2), 14.0 / 16.0)
        self.assertEqual(tl.line_center_ratio(-1), 0.0)
        self.assertEqual(tl.line_center_ratio(99), 0.0)
        self.assertEqual(tl.line_for_ratio(0.0), 0)
        self.assertEqual(tl.line_for_ratio(0.5), 1)
        self.assertEqual(tl.line_for_ratio(0.95), 2)
        self.assertEqual(tl.line_for_ratio(1.5), 2)

        # _current_playback_ratio_locked rejects bools, NaN, inf, and non-positive durations
        ratio_fn = LyricSyncEngine._current_playback_ratio_locked
        self.assertIsNone(ratio_fn({"spotify_progress_ms": True, "duration_ms": 1000}))
        self.assertIsNone(ratio_fn({"spotify_progress_ms": 500, "duration_ms": True}))
        self.assertIsNone(ratio_fn({"spotify_progress_ms": float("nan"), "duration_ms": 1000}))
        self.assertIsNone(ratio_fn({"spotify_progress_ms": 500, "duration_ms": float("inf")}))
        self.assertIsNone(ratio_fn({"spotify_progress_ms": 500, "duration_ms": 0}))
        self.assertIsNone(ratio_fn({"spotify_progress_ms": 500, "duration_ms": -100}))
        self.assertAlmostEqual(
            ratio_fn({"estimated_progress_ms": 60000, "duration_ms": 240000}),
            0.25,
        )

    def test_soft_position_prior_prevents_false_chorus_jump_in_beam_and_line_modes(
        self,
    ) -> None:
        lyrics = self._build_multi_chorus_lyrics()
        # Spoken/sung Chorus 1 line with slight trailing particle noise ('よ') that would
        # score slightly higher on Final Chorus (L18) without a position prior.
        chorus_asr_with_noise = "ひかりのかけらをてのひらにあつめてよ"

        for align_mode in ("beam", "line"):
            # 1. Early/mid playback (~31% into 240s track): position_prior keeps match at Chorus 1 (L6)
            #    while position_prior_enabled=False falsely jumps to Final Chorus (L18).
            for prior_enabled, expected_idx in ((False, 18), (True, 6)):
                clock = _FakeClock(0.0)
                eng = LyricSyncEngine(
                    clock=clock,
                    emit_events=False,
                    alignment_mode=align_mode,
                    phonological_norm=True,
                    fuzzy_lookahead_lines=4,
                    recovery_lookahead_lines=20,
                    position_prior_enabled=prior_enabled,
                    position_prior_tolerance=0.15,
                    position_prior_weight=0.45,
                    position_prior_floor=0.60,
                    seek_detection_enabled=True,
                )
                eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:chorus"})
                clock.now = 5.0
                self.assertIsNone(
                    eng.update_playback_progress(
                        15000, 240000, song_id="sp:chorus", is_playing=True
                    )
                )
                m0, _ = eng.evaluate_recognized_text("つめたいよるのしずくがまどをたたいた")
                self.assertIsNotNone(m0)
                assert m0 is not None
                self.assertEqual(m0["matched_index"], 0)

                # Advance 60s monotonically (no seek jump) -> Phase 2 opens across L6..L18
                clock.now = 65.0
                self.assertIsNone(
                    eng.update_playback_progress(
                        75000, 240000, song_id="sp:chorus", is_playing=True
                    )
                )
                match_payload, step_trace = eng.evaluate_recognized_text(
                    chorus_asr_with_noise
                )
                self.assertIsNotNone(match_payload)
                assert match_payload is not None
                self.assertEqual(
                    match_payload["matched_index"],
                    expected_idx,
                    f"mode={align_mode}, prior={prior_enabled}",
                )
                if prior_enabled:
                    by_idx = {
                        c["index"]: c for c in step_trace.get("candidates", [])
                    }
                    self.assertIn(6, by_idx)
                    self.assertIn(18, by_idx)
                    self.assertGreater(
                        by_idx[6]["position_prior"], by_idx[18]["position_prior"]
                    )

            # 2. Late playback (~87.5% into 240s track) near Bridge -> matches Final Chorus (L18)
            clock_late = _FakeClock(0.0)
            eng_late = LyricSyncEngine(
                clock=clock_late,
                emit_events=False,
                alignment_mode=align_mode,
                phonological_norm=True,
                fuzzy_lookahead_lines=4,
                recovery_lookahead_lines=8,
                position_prior_enabled=True,
            )
            eng_late.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:chorus"})
            eng_late.apply_manual_jump(16)
            clock_late.now = 2.0
            eng_late.update_playback_progress(
                210000, 240000, song_id="sp:chorus", is_playing=True
            )
            clock_late.now = 4.0
            late_match, late_trace = eng_late.evaluate_recognized_text(
                chorus_asr_with_noise
            )
            self.assertIsNotNone(late_match)
            assert late_match is not None
            self.assertEqual(late_match["matched_index"], 18)
            by_idx_late = {c["index"]: c for c in late_trace.get("candidates", [])}
            if 18 in by_idx_late:
                self.assertAlmostEqual(by_idx_late[18]["position_prior"], 1.0)

            # 3. System Media mode (progress_ms=None, duration_ms=None): position prior stays neutral 1.0
            clock_sm = _FakeClock(0.0)
            eng_sm = LyricSyncEngine(
                clock=clock_sm,
                emit_events=False,
                alignment_mode=align_mode,
                phonological_norm=True,
                fuzzy_lookahead_lines=4,
                recovery_lookahead_lines=20,
                position_prior_enabled=True,
            )
            eng_sm.reset_with_lyrics(lyrics, track_meta={"song_id": "smtc:chorus"})
            clock_sm.now = 5.0
            eng_sm.update_playback_progress(None, None, song_id="smtc:chorus")
            m0_sm, _ = eng_sm.evaluate_recognized_text("つめたいよるのしずくがまどをたたいた")
            self.assertIsNotNone(m0_sm)
            clock_sm.now = 65.0
            eng_sm.update_playback_progress(None, None, song_id="smtc:chorus")
            sm_match, sm_trace = eng_sm.evaluate_recognized_text(chorus_asr_with_noise)
            self.assertIsNotNone(sm_match)
            assert sm_match is not None
            self.assertEqual(sm_match["matched_index"], 18)
            for cand in sm_trace.get("candidates", []):
                self.assertAlmostEqual(cand["position_prior"], 1.0)

    def test_spotify_rewind_and_fast_forward_seek_detection_reanchors_engine(
        self,
    ) -> None:
        lyrics = self._build_long_multi_chorus_lyrics()

        for align_mode in ("beam", "line"):
            clock = _FakeClock(0.0)
            eng = LyricSyncEngine(
                clock=clock,
                emit_events=False,
                alignment_mode=align_mode,
                phonological_norm=True,
                position_prior_enabled=True,
                seek_detection_enabled=True,
                seek_rewind_threshold_ms=3500,
                seek_forward_threshold_ms=12000,
                seek_window_ratio_radius=0.35,
            )
            eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:seek1"})

            # Advance late into the song (Bridge L19, progress 185s / 240s)
            eng.apply_manual_jump(19)
            clock.now = 10.0
            self.assertIsNone(
                eng.update_playback_progress(
                    185000, 240000, song_id="sp:seek1", is_playing=True
                )
            )
            clock.now = 12.0
            m_late, _ = eng.evaluate_recognized_text("ながれるくもをじっとみつめてた")
            self.assertIsNotNone(m_late)
            assert m_late is not None
            self.assertEqual(m_late["matched_index"], 20)

            # 1. Rewind back to Chorus 1 region (40s / 240s -> ratio 0.167, near L3/L4)
            clock.now = 15.0
            rewind_ev = eng.update_playback_progress(
                40000, 240000, song_id="sp:seek1", is_playing=True
            )
            self.assertIsNotNone(rewind_ev)
            assert rewind_ev is not None
            self.assertEqual(rewind_ev["type"], "rewind")
            self.assertEqual(rewind_ev["from_ms"], 185000)
            self.assertEqual(rewind_ev["to_ms"], 40000)

            prompt_after_rewind = eng.get_upcoming_prompt()
            self.assertTrue(prompt_after_rewind)
            self.assertNotIn("いつかまたあえる", prompt_after_rewind)

            clock.now = 17.0
            rewound_match, rewound_trace = eng.evaluate_recognized_text(
                "きみのなまえをなんどもよんだ"
            )
            self.assertIsNotNone(rewound_match)
            assert rewound_match is not None
            self.assertLess(rewound_match["matched_index"], 10)
            self.assertEqual(rewound_match["matched_index"], 3)
            self.assertTrue(rewound_match["seek_reanchored"])
            self.assertTrue(rewound_trace["seek_reanchored"])
            self.assertEqual(rewound_trace["seek_detected"]["type"], "rewind")

            # 2. Large fast-forward beyond normal lookahead (42s -> 205s / 240s, skipping 15+ lines)
            clock.now = 19.0
            ff_ev = eng.update_playback_progress(
                205000, 240000, song_id="sp:seek1", is_playing=True
            )
            self.assertIsNotNone(ff_ev)
            assert ff_ev is not None
            self.assertEqual(ff_ev["type"], "fast_forward")

            clock.now = 21.0
            ff_match, ff_trace = eng.evaluate_recognized_text(
                "きみのなまえをなんどもよんだ"
            )
            self.assertIsNotNone(ff_match)
            assert ff_match is not None
            self.assertEqual(ff_match["matched_index"], 21)
            self.assertTrue(ff_match["seek_reanchored"])
            self.assertEqual(ff_trace["seek_detected"]["type"], "fast_forward")

            # 3. Rewind recovery even after reaching the final line (end_of_lyrics)
            eng.apply_manual_jump(len(lyrics) - 1)
            clock.now = 25.0
            _, eol_trace = eng.evaluate_recognized_text("てすとてすと")
            self.assertEqual(eol_trace["decision"], "end_of_lyrics")

            clock.now = 27.0
            eol_rewind = eng.update_playback_progress(
                38000, 240000, song_id="sp:seek1", is_playing=True
            )
            self.assertIsNotNone(eol_rewind)
            assert eol_rewind is not None
            self.assertEqual(eol_rewind["type"], "rewind")

            clock.now = 29.0
            recovered_after_eol, _ = eng.evaluate_recognized_text(
                "きみのなまえをなんどもよんだ"
            )
            self.assertIsNotNone(recovered_after_eol)
            assert recovered_after_eol is not None
            self.assertEqual(recovered_after_eol["matched_index"], 3)
            self.assertTrue(recovered_after_eol["seek_reanchored"])

            # 4. Track change guards: different duration_ms OR different song_id must NOT trigger rewind
            clock.now = 32.0
            self.assertIsNone(
                eng.update_playback_progress(
                    2000, 195000, song_id="sp:seek1", is_playing=True
                )
            )
            clock.now = 34.0
            self.assertIsNone(
                eng.update_playback_progress(
                    2000, 240000, song_id="sp:seek1", is_playing=True
                )
            )
            clock.now = 36.0
            eng.update_playback_progress(
                180000, 240000, song_id="sp:seek1", is_playing=True
            )
            clock.now = 38.0
            self.assertIsNone(
                eng.update_playback_progress(
                    1500, 240000, song_id="sp:other_song", is_playing=True
                )
            )

        # 5. Pause -> seek while paused & pause -> >=12s resume without seek
        p_clock = _FakeClock(0.0)
        p_eng = LyricSyncEngine(
            clock=p_clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
        )
        p_eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:pause"})
        p_clock.now = 5.0
        p_eng.update_playback_progress(150000, 240000, song_id="sp:pause", is_playing=True)
        # Pausing with track metadata preserves progress history
        p_clock.now = 8.0
        self.assertIsNone(
            p_eng.update_playback_progress(153000, 240000, song_id="sp:pause", is_playing=False)
        )
        # Waiting 15s while paused and resuming with same progress must NOT false-trigger fast_forward
        p_clock.now = 23.0
        self.assertIsNone(
            p_eng.update_playback_progress(153000, 240000, song_id="sp:pause", is_playing=True)
        )
        # Re-pause, then wait 15s and resume 14s ahead (< wall_dt_ms=15s) -> still NOT fast_forward
        p_clock.now = 25.0
        p_eng.update_playback_progress(155000, 240000, song_id="sp:pause", is_playing=False)
        p_clock.now = 40.0
        self.assertIsNone(
            p_eng.update_playback_progress(169000, 240000, song_id="sp:pause", is_playing=True)
        )
        # Pause then drag backwards by 90s while paused -> detects rewind immediately!
        p_clock.now = 42.0
        p_eng.update_playback_progress(171000, 240000, song_id="sp:pause", is_playing=False)
        p_clock.now = 44.0
        pause_drag_ev = p_eng.update_playback_progress(
            40000, 240000, song_id="sp:pause", is_playing=False
        )
        self.assertIsNotNone(pause_drag_ev)
        assert pause_drag_ev is not None
        self.assertEqual(pause_drag_ev["type"], "rewind")

        # 6. Short rewind (5s back between 5s Spotify polls) triggers consistently on live & replay
        sr_clock = _FakeClock(0.0)
        sr_eng = LyricSyncEngine(
            clock=sr_clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
        )
        sr_eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:short_rw"})
        sr_clock.now = 5.0
        self.assertIsNone(
            sr_eng.update_playback_progress(100000, 240000, song_id="sp:short_rw", is_playing=True)
        )
        sr_clock.now = 10.0
        sr_ev = sr_eng.update_playback_progress(
            99500, 240000, song_id="sp:short_rw", is_playing=True
        )
        self.assertIsNotNone(sr_ev)
        assert sr_ev is not None
        self.assertEqual(sr_ev["type"], "rewind")

        # 7. Lazy-opened trace during active seek preserves seek_reanchor_active state
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_enabled = False
            lz_clock = _FakeClock(0.0)
            lz_rec = MatchTraceRecorder(
                traces_dir=Path(tmpdir),
                is_enabled_fn=lambda: trace_enabled,
                clock=lz_clock,
            )
            lz_eng = LyricSyncEngine(
                trace_recorder=lz_rec,
                clock=lz_clock,
                emit_events=False,
                alignment_mode="beam",
                phonological_norm=True,
            )
            try:
                lz_eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:lazy_seek"})
                lz_eng.apply_manual_jump(19)
                lz_clock.now = 10.0
                lz_eng.update_playback_progress(
                    185000, 240000, song_id="sp:lazy_seek", is_playing=True
                )
                lz_clock.now = 14.0
                lz_ev = lz_eng.update_playback_progress(
                    40000, 240000, song_id="sp:lazy_seek", is_playing=True
                )
                self.assertIsNotNone(lz_ev)
                # Enable trace recording while seek re-anchor is still active before matching
                trace_enabled = True
                lz_clock.now = 16.0
                m_lz, _ = lz_eng.evaluate_recognized_text("きみのなまえをなんどもよんだ")
                self.assertIsNotNone(m_lz)
                assert m_lz is not None
                self.assertEqual(m_lz["matched_index"], 3)
                self.assertTrue(m_lz["seek_reanchored"])
                lz_path = lz_rec.current_trace_path
            finally:
                lz_eng.close_trace_session("done", clear_pending=True)

            assert lz_path is not None
            lz_trace = load_trace(lz_path)
            init_state = lz_trace["session_start"]["initial_state"]
            self.assertTrue(init_state.get("seek_reanchor_active"))
            self.assertEqual(init_state.get("seek_type"), "rewind")
            lz_replay = eval_matching.replay_trace(
                lz_trace, eval_matching.parse_strategy_spec("baseline"), anchor_mode="eval"
            )
            self.assertEqual(lz_replay["summary"]["live_parity_rate"], 1.0)
            self.assertEqual(lz_replay["timeline"][0]["matched_index"], 3)
            self.assertTrue(lz_replay["timeline"][0]["seek_reanchored"])

    def test_eval_matching_beam_pos_prior_reduces_chorus_jumps_and_handles_rewind_trace(
        self,
    ) -> None:
        spec = eval_matching.parse_strategy_spec("beam_pos_prior")
        self.assertEqual(spec.name, "beam_pos_prior")
        preset_defaults = eval_matching.STRATEGIES["beam_pos_prior"]._DEFAULT_OVERRIDES
        self.assertTrue(preset_defaults["position_prior_enabled"])
        self.assertTrue(preset_defaults["seek_detection_enabled"])

        custom = eval_matching.parse_strategy_spec(
            "baseline:align_mode=beam,pos_prior=true,pos_tol=0.12,pos_weight=0.5,"
            "pos_floor=0.55,seek_detect=true,seek_rewind_ms=4000,seek_forward_ms=10000,"
            "seek_radius=0.3"
        )
        self.assertEqual(custom.params["alignment_mode"], "beam")
        self.assertTrue(custom.params["position_prior_enabled"])
        self.assertAlmostEqual(custom.params["position_prior_tolerance"], 0.12)
        self.assertAlmostEqual(custom.params["position_prior_weight"], 0.5)
        self.assertAlmostEqual(custom.params["position_prior_floor"], 0.55)
        self.assertTrue(custom.params["seek_detection_enabled"])
        self.assertEqual(custom.params["seek_rewind_threshold_ms"], 4000)
        self.assertEqual(custom.params["seek_forward_threshold_ms"], 10000)
        self.assertAlmostEqual(custom.params["seek_window_ratio_radius"], 0.3)

        lyrics = self._build_multi_chorus_lyrics()
        trace_data = {
            "path": "synthetic_pos_prior_seek.jsonl",
            "session_start": {
                "type": "session_start",
                "schema_version": 1,
                "track": {
                    "song_name": "ChorusSeekTest",
                    "artist_name": "Tester",
                    "song_id": "sp:trace_seek",
                },
                "asr_config": {"block_seconds": 4.0, "step_seconds": 2.0},
                "matcher_config": {
                    "alignment_mode": "beam",
                    "fuzzy_lookahead_lines": 4,
                    "recovery_lookahead_lines": 20,
                    "position_prior_enabled": True,
                    "seek_detection_enabled": True,
                },
                "initial_state": {"lazy_opened": False, "current_index": -1},
                "lyrics": lyrics,
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 5.0,
                    "asr": {"text": "つめたいよるのしずくがまどをたたいた"},
                    "playback": {
                        "spotify_progress_ms": 15000,
                        "estimated_progress_ms": 15000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 0,
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 65.0,
                    # Ambiguous Chorus 1 ASR with trailing particle + monotonic playback (Phase 2 opens)
                    "asr": {"text": "ひかりのかけらをてのひらにあつめてよ"},
                    "playback": {
                        "spotify_progress_ms": 75000,
                        "estimated_progress_ms": 75000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 6,
                },
                {
                    "type": "asr_step",
                    "seq": 3,
                    "elapsed_sec": 69.0,
                    "asr": {"text": "きえないおもいをそらにとばした"},
                    "playback": {
                        "spotify_progress_ms": 79000,
                        "estimated_progress_ms": 79000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 7,
                },
                {
                    "type": "asr_step",
                    "seq": 4,
                    "elapsed_sec": 73.0,
                    "asr": {"text": "はるかなみらいへこえをひびかせて"},
                    "playback": {
                        "spotify_progress_ms": 83000,
                        "estimated_progress_ms": 83000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 8,
                },
                {
                    "type": "asr_step",
                    "seq": 5,
                    "elapsed_sec": 77.0,
                    # Rewind back to Verse 1 (~15s) after singing Chorus 1
                    "asr": {"text": "つめたいよるのしずくがまどをたたいた"},
                    "playback": {
                        "spotify_progress_ms": 15000,
                        "estimated_progress_ms": 15000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 0,
                },
            ],
        }

        opt_spec = eval_matching.parse_strategy_spec("beam_asr_opt:recovery_lookahead=20")
        pos_spec = eval_matching.parse_strategy_spec("beam_pos_prior:recovery_lookahead=20")
        run_opt = eval_matching.replay_trace(trace_data, opt_spec, anchor_mode="eval")
        run_pos = eval_matching.replay_trace(trace_data, pos_spec, anchor_mode="eval")

        # Without pos prior, seq 2 falsely jumps to Final Chorus (L18) and loses the rest of Chorus 1 + rewind;
        # with pos prior, seq 2 stays on L6, follows sequentially L6->L7->L8, and rewind re-anchors back to L0.
        self.assertEqual(run_opt["timeline"][1]["matched_index"], 18)
        self.assertGreater(run_opt["summary"]["max_jump"], run_pos["summary"]["max_jump"])
        self.assertGreater(run_pos["summary"]["line_coverage"], run_opt["summary"]["line_coverage"])
        self.assertGreater(run_pos["summary"]["sequential_rate"], run_opt["summary"]["sequential_rate"])

        self.assertEqual(run_pos["timeline"][1]["matched_index"], 6)
        self.assertEqual(run_pos["timeline"][2]["matched_index"], 7)
        self.assertEqual(run_pos["timeline"][3]["matched_index"], 8)
        self.assertEqual(run_pos["timeline"][4]["matched_index"], 0)
        self.assertGreaterEqual(run_pos["summary"]["seek_reanchors"], 1)
        self.assertGreaterEqual(run_pos["summary"]["rewind_advances"], 1)

        tl_text = eval_matching.format_timeline(run_pos)
        self.assertIn("[SEEK:rewind", tl_text)

        # Explicit empty playback dict clears engine playback state in BaselineStrategy replay
        strat = eval_matching.BaselineStrategy(eval_matching.parse_strategy_spec("beam_pos_prior"))
        vclock = eval_matching.VirtualClock(0.0)
        strat.reset(lyrics, trace_data["session_start"], vclock)
        strat.update_playback_progress(
            {
                "spotify_progress_ms": 80000,
                "estimated_progress_ms": 80000,
                "duration_ms": 240000,
                "is_playing": True,
            }
        )
        self.assertEqual(strat._engine.get_playback_progress()["spotify_progress_ms"], 80000)
        strat.update_playback_progress(
            {
                "spotify_progress_ms": None,
                "estimated_progress_ms": None,
                "duration_ms": None,
                "is_playing": False,
            }
        )
        cleared = strat._engine.get_playback_progress()
        self.assertIsNone(cleared["spotify_progress_ms"])
        self.assertIsNone(cleared["duration_ms"])
        self.assertFalse(cleared["is_playing"])

        # Comment 4653186528 regression: poll-to-ASR offsets must cancel out and preserve est_ms
        # Scenario: poll 1 at t=5s (sp=100_000), ASR step 1 at t=9s (est=104_000),
        # rewind 5.5s at t=10s (sp=99_500), ASR step 2 at t=11s (est=100_500).
        offset_trace = {
            "path": "synthetic_poll_offset_short_rewind.jsonl",
            "session_start": {
                "type": "session_start",
                "schema_version": 1,
                "track": {
                    "song_name": "OffsetRewindTest",
                    "artist_name": "Tester",
                    "song_id": "sp:offset_rw",
                },
                "asr_config": {"block_seconds": 4.0, "step_seconds": 2.0},
                "matcher_config": {
                    "alignment_mode": "beam",
                    "position_prior_enabled": True,
                    "seek_detection_enabled": True,
                },
                "initial_state": {"lazy_opened": True, "current_index": 12},
                "lyrics": lyrics,
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 9.0,
                    "asr": {"text": "あめあがりのみちにみずたまり"},
                    "playback": {
                        "spotify_progress_ms": 100000,
                        "estimated_progress_ms": 104000,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 13,
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 11.0,
                    "asr": {"text": "きえないおもいをそらにとばした"},
                    "playback": {
                        "spotify_progress_ms": 99500,
                        "estimated_progress_ms": 100500,
                        "duration_ms": 240000,
                        "is_playing": True,
                    },
                    "decision": "matched_phase1",
                    "matched_index": 7,
                },
            ],
        }
        offset_run = eval_matching.replay_trace(
            offset_trace, eval_matching.parse_strategy_spec("beam_pos_prior"), anchor_mode="eval"
        )
        self.assertEqual(offset_run["summary"]["seek_reanchors"], 1)
        self.assertEqual(offset_run["summary"]["rewind_advances"], 1)
        self.assertEqual(offset_run["timeline"][1]["matched_index"], 7)
        self.assertIsNotNone(offset_run["timeline"][1]["seek_detected"])
        self.assertEqual(offset_run["timeline"][1]["seek_detected"]["type"], "rewind")

        # Verify BaselineStrategy preserves engine estimated_progress_ms without sp-lag
        strat2 = eval_matching.BaselineStrategy(eval_matching.parse_strategy_spec("beam_pos_prior"))
        vclock2 = eval_matching.VirtualClock(9.0)
        strat2.reset(lyrics, offset_trace["session_start"], vclock2)
        strat2.update_playback_progress(offset_trace["events"][0]["playback"])
        self.assertEqual(strat2._engine.get_playback_progress()["estimated_progress_ms"], 104000)
        vclock2.now = 11.0
        strat2.update_playback_progress(offset_trace["events"][1]["playback"])
        self.assertEqual(strat2._engine.get_playback_progress()["estimated_progress_ms"], 100500)


class TestMatcherStabilityOvershootAndBeamPruning(unittest.TestCase):
    @staticmethod
    def _build_unique_lyrics() -> list[dict]:
        texts = [
            "あさやけのほどうをあるきだした",          # 0
            "しろいいきがそらにきえてゆく",            # 1
            "とおいでんしゃのおとがきこえた",          # 2
            "ごごのかふぇでほんをひらいて",            # 3
            "あめあがりのみちにみずたまり",            # 4
            "ゆうぐれのこうえんでたちどまる",          # 5
            "よるがふけてほしがみえてきた",            # 6
            "ちいさなてがみをぽけっとにいれて",        # 7
            "あしたのひかりをしんじてあるく",          # 8
            "いつかまたあえるそのひまで",              # 9
        ]
        return [_line(i, t) for i, t in enumerate(texts)]

    def test_non_repeated_overshoot_guard_blocks_extreme_jumps_and_preserves_seq_and_catchup(
        self,
    ) -> None:
        lyrics = self._build_unique_lyrics()

        # 1. Extreme overshoot (lead > 0.35, delta >= 2) on non-repeated line is blocked in beam & line modes,
        #    while position_prior_overshoot_guard=False allows the jump.
        for align_mode in ("beam", "line"):
            for guard_enabled, expected_match in ((False, 7), (True, None)):
                clock = _FakeClock(0.0)
                eng = LyricSyncEngine(
                    clock=clock,
                    emit_events=False,
                    alignment_mode=align_mode,
                    phonological_norm=True,
                    fuzzy_lookahead_lines=4,
                    recovery_lookahead_lines=10,
                    position_prior_enabled=True,
                    position_prior_overshoot_guard=guard_enabled,
                )
                eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:ov1"})
                clock.now = 2.0
                eng.update_playback_progress(
                    15000, 240000, song_id="sp:ov1", is_playing=True
                )
                self.assertEqual(
                    eng.process_recognized_text(lyrics[0]["original"])["matched_index"],
                    0,
                )

                # Advance time so lookahead reaches L7 (ratio ~0.77), while playback is only 10% (24s/240s)
                clock.now = 16.0
                eng.update_playback_progress(
                    24000, 240000, song_id="sp:ov1", is_playing=True
                )
                mp, st = eng.evaluate_recognized_text(lyrics[7]["original"])
                if expected_match is None:
                    self.assertIsNone(mp, f"mode={align_mode} should block extreme overshoot")
                    by_idx = {c["index"]: c for c in st.get("candidates", [])}
                    self.assertIn(7, by_idx)
                    self.assertLess(by_idx[7]["position_prior"], 1.0)
                    self.assertGreater(by_idx[7]["effective_threshold"], 0.85)
                else:
                    self.assertIsNotNone(mp)
                    assert mp is not None
                    self.assertEqual(mp["matched_index"], expected_match)

        # 2. Moderate overshoot (0.22 < lead <= 0.35, delta >= 2): soft penalty blocks noisy/marginal match
        #    while clean 1.0 exact match passes (no extreme threshold bump).
        noisy_l5 = "ゆうぐれのほえんでたちとまる"  # raw_sim ~0.831 > 0.73
        for ov_guard, expect_noisy in ((False, 5), (True, None)):
            clock_mod = _FakeClock(0.0)
            eng_mod = LyricSyncEngine(
                clock=clock_mod,
                emit_events=False,
                alignment_mode="beam",
                phonological_norm=True,
                fuzzy_lookahead_lines=6,
                position_prior_enabled=True,
                position_prior_overshoot_guard=ov_guard,
                position_prior_overshoot_weight=1.5,
            )
            eng_mod.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:ov_mod"})
            clock_mod.now = 2.0
            eng_mod.update_playback_progress(
                48000, 240000, song_id="sp:ov_mod", is_playing=True
            )  # pb_ratio = 0.20; L5 center ratio ~0.53 -> lead ~ +0.33 (in (0.22, 0.35])
            eng_mod.apply_manual_jump(0)
            eng_mod.process_recognized_text("あ")
            clock_mod.now = 12.0
            mp_noisy, st_noisy = eng_mod.evaluate_recognized_text(noisy_l5)
            cands_5 = [c for c in st_noisy.get("candidates", []) if c["index"] == 5]
            self.assertTrue(cands_5)
            if expect_noisy is None:
                self.assertIsNone(mp_noisy)
                self.assertGreater(cands_5[0]["raw_sim"], 0.73)
                self.assertLess(cands_5[0]["position_prior"], 1.0)
                self.assertLess(cands_5[0]["score"], cands_5[0]["effective_threshold"])
            else:
                self.assertIsNotNone(mp_noisy)
                assert mp_noisy is not None
                self.assertEqual(mp_noisy["matched_index"], expect_noisy)

        # Exact L5 at same moderate lead still passes under default guard settings
        clock_mod_ok = _FakeClock(0.0)
        eng_mod_ok = LyricSyncEngine(
            clock=clock_mod_ok,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
            fuzzy_lookahead_lines=6,
            position_prior_enabled=True,
            position_prior_overshoot_guard=True,
        )
        eng_mod_ok.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:ov_mod_ok"})
        clock_mod_ok.now = 2.0
        eng_mod_ok.update_playback_progress(
            48000, 240000, song_id="sp:ov_mod_ok", is_playing=True
        )
        eng_mod_ok.apply_manual_jump(0)
        eng_mod_ok.process_recognized_text("あ")
        clock_mod_ok.now = 12.0
        mp_exact, st_exact = eng_mod_ok.evaluate_recognized_text(lyrics[5]["original"])
        self.assertIsNotNone(mp_exact)
        assert mp_exact is not None
        self.assertEqual(mp_exact["matched_index"], 5)
        cands_exact_5 = [c for c in st_exact.get("candidates", []) if c["index"] == 5]
        self.assertTrue(cands_exact_5)
        self.assertLess(cands_exact_5[0]["position_prior"], 1.0)

        # 3. Sequential +1 advance is NEVER penalized even under extreme lead > 0.35
        clock_seq = _FakeClock(0.0)
        eng_seq = LyricSyncEngine(
            clock=clock_seq,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
            position_prior_enabled=True,
            position_prior_overshoot_guard=True,
        )
        eng_seq.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:seq"})
        eng_seq.apply_manual_jump(8)
        clock_seq.now = 2.0
        eng_seq.update_playback_progress(
            24000, 240000, song_id="sp:seq", is_playing=True
        )  # pb_ratio = 0.10 while L9 ratio ~0.95 (lead +0.85)
        mp_seq, st_seq = eng_seq.evaluate_recognized_text(lyrics[9]["original"])
        self.assertIsNotNone(mp_seq)
        assert mp_seq is not None
        self.assertEqual(mp_seq["matched_index"], 9)
        by_idx_seq = {c["index"]: c for c in st_seq.get("candidates", [])}
        self.assertAlmostEqual(by_idx_seq[9]["position_prior"], 1.0)

        # 4. Catch-up jump behind playback (lead < 0, delta >= 2) is NEVER penalized
        clock_cu = _FakeClock(0.0)
        eng_cu = LyricSyncEngine(
            clock=clock_cu,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
            fuzzy_lookahead_lines=6,
            position_prior_enabled=True,
            position_prior_overshoot_guard=True,
        )
        eng_cu.reset_with_lyrics(lyrics, track_meta={"song_id": "sp:cu"})
        eng_cu.apply_manual_jump(0)
        clock_cu.now = 2.0
        eng_cu.update_playback_progress(
            204000, 240000, song_id="sp:cu", is_playing=True
        )  # pb_ratio = 0.85 vs L5 (~0.55) -> lead = -0.30
        eng_cu.process_recognized_text("あ")
        clock_cu.now = 12.0
        mp_cu, st_cu = eng_cu.evaluate_recognized_text(lyrics[5]["original"])
        self.assertIsNotNone(mp_cu)
        assert mp_cu is not None
        self.assertEqual(mp_cu["matched_index"], 5)
        by_idx_cu = {c["index"]: c for c in st_cu.get("candidates", [])}
        self.assertAlmostEqual(by_idx_cu[5]["position_prior"], 1.0)

        # 5. System Media mode (progress_ms=None, duration_ms=None) stays neutral (prior=1.0)
        clock_sm = _FakeClock(0.0)
        eng_sm = LyricSyncEngine(
            clock=clock_sm,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=True,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=10,
            position_prior_enabled=True,
            position_prior_overshoot_guard=True,
        )
        eng_sm.reset_with_lyrics(lyrics, track_meta={"song_id": "smtc:ov"})
        eng_sm.apply_manual_jump(0)
        clock_sm.now = 2.0
        eng_sm.process_recognized_text("あ")
        clock_sm.now = 12.0
        eng_sm.update_playback_progress(None, None, song_id="smtc:ov")
        mp_sm, st_sm = eng_sm.evaluate_recognized_text(lyrics[7]["original"])
        self.assertIsNotNone(mp_sm)
        assert mp_sm is not None
        self.assertEqual(mp_sm["matched_index"], 7)
        for cand in st_sm.get("candidates", []):
            self.assertAlmostEqual(cand["position_prior"], 1.0)

    def test_beam_stale_hypothesis_pruning_on_commit_and_advance(self) -> None:
        lyrics = self._build_unique_lyrics()[:6]

        # Test pruning cutoffs for beam_prune_max_lag = 0, 1, -1
        for max_lag, expected_min_line in ((0, 2), (1, 1), (-1, 0)):
            clock = _FakeClock(0.0)
            eng = LyricSyncEngine(
                clock=clock,
                emit_events=False,
                alignment_mode="beam",
                phonological_norm=True,
                beam_prune_max_lag=max_lag,
            )
            eng.reset_with_lyrics(lyrics)
            tl = eng._timeline
            eng._current_index = 1
            eng._beam = [
                _BeamHypothesis(pos=tl.line_ends[1], score=40.0, last_adv_time=2.0, last_line=1),
                _BeamHypothesis(pos=tl.line_ends[0], score=35.0, last_adv_time=1.0, last_line=0),
            ]
            clock.now = 4.0
            m2 = eng.process_recognized_text(lyrics[2]["original"])
            self.assertIsNotNone(m2)
            assert m2 is not None
            self.assertEqual(m2["matched_index"], 2)
            kept_lines = [h.last_line for h in eng._beam]
            self.assertTrue(
                all(line >= expected_min_line for line in kept_lines),
                f"lag={max_lag}, kept={kept_lines}",
            )

        # Reproduce stale behind-cur high-score hypothesis blocking L4 without pruning vs advancing with pruning
        for prune_lag, echo_w, expect_l4 in ((-1, 0.45, None), (0, 0.20, 4)):
            clock = _FakeClock(0.0)
            eng = LyricSyncEngine(
                clock=clock,
                emit_events=False,
                alignment_mode="beam",
                phonological_norm=True,
                beam_prune_max_lag=prune_lag,
                beam_echo_weight=echo_w,
            )
            eng.reset_with_lyrics(lyrics)
            tl = eng._timeline
            eng._current_index = 2
            # Stale L0 hypothesis (score=95.0, last_adv_time=3.5) vs L2 (score=60.0, last_adv_time=2.0)
            eng._beam = [
                _BeamHypothesis(pos=tl.line_ends[2], score=60.0, last_adv_time=2.0, last_line=2),
                _BeamHypothesis(pos=tl.line_ends[0], score=95.0, last_adv_time=3.5, last_line=0),
            ]
            clock.now = 4.0
            m3 = eng.process_recognized_text(lyrics[3]["original"])
            self.assertIsNotNone(m3)
            assert m3 is not None
            self.assertEqual(m3["matched_index"], 3)

            # Next step: ASR has prefix of L4 + L1 echo; without pruning, stale L0->L1 outscores L3->L4
            clock.now = 6.2
            m4 = eng.process_recognized_text(
                lyrics[4]["original"][:5] + lyrics[1]["original"]
            )
            if expect_l4 is None:
                self.assertIsNone(m4)
            else:
                self.assertIsNotNone(m4)
                assert m4 is not None
                self.assertEqual(m4["matched_index"], expect_l4)

    def test_beam_echo_weight_prevents_old_echo_from_blocking_next_line(self) -> None:
        long_l0 = "あさやけのほだをあるきだしたまみむめもや"  # 20 normalized chars -> raw=40.0
        custom_lyrics = [
            _line(0, long_l0),
            _line(1, "しろいいきがそらにきえてゆくかきくけこさ"),
            _line(2, "とおいでんしゃのおとがきこえた"),
            _line(3, "ごごのかふぇでほんをひらいて"),
            _line(4, "あめあがりのみちにみずたまり"),
            _line(5, "ゆうぐれのこうえんでたちどまる"),
            _line(6, "よるがふけてほしがみえてきた"),
            _line(7, "ちいさなてがみをぽけっとにいれて"),
        ]
        # Echo on L0 (best_echo_raw=40.0) vs L2 start (7 chars, raw=14.0, step_gain=17.5):
        # echo_w=0.45 -> 40*0.45 = 18.0 > 17.5 (holds L1), whereas echo_w=0.20 -> 40*0.20 = 8.0 < 17.5 (advances to L2).
        for echo_w, should_advance in ((0.45, False), (0.20, True)):
            clock = _FakeClock(0.0)
            eng = LyricSyncEngine(
                clock=clock,
                emit_events=False,
                alignment_mode="beam",
                phonological_norm=True,
                beam_echo_weight=echo_w,
                beam_prune_max_lag=0,
                beam_back_slack=45,
                fuzzy_lookahead_lines=2,
                recovery_lookahead_lines=6,
            )
            eng.reset_with_lyrics(custom_lyrics)
            tl = eng._timeline
            eng._current_index = 1
            eng._beam = [
                _BeamHypothesis(
                    pos=tl.line_ends[1],
                    score=150.0,
                    last_adv_time=2.0,
                    last_line=1,
                )
            ]
            clock.now = 6.0
            mp = eng.process_recognized_text("とおいでんしゃの" + long_l0)
            if should_advance:
                self.assertIsNotNone(mp, f"echo_w={echo_w} should advance to L2")
                assert mp is not None
                self.assertEqual(mp["matched_index"], 2)
            else:
                self.assertIsNone(mp, f"echo_w={echo_w} expected echo to hold L1")

    def test_issue22_matcher_config_and_eval_matching_cli_and_legacy_parity(self) -> None:
        eng = LyricSyncEngine(emit_events=False)
        cfg = eng.get_matcher_config()
        self.assertAlmostEqual(cfg["beam_echo_weight"], 0.20)
        self.assertEqual(cfg["beam_prune_max_lag"], 0)
        self.assertTrue(cfg["position_prior_overshoot_guard"])
        self.assertAlmostEqual(cfg["position_prior_overshoot_tolerance"], 0.22)
        self.assertAlmostEqual(cfg["position_prior_overshoot_weight"], 0.65)
        self.assertAlmostEqual(cfg["position_prior_extreme_overshoot"], 0.35)
        self.assertAlmostEqual(cfg["position_prior_extreme_threshold_bump"], 0.12)

        spec = eval_matching.parse_strategy_spec(
            "beam_pos_prior:beam_echo_weight=0.25,beam_prune_lag=1,"
            "pos_overshoot=true,pos_overshoot_tol=0.20,pos_overshoot_weight=0.8,"
            "pos_extreme_overshoot=0.30,pos_extreme_bump=0.15"
        )
        self.assertAlmostEqual(spec.params["beam_echo_weight"], 0.25)
        self.assertEqual(spec.params["beam_prune_max_lag"], 1)
        self.assertTrue(spec.params["position_prior_overshoot_guard"])
        self.assertAlmostEqual(spec.params["position_prior_overshoot_tolerance"], 0.20)
        self.assertAlmostEqual(spec.params["position_prior_overshoot_weight"], 0.8)
        self.assertAlmostEqual(spec.params["position_prior_extreme_overshoot"], 0.30)
        self.assertAlmostEqual(spec.params["position_prior_extreme_threshold_bump"], 0.15)

        pos_defaults = eval_matching.STRATEGIES["beam_pos_prior"]._DEFAULT_OVERRIDES
        self.assertTrue(pos_defaults["position_prior_overshoot_guard"])
        self.assertEqual(pos_defaults["beam_prune_max_lag"], 0)
        self.assertAlmostEqual(pos_defaults["beam_echo_weight"], 0.20)

        # Legacy baseline strategy without Issue #22 keys in matcher_config preserves pre-Issue-22 defaults
        legacy_strat = eval_matching.BaselineStrategy(
            eval_matching.parse_strategy_spec("baseline")
        )
        legacy_strat.reset(
            self._build_unique_lyrics(),
            {"matcher_config": {"alignment_mode": "beam", "position_prior_enabled": True}},
            eval_matching.VirtualClock(0.0),
        )
        legacy_cfg = legacy_strat.engine.get_matcher_config()
        self.assertFalse(legacy_cfg["position_prior_overshoot_guard"])
        self.assertEqual(legacy_cfg["beam_prune_max_lag"], -1)
        self.assertAlmostEqual(legacy_cfg["beam_echo_weight"], 0.45)


class TestLagReanchorAndBeamConvergence(unittest.TestCase):
    @staticmethod
    def _build_song(n_lines: int = 24) -> list[dict]:
        stems = [
            "あさひがのぼるさかみちで",
            "かぜになびくしろいはたを",
            "とおいそらにえがいたゆめ",
            "なつのあめがとおりすぎる",
            "あおいそらのしたでわらう",
            "しろいくもがおいかけてく",
            "よるのまちにあかりともる",
            "ほしのかずをかぞえながら",
            "きみのこえがきこえてくる",
            "ながいみちをあるきつづけ",
            "ふるいしゃしんめくりながら",
            "あたらしいうたをうたうよ",
            "みどりのかぜふきぬけてく",
            "うみのむこうにひかりさす",
            "ちいさなてをつなぎとめて",
            "あしたのゆめかたりあおう",
            "なみのおとがひびきわたる",
            "ゆうやけぞらあかくそまる",
            "とおいまちのあかりみえる",
            "ふゆのよるにゆきがまうよ",
            "しろいいきをそらにはいて",
            "はるのあしおときこえてる",
            "はなびらがまいおちてくる",
            "ぼくらはずっとすすんでく",
        ]
        # Make lines 2 and 22 share chorus text for repeated-chorus rejection test
        lines: list[dict] = []
        for idx in range(n_lines):
            if idx in (2, 22):
                txt = "さびのふれーずくりかえすよる"
            else:
                txt = stems[idx % len(stems)]
            lines.append(_line(idx, txt))
        return lines

    def test_beam_phase3_lag_reanchor_recovers_and_continues_sequentially(self) -> None:
        lyrics = self._build_song(24)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=False,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=True,
            lag_reanchor_stall_seconds=10.0,
            lag_reanchor_min_ratio_lag=0.15,
        )
        eng.reset_with_lyrics(lyrics)

        clock.now = 5.0
        eng.update_playback_progress(5000, 120000, song_id="lag-beam", is_playing=True)
        m0, _ = eng.evaluate_recognized_text(lyrics[0]["original"])
        self.assertIsNotNone(m0)
        assert m0 is not None
        self.assertEqual(m0["matched_index"], 0)

        # Stall > 10s while playback moves to ~80% (~L19, well past L0 + recovery_lookahead=8)
        clock.now = 96.0
        eng.update_playback_progress(96000, 120000, song_id="lag-beam", is_playing=True)
        m_re, tr_re = eng.evaluate_recognized_text(lyrics[19]["original"])
        self.assertIsNotNone(m_re)
        assert m_re is not None
        self.assertEqual(m_re["matched_index"], 19)
        self.assertTrue(m_re["lag_reanchored"])
        self.assertEqual(tr_re["decision"], "matched_phase3_reanchor")
        self.assertTrue(tr_re["lag_reanchored"])
        self.assertIsNotNone(tr_re["phase3_range"])

        # Beam was reset to L19 so subsequent L20 advances normally via Phase 1
        clock.now = 100.0
        eng.update_playback_progress(100000, 120000, song_id="lag-beam", is_playing=True)
        m_next, tr_next = eng.evaluate_recognized_text(lyrics[20]["original"])
        self.assertIsNotNone(m_next)
        assert m_next is not None
        self.assertEqual(m_next["matched_index"], 20)
        self.assertEqual(tr_next["decision"], "matched_phase1")
        self.assertFalse(tr_next["lag_reanchored"])

    def test_line_mode_phase3_lag_reanchor_recovers_after_stall(self) -> None:
        lyrics = self._build_song(24)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="line",
            phonological_norm=False,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=True,
            lag_reanchor_stall_seconds=10.0,
        )
        eng.reset_with_lyrics(lyrics)

        clock.now = 5.0
        eng.update_playback_progress(5000, 120000, song_id="lag-line", is_playing=True)
        m0 = eng.process_recognized_text(lyrics[0]["original"])
        self.assertIsNotNone(m0)

        clock.now = 96.0
        eng.update_playback_progress(96000, 120000, song_id="lag-line", is_playing=True)
        m_re, tr_re = eng.evaluate_recognized_text(lyrics[19]["original"])
        self.assertIsNotNone(m_re)
        assert m_re is not None
        self.assertEqual(m_re["matched_index"], 19)
        self.assertTrue(m_re["lag_reanchored"])
        self.assertEqual(tr_re["decision"], "matched_phase3_reanchor")

    def test_phase3_rejects_short_noise_and_distant_repeated_chorus(self) -> None:
        lyrics = self._build_song(24)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=False,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=True,
            lag_reanchor_stall_seconds=10.0,
            lag_reanchor_min_chars=6,
            lag_reanchor_window_radius=0.25,
        )
        eng.reset_with_lyrics(lyrics)

        clock.now = 5.0
        eng.update_playback_progress(5000, 120000, song_id="lag-guard", is_playing=True)
        self.assertIsNotNone(eng.process_recognized_text(lyrics[0]["original"]))

        # Short (<6 chars) snippet inside L19 must be rejected even when stalled at 80%
        clock.now = 96.0
        eng.update_playback_progress(96000, 120000, song_id="lag-guard", is_playing=True)
        m_short, tr_short = eng.evaluate_recognized_text("ゆきが")
        self.assertIsNone(m_short)
        self.assertEqual(tr_short["decision"], "no_match")

        # Repeated chorus (L22) far from playback_ratio=0.45 (~L10) is penalized by bidirectional prior
        eng_wide = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=False,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=True,
            lag_reanchor_stall_seconds=10.0,
            lag_reanchor_window_radius=0.55,
            position_prior_enabled=True,
            position_prior_weight=0.45,
        )
        eng_wide.reset_with_lyrics(lyrics)
        eng_wide.apply_manual_jump(3)
        clock.now = 105.0
        eng_wide.update_playback_progress(20000, 120000, song_id="lag-chorus", is_playing=True)
        self.assertIsNotNone(eng_wide.process_recognized_text(lyrics[4]["original"]))

        clock.now = 154.0
        eng_wide.update_playback_progress(54000, 120000, song_id="lag-chorus", is_playing=True)
        # L22 is at ratio ~0.94 while playback_ratio=0.45 -> bidirectional prior penalizes repeated L22 below 0.82
        m_chorus, tr_chorus = eng_wide.evaluate_recognized_text(lyrics[22]["original"])
        self.assertIsNone(m_chorus)
        self.assertEqual(tr_chorus["decision"], "no_match")
        self.assertIsNotNone(tr_chorus["phase3_range"])

    def test_no_playback_mode_progressive_escape_respects_stall_threshold(self) -> None:
        lyrics = self._build_song(24)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=False,
            fuzzy_lookahead_lines=4,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=True,
            lag_reanchor_no_playback_stall_seconds=18.0,
            lag_reanchor_no_playback_max_extra_lines=24,
        )
        eng.reset_with_lyrics(lyrics)

        clock.now = 2.0
        self.assertIsNotNone(eng.process_recognized_text(lyrics[0]["original"]))

        # Before 18s (e.g. t=16s -> elapsed=14s): L12 is outside recovery_lookahead=8 and Phase 3 must stay closed
        clock.now = 16.0
        m_early, tr_early = eng.evaluate_recognized_text(lyrics[12]["original"])
        self.assertIsNone(m_early)
        self.assertIsNone(tr_early["phase3_range"])

        # Clear buffer and advance past 18s (t=24s -> elapsed=22s -> extra_lines >= 6 -> reaches L14)
        eng._agent.reset()
        clock.now = 24.0
        m_esc, tr_esc = eng.evaluate_recognized_text(lyrics[12]["original"])
        self.assertIsNotNone(m_esc)
        assert m_esc is not None
        self.assertEqual(m_esc["matched_index"], 12)
        self.assertEqual(tr_esc["decision"], "matched_phase3_reanchor")
        self.assertTrue(m_esc["lag_reanchored"])

    def test_secondary_beam_hypothesis_cannot_drift_past_recovery_lookahead(self) -> None:
        lyrics = self._build_song(24)
        clock = _FakeClock(0.0)
        eng = LyricSyncEngine(
            clock=clock,
            emit_events=False,
            alignment_mode="beam",
            phonological_norm=False,
            fuzzy_lookahead_lines=3,
            recovery_lookahead_lines=8,
            lag_reanchor_enabled=False,
            beam_echo_weight=0.20,
            beam_width=4,
        )
        eng.reset_with_lyrics(lyrics)
        tl = eng._timeline

        # Seed primary hypothesis at L0 (high score so secondary doesn't win yet) and a secondary hypothesis near L8
        eng._current_index = 0
        eng._last_success_at = 2.0
        eng._beam = [
            _BeamHypothesis(pos=tl.line_ends[0], score=100.0, last_adv_time=2.0, last_line=0),
            _BeamHypothesis(pos=tl.line_ends[8], score=5.0, last_adv_time=2.0, last_line=8),
        ]

        # Even after 20 seconds, global_max_target = 0 + 8 = 8, so secondary hypothesis at L8 cannot expand to L12
        clock.now = 22.0
        mp, tr = eng.evaluate_recognized_text(lyrics[12]["original"])
        self.assertIsNone(mp)
        self.assertEqual(tr["decision"], "no_match")
        self.assertTrue(all(h.last_line <= 8 for h in eng._beam))

    def test_eval_matching_cli_lag_reanchor_params_and_p3_aggregation(self) -> None:
        eng = LyricSyncEngine(emit_events=False)
        cfg = eng.get_matcher_config()
        self.assertTrue(cfg["lag_reanchor_enabled"])
        self.assertAlmostEqual(cfg["lag_reanchor_stall_seconds"], 10.0)
        self.assertAlmostEqual(cfg["lag_reanchor_min_ratio_lag"], 0.15)
        self.assertAlmostEqual(cfg["lag_reanchor_window_radius"], 0.25)
        self.assertAlmostEqual(cfg["lag_reanchor_min_sim"], 0.82)
        self.assertEqual(cfg["lag_reanchor_min_chars"], 6)
        self.assertAlmostEqual(cfg["lag_reanchor_no_playback_stall_seconds"], 18.0)

        spec = eval_matching.parse_strategy_spec(
            "beam_pos_prior:lag_reanchor=false,lag_stall_sec=12.5,"
            "lag_min_ratio=0.20,lag_radius=0.30,lag_min_sim=0.85,"
            "lag_min_chars=7,lag_no_pb_sec=20.0"
        )
        self.assertFalse(spec.params["lag_reanchor_enabled"])
        self.assertAlmostEqual(spec.params["lag_reanchor_stall_seconds"], 12.5)
        self.assertAlmostEqual(spec.params["lag_reanchor_min_ratio_lag"], 0.20)
        self.assertAlmostEqual(spec.params["lag_reanchor_window_radius"], 0.30)
        self.assertAlmostEqual(spec.params["lag_reanchor_min_sim"], 0.85)
        self.assertEqual(spec.params["lag_reanchor_min_chars"], 7)
        self.assertAlmostEqual(
            spec.params["lag_reanchor_no_playback_stall_seconds"], 20.0
        )

        # Replay a synthetic trace containing a Phase 3 lag re-anchor step and verify aggregation & tables
        lyrics = self._build_song(24)
        trace_data = {
            "path": "synthetic_p3.jsonl",
            "session_start": {
                "track": {"artist": "Test", "title": "LagSong"},
                "lyrics": lyrics,
                "asr_config": {"step_seconds": 1.5},
                "matcher_config": {},
            },
            "events": [
                {
                    "type": "asr_step",
                    "seq": 1,
                    "elapsed_sec": 2.0,
                    "playback": {
                        "spotify_progress_ms": 2000,
                        "estimated_progress_ms": 2000,
                        "duration_ms": 120000,
                        "is_playing": True,
                    },
                    "asr": {"text": lyrics[0]["original"]},
                },
                {
                    "type": "asr_step",
                    "seq": 2,
                    "elapsed_sec": 96.0,
                    "playback": {
                        "spotify_progress_ms": 96000,
                        "estimated_progress_ms": 96000,
                        "duration_ms": 120000,
                        "is_playing": True,
                    },
                    "asr": {"text": lyrics[19]["original"]},
                },
            ],
        }
        run = eval_matching.replay_trace(
            trace_data, eval_matching.parse_strategy_spec("beam_pos_prior")
        )
        self.assertEqual(run["summary"]["matches_p1"], 1)
        self.assertEqual(run["summary"]["matches_p2"], 0)
        self.assertEqual(run["summary"]["matches_p3"], 1)
        self.assertEqual(run["summary"]["lag_reanchors"], 1)
        self.assertEqual(run["summary"]["total_matches"], 2)

        agg = eval_matching.aggregate_summaries([run], "beam_pos_prior", "eval")
        self.assertEqual(agg["matches_p3"], 1)
        self.assertEqual(agg["lag_reanchors"], 1)
        self.assertIn("1+0+1", eval_matching.format_comparison_table([agg]))
        self.assertIn("2 (1+0+1)", eval_matching.format_comparison_markdown([agg]))


class TestPromptSanitizationAndStaleCutoff(unittest.TestCase):
    def test_sanitize_prompt_line_strips_brackets_pua_and_leetspeak(self) -> None:
        # Full-line parenthesized backing vocals keep inner text without brackets.
        self.assertEqual(
            sanitize_prompt_line("(子供みたいに戯れあってさ)"),
            "子供みたいに戯れあってさ",
        )
        # Inline / dangling brackets and Private Use Area chars are removed cleanly.
        inline_clean = sanitize_prompt_line("どこにいるの (ここにいるよ) 何をしているの (\ue000")
        self.assertNotIn("(", inline_clean)
        self.assertNotIn(")", inline_clean)
        self.assertNotIn("\ue000", inline_clean)
        self.assertIn("ここにいるよ", inline_clean)

        # Leetspeak / Greek / ideographic-zero tokens use <rt> reading when available.
        self.assertEqual(
            sanitize_prompt_line("get 1〇st iπ 31", "げっとろすといんみ"),
            "げっとろすといんみ",
        )
        self.assertEqual(
            sanitize_prompt_line("i luv u 6a6y", "あいらゔゆーべいびー"),
            "あいらゔゆーべいびー",
        )

        # Without reading fallback, unsafe tokens are stripped while preserving clean words.
        self.assertEqual(sanitize_prompt_line("i luv u 6a6y"), "i luv u")
        no_leet = sanitize_prompt_line("get 1〇st iπ 31")
        self.assertNotIn("〇", no_leet)
        self.assertNotIn("π", no_leet)
        self.assertIn("get", no_leet)

        # Valid English contractions and ordinals remain intact.
        self.assertEqual(
            sanitize_prompt_line("It's a 1st small world"),
            "It's a 1st small world",
        )

    def test_upcoming_prompt_cuts_off_when_stale_or_lagging_and_recovers_on_seek(self) -> None:
        now = [100.0]
        eng = LyricSyncEngine(
            emit_events=False,
            clock=lambda: now[0],
            prompt_stale_seconds=10.0,
            prompt_max_ratio_lag=0.15,
        )
        lyrics = [
            {
                "index": i,
                "original": (
                    "(子供みたいに戯れあってさ)"
                    if i == 1
                    else (
                        "get 1〇st iπ 31"
                        if i == 2
                        else f"歌詞ライン{i}番目のフレーズ"
                    )
                ),
                "normalized": (
                    "こどもみたいにじゃれあってさ"
                    if i == 1
                    else (
                        "げっとろすといんみ"
                        if i == 2
                        else f"かしらいん{i}ばんめのふれーず"
                    )
                ),
                "reading": (
                    "こどもみたいにじゃれあってさ"
                    if i == 1
                    else ("げっとろすといんみ" if i == 2 else f"かしらいん{i}ばんめのふれーず")
                ),
                "ruby_html": "",
                "stanza_break": False,
            }
            for i in range(20)
        ]
        eng.reset_with_lyrics(lyrics, track_meta={"song_id": "sp-prompt"})
        eng.apply_manual_jump(0)
        eng.update_playback_progress(1000, 100000, song_id="sp-prompt", is_playing=True)

        # Next line is index 1 (parenthesized) -> bracketless hint.
        self.assertEqual(eng.get_upcoming_prompt(), "子供みたいに戯れあってさ")
        # Next line index 2 (leetspeak) -> clean reading hint after matching line 1.
        eng.process_recognized_text("こどもみたいにじゃれあってさ")
        self.assertEqual(eng.get_current_index(), 1)
        self.assertEqual(eng.get_upcoming_prompt(), "げっとろすといんみ")

        # Stale after elapsed >= 10s since last match -> cuts off prompt to "".
        now[0] = 110.5
        self.assertEqual(eng.get_upcoming_prompt(), "")
        self.assertEqual(eng.get_asr_context()["initial_prompt"], "")

        # Fresh match restores prompt, then gradual playback_ratio lag > 0.15 cuts it off.
        now[0] = 111.0
        eng.process_recognized_text("げっとろすといんみ")
        self.assertEqual(eng.get_current_index(), 2)
        eng.update_playback_progress(15000, 100000, song_id="sp-prompt", is_playing=True)
        self.assertTrue(eng.get_upcoming_prompt())
        # Advance clock & playback gradually (no seek triggered) until ratio lag > 0.15.
        now[0] = 119.0
        eng.update_playback_progress(29000, 100000, song_id="sp-prompt", is_playing=True)
        self.assertFalse(eng._seek_reanchor_active)
        self.assertEqual(eng.get_upcoming_prompt(), "")

        # Active seek re-anchor overrides staleness/lag and supplies sanitized hint near playback ratio.
        now[0] = 120.0
        eng.update_playback_progress(75000, 100000, song_id="sp-prompt", is_playing=True)
        self.assertTrue(eng._seek_reanchor_active)
        seek_prompt = eng.get_upcoming_prompt()
        self.assertTrue(seek_prompt)
        self.assertNotIn("(", seek_prompt)


class TestMultiLineSpanSplitAndImmediateShortLines(unittest.TestCase):
    def test_multiline_span_splits_leading_line_and_retains_tail_for_short_end(self) -> None:
        now = [100.0]
        eng = LyricSyncEngine(
            emit_events=False,
            clock=lambda: now[0],
            alignment_mode="beam",
            retain_tail=True,
            position_prior_enabled=False,
        )
        lyrics = [
            _line(0, "愛してしまった思いを", "あいしてしまったおもいを"),
            _line(1, "全部", "ぜんぶ"),
            _line(2, "次の振り出しへ", "つぎのふりだしへ"),
            _line(3, "歩き出す風の向こう", "あるきだすかぜのむこう"),
        ]
        eng.reset_with_lyrics(lyrics)

        res1 = eng.process_recognized_text("しまった思いを全部")
        self.assertIsNotNone(res1)
        assert res1 is not None
        self.assertEqual(res1["matched_index"], 0)
        self.assertIn("ぜんぶ", eng._agent.asr_buffer)

        now[0] = 101.5
        res2 = eng.process_recognized_text("次の振り出しへ")
        self.assertIsNotNone(res2)
        assert res2 is not None
        self.assertEqual(res2["matched_index"], 1)

        now[0] = 103.0
        res3 = eng.process_recognized_text("歩き出す風の向こう")
        self.assertIsNotNone(res3)
        assert res3 is not None
        self.assertIn(res3["matched_index"], {2, 3})

    def test_fast_two_line_span_splits_and_advances_sequentially(self) -> None:
        now = [200.0]
        eng = LyricSyncEngine(
            emit_events=False,
            clock=lambda: now[0],
            alignment_mode="beam",
            retain_tail=True,
            position_prior_enabled=False,
        )
        lyrics = [
            _line(0, "今日も才能変わらず真ん中", "きょうもさいのうかわらずまんなか"),
            _line(1, "積み上げてく夜の風", "つみあげてくよるのかぜ"),
            _line(2, "誰にも止められない", "だれにもとめられない"),
        ]
        eng.reset_with_lyrics(lyrics)

        res1 = eng.process_recognized_text(
            "今日も才能変わらず真ん中積み上げてく夜の風"
        )
        self.assertIsNotNone(res1)
        assert res1 is not None
        self.assertEqual(res1["matched_index"], 0)
        self.assertTrue(eng._agent.asr_buffer)

        now[0] = 201.5
        res2 = eng.process_recognized_text("誰にも止められない")
        self.assertIsNotNone(res2)
        assert res2 is not None
        self.assertEqual(res2["matched_index"], 1)

    def test_immediate_next_short_line_allowance_and_jump_guard(self) -> None:
        now = [300.0]
        # 1. Immediate-next 3-kana line with 1-char dakuten difference ('ぐばい' vs 'くばい') advances.
        eng = LyricSyncEngine(
            emit_events=False,
            clock=lambda: now[0],
            alignment_mode="beam",
            short_line_guard=True,
            short_line_max_len=4,
            position_prior_enabled=False,
        )
        lyrics = [
            _line(0, "はじまりのあさ", "はじまりのあさ"),
            _line(1, "ぐばい", "ぐばい"),
            _line(2, "つぎのまちへ", "つぎのまちへ"),
        ]
        eng.reset_with_lyrics(lyrics)
        eng.apply_manual_jump(0)
        now[0] = 301.5
        res_3 = eng.process_recognized_text("くばい")
        self.assertIsNotNone(res_3)
        assert res_3 is not None
        self.assertEqual(res_3["matched_index"], 1)

        # 2. Immediate-next 2-kana line at buffer head advances, while delta >= 2 stays guarded.
        eng2 = LyricSyncEngine(
            emit_events=False,
            clock=lambda: now[0],
            alignment_mode="beam",
            short_line_guard=True,
            short_line_max_len=4,
            position_prior_enabled=False,
        )
        lyrics2 = [
            _line(0, "はじまりのあさ", "はじまりのあさ"),
            _line(1, "でも", "でも"),
            _line(2, "あるきだすよ", "あるきだすよ"),
        ]
        eng2.reset_with_lyrics(lyrics2)
        # At current_index=-1, L1 ('でも') is delta >= 2 (not immediate next) -> blocked.
        self.assertIsNone(eng2.process_recognized_text("でもまだ"))

        eng2.apply_manual_jump(0)
        now[0] = 303.0
        res_2 = eng2.process_recognized_text("でもまだ")
        self.assertIsNotNone(res_2)
        assert res_2 is not None
        self.assertEqual(res_2["matched_index"], 1)


class TestIssue36PhonologyAndDualMatchKey(unittest.TestCase):
    def test_vu_homophone_inflections_and_alnum_vocalizations(self) -> None:
        # ゔ -> ぶ normalization
        self.assertEqual(
            normalize_singing_phonology("あいらゔゆべいび"),
            normalize_singing_phonology("あいらぶゆべいび"),
        )
        # Single letters, slang, and 6a6y -> i luv u baby
        self.assertEqual(
            normalize_singing_phonology(
                english_to_hiragana_approx(normalize_japanese_numbers("i luv u 6a6y"))
            ),
            normalize_singing_phonology(
                english_to_hiragana_approx("i love you baby")
            ),
        )
        # Suffix inflection stemming (waits, where'll, feels, walked)
        self.assertEqual(english_to_hiragana_approx("waits"), "うぇいつ")
        self.assertEqual(english_to_hiragana_approx("where'll"), "うぇある")
        self.assertEqual(english_to_hiragana_approx("feels"), "ふぃーるず")
        self.assertEqual(english_to_hiragana_approx("walked"), "うぉーくと")
        # Alphanumeric tokens and hyphenated repeated vocalizations
        self.assertEqual(
            normalize_singing_phonology(
                normalize_match_text(
                    english_to_hiragana_approx(normalize_japanese_numbers("Co2"))
                )
            ),
            "しおつ",
        )
        self.assertEqual(
            normalize_singing_phonology(english_to_hiragana_approx("DA-DADADADA")),
            "だだだだだ",
        )

    def test_dual_match_key_matches_both_rt_reading_and_literal_pronunciation(
        self,
    ) -> None:
        lyrics = [
            {
                "index": 0,
                "original": "子供みたいに戯れあってさ",
                "reading": "こどもみたいにたわむれあってさ",
                "normalized": "こどもみたいにたわむれあってさ",
                "alt_normalized": "こどもみたいにじゃれあってさ",
                "ruby_html": "",
                "stanza_break": False,
            },
            {
                "index": 1,
                "original": "愛を歌う",
                "reading": "LOVEをうたう",
                "normalized": "loveをうたう",
                "alt_normalized": "あいをうたう",
                "ruby_html": "",
                "stanza_break": False,
            },
        ]

        for mode in ("beam", "line"):
            with self.subTest(mode=mode, path="rt"):
                eng_rt = LyricSyncEngine(
                    emit_events=False,
                    alignment_mode=mode,
                    position_prior_enabled=False,
                )
                eng_rt.reset_with_lyrics(lyrics)
                r0 = eng_rt.process_recognized_text("子供みたいに戯れあってさ")
                # Even if ASR hears literal 'じゃれあってさ' or <rt> 'たわむれあってさ'
                self.assertIsNotNone(r0)
                assert r0 is not None
                self.assertEqual(r0["matched_index"], 0)
                r1 = eng_rt.process_recognized_text("らぶをうたう")
                self.assertIsNotNone(r1)
                assert r1 is not None
                self.assertEqual(r1["matched_index"], 1)

            with self.subTest(mode=mode, path="literal"):
                eng_lit = LyricSyncEngine(
                    emit_events=False,
                    alignment_mode=mode,
                    position_prior_enabled=False,
                )
                eng_lit.reset_with_lyrics(lyrics)
                r0 = eng_lit.process_recognized_text("こどもみたいにじゃれあってさ")
                self.assertIsNotNone(r0)
                assert r0 is not None
                self.assertEqual(r0["matched_index"], 0)
                r1 = eng_lit.process_recognized_text("あいをうたう")
                self.assertIsNotNone(r1)
                assert r1 is not None
                self.assertEqual(r1["matched_index"], 1)


class TestIssue37HallucinationAndCorpusRescue(unittest.TestCase):
    def test_structured_credit_by_initial_and_outro_hallucinations(self) -> None:
        cleaned, removed = strip_unconditional_hallucinations("サブタイトル キョウ")
        self.assertEqual(cleaned, "")
        self.assertTrue(removed)

        cleaned_by, removed_by = strip_unconditional_hallucinations("by H.")
        self.assertEqual(cleaned_by, "")
        self.assertTrue(removed_by)

        # Normal English lyrics like "by heart" must not be stripped.
        cleaned_ok, removed_ok = strip_unconditional_hallucinations("learn it by heart")
        self.assertEqual(cleaned_ok, "learn it by heart")
        self.assertEqual(removed_ok, [])

        # Outro fillers are dropped when absent from corpus, kept when present.
        for noise in ("サブタイトル キョウ", "by H.", "エンディング", "エンディングエンディング", "次回予告"):
            res_drop = filter_asr_segments(
                [{"text": noise, "avg_logprob": -0.2, "no_speech_prob": 0.05, "compression_ratio": 1.0}],
                lyrics_corpus="夜空に咲く花火を見上げて",
            )
            self.assertEqual(res_drop["text"], "", msg=f"failed to drop {noise}")

        res_keep = filter_asr_segments(
            [{"text": "エンディング", "avg_logprob": -0.2, "no_speech_prob": 0.05, "compression_ratio": 1.0}],
            lyrics_corpus="エンディングまであと少し",
        )
        self.assertEqual(res_keep["text"], "エンディング")

    def test_corpus_aware_confidence_exemptions_rescue_true_lyrics_only(self) -> None:
        corpus = (
            "hu hu hu hu hu\n"
            "huhuhuhuhu\n"
            "恐れずに\nおそれずに\n"
            "詰まるまで\nつまるまで\n"
            "you're my special\nyouremyspecial\nゆあまいすぺしゃる\n"
            "ダンダダンダンダダンダンダダン\nだんだだんだんだだんだんだだん\n"
        )

        # 1. Scat / humming with high no_speech_prob but strong avg_logprob >= -0.50 -> rescued.
        scat_res = filter_asr_segments(
            [{"text": "HU HU HU HU HU", "avg_logprob": -0.31, "no_speech_prob": 0.92, "compression_ratio": 1.4}],
            lyrics_corpus=corpus,
        )
        self.assertEqual(scat_res["text"], "HU HU HU HU HU")

        # 2. Heavy-instrumental true lyrics with low_avg_logprob (-1.12) & nsp <= 0.30 -> rescued.
        for lyric in ("恐れずに", "詰まるまで", "You're my special"):
            res = filter_asr_segments(
                [{"text": lyric, "avg_logprob": -1.12, "no_speech_prob": 0.15, "compression_ratio": 1.1}],
                lyrics_corpus=corpus,
            )
            self.assertEqual(res["text"], lyric, msg=f"failed to rescue {lyric}")

        # Non-corpus gibberish with identical -1.12 logprob is still dropped.
        non_corpus_low = filter_asr_segments(
            [{"text": "関係ない雑音フレーズ", "avg_logprob": -1.12, "no_speech_prob": 0.15, "compression_ratio": 1.1}],
            lyrics_corpus=corpus,
        )
        self.assertEqual(non_corpus_low["text"], "")

        # 3. Repetitive chorus (>= 12 chars) with high compression_ratio (3.68) in corpus -> rescued; non-corpus dropped.
        chorus_res = filter_asr_segments(
            [{"text": "ダンダダンダンダダンダンダダン", "avg_logprob": -0.35, "no_speech_prob": 0.10, "compression_ratio": 3.68}],
            lyrics_corpus=corpus,
        )
        self.assertEqual(chorus_res["text"], "ダンダダンダンダダンダンダダン")

        non_corpus_cr = filter_asr_segments(
            [{"text": "らららららららららららららら", "avg_logprob": -0.35, "no_speech_prob": 0.10, "compression_ratio": 3.68}],
            lyrics_corpus=corpus,
        )
        self.assertEqual(non_corpus_cr["text"], "")


if __name__ == "__main__":
    unittest.main()
