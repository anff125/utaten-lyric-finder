"""Unit tests for UtaTen web scraper phonetic verification and partial fallback guardrails."""

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from utaten_finder.lyrics import web_scraper  # noqa: E402


def _make_utaten_html(artist: str, title: str, kana: str = "") -> str:
    kana_block = f'<span class="newLyricTitle__kana">読み：{kana}</span>' if kana else ""
    return f"""
    <html>
      <body>
        <h2 class="newLyricTitle__main">{title}<span class="newLyricTitle_afterTxt">歌詞</span></h2>
        {kana_block}
        <dl><dt class="newLyricWork__name">{artist}</dt></dl>
        <div class="lyricBody"><div class="hiragana">テスト歌詞</div></div>
      </body>
    </html>
    """


def _mock_response(html: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = html
    resp.content = html.encode("utf-8")
    resp.encoding = "utf-8"
    return resp


class TestWebScraperVerificationAndGuardrails(unittest.TestCase):
    def test_verify_utaten_page_matches_loanword_and_romaji_titles(self) -> None:
        cases = [
            (
                "sajou no hana",
                "gray",
                "sajou no hana",
                "グレイ",
                "ぐれい",
            ),
            (
                "Vaundy",
                "Kaiju no Hanauta - DOME TOUR 2026 ”SILENCE”",
                "Vaundy",
                "怪獣の花唄",
                "かいじゅうのはなうた",
            ),
            (
                "ヨルシカ",
                "DARMA GRAND PRIX",
                "ヨルシカ",
                "だるまグランプリ",
                "だるまぐらんぷり",
            ),
            (
                "Vaundy",
                "Jinsei wa mix nuts no kumiawase",
                "Vaundy",
                "人生はミックスナッツの組み合わせ",
                "じんせいはみっくすなっつのくみあわせ",
            ),
            (
                "Vaundy",
                "Kiseki",
                "Vaundy",
                "軌跡",
                "きせき",
            ),
        ]

        for target_artist, target_song, page_artist, page_title, page_kana in cases:
            with self.subTest(artist=target_artist, song=target_song):
                html = _make_utaten_html(page_artist, page_title, page_kana)
                with patch(
                    "utaten_finder.lyrics.web_scraper.requests.get",
                    return_value=_mock_response(html),
                ):
                    ok, got_artist, got_title = web_scraper.verify_utaten_page(
                        "https://utaten.com/lyric/jb12345678/",
                        target_artist,
                        target_song,
                    )
                self.assertTrue(ok)
                self.assertEqual(got_artist, page_artist)
                self.assertEqual(got_title, page_title)

    def test_is_plausible_partial_match_rejects_unrelated_or_cross_language_hits(
        self,
    ) -> None:
        rejected = [
            ("hue", "爛情歌", "全く別の歌手", "関係ない日本の歌", False),
            ("李浩瑋 Howard Lee", "天氣", "誰か", "天気予報", False),
            ("Vaundy", "Missing", "Vaundy", "忘れる前に", True),
            ("Vaundy", "kimagure", "Vaundy", "忘れる前に", True),
            ("hue", "在", "別のアーティスト", "存在しない曲", False),
        ]
        for t_artist, t_song, p_artist, p_song, artist_verified in rejected:
            with self.subTest(artist=t_artist, song=t_song):
                self.assertFalse(
                    web_scraper.is_plausible_partial_match(
                        t_artist,
                        t_song,
                        p_artist,
                        p_song,
                        artist_verified=artist_verified,
                    )
                )

        # Genuine close partial match with verified artist should still be allowed.
        self.assertTrue(
            web_scraper.is_plausible_partial_match(
                "Vaundy",
                "Audio 015",
                "Vaundy",
                "Audio 007",
                artist_verified=True,
            )
        )

    def test_search_utaten_rejects_unrelated_hits_with_not_found_instead_of_partial(
        self,
    ) -> None:
        unrelated_url = "https://utaten.com/lyric/mi25100128/"
        unrelated_html = _make_utaten_html("Vaundy", "忘れる前に", "わすれるまえに")

        ddgs_instance = MagicMock()
        ddgs_instance.text.return_value = [{"href": unrelated_url}]
        ddgs_cm = MagicMock()
        ddgs_cm.__enter__.return_value = ddgs_instance
        ddgs_cm.__exit__.return_value = False

        calls: list[tuple[str, str]] = []

        def _fake_get(url: str, **_kwargs):
            if url.startswith("https://utaten.com/search"):
                search_html = (
                    '<p class="searchResult__title">'
                    '<a href="/lyric/mi25100128/">忘れる前に</a>'
                    "</p>"
                )
                return _mock_response(search_html)
            return _mock_response(unrelated_html)

        for artist, song in (
            ("Vaundy", "Missing"),
            ("hue", "爛情歌"),
            ("李浩瑋 Howard Lee", "天氣"),
        ):
            calls.clear()
            with (
                patch("utaten_finder.lyrics.web_scraper.requests.get", side_effect=_fake_get),
                patch("utaten_finder.lyrics.web_scraper.DDGS", return_value=ddgs_cm),
            ):
                web_scraper.search_utaten(
                    artist, song, lambda url, status: calls.append((url, status))
                )
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "not_found")
            self.assertIn("google.com/search", calls[0][0])


if __name__ == "__main__":
    unittest.main()
