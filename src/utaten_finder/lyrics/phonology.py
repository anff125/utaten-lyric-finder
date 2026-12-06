"""Japanese singing phonological normalization, weighted edit distance, and continuous timeline alignment."""

from dataclasses import dataclass
import re
from typing import Any

from rapidfuzz import fuzz

_EXTRA_PUNCT_RE = re.compile(r"[・･（）()\[\]【】\"'“”‘’♪♫☆★○◯]")
_SMALL_VOWEL_MAP = str.maketrans("ぁぃぅぇぉ", "あいうえお")
_HOMOPHONE_MAP = str.maketrans("をぢづゐゑゔ", "おじずいえぶ")
_PARTICLE_MAP = str.maketrans("はへ", "わえ")
_FULLWIDTH_DIGITS_MAP = str.maketrans("０１２３４５６７８９", "0123456789")
_FULLWIDTH_ASCII_LOWER_MAP = str.maketrans(
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz",
)

_DIGIT_READINGS: dict[str, str] = {
    "0": "ぜろ",
    "1": "いち",
    "2": "に",
    "3": "さん",
    "4": "よん",
    "5": "ご",
    "6": "ろく",
    "7": "なな",
    "8": "はち",
    "9": "きゅう",
}
_TSU_COUNTER_MAP: dict[str, str] = {
    "1": "ひとつ",
    "2": "ふたつ",
    "3": "みっつ",
    "4": "よっつ",
    "5": "いつつ",
    "6": "むっつ",
    "7": "ななつ",
    "8": "やっつ",
    "9": "ここのつ",
}
_THOUSANDS_READINGS: dict[int, str] = {
    1: "せん",
    2: "にせん",
    3: "さんぜん",
    4: "よんせん",
    5: "ごせん",
    6: "ろくせん",
    7: "ななせん",
    8: "はっせん",
    9: "きゅうせん",
}
_HUNDREDS_READINGS: dict[int, str] = {
    1: "ひゃく",
    2: "にひゃく",
    3: "さんびゃく",
    4: "よんひゃく",
    5: "ごひゃく",
    6: "ろっぴゃく",
    7: "ななひゃく",
    8: "はっぴゃく",
    9: "きゅうひゃく",
}
_TENS_READINGS: dict[int, str] = {
    1: "じゅう",
    2: "にじゅう",
    3: "さんじゅう",
    4: "よんじゅう",
    5: "ごじゅう",
    6: "ろくじゅう",
    7: "ななじゅう",
    8: "はちじゅう",
    9: "きゅうじゅう",
}
_ONES_READINGS: dict[int, str] = {
    1: "いち",
    2: "に",
    3: "さん",
    4: "よん",
    5: "ご",
    6: "ろく",
    7: "なな",
    8: "はち",
    9: "きゅう",
}

_LATIN_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*", re.IGNORECASE)
_TEMP_CELSIUS_RE = re.compile(r"(\d+)℃")
_COUNTER_1_NIN_RE = re.compile(r"(?<!\d)1(?:人|にん|ひと)")
_COUNTER_2_NIN_RE = re.compile(r"(?<!\d)2(?:人|にん|ひと)")
_COUNTER_TSU_RE = re.compile(r"(?<!\d)([1-9])つ")
_COUNTER_4_JI_RE = re.compile(r"(?<!\d)4(?:時|じ)")
_COUNTER_7_JI_RE = re.compile(r"(?<!\d)7(?:時|じ)")
_COUNTER_9_JI_RE = re.compile(r"(?<!\d)9(?:時|じ)")
_COUNTER_1_KAI_RE = re.compile(r"(?<!\d)1(?:回|かい)")
_COUNTER_1_KAGETSU_RE = re.compile(r"(?<!\d)1(?:ヶ月|か月|ヵ月|ケ月|かげつ)")
_DIGIT_RUN_RE = re.compile(r"(?<![A-Za-z])[0-9]+(?![A-Za-z])")


def _read_under_10000(value: int) -> str:
    parts: list[str] = []
    q = value // 1000
    h = (value % 1000) // 100
    t = (value % 100) // 10
    o = value % 10
    if q:
        parts.append(_THOUSANDS_READINGS[q])
    if h:
        parts.append(_HUNDREDS_READINGS[h])
    if t:
        parts.append(_TENS_READINGS[t])
    if o:
        parts.append(_ONES_READINGS[o])
    return "".join(parts)


def _digits_to_japanese_hiragana(digits: str) -> str:
    if not digits:
        return ""
    if digits == "0":
        return "ぜろ"
    if len(digits) > 1 and digits.startswith("0"):
        return "".join(_DIGIT_READINGS[ch] for ch in digits)
    value = int(digits)
    if value == 0:
        return "ぜろ"
    if (len(digits) >= 5 and value % 100 != 0) or value > 99999999:
        return "".join(_DIGIT_READINGS[ch] for ch in digits)
    if value < 10000:
        return _read_under_10000(value)
    man = value // 10000
    rem = value % 10000
    return f"{_read_under_10000(man)}まん{_read_under_10000(rem) if rem else ''}"


def normalize_japanese_numbers(text: str) -> str:
    """Normalize fullwidth digits and common Japanese numeric/counter readings to hiragana."""
    if not text:
        return ""
    s = text.translate(_FULLWIDTH_DIGITS_MAP)
    if not _DIGIT_RUN_RE.search(s):
        return s
    s = _TEMP_CELSIUS_RE.sub(r"\1ど", s)
    s = _COUNTER_1_NIN_RE.sub("ひとり", s)
    s = _COUNTER_2_NIN_RE.sub("ふたり", s)
    s = _COUNTER_TSU_RE.sub(lambda m: _TSU_COUNTER_MAP[m.group(1)], s)
    s = _COUNTER_4_JI_RE.sub("よじ", s)
    s = _COUNTER_7_JI_RE.sub("しちじ", s)
    s = _COUNTER_9_JI_RE.sub("くじ", s)
    s = _COUNTER_1_KAI_RE.sub("いっかい", s)
    s = _COUNTER_1_KAGETSU_RE.sub("いっかげつ", s)
    return _DIGIT_RUN_RE.sub(lambda m: _digits_to_japanese_hiragana(m.group(0)), s)


# Short scat / vocalization tokens kept as-is to avoid collapsing or shrinking below short-line guards.
_VOCALIZATION_PASSTHROUGH: frozenset[str] = frozenset(
    {
        "ah",
        "oh",
        "uh",
        "hu",
        "ya",
        "da",
        "la",
        "du",
        "lu",
        "tu",
        "sa",
        "ha",
        "di",
        "wo",
        "de",
    }
)

# Compact lexicon of high-frequency English words/contractions in J-pop/rap lyrics.
_EN_LEXICON: dict[str, str] = {
    "a": "あ",
    "again": "あげいん",
    "alive": "あらいぶ",
    "all": "おーる",
    "alone": "あろーん",
    "alright": "おーるらいと",
    "always": "おーるうぇいず",
    "am": "あむ",
    "an": "あん",
    "and": "あんど",
    "another": "あなざー",
    "anything": "えにしんぐ",
    "are": "あー",
    "around": "あらうんど",
    "as": "あず",
    "at": "あっと",
    "away": "あうぇい",
    "ay": "えい",
    "baby": "べいびー",
    "back": "ばっく",
    "bad": "ばっど",
    "bang": "ばん",
    "be": "びー",
    "beat": "びーと",
    "beautiful": "びゅーてぃふる",
    "bedroom": "べっどるーむ",
    "believe": "びりーぶ",
    "best": "べすと",
    "big": "びっぐ",
    "black": "ぶらっく",
    "blah": "ぶら",
    "blue": "ぶるー",
    "boy": "ぼーい",
    "break": "ぶれいく",
    "bring": "ぶりんぐ",
    "but": "ばっと",
    "by": "ばい",
    "bye": "ばい",
    "c": "しー",
    "can": "きゃん",
    "can't": "きゃんと",
    "cant": "きゃんと",
    "cause": "こーず",
    "chainsaw": "ちぇーんそー",
    "change": "ちぇんじ",
    "chupacabra": "ちゅぱかぶら",
    "close": "くろーず",
    "cold": "こーるど",
    "come": "かむ",
    "could": "くっど",
    "cos": "かーず",
    "crazy": "くれいじー",
    "cuz": "かーず",
    "cry": "くらい",
    "dance": "だんす",
    "dancing": "だんしんぐ",
    "dark": "だーく",
    "day": "でい",
    "daylight": "でいらいと",
    "dead": "でっど",
    "deep": "でぃーぷ",
    "die": "だい",
    "do": "どぅ",
    "don't": "どんと",
    "dont": "どんと",
    "down": "だうん",
    "dracula": "どらきゅら",
    "dream": "どりーむ",
    "em": "えむ",
    "end": "えんど",
    "even": "いーぶん",
    "ever": "えばー",
    "every": "えぶり",
    "everybody": "えぶりばでぃ",
    "everything": "えぶりしんぐ",
    "everytime": "えぶりたいむ",
    "eye": "あい",
    "eyes": "あいず",
    "face": "ふぇいす",
    "fake": "ふぇいく",
    "fall": "ふぉーる",
    "fallin": "ふぉーりん",
    "falling": "ふぉーりんぐ",
    "fast": "ふぁすと",
    "feel": "ふぃーる",
    "feeling": "ふぃーりんぐ",
    "feels": "ふぃーるず",
    "find": "ふぁいんど",
    "fine": "ふぁいん",
    "fire": "ふぁいあ",
    "five": "ふぁいぶ",
    "flash": "ふらっしゅ",
    "fly": "ふらい",
    "for": "ふぉー",
    "forever": "ふぉーえばー",
    "forget": "ふぉーげっと",
    "four": "ふぉー",
    "free": "ふりー",
    "from": "ふろむ",
    "get": "げっと",
    "girl": "がーる",
    "give": "ぎぶ",
    "go": "ごー",
    "going": "ごーいんぐ",
    "gonna": "ごな",
    "good": "ぐっど",
    "goodbye": "ぐっばい",
    "goodnight": "ぐっどないと",
    "got": "ごっと",
    "gotta": "ごった",
    "haha": "はは",
    "hand": "はんど",
    "hands": "はんず",
    "happy": "はっぴー",
    "hard": "はーど",
    "hate": "へいと",
    "have": "はぶ",
    "he": "ひー",
    "he'll": "ひーる",
    "heart": "はーと",
    "hello": "はろー",
    "here": "ひあ",
    "hey": "へい",
    "high": "はい",
    "hold": "ほーるど",
    "home": "ほーむ",
    "hope": "ほーぷ",
    "hot": "ほっと",
    "how": "はう",
    "huh": "はっ",
    "i": "あい",
    "i'd": "あいど",
    "i'll": "あいる",
    "i'm": "あいむ",
    "i've": "あいぶ",
    "ill": "あいる",
    "im": "あいむ",
    "in": "いん",
    "into": "いんとぅ",
    "intro": "いんとろ",
    "is": "いず",
    "it": "いっと",
    "it'll": "いとる",
    "it's": "いっつ",
    "its": "いっつ",
    "just": "じゃすと",
    "keep": "きーぷ",
    "kill": "きる",
    "know": "のー",
    "left": "れふと",
    "let": "れっと",
    "let's": "れっつ",
    "lets": "れっつ",
    "life": "らいふ",
    "light": "らいと",
    "like": "らいく",
    "little": "りとる",
    "live": "りぶ",
    "lonely": "ろんりー",
    "long": "ろんぐ",
    "look": "るっく",
    "lost": "ろすと",
    "love": "らぶ",
    "luv": "らぶ",
    "lyrical": "りりかる",
    "make": "めいく",
    "man": "まん",
    "many": "めにー",
    "massacre": "まさかー",
    "me": "みー",
    "midnight": "みっどないと",
    "mind": "まいんど",
    "mirage": "みらーじゅ",
    "miss": "みす",
    "moon": "むーん",
    "more": "もあ",
    "morning": "もーにんぐ",
    "move": "むーぶ",
    "much": "まっち",
    "music": "みゅーじっく",
    "my": "まい",
    "myself": "まいせるふ",
    "need": "にーど",
    "never": "ねばー",
    "new": "にゅー",
    "night": "ないと",
    "no": "のー",
    "nobody": "のーばでぃ",
    "not": "のっと",
    "nothing": "なっしんぐ",
    "now": "なう",
    "of": "おぶ",
    "ok": "おーけー",
    "okay": "おーけー",
    "old": "おーるど",
    "on": "おん",
    "one": "わん",
    "only": "おんりー",
    "open": "おーぷん",
    "or": "おあ",
    "out": "あうと",
    "over": "おーばー",
    "pain": "ぺいん",
    "party": "ぱーてぃー",
    "people": "ぴーぷる",
    "play": "ぷれい",
    "please": "ぷりーず",
    "rain": "れいん",
    "ready": "れでぃ",
    "real": "りある",
    "really": "りありー",
    "red": "れっど",
    "remember": "りめんばー",
    "right": "らいと",
    "r": "あー",
    "run": "らん",
    "sad": "さっど",
    "said": "せっど",
    "say": "せい",
    "see": "しー",
    "she": "しー",
    "she'll": "しーる",
    "shining": "しゃいにんぐ",
    "shit": "しっと",
    "should": "しゅっど",
    "shut": "しゃっと",
    "sick": "しっく",
    "singin": "しんぎん",
    "sky": "すかい",
    "sleep": "すりーぷ",
    "slow": "すろー",
    "small": "すもーる",
    "smile": "すまいる",
    "so": "そー",
    "some": "さむ",
    "someone": "さむわん",
    "something": "さむしんぐ",
    "sometime": "さむたいむ",
    "sometimes": "さむたいむず",
    "song": "そんぐ",
    "sorry": "そーりー",
    "sorrow": "そろー",
    "sorrows": "そろーず",
    "special": "すぺしゃる",
    "specialz": "すぺしゃるず",
    "star": "すたー",
    "stars": "すたーず",
    "start": "すたーと",
    "state": "すていと",
    "stay": "すてい",
    "step": "すてっぷ",
    "still": "すてぃる",
    "stop": "すとっぷ",
    "strong": "すとろんぐ",
    "sun": "さん",
    "sweet": "すいーと",
    "take": "ていく",
    "tears": "てぃあーず",
    "thank": "さんく",
    "thanks": "さんくす",
    "that": "ざっと",
    "that's": "ざっつ",
    "thats": "ざっつ",
    "the": "ざ",
    "there": "ぜあ",
    "they": "ぜい",
    "they'll": "ぜいる",
    "they've": "ぜいぶ",
    "thing": "しんぐ",
    "think": "しんく",
    "this": "でぃす",
    "three": "すりー",
    "time": "たいむ",
    "to": "とぅ",
    "today": "とぅでい",
    "together": "とぅげざー",
    "tomorrow": "とぅもろー",
    "tonight": "とぅないと",
    "too": "とぅー",
    "top": "とっぷ",
    "true": "とぅるー",
    "try": "とらい",
    "turn": "たーん",
    "two": "とぅー",
    "u": "ゆー",
    "under": "あんだー",
    "until": "あんてぃる",
    "up": "あっぷ",
    "very": "べりー",
    "wait": "うぇいと",
    "wake": "うぇいく",
    "walk": "うぉーく",
    "wanna": "わな",
    "want": "うぉんと",
    "warning": "うぉーにんぐ",
    "way": "うぇい",
    "we": "うぃー",
    "we'll": "うぃーる",
    "we're": "うぃあ",
    "we've": "うぃーぶ",
    "were": "うぃあ",
    "what": "ほわっと",
    "what's": "ほわっつ",
    "whats": "ほわっつ",
    "when": "ほえん",
    "where": "ほえあ",
    "where'll": "うぇある",
    "white": "ほわいと",
    "who": "ふー",
    "why": "ほわい",
    "wind": "うぃんど",
    "with": "うぃず",
    "won't": "うぉんと",
    "wont": "うぉんと",
    "wonderland": "わんだーらんど",
    "world": "わーるど",
    "would": "うっど",
    "wow": "わお",
    "wrong": "ろんぐ",
    "yeah": "いえー",
    "yes": "いえす",
    "you": "ゆー",
    "you'd": "ゆーど",
    "you're": "ゆあ",
    "you've": "ゆーぶ",
    "your": "ゆあ",
    "youre": "ゆあ",
    "yourself": "ゆあせるふ",
    "yummy": "やみー",
    "zero": "ぜろ",
}

_ROMAJI_SYLLABLES: dict[str, str] = {
    "kya": "きゃ", "kyu": "きゅ", "kyo": "きょ",
    "gya": "ぎゃ", "gyu": "ぎゅ", "gyo": "ぎょ",
    "sha": "しゃ", "shi": "し", "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    "sya": "しゃ", "syu": "しゅ", "syo": "しょ",
    "cha": "ちゃ", "chi": "ち", "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "tya": "ちゃ", "tyu": "ちゅ", "tyo": "ちょ",
    "tsu": "つ",
    "nya": "にゃ", "nyu": "にゅ", "nyo": "にょ",
    "hya": "ひゃ", "hyu": "ひゅ", "hyo": "ひょ",
    "bya": "びゃ", "byu": "びゅ", "byo": "びょ",
    "pya": "ぴゃ", "pyu": "ぴゅ", "pyo": "ぴょ",
    "mya": "みゃ", "myu": "みゅ", "myo": "みょ",
    "rya": "りゃ", "ryu": "りゅ", "ryo": "りょ",
    "jya": "じゃ", "jyu": "じゅ", "jyo": "じょ",
    "dya": "ぢゃ", "dyu": "ぢゅ", "dyo": "ぢょ",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "za": "ざ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "ja": "じゃ", "ji": "じ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    "ta": "た", "ti": "てぃ", "tu": "とぅ", "te": "て", "to": "と",
    "da": "だ", "di": "でぃ", "du": "どぅ", "de": "で", "do": "ど",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "hu": "ふ", "fu": "ふ", "he": "へ", "ho": "ほ",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wi": "うぃ", "we": "うぇ", "wo": "を",
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
}
_ROMAJI_GEMINATE = frozenset("kstpgzbcdjfh")


def _romaji_to_hiragana(token: str) -> str | None:
    """Convert strict Japanese Romaji token to hiragana, or return None if invalid."""
    if not token or "'" in token:
        return None
    out: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        matched = False
        for width in (3, 2, 1):
            if i + width <= n:
                chunk = token[i : i + width]
                kana = _ROMAJI_SYLLABLES.get(chunk)
                if kana is not None:
                    out.append(kana)
                    i += width
                    matched = True
                    break
        if matched:
            continue
        ch = token[i]
        if ch == "n":
            out.append("ん")
            i += 1
            continue
        if (
            i + 1 < n
            and ch == token[i + 1]
            and ch in _ROMAJI_GEMINATE
        ):
            out.append("っ")
            i += 1
            continue
        return None
    return "".join(out)


def _segment_lexicon_exact(token: str) -> str | None:
    """Split a concatenated Latin token into >= 2 exact _EN_LEXICON entries via DP."""
    n = len(token)
    if n < 4:
        return None
    # dp[i] = (piece_count, parts_list) for prefix token[:i]
    dp: list[tuple[int, list[str]] | None] = [None] * (n + 1)
    dp[0] = (0, [])
    for i in range(n):
        cur = dp[i]
        if cur is None:
            continue
        cnt, parts = cur
        for j in range(i + 1, n + 1):
            sub = token[i:j]
            kana = _EN_LEXICON.get(sub)
            if kana is None:
                continue
            cand_cnt = cnt + 1
            prev_best = dp[j]
            if prev_best is None or cand_cnt < prev_best[0]:
                dp[j] = (cand_cnt, parts + [kana])
    res = dp[n]
    if res is not None and res[0] >= 2:
        return "".join(res[1])
    return None


_EN_ONSET_MAP: dict[str, dict[str, str]] = {
    "k": {"a": "か", "e": "け", "i": "き", "o": "こ", "u": "く"},
    "g": {"a": "が", "e": "げ", "i": "ぎ", "o": "ご", "u": "ぐ"},
    "s": {"a": "さ", "e": "せ", "i": "し", "o": "そ", "u": "す"},
    "z": {"a": "ざ", "e": "ぜ", "i": "じ", "o": "ぞ", "u": "ず"},
    "t": {"a": "た", "e": "て", "i": "てぃ", "o": "と", "u": "とぅ"},
    "d": {"a": "だ", "e": "で", "i": "でぃ", "o": "ど", "u": "どぅ"},
    "n": {"a": "な", "e": "ね", "i": "に", "o": "の", "u": "ぬ"},
    "h": {"a": "は", "e": "へ", "i": "ひ", "o": "ほ", "u": "ふ"},
    "b": {"a": "ば", "e": "べ", "i": "び", "o": "ぼ", "u": "ぶ"},
    "p": {"a": "ぱ", "e": "ぺ", "i": "ぴ", "o": "ぽ", "u": "ぷ"},
    "m": {"a": "ま", "e": "め", "i": "み", "o": "も", "u": "む"},
    "r": {"a": "ら", "e": "れ", "i": "り", "o": "ろ", "u": "る"},
    "l": {"a": "ら", "e": "れ", "i": "り", "o": "ろ", "u": "る"},
    "v": {"a": "ば", "e": "べ", "i": "び", "o": "ぼ", "u": "ぶ"},
    "f": {"a": "ふぁ", "e": "ふぇ", "i": "ふぃ", "o": "ふぉ", "u": "ふ"},
    "w": {"a": "わ", "e": "うぇ", "i": "うぃ", "o": "うぉ", "u": "う"},
    "y": {"a": "や", "e": "いぇ", "i": "い", "o": "よ", "u": "ゆ"},
    "j": {"a": "じゃ", "e": "じぇ", "i": "じ", "o": "じょ", "u": "じゅ"},
    "sh": {"a": "しゃ", "e": "しぇ", "i": "し", "o": "しょ", "u": "しゅ"},
    "ch": {"a": "ちゃ", "e": "ちぇ", "i": "ち", "o": "ちょ", "u": "ちゅ"},
    "th": {"a": "さ", "e": "せ", "i": "し", "o": "そ", "u": "す"},
    "ph": {"a": "ふぁ", "e": "ふぇ", "i": "ふぃ", "o": "ふぉ", "u": "ふ"},
    "qu": {"a": "くぁ", "e": "くぇ", "i": "くぃ", "o": "くぉ", "u": "く"},
}
_EN_CODA_MAP: dict[str, str] = {
    "k": "く", "g": "ぐ", "s": "す", "z": "ず", "t": "と", "d": "ど",
    "n": "ん", "m": "む", "h": "", "b": "ぶ", "p": "ぷ", "r": "ー",
    "l": "る", "v": "ぶ", "f": "ふ", "w": "う", "y": "い", "j": "じ",
    "c": "く", "q": "く", "x": "っくす",
    "sh": "っしゅ", "ch": "っち", "th": "す", "ph": "ふ", "ck": "っく",
    "ng": "んぐ",
}
_EN_VOWEL_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("oo", "うー"), ("ee", "いー"), ("ea", "いー"), ("ai", "えい"),
    ("ay", "えい"), ("ei", "えい"), ("ey", "えい"), ("ou", "あう"),
    ("ow", "あう"), ("au", "おー"), ("aw", "おー"), ("oi", "おい"),
    ("oy", "おい"), ("oa", "おー"), ("ie", "いー"),
)
_EN_SINGLE_VOWEL: dict[str, str] = {"a": "あ", "e": "え", "i": "い", "o": "お", "u": "あ"}


def _en_grapheme_to_hiragana(token: str) -> str:
    """Heuristic grapheme-to-hiragana fallback for unknown English words."""
    s = token.replace("'", "")
    if not s:
        return ""
    if s.startswith("kn") and len(s) > 2:
        s = s[1:]
    elif s.startswith("wr") and len(s) > 2:
        s = s[1:]

    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("tion", i) or s.startswith("sion", i):
            out.append("しょん")
            i += 4
            continue
        if s.startswith("ture", i):
            out.append("ちゃー")
            i += 4
            continue
        if s.startswith("igh", i):
            out.append("あい")
            i += 3
            continue

        # Vowel digraphs at current position
        matched_vd = False
        for vd, vkana in _EN_VOWEL_DIGRAPHS:
            if s.startswith(vd, i):
                out.append(vkana)
                i += len(vd)
                matched_vd = True
                break
        if matched_vd:
            continue

        ch = s[i]
        # Silent trailing 'e' after consonant if there was already a vowel
        if ch == "e" and i == n - 1 and len(s) > 2 and s[i - 1] not in "aeiouy":
            i += 1
            continue

        if ch in _EN_SINGLE_VOWEL:
            # Simple magic-e check: V + C + e at word end
            if (
                i + 2 == n - 1
                and s[i + 1] not in "aeiouy"
                and s[i + 2] == "e"
            ):
                magic = {"a": "えい", "e": "いー", "i": "あい", "o": "おう", "u": "ゆー"}
                out.append(magic[ch])
                i += 1
                continue
            out.append(_EN_SINGLE_VOWEL[ch])
            i += 1
            continue

        # Consonant onset (digraph or single)
        if i + 1 < n and s[i : i + 2] in ("sh", "ch", "th", "ph", "qu", "ck", "ng"):
            cons = s[i : i + 2]
            c_len = 2
        elif i + 1 < n and s[i : i + 2] == "wh":
            cons = "w"
            c_len = 2
        else:
            cons = ch
            c_len = 1
            if cons == "c":
                nxt = s[i + 1] if i + 1 < n else ""
                cons = "s" if nxt in "eiy" else "k"
            elif cons == "g":
                nxt = s[i + 1] if i + 1 < n else ""
                cons = "j" if nxt in "eiy" else "g"

        # Skip duplicate consonant (e.g. tt, pp, ll)
        if c_len == 1 and i + 1 < n and s[i + 1] == ch and ch not in "aeiou":
            if ch in "ktpgb":
                out.append("っ")
            i += 1
            continue

        nxt_pos = i + c_len
        if nxt_pos < n and s[nxt_pos] in "aeiou" and cons in _EN_ONSET_MAP:
            vow = s[nxt_pos]
            # Check magic-e on following vowel
            if (
                nxt_pos + 2 == n - 1
                and s[nxt_pos + 1] not in "aeiouy"
                and s[nxt_pos + 2] == "e"
                and vow in ("a", "i", "o")
            ):
                base_k = _EN_ONSET_MAP[cons][vow]
                if vow == "a":
                    out.append(_EN_ONSET_MAP[cons]["e"] + "い")
                elif vow == "i":
                    out.append(_EN_ONSET_MAP[cons]["a"] + "い")
                else:
                    out.append(base_k + "う")
                i = nxt_pos + 1
                continue
            # Check vowel digraph after onset
            vd_after = False
            for vd, vkana in _EN_VOWEL_DIGRAPHS:
                if s.startswith(vd, nxt_pos):
                    lead = vkana[0]
                    vmap = {"あ": "a", "い": "i", "う": "u", "え": "e", "お": "o"}
                    mapped = _EN_ONSET_MAP[cons].get(vmap.get(lead, "a"))
                    out.append((mapped or _EN_ONSET_MAP[cons]["a"]) + vkana[1:])
                    i = nxt_pos + len(vd)
                    vd_after = True
                    break
            if vd_after:
                continue

            # Closed syllable 'u' -> 'a' vowel sound (e.g. but -> ばっと, run -> らん)
            eff_vow = (
                "a"
                if (
                    vow == "u"
                    and nxt_pos + 1 < n
                    and s[nxt_pos + 1] not in "aeiouyr"
                )
                else vow
            )
            out.append(_EN_ONSET_MAP[cons][eff_vow])
            i = nxt_pos + 1
            continue

        if nxt_pos < n and s[nxt_pos] == "y" and cons in _EN_ONSET_MAP:
            out.append(_EN_ONSET_MAP[cons]["i"] + ("ー" if nxt_pos == n - 1 else ""))
            i = nxt_pos + 1
            continue

        out.append(_EN_CODA_MAP.get(cons, ""))
        i += c_len

    return "".join(out)


_EN_ALNUM_MAP: dict[str, str] = {
    "co2": "しーおーつー",
    "mp3": "えむぴーすりー",
    "2d": "つーでぃー",
    "3d": "すりーでぃー",
    "6a6y": "べいびー",
}
_EN_ALNUM_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in _EN_ALNUM_MAP) + r")\b",
    re.IGNORECASE,
)
_HYPHEN_VOCAL_RE = re.compile(r"(?i)\b([a-z]{2})-(\1{2,})\b")


def _lookup_inflected_lexicon(token: str) -> str | None:
    if not token or len(token) < 4:
        return None
    for suffix, kana_suffix in (
        ("'ll", "る"),
        ("'ve", "ぶ"),
        ("'d", "ど"),
    ):
        if token.endswith(suffix):
            stem = token[: -len(suffix)]
            base = _EN_LEXICON.get(stem)
            if base is not None:
                return f"{base}{kana_suffix}"

    if token.endswith("'s"):
        stem = token[:-2]
        base = _EN_LEXICON.get(stem)
        if base is not None and stem:
            if base.endswith("と"):
                return f"{base[:-1]}つ"
            if stem[-1] in "pkf":
                return f"{base}す"
            return f"{base}ず"

    clean = token.replace("'", "")
    if len(clean) < 4:
        return None

    if clean.endswith("ies") and len(clean) >= 5:
        base = _EN_LEXICON.get(clean[:-3] + "y")
        if base is not None:
            return f"{base}ず"

    if clean.endswith("es"):
        for stem in (clean[:-2], clean[:-1]):
            base = _EN_LEXICON.get(stem)
            if base is not None:
                return f"{base}ず"

    if clean.endswith("s") and not clean.endswith("ss"):
        stem = clean[:-1]
        base = _EN_LEXICON.get(stem)
        if base is not None and stem:
            if base.endswith("と"):
                return f"{base[:-1]}つ"
            if base.endswith("ど"):
                return f"{base[:-1]}ず"
            if stem[-1] in "pkf":
                return f"{base}す"
            return f"{base}ず"

    if clean.endswith("ing") and len(clean) >= 5:
        cand_stems = [clean[:-3], clean[:-3] + "e"]
        if len(clean) >= 6 and clean[-4] == clean[-5]:
            cand_stems.append(clean[:-4])
        for stem in cand_stems:
            base = _EN_LEXICON.get(stem)
            if base is not None:
                return f"{base}いんぐ"

    if clean.endswith("ed"):
        cand_stems = [clean[:-2], clean[:-1]]
        if clean.endswith("ied") and len(clean) >= 5:
            cand_stems.append(clean[:-3] + "y")
        if len(clean) >= 5 and clean[-3] == clean[-4]:
            cand_stems.append(clean[:-3])
        for stem in cand_stems:
            base = _EN_LEXICON.get(stem)
            if base is not None and stem:
                suffix = "と" if stem[-1] in "pkfs" else "ど"
                return f"{base}{suffix}"

    return None


def _convert_latin_token_to_hiragana(token: str) -> str:
    if not token:
        return ""
    if token in _VOCALIZATION_PASSTHROUGH:
        return token
    direct = _EN_LEXICON.get(token)
    if direct is not None:
        return direct
    no_apos = token.replace("'", "")
    if no_apos != token:
        direct_no_apos = _EN_LEXICON.get(no_apos)
        if direct_no_apos is not None:
            return direct_no_apos

    inflected = _lookup_inflected_lexicon(token)
    if inflected is not None:
        return inflected

    romaji = _romaji_to_hiragana(token)
    if romaji is not None:
        return romaji

    segmented = _segment_lexicon_exact(no_apos)
    if segmented is not None:
        return segmented

    return _en_grapheme_to_hiragana(token)


def english_to_hiragana_approx(text: str) -> str:
    """Convert English/Romaji Latin tokens into approximate hiragana for mixed-language matching."""
    if not text:
        return ""
    s = text.translate(_FULLWIDTH_ASCII_LOWER_MAP).replace("’", "'")
    s = _EN_ALNUM_RE.sub(lambda m: _EN_ALNUM_MAP[m.group(0).lower()], s)
    s = _HYPHEN_VOCAL_RE.sub(
        lambda m: _romaji_to_hiragana(m.group(1).lower() + m.group(2).lower())
        or m.group(0),
        s,
    )
    if not _LATIN_TOKEN_RE.search(s):
        return s
    return _LATIN_TOKEN_RE.sub(
        lambda m: _convert_latin_token_to_hiragana(m.group(0).lower()), s
    )


DAKUTEN_BASE_MAP: dict[str, str] = dict(
    zip(
        "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゔ",
        "かきくけこさしすせそたちつてとはひふへほはひふへほう",
    )
)
_DAKUTEN_TRANSLATION = str.maketrans(DAKUTEN_BASE_MAP)

_A_COL = frozenset("あかさたなはまやらわがざだばぱゃ")
_I_COL = frozenset("いきしちにひみりぎじぢびぴ")
_U_COL = frozenset("うくすつぬふむゆるぐずづぶぷゅゔ")
_E_COL = frozenset("えけせてねへめれげぜでべぺ")
_O_COL = frozenset("おこそとのほもよろをごぞどぼぽょ")


def collapse_japanese_long_vowels(text: str, *, include_ei: bool = False) -> str:
    """Collapse consecutive same-row vowel elongations (e.g. おう/おお -> お)."""
    if not text:
        return ""
    out = [text[0]]
    for ch in text[1:]:
        prev = out[-1]
        if ch == "あ" and prev in _A_COL:
            continue
        if ch == "い" and (prev in _I_COL or (include_ei and prev in _E_COL)):
            continue
        if ch == "う" and (prev in _U_COL or prev in _O_COL):
            continue
        if ch == "え" and prev in _E_COL:
            continue
        if ch in ("お", "を") and prev in _O_COL:
            continue
        out.append(ch)
    return "".join(out)


def strip_dakuten(text: str) -> str:
    """Map voiced and semi-voiced Japanese kana to their unvoiced base characters."""
    if not text:
        return ""
    return text.translate(_DAKUTEN_TRANSLATION)


def normalize_singing_phonology(
    text: str,
    *,
    normalize_particles: bool = True,
    collapse_long_vowels: bool = True,
    include_ei: bool = False,
    drop_sokuon: bool = True,
    strip_dakuten_marks: bool = False,
    normalize_numbers: bool = False,
    normalize_english: bool = False,
) -> str:
    """Normalize Japanese singing text into phonologically equivalent kana."""
    if not text:
        return ""
    s = text
    if normalize_numbers:
        s = normalize_japanese_numbers(s)
    if normalize_english:
        s = english_to_hiragana_approx(s)
    s = _EXTRA_PUNCT_RE.sub("", s)
    s = s.translate(_SMALL_VOWEL_MAP).translate(_HOMOPHONE_MAP)
    if normalize_particles:
        s = s.translate(_PARTICLE_MAP)
    if collapse_long_vowels:
        s = collapse_japanese_long_vowels(s, include_ei=include_ei)
    if drop_sokuon:
        s = s.replace("っ", "")
    if strip_dakuten_marks:
        s = s.translate(_DAKUTEN_TRANSLATION)
    return s


def weighted_indel_ratio(
    a: str, b: str, *, dakuten_cost: float = 0.35
) -> float:
    """Return calibrated Indel similarity [0..1] with reduced voiced/unvoiced substitution penalty."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if a == b:
        return 1.0
    if dakuten_cost >= 1.0:
        return fuzz.ratio(a, b) / 100.0

    sub_dak = 2.0 * float(dakuten_cost)
    b_bases = [DAKUTEN_BASE_MAP.get(ch, ch) for ch in b]
    prev = [float(j) for j in range(lb + 1)]
    for i in range(1, la + 1):
        ca = a[i - 1]
        ba = DAKUTEN_BASE_MAP.get(ca, ca)
        curr = [float(i)] + [0.0] * lb
        for j in range(1, lb + 1):
            cb = b[j - 1]
            if ca == cb:
                cost = 0.0
            elif ba == b_bases[j - 1]:
                cost = sub_dak
            else:
                cost = 2.0
            v_sub = prev[j - 1] + cost
            v_del = prev[j] + 1.0
            v_ins = curr[j - 1] + 1.0
            curr[j] = (
                v_sub
                if v_sub <= v_del and v_sub <= v_ins
                else (v_del if v_del <= v_ins else v_ins)
            )
        prev = curr
    return max(0.0, 1.0 - prev[lb] / (la + lb))


def weighted_partial_ratio_alignment(
    src: str, dest: str, *, dakuten_cost: float = 0.35
) -> tuple[float, int, int, int, int]:
    """Calibrated weighted partial alignment matching RapidFuzz partial_ratio_alignment semantics."""
    if not src or not dest:
        return (0.0, 0, 0, 0, 0)
    if dakuten_cost >= 1.0:
        alignment = fuzz.partial_ratio_alignment(src, dest)
        if alignment is None:
            return (0.0, 0, 0, 0, 0)
        return (
            alignment.score / 100.0,
            int(alignment.src_start),
            int(alignment.src_end),
            int(alignment.dest_start),
            int(alignment.dest_end),
        )

    swapped = False
    if len(src) <= len(dest):
        short, long_s = src, dest
    else:
        short, long_s = dest, src
        swapped = True

    ls, ll = len(short), len(long_s)
    # Fast upper-bound prefilter: dakuten-stripped partial_ratio upper-bounds weighted partial score.
    ub = fuzz.partial_ratio(strip_dakuten(short), strip_dakuten(long_s)) / 100.0
    if ub < 0.55:
        alignment = fuzz.partial_ratio_alignment(src, dest)
        if alignment is None:
            return (0.0, 0, 0, 0, 0)
        return (
            alignment.score / 100.0,
            int(alignment.src_start),
            int(alignment.src_end),
            int(alignment.dest_start),
            int(alignment.dest_end),
        )

    best_score = -1.0
    best_a, best_b = 0, ls
    for j in range(0, ll - ls + 1):
        sc = weighted_indel_ratio(
            short, long_s[j : j + ls], dakuten_cost=dakuten_cost
        )
        if sc > best_score:
            best_score = sc
            best_a, best_b = j, j + ls
            if best_score >= 0.9999:
                break

    if best_score < 0.9999:
        min_k = max(1, int(ls * 0.5))
        for k in range(min_k, ls):
            sc_pre = weighted_indel_ratio(
                short, long_s[0:k], dakuten_cost=dakuten_cost
            )
            if sc_pre > best_score:
                best_score = sc_pre
                best_a, best_b = 0, k
            sc_suf = weighted_indel_ratio(
                short, long_s[ll - k : ll], dakuten_cost=dakuten_cost
            )
            if sc_suf > best_score:
                best_score = sc_suf
                best_a, best_b = ll - k, ll

    if best_score < 0.0:
        best_score = 0.0
    if not swapped:
        return (best_score, 0, ls, best_a, best_b)
    return (best_score, best_a, best_b, 0, ls)


def score_similarity_weighted_detailed(
    na: str,
    nb: str,
    *,
    min_coverage_ratio: float = 0.4,
    dakuten_cost: float = 0.35,
) -> dict[str, Any]:
    """Return detailed similarity breakdown using weighted voiced/unvoiced Indel scoring."""
    if not na or not nb:
        return {
            "coverage": 0.0,
            "raw_partial_score": 0.0,
            "partial_score": 0.0,
            "ratio_score": 0.0,
            "final_score": 0.0,
            "src_start": 0,
            "src_end": 0,
            "dest_start": 0,
            "dest_end": 0,
        }

    coverage = min(len(na) / len(nb), 1.0)
    raw_partial_score, src_start, src_end, dest_start, dest_end = (
        weighted_partial_ratio_alignment(na, nb, dakuten_cost=dakuten_cost)
    )
    partial_score = raw_partial_score
    if coverage < min_coverage_ratio:
        partial_score *= coverage / min_coverage_ratio

    ratio_score = weighted_indel_ratio(na, nb, dakuten_cost=dakuten_cost)
    final_score = max(partial_score, ratio_score)
    return {
        "coverage": coverage,
        "raw_partial_score": raw_partial_score,
        "partial_score": partial_score,
        "ratio_score": ratio_score,
        "final_score": final_score,
        "src_start": src_start,
        "src_end": src_end,
        "dest_start": dest_start,
        "dest_end": dest_end,
    }


@dataclass(frozen=True)
class LocalAlignmentPeak:
    """Single local alignment match peak within a reference character window."""

    raw_score: float
    local_sim: float
    q_start: int
    q_end: int
    ref_start: int
    ref_end: int


class ContinuousLyricsTimeline:
    """Concatenated kana timeline mapping global character offsets to lyric line indices."""

    def __init__(self, match_keys: list[str]) -> None:
        parts: list[str] = []
        line_starts: list[int] = []
        line_ends: list[int] = []
        char_to_line: list[int] = []
        cursor = 0

        for idx, key in enumerate(match_keys):
            line_starts.append(cursor)
            if key:
                parts.append(key)
                char_to_line.extend([idx] * len(key))
                cursor += len(key)
            line_ends.append(cursor)

        self.full_text: str = "".join(parts)
        self.total_chars: int = len(self.full_text)
        self.line_starts: list[int] = line_starts
        self.line_ends: list[int] = line_ends
        self.char_to_line: list[int] = char_to_line
        self.line_count: int = len(match_keys)

    def char_ratio(self, pos: int | float) -> float:
        """Return normalized cumulative character ratio [0..1] for global position ``pos``."""
        if self.total_chars <= 0:
            return 0.0
        return min(1.0, max(0.0, float(pos) / self.total_chars))

    def line_center_ratio(self, line_idx: int) -> float:
        """Return normalized cumulative character midpoint ratio [0..1] for ``line_idx``."""
        if 0 <= line_idx < self.line_count:
            if self.total_chars > 0:
                mid = 0.5 * (self.line_starts[line_idx] + self.line_ends[line_idx])
                return min(1.0, max(0.0, mid / self.total_chars))
            return (line_idx + 0.5) / self.line_count
        return 0.0

    def line_for_ratio(self, ratio: float) -> int:
        """Map normalized playback ratio [0..1] to the nearest lyric line index."""
        if self.line_count <= 0:
            return 0
        r = min(1.0, max(0.0, float(ratio)))
        if self.total_chars > 0 and self.char_to_line:
            char_idx = min(
                self.total_chars - 1, max(0, int(round(r * self.total_chars)))
            )
            return int(self.char_to_line[char_idx])
        return min(self.line_count - 1, max(0, int(round(r * (self.line_count - 1)))))

    def line_length(self, line_idx: int) -> int:
        """Return character length of ``line_idx`` in the continuous timeline."""
        if 0 <= line_idx < self.line_count:
            return self.line_ends[line_idx] - self.line_starts[line_idx]
        return 0

    def line_progress(self, line_idx: int, pos: int) -> float:
        """Return normalized progress [0..1] of global character ``pos`` within ``line_idx``."""
        length = self.line_length(line_idx)
        if length <= 0:
            return 1.0
        rel = pos - self.line_starts[line_idx]
        if rel <= 0:
            return 0.0
        return min(1.0, rel / length)


def smith_waterman_local_peaks(
    query: str,
    ref: str,
    *,
    match_score: float = 2.0,
    dakuten_score: float = 1.2,
    mismatch_penalty: float = -1.6,
    gap_penalty: float = -1.5,
    min_raw_score: float = 6.0,
    top_k: int = 5,
    min_sep: int = 5,
) -> list[LocalAlignmentPeak]:
    """Find top non-overlapping local alignment peaks using weighted Smith-Waterman DP."""
    lq, lr = len(query), len(ref)
    if lq == 0 or lr == 0 or top_k <= 0:
        return []

    q_bases = [DAKUTEN_BASE_MAP.get(ch, ch) for ch in query]
    r_bases = [DAKUTEN_BASE_MAP.get(ch, ch) for ch in ref]

    prev_h = [0.0] * (lr + 1)
    prev_qs = [0] * (lr + 1)
    prev_rs = [0] * (lr + 1)
    col_best: list[tuple[float, int, int, int, int] | None] = [None] * (lr + 1)

    for i in range(1, lq + 1):
        cq = query[i - 1]
        bq = q_bases[i - 1]
        curr_h = [0.0] * (lr + 1)
        curr_qs = [i] * (lr + 1)
        curr_rs = list(range(lr + 1))

        for j in range(1, lr + 1):
            cr = ref[j - 1]
            if cq == cr:
                sub = match_score
            elif bq == r_bases[j - 1]:
                sub = dakuten_score
            else:
                sub = mismatch_penalty

            d = prev_h[j - 1] + sub
            u = prev_h[j] + gap_penalty
            l_val = curr_h[j - 1] + gap_penalty

            if d >= u and d >= l_val and d > 0.0:
                curr_h[j] = d
                if prev_h[j - 1] > 0.0:
                    curr_qs[j] = prev_qs[j - 1]
                    curr_rs[j] = prev_rs[j - 1]
                else:
                    curr_qs[j] = i - 1
                    curr_rs[j] = j - 1
            elif u >= l_val and u > 0.0:
                curr_h[j] = u
                curr_qs[j] = prev_qs[j]
                curr_rs[j] = prev_rs[j]
            elif l_val > 0.0:
                curr_h[j] = l_val
                curr_qs[j] = curr_qs[j - 1]
                curr_rs[j] = curr_rs[j - 1]

            val = curr_h[j]
            if val >= min_raw_score:
                prev_best = col_best[j]
                if prev_best is None or val > prev_best[0]:
                    col_best[j] = (val, curr_qs[j], i, curr_rs[j], j)

        prev_h = curr_h
        prev_qs = curr_qs
        prev_rs = curr_rs

    candidates: list[LocalAlignmentPeak] = []
    for item in col_best:
        if item is None:
            continue
        raw_sc, qs, qe, rs, re_ = item
        span_len = max(qe - qs, re_ - rs, 1)
        local_sim = min(1.0, raw_sc / (match_score * span_len))
        candidates.append(
            LocalAlignmentPeak(
                raw_score=raw_sc,
                local_sim=local_sim,
                q_start=qs,
                q_end=qe,
                ref_start=rs,
                ref_end=re_,
            )
        )

    candidates.sort(key=lambda peak: peak.raw_score, reverse=True)
    selected: list[LocalAlignmentPeak] = []
    for peak in candidates:
        if any(abs(peak.ref_end - kept.ref_end) < min_sep for kept in selected):
            continue
        selected.append(peak)
        if len(selected) >= top_k:
            break
    return selected
