"""Shared phonetic alphabet: broad, one character per sound.

Every language's spelling maps into the same symbols, for training targets and
for scoring. Doubled sounds and vowel length are collapsed, because the source
spellings mark them inconsistently. Kazakh щ is the one exception. Text the rules cannot read (digits, foreign
letters) raises UnsupportedText, so the clip is dropped instead of mislabelled.
"""

import re
import unicodedata

BACK, FRONT = "aoɯu", "æeiøy"
VOWELS = BACK + FRONT
CONSONANTS = "pbtdkɡqʁχhmnŋlrszʃʒčǰcfvwjθð"
SYMBOLS = frozenset(VOWELS + CONSONANTS)


class UnsupportedText(ValueError):
    """The text has characters the language's rules cannot read."""


def _table(pairs):
    """Parse 'spelling=sound' pairs. An empty sound means the letter is silent."""
    return dict(p.split("=") for p in pairs.split())


def _greedy(word, table):
    """Longest-match replacement."""
    out, i, longest = [], 0, max(map(len, table))
    while i < len(word):
        for n in range(min(longest, len(word) - i), 0, -1):
            if word[i : i + n] in table:
                out.append(table[word[i : i + n]])
                i += n
                break
        else:
            raise UnsupportedText(f"{word[i]!r} in {word!r}")
    return "".join(out)


# --- Cyrillic Turkic -------------------------------------------------------

_CYR = _table(
    "а=a б=b в=v г=ɡ д=d ё=jo ж=ʒ з=z и=i й=j к=k л=l м=m н=n о=o п=p р=r с=s т=t "
    "ф=f х=χ ц=c ч=č ш=ʃ щ=ʃ ъ= ь= ы=ɯ э=e ң=ŋ ө=ø"
)
_LONG_SH = "Ш"  # Kazakh щ: the only doubled sound that is kept.
_KK = _CYR | _table("щ=Ш е=e і=i ә=æ ғ=ʁ қ=q ұ=u ү=y һ=h")
_KY = _CYR | _table("ж=ǰ у=u ү=y")
_TT = _CYR | _table("в=w ә=æ җ=ǰ һ=h")
_BA = _CYR | _table("в=w ә=æ ғ=ʁ ҡ=q ҙ=ð ҫ=θ һ=h")
_CYR_FRONT, _CYR_BACK = "әеэөүіи", "аоуұыё"
_CYR_VOWELS = _CYR_FRONT + _CYR_BACK + "юя"


def _front(word, i):
    """Vowel harmony at position i: nearest earlier vowel, else nearest later one."""
    for c in [*reversed(word[:i]), *word[i + 1 :]]:
        if c in _CYR_FRONT:
            return True
        if c in _CYR_BACK:
            return False
    return False


def _cyrillic(table, glide_u="", split_iu=False, uvular=False, iotated_e=False, front_ya=False):
    def convert(word):
        out = []
        for i, c in enumerate(word):
            before, after = word[i - 1 : i], word[i + 1 : i + 2]
            after_vowel = bool(before) and before in _CYR_VOWELS
            starts_syllable = not before or after_vowel or before in "ьъ"
            if c in glide_u and (after_vowel or (not before and after and after in _CYR_VOWELS)):
                out.append("w")
            elif split_iu and c == "у":
                # One sound after a consonant (су, келу), with a glide before a vowel (қуыс).
                if before:
                    out.append("uw" if after and after in _CYR_VOWELS else "u")
                else:
                    out.append("yw" if _front(word, i) else "uw")
            elif split_iu and c == "и":
                out.append("ij" if _front(word, i) or not re.search("[аоұыё]", word) else "ɯj")
            elif c == "у":
                out.append("u")
            elif c == "ү":
                out.append("y")
            elif c == "е" and iotated_e:
                # ел is jel, but after a glide there is no second one: әуе.
                out.append("je" if starts_syllable and not "".join(out).endswith("w") else "e")
            elif c == "ю":
                # Kazakh ю follows у, which is never fronted: келу, сүю.
                out.append("jy" if _front(word, i) and not split_iu else "ju")
            elif c == "я":
                out.append("jæ" if front_ya and _front(word, i) else "ja")
            elif uvular and c in "кг":
                near = after if after and after in _CYR_VOWELS else before
                if near and near in _CYR_VOWELS:
                    back = near in _CYR_BACK + "я"
                else:
                    back = not _front(word, i)
                out.append({"к": "kq", "г": "ɡʁ"}[c][back])
            elif c in table:
                out.append(table[c])
            else:
                raise UnsupportedText(f"{c!r} in {word!r}")
        return "".join(out)

    return convert


# --- Latin and Arabic Turkic -----------------------------------------------

_KAA = _table(
    "a=a á=æ b=b c=c ch=č d=d e=e é=e f=f g=ɡ ǵ=ʁ h=h x=χ ı=ɯ í=ɯ i=i j=ʒ k=k q=q l=l m=m "
    "n=n ń=ŋ o=o ó=ø p=p r=r s=s sh=ʃ t=t u=u ú=y v=v w=w y=j z=z"
)
_TR = _table(
    "a=a â=a b=b c=ǰ ç=č d=d e=e f=f g=ɡ ğ= h=h ı=ɯ i=i î=i j=ʒ k=k l=l m=m n=n o=o ö=ø p=p "
    "r=r s=s ş=ʃ t=t u=u û=u ü=y v=v y=j z=z"
)
_UZ = _table(
    "a=æ b=b ch=č d=d e=e f=f g=ɡ g'=ʁ h=h i=i j=ǰ k=k l=l m=m n=n ng=ŋ o=a o'=o p=p q=q r=r "
    "s=s sh=ʃ t=t u=u v=w x=χ y=j z=z '="
)
_UG = _table(
    "ئ= ا=a ە=æ ې=e ى=i و=o ۇ=u ۆ=ø ۈ=y ب=b پ=p ت=t ج=ǰ چ=č خ=χ د=d ر=r ز=z ژ=ʒ س=s ش=ʃ "
    "غ=ʁ ف=f ق=q ك=k گ=ɡ ڭ=ŋ ل=l م=m ن=n ھ=h ۋ=w ي=j"
)


def _karakalpak(word):
    # Final uw is the same sound as Kazakh and Tatar у: suw, су.
    word = re.sub("(?<=[uú])w(?![aáeıioóuú])", "", word)
    return _greedy(word, _KAA)


def _latin(table):
    return lambda word: _greedy(word, table)


def _turkish_lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def _uzbek(word):
    sounds = _greedy(word, _UZ)
    # Next to a uvular the vowels are back: qiz [qɯz], qar [qar].
    sounds = re.sub(r"(?<=[qʁχ])[iæ]|[iæ](?=[qʁχ])", lambda m: {"i": "ɯ", "æ": "a"}[m[0]], sounds)
    return sounds


def _uyghur(word):
    return re.sub(r"(?<=[qʁχ])i|i(?=[qʁχ])", "ɯ", _greedy(word, _UG))


# --- Control languages -----------------------------------------------------

_KA = _table(
    "ა=a ბ=b გ=ɡ დ=d ე=e ვ=v ზ=z თ=t ი=i კ=k ლ=l მ=m ნ=n ო=o პ=p ჟ=ʒ რ=r ს=s ტ=t უ=u ფ=p "
    "ქ=k ღ=ʁ ყ=q შ=ʃ ჩ=č ც=c ძ=dz წ=c ჭ=č ხ=χ ჯ=ǰ ჰ=h"
)
_HU = _table(
    "a=a á=a b=b c=c cs=č ccs=č d=d dz=dz dzs=ǰ e=e é=e f=f g=ɡ gy=dj ggy=dj h=h ch=h i=i í=i "
    "j=j k=k l=l ly=j lly=j m=m n=n ny=nj nny=nj o=o ó=o ö=ø ő=ø p=p qu=kv r=r s=ʃ sz=s ssz=s "
    "t=t ty=tj tty=tj u=u ú=u ü=y ű=y v=v w=v x=ks y=i z=z zs=ʒ zzs=ʒ"
)
_SW = _table(
    "a=a b=b ch=č d=d dh=ð e=e f=f g=ɡ gh=ʁ h=h i=i j=ǰ k=k kh=χ l=l m=m n=n ng=ŋɡ ng'=ŋ ny=nj "
    "o=o p=p r=r s=s sh=ʃ t=t th=θ u=u v=v w=w y=j z=z '="
)
_ES = _table(
    "a=a b=b c=k ce=se ci=si ch=č d=d e=e f=f g=ɡ ge=χe gi=χi gue=ɡe gui=ɡi gü=ɡw h= i=i j=χ k=k "
    "l=l ll=j m=m n=n ñ=nj o=o p=p qu=k r=r s=s t=t u=u ü=u v=b w=w x=ks y=j z=s"
)
_CY = _table(
    "a=a b=b c=k ch=χ d=d dd=ð e=e f=v ff=f g=ɡ ng=ŋ h=h i=i j=ǰ k=k l=l ll=l m=m n=n o=o p=p "
    "ph=f r=r rh=r s=s sh=ʃ t=t th=θ u=i v=v z=z '="
)
_DE = _table(
    "a=a aa=a ah=a ai=aj au=aw ay=aj ä=e äh=e äu=oj b=b c=k ch=χ chs=ks ck=k d=d dsch=ǰ dt=t e=e "
    "ee=e eh=e ei=aj ey=aj eu=oj f=f g=ɡ h=h i=i ie=i ih=i ieh=i j=j k=k l=l m=m n=n ng=ŋ nk=ŋk "
    "o=o oh=o oo=o ö=ø öh=ø p=p ph=f qu=kv r=r s=s ss=s ß=s sch=ʃ t=t th=t tsch=č tz=c u=u uh=u "
    "ü=y üh=y v=f w=v x=ks y=y z=c é=e è=e à=a"
)


def _spanish(word):
    if word == "y":
        return "i"
    word = word.translate(str.maketrans("áéíóú", "aeiou"))
    return _greedy(re.sub("y$", "i", word), _ES)


def _welsh(word):
    word = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    vowels = "aeiouwy"
    out, i = [], 0
    while i < len(word):
        c, rest = word[i], word[i + 1 :]
        if c == "w":
            glide = (rest[:1] and rest[0] in "aeioy") or (i and word[i - 1] in "aeiy")
            out.append("w" if glide else "u")
        elif c == "y":
            clitic = word in {"y", "yr", "yn", "ym", "yng", "fy", "dy", "myn"}
            out.append("ɯ" if clitic or re.search(f"[{vowels}]", rest.lstrip("w")) else "i")
        elif c == "s" and re.match("i[aeowy]", rest):
            out.append("ʃ")
            i += 1
        else:
            for n in (2, 1):
                if len(word[i : i + n]) == n and word[i : i + n] in _CY:
                    out.append(_CY[word[i : i + n]])
                    i += n - 1
                    break
            else:
                raise UnsupportedText(f"{c!r} in {word!r}")
        i += 1
    return "".join(out)


def _german(word):
    word = re.sub("^s(?=[pt])", "sch", word)
    word = re.sub("(?<=[aeiouäöüy])h(?=[eiu])", "", word)
    word = re.sub("ig$", "ich", word)
    word = re.sub("(?<!n)g$", "k", word)
    word = re.sub("b$", "p", re.sub("d$", "t", word))
    voiced = re.sub("(^|(?<=[aeiouäöüylmnr]))s(?=[aeiouäöüy])", "\0", word)
    return "z".join(_greedy(part, _DE) if part else "" for part in voiced.split("\0"))


_TA_CONS = _table(
    "க=k ங=ŋ ச=č ஞ=nj ட=t ண=n த=t ந=n ப=p ம=m ய=j ர=r ல=l வ=v ழ=r ள=l ற=r ன=n ஶ=ʃ ஜ=ǰ ஷ=ʃ ஸ=s ஹ=h"
)
_TA_VOWELS = _table("அ=a ஆ=a இ=i ஈ=i உ=u ஊ=u எ=e ஏ=e ஐ=aj ஒ=o ஓ=o ஔ=aw")
_TA_SIGNS = _table("ா=a ி=i ீ=i ு=u ூ=u ெ=e ே=e ை=aj ொ=o ோ=o ௌ=aw")
_TA_VOICED = {"க": "ɡ", "ட": "d", "த": "d", "ப": "b"}


def _tamil(word):
    word = unicodedata.normalize("NFC", word).replace("ஃப", "F").replace("ஃ", "")
    out, virama = [], "்"
    for i, c in enumerate(word):
        before, after = word[i - 1 : i], word[i + 1 : i + 2]
        if c in _TA_VOWELS:
            out.append(_TA_VOWELS[c])
            continue
        if c in _TA_SIGNS:
            out.append(_TA_SIGNS[c])
            continue
        if c == virama:
            continue
        if c == "F":
            sound = "f"
        elif c not in _TA_CONS:
            raise UnsupportedText(f"{c!r} in {word!r}")
        else:
            sound = _TA_CONS[c]
            cluster = word[i - 2 : i - 1] if before == virama else ""
            after_nasal = bool(cluster) and cluster in "ஙஞணநமன"
            between_vowels = i > 0 and before != virama and after != virama
            if c in _TA_VOICED and (after_nasal or between_vowels):
                sound = _TA_VOICED[c]
            elif c == "ச":
                sound = "ǰ" if after_nasal else "č" if cluster or after == virama else "s"
            elif c == "ற" and (cluster == "ற" or word[i + 1 : i + 3] == virama + "ற"):
                sound = "tr" if cluster else ""
            elif c == "ஞ" and word[i + 1 : i + 2] == virama:
                sound = "n"
        out.append(sound if after and (after == virama or after in _TA_SIGNS) else sound + "a")
    return "".join(out)


LANGUAGES = {
    "kk": _cyrillic(_KK, glide_u="у", split_iu=True, iotated_e=True),
    "kaa": _karakalpak,
    "ky": _cyrillic(_KY, uvular=True, iotated_e=True),
    "tt": _cyrillic(_TT, glide_u="уү", uvular=True, iotated_e=True, front_ya=True),
    "ba": _cyrillic(_BA, glide_u="уү", iotated_e=True, front_ya=True),
    "uz": _uzbek,
    "ug": _uyghur,
    "tr": _latin(_TR),
    "ka": _latin(_KA),
    "hu": _latin(_HU),
    "de": _german,
    "es": _spanish,
    "sw": _latin(_SW),
    "cy": _welsh,
    "ta": _tamil,
}
_APOSTROPHE_LANGUAGES = {"uz", "sw", "cy"}


def to_phones(text, lang):
    """Convert a sentence to shared symbols, with single spaces between words."""
    text = unicodedata.normalize("NFKC" if lang == "ug" else "NFC", text)
    text = _turkish_lower(text) if lang == "tr" else text.lower()
    text = re.sub("[\u200b-\u200f\u00ad\u0640]", "", text)
    text = re.sub("[‘’ʻʼ`´]", "'", text)
    keep = "'" if lang in _APOSTROPHE_LANGUAGES else ""
    chars = []
    for c in text:
        category = unicodedata.category(c)
        if c == keep or category[0] in "LM":
            chars.append(c)
        elif category[0] in "PZC":
            # An apostrophe inside a Turkish or Tatar word does not split it.
            chars.append("" if c == "'" else " ")
        else:
            raise UnsupportedText(f"{c!r} in {text!r}")
    words = [LANGUAGES[lang](w) for w in "".join(chars).split() if w.strip("'")]
    phones = " ".join(re.sub(r"(.)\1+", r"\1", w) for w in words if w).replace(_LONG_SH, "ʃʃ")
    if not phones:
        raise UnsupportedText(f"nothing to read in {text!r}")
    return phones
