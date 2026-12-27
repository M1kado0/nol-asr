"""Shared phonetic alphabet: broad, one character per sound.

Every language's spelling maps into the same symbols, for training targets and for scoring. A language's rules
follow published descriptions of its sounds and may name sounds outside the shared set in IPA. One table then
picks the nearest shared symbol, so a sound gets the same symbol everywhere. Where descriptions disagree, the
letter keeps its usual value. Doubled sounds and vowel length are collapsed, because the source spellings mark
them inconsistently. Kazakh щ is the one exception. Text the rules cannot read (digits, foreign letters) raises
UnsupportedText, so the clip is dropped instead of mislabelled.

The Kyrgyz pilot used the rules at tag v0.1. Welsh was in its control mixture only and keeps those rules.
"""

import re
import unicodedata

BACK, FRONT = "aoɯu", "æeiøy"
VOWELS = BACK + FRONT
CONSONANTS = "pbtdkɡqʁχhmnŋlrszʃʒčǰcfvwjθð"
SYMBOLS = frozenset(VOWELS + CONSONANTS)
# Sounds outside the set and their nearest symbol, for every language.
NEAREST = str.maketrans({
    # The back unrounded vowel of Kazakh, Turkish and Kyrgyz is schwa-like (McCollum and Chen 2021).
    "ə": "ɯ", "ɤ": "ɯ", "ɨ": "ɯ",
    "ɪ": "i", "ʊ": "u", "ɐ": "a", "ʋ": "v",
    "ç": "χ", "ʝ": "j", "ɲ": "nj", "ɕ": "ʃ", "ʑ": "ʒ", "ʐ": "ʒ",
})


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
_TT = _CYR | _table("в=w ә=æ ч=ɕ җ=ʑ щ=ɕ һ=h")  # ч and җ are fricatives in the literary language
_BA = _CYR | _table("в=w ә=æ е=ɪ э=ɪ о=ʊ ғ=ʁ ҡ=q ҙ=ð ҫ=θ һ=h")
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
                out.append("j" * (starts_syllable and not "".join(out).endswith("w")) + table.get("е", "e"))
            elif c == "ю":
                # Kazakh ю follows у, which is never fronted: келу, сүю.
                out.append("jy" if _front(word, i) and not split_iu else "ju")
            elif c == "я":
                out.append("jæ" if front_ya and _front(word, i) else "ja")
            elif uvular and c in "кг":
                near = after if after and after in _CYR_VOWELS else before
                if table is _TT and after == "ъ":
                    back = True
                elif near and near in _CYR_VOWELS:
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
    "a=æ b=b ch=č d=d e=e f=f g=ɡ g'=ʁ h=h i=i j=ǰ k=k l=l m=m n=n ng=ŋ ng'=nʁ o=a o'=o p=p q=q r=r "
    "s=s sh=ʃ t=t u=u v=ʋ x=χ y=j z=z '="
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
    sounds = _greedy(word, _UG)
    if len(word) > 1:
        sounds = _devoice_final_stop(sounds)
    return re.sub(r"(?<=[qʁχ])i|i(?=[qʁχ])", "ɯ", sounds)


# --- Control languages -----------------------------------------------------

_KA = _table(
    "ა=a ბ=b გ=ɡ დ=d ე=e ვ=v ზ=z თ=t ი=i კ=k ლ=l მ=m ნ=n ო=o პ=p ჟ=ʒ რ=r ს=s ტ=t უ=u ფ=p "
    "ქ=k ღ=ʁ ყ=q შ=ʃ ჩ=č ც=c ძ=dz წ=c ჭ=č ხ=χ ჯ=ǰ ჰ=h"
)
# Palatal stops [c ɟ] project to k and ɡ as in Turkish. Project c denotes [ts].
_HU = _table(
    "a=a á=a b=b c=c cs=č ccs=č d=d dz=dz dzs=ǰ e=e é=e f=f g=ɡ gy=ɡ ggy=ɡ ndj=ɲɡ h=h ch=h i=i í=i "
    "j=j k=k l=l lj=j ly=j lly=j m=m n=n ny=ɲ nny=ɲ o=o ó=o ö=ø ő=ø p=p qu=kv r=r s=ʃ sz=s ssz=s "
    "t=t ty=k tty=k tsz=c u=u ú=u ü=y ű=y v=v w=v x=ks y=i z=z zs=ʒ zzs=ʒ"
)
_ET = _table(
    "a=a b=p d=t e=e f=f g=k h=h i=i j=j k=k l=l m=m n=n o=o p=p r=r s=s š=ʃ z=z ž=ʒ t=t u=u v=v "
    "õ=ɤ ä=æ ö=ø ü=y"
)
_PL = _table(
    "a=a ą=ow b=b c=c ch=χ ci=č cz=č ć=č d=d dz=dz dzi=ǰ dź=ǰ dż=ǰ e=e ę=ew f=f g=ɡ h=χ i=i j=j k=k l=l "
    "ł=w m=m n=n ni=ɲ ń=ɲ o=o ó=u p=p r=r rz=ʐ s=s si=ɕ sz=ʃ ś=ɕ t=t u=u w=v y=ɨ z=z zi=ʑ ź=ʑ ż=ʒ"
)
_KAB = _table(
    "a=a æ=æ b=b c=ʃ č=č d=d ð=ð ḍ=ð e=ə f=f g=ɡ ʝ=ʝ ǧ=ǰ ğ=ǰ ɣ=ʁ γ=ʁ h=h ḥ=h i=i j=ʒ k=k ç=ç l=l m=m n=n "
    "o=o p=p q=q r=r ṛ=r s=s ṣ=s t=t θ=θ ṭ=t ţ=c u=u v=v w=w x=χ y=j z=z ẓ=z ɛ= ε= ԑ="
)
_CY = _table(
    "a=a b=b c=k ch=χ d=d dd=ð e=e f=v ff=f g=ɡ ng=ŋ h=h i=i j=ǰ k=k l=l ll=l m=m n=n o=o p=p "
    "ph=f r=r rh=r s=s sh=ʃ t=t th=θ u=i v=v z=z '="
)
_DE = _table(
    "a=a aa=a ah=a ai=aj au=aw ay=aj ä=e äh=e äu=oj b=b c=k ch=χ chs=ks ck=k d=d dsch=ǰ dt=t e=e "
    "ee=e eh=e ei=aj ey=aj eu=oj f=f g=ɡ h=h i=i ie=i ih=i ieh=i j=j k=k l=l m=m n=n ng=ŋ "
    "o=o oh=o oo=o ö=ø öh=ø p=p ph=f qu=kv r=ʁ s=s ss=s ß=s sch=ʃ t=t th=t tsch=č tz=c u=u uh=u "
    "ü=y üh=y v=f w=v x=ks y=y z=c é=e è=e à=a ə=ə ɐ=ɐ Z=z |="
)


# German first parts. All but ver-, zer- and ent- need a full vowel later: an-fang, but not andere.
_DE_FIRST = re.compile(
    "(ver|zer|ent)(?=[^aeiouäöüy]+[aeiouäöüy])|((aller|hinter|unter|über|weiter|wieder|durch|nach|voll|auf|aus|bei|ein|"
    "her|hin|ins|mit|vor|ab|an|er|um|ur|zu)(?=[^aeiouäöüy].*[aiouäöüy]))"
)
# What may follow a schwa at the end of a word and inside it, and syllables that leave the one before unstressed.
_DE_END = "[lmnrst]?|l[nst]|lst|nd[se]?|ns?t?(?<!nt)|r[nst]|rns|rst|st"
_DE_INSIDE = "[lnrt]|nd|l[nt]|r[nt]|(l|n|r|nt)(l|h|k|b|s|sch)"
_DE_SUFFIXES = {"ich", "ig", "isch", "ung", "ungs", "eit", "aft", "in", "inn", "am", "ar", "is", "iss", "os"}
_VOICED, _VOICELESS = "bdɡzʒʑʐvǰ", "ptksʃɕʃfč"


def _voicing(word, final=False):
    """Obstruents in a row take the voicing of the last one. v and Polish rz do not pass theirs on.

    With `final`, a voiced obstruent at the end of a word loses its voice.
    """
    out, after = [], "p" if final else ""
    for c in reversed(word):
        if after and after in "ptksʃɕfčcχh" and c in _VOICED:
            c = _VOICELESS[_VOICED.index(c)]
        elif after and after in "bdɡzʒʑǰ" and c in "ptksʃɕč":
            c = _VOICED[_VOICELESS.index(c)]
        out.append(c)
        after = c
    return "".join(reversed(out))


def _devoice_final_stop(sounds):
    return re.sub("[bdɡ]$", lambda m: _VOICELESS[_VOICED.index(m[0])], sounds)


def _georgian(word):
    # v is voiceless before a voiceless consonant. The stops b, d and ɡ are voiceless at the end of a word.
    sounds = re.sub("v(?=[ptkqsʃcčχh])", "f", _greedy(word, _KA))
    return _devoice_final_stop(sounds)


def _hungarian(word):
    return _voicing(_greedy(word, _HU))


def _estonian(word):
    # The second half of a diphthong is a glide: laud, mõis.
    sounds = re.sub("(?<=[aoɤuæeøy])i", "j", _greedy(word, _ET))
    return re.sub("(?<=[aoɤæeiø])u", "w", sounds)


def _polish(word):
    word = re.sub("(?<=[cszn])i(?![aąeęoóuy])", "ii", word)  # ci is a soft c before a vowel, soft c and i elsewhere
    word = re.sub("(?<=[pbmfwkghlrtd])i(?=[aąeęoóu])", "j", word)
    # Nasal vowels: a nasal consonant before a stop, none before l and ł, a glide elsewhere.
    word = re.sub("ą(?=[lł])", "o", re.sub("ę(?=[lł]|$)", "e", word))
    for nasal, before in ("m", "[pb]"), ("ń", "ć|ci|dź|dzi"), ("n", "[tdkg]|c(?!h)"):
        word = re.sub(f"ą(?={before})", "o" + nasal, re.sub(f"ę(?={before})", "e" + nasal, word))
    sounds = re.sub("(?<!^na)(?<=[ae])u", "w", _greedy(word, _PL))
    sounds = re.sub("(?<=[ptksʃɕčcχf])[vʐ]", lambda m: {"v": "f", "ʐ": "ʃ"}[m[0]], sounds)
    return _voicing(sounds, final=any(c in VOWELS + "ɨ" for c in sounds))  # w and z lean on the next word


def _kabyle(word):
    if word == "yettawi":
        word = "yeţawi"
    stop_g = word in {"ngeb", "ngeḥ", "ngeẓwer", "angaẓ", "ngedwi", "nages", "ngedwal"}
    # Single d, t, g and k are fricatives except after the listed consonants. Doubled ones are stops.
    for stop, sound, after in ("d", "ð", "ln"), ("t", "θ", "lmn"), ("g", "ʝ", "bjrzɛ"), ("k", "ç", "fbslrnḥcɛ"):
        if stop == "g" and stop_g:
            continue
        word = re.sub(f"(?<![{after}{stop}]){stop}(?!{stop})", sound, word)
    # a is fronted, except next to emphatic and uvular consonants.
    return _greedy(re.sub("(?<![ḍṭṣẓṛqɣγx])a(?![ḍṭṣẓṛqɣγx])", "æ", word), _KAB)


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
    if first := _DE_FIRST.match(word):  # Read the parts apart: aus-gezeichnet, ver-stehen.
        return _german(first[0]) + _german(word[first.end() :])
    vowel = "aeiouäöüy"
    word = re.sub("^s(?=[pt])", "sch", word)
    word = re.sub(f"ig(?![{vowel}])", "ich", word.replace("tion", "zion"))
    word = re.sub(f"(?<=[^{vowel}])i(?=[aou])", "j", word)
    # | keeps two vowels apart: gehen with its silent h, neue.
    word = re.sub("(?<=[aeä][uiy])(?=e)", "|", re.sub(f"(?<=[{vowel}])h(?=[eiu])", "|", word))
    # Unstressed e is a schwa: after the last full vowel, before a suffix, and in ge- and be-.
    parts = re.split(f"([{vowel}]+)", word)  # consonants at even places, vowels at odd ones
    last, full = len(parts) - 2, False
    for n in range(last, 1, -2):
        if parts[n] == "e" and re.fullmatch(_DE_END if n == last else _DE_INSIDE, parts[n + 1]):
            parts[n] = "ə"
        elif parts[n] + parts[n + 1] not in _DE_SUFFIXES:
            full = True
            break
    if full and parts[0] in ("b", "g") and parts[1] == "e" and not re.match(f"[lmnr][^{vowel}]", parts[2]):
        parts[1] = "ə"
    word = re.sub("(?<=^[bg]ə)s(?=[pt])", "sch", "".join(parts))
    # r is uvular. It turns into a vowel in unstressed -er, in er- and at the end of a word.
    word = re.sub(f"ər(?![{vowel}ə])", "ɐ", word)
    word = re.sub(f"(?<=^e)r(?=[^{vowel}ər])|(?<=[{vowel}h])r$", "ɐ", word)
    word = re.sub("b(?=[sptkf]|lich|$)", "p", re.sub("(?<!^)d(?=[sptkf]|lich|$)", "t", word))
    word = re.sub("(?<!n)g(?=[sptkf]|lich|$)", "k", word)
    return _greedy(re.sub(f"(^|(?<=[{vowel}əɐlmnr]))s(?=[{vowel}əɐ])", "Z", word), _DE)


_TA_CONS = _table(
    "க=k ங=ŋ ச=č ஞ=ɲ ட=t ண=n த=t ந=n ப=p ம=m ய=j ர=r ல=l வ=ʋ ழ=r ள=l ற=r ன=n ஶ=ʃ ஜ=ǰ ஷ=ʃ ஸ=s ஹ=h"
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
            elif c == "ற" and cluster == "ன":
                sound = "dr"
            elif c == "ஞ" and word[i + 1 : i + 2] == virama:
                sound = "n"
        out.append(sound if after and (after == virama or after in _TA_SIGNS) else sound + "a")
    sounds = "".join(out)
    if word.endswith("ு") and sum(c in VOWELS for c in sounds) > 1:
        sounds = sounds[:-1] + "ɯ"  # A final short u loses its rounding, except in words of one syllable.
    return sounds


LANGUAGES = {
    "kk": _cyrillic(_KK, glide_u="у", split_iu=True, iotated_e=True),
    "kaa": _karakalpak,
    "ky": _cyrillic(_KY, uvular=True, iotated_e=True),
    "tt": _cyrillic(_TT, glide_u="уү", uvular=True, iotated_e=True, front_ya=True),
    "ba": _cyrillic(_BA, glide_u="уү", iotated_e=True, front_ya=True),
    "uz": _uzbek,
    "ug": _uyghur,
    "tr": _latin(_TR),
    "ka": _georgian,
    "hu": _hungarian,
    "de": _german,
    "et": _estonian,
    "pl": _polish,
    "kab": _kabyle,
    "cy": _welsh,
    "ta": _tamil,
}
_APOSTROPHE_LANGUAGES = {"uz", "cy"}


def _nasals(word, lang):
    """n takes the place of the stop after it, where published descriptions say so."""
    if lang in {"ta", "cy"}:  # Tamil writes ŋ itself. Welsh retains the pilot rules.
        return word
    if lang in {"kk", "tt", "hu"}:
        word = re.sub("n(?=[pb])", "m", word)
    turkic_uvulars = "qʁ" if lang in {"kk", "kaa", "ky", "tt", "ba", "uz", "ug"} else ""
    return re.sub(f"n(?=[kɡ{turkic_uvulars}])", "ŋ", word)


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
    words = [_nasals(LANGUAGES[lang](w).translate(NEAREST), lang) for w in "".join(chars).split() if w.strip("'")]
    phones = " ".join(re.sub(r"(.)\1+", r"\1", w) for w in words if w).replace(_LONG_SH, "ʃʃ")
    if not phones:
        raise UnsupportedText(f"nothing to read in {text!r}")
    return phones
