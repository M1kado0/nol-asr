import pytest

from nol_asr.alphabet import LANGUAGES, SYMBOLS, UnsupportedText, to_phones

CASES = {
    # The owner, a Kazakh speaker, chose the readings of у, и, щ and the loans on 2026-12-25.
    "kk": {"қыз": "qɯz", "күн": "kyn", "су": "su", "оқу": "oqu", "келу": "kelu", "келуі": "keluwi", "сүю": "syju", "ел": "jel", "емес": "jemes", "әуе": "æwe", "жиен": "ʒijen", "уақыт": "waqɯt", "ауыл": "awɯl",
           "қуыс": "quwɯs", "қиын": "qɯjɯn", "киім": "kijim", "тіл": "til", "ұл": "ul", "ғылым": "ʁɯlɯm",
           "жаңа": "ʒaŋa", "қатты": "qatɯ", "аю": "aju", "цирк": "cijrk", "фильм": "fijlm", "этика": "etijka",
           "экономика": "ekonomɯjka", "университет": "ywnijversijtet", "компьютер": "kompjuter",
           "ащы": "aʃʃɯ", "тұщы": "tuʃʃɯ"},
    "kaa": {"qız": "qɯz", "kún": "kyn", "suw": "su", "quwıs": "quwɯs", "oqıw": "oqɯw", "waqıt": "waqɯt", "awıl": "awɯl", "jańa": "ʒaŋa",
            "ushın": "uʃɯn", "ǵárezsiz": "ʁærezsiz", "til": "til"},
    "ky": {"кыз": "qɯz", "күн": "kyn", "китеп": "kitep", "тоо": "to", "жок": "ǰoq", "агай": "aʁaj",
           "ел": "jel", "келди": "keldi", "өлкө": "ølkø"},
    "tt": {"кыз": "qɯz", "күл": "kyl", "вакыт": "waqɯt", "авыл": "awɯl", "тау": "taw", "җир": "ǰir",
           "дөнья": "dønjæ", "чәй": "čæj", "мәктәп": "mæktæp", "егет": "jeɡet", "су": "su"},
    "ba": {"ҡыҙ": "qɯð", "ваҡыт": "waqɯt", "һыу": "hɯw", "ауыл": "awɯl", "йыл": "jɯl", "аҫ": "aθ", "һауа": "hawa"},
    "uz": {"qiz": "qɯz", "yo'q": "joq", "yoʻq": "joq", "bola": "balæ", "choy": "čaj", "og‘iz": "aʁɯz",
           "yangi": "jæŋi", "suv": "suw", "kitob": "kitab"},
    "ug": {"قىز": "qɯz", "ئىككى": "iki", "كىتاب": "kitab", "يول": "jol", "كۈن": "kyn", "ئۆي": "øj", "ياڭى": "jaŋi"},
    "tr": {"kız": "kɯz", "IŞIK": "ɯʃɯk", "İki": "iki", "ağaç": "ač", "çocuk": "čoǰuk", "gün": "ɡyn", "yok": "jok"},
    "ka": {"წყალი": "cqali", "ხე": "χe", "ღამე": "ʁame", "ჯარი": "ǰari", "ძმა": "dzma"},
    "hu": {"szép": "sep", "magyar": "madjar", "hosszú": "hosu", "üzsi": "yʒi", "könyv": "kønjv", "csak": "čak", "király": "kiraj"},
    "de": {"schön": "ʃøn", "Straße": "ʃtrase", "Zeit": "cajt", "Buch": "buχ", "Tag": "tak", "über": "yber",
           "deutsch": "dojč", "gehen": "ɡen", "Haus": "haws", "sagen": "zaɡen"},
    "es": {"queso": "keso", "gente": "χente", "guerra": "ɡera", "niño": "ninjo", "calle": "kaje", "hacer": "aser",
           "vergüenza": "berɡwensa", "chico": "čiko", "y": "i"},
    "sw": {"ng'ombe": "ŋombe", "ngoma": "ŋɡoma", "chakula": "čakula", "ghali": "ʁali", "nyumba": "njumba", "jambo": "ǰambo"},
    "cy": {"dydd": "dið", "llan": "lan", "chwech": "χweχ", "fawr": "vawr", "ffordd": "forð", "yn": "ɯn", "cwm": "kum"},
    "ta": {"அம்மா": "ama", "தமிழ்": "tamir", "பாட்டு": "patu", "மகன்": "maɡan", "பஞ்சு": "panǰu", "வீடு": "vidu"},
}


@pytest.mark.parametrize("lang,word,want", [(l, w, p) for l, d in CASES.items() for w, p in d.items()])
def test_known_words(lang, word, want):
    assert to_phones(word, lang) == want


def test_every_language_is_tested():
    assert set(CASES) == set(LANGUAGES)


def test_punctuation_and_spaces_are_dropped():
    assert to_phones("  Қыз,  — күн! ", "kk") == "qɯz kyn"


@pytest.mark.parametrize("text,lang", [("2024 жыл", "kk"), ("COVID келди", "ky"), ("қыз", "kaa"), ("", "tt")])
def test_unreadable_text_is_rejected_not_guessed(text, lang):
    with pytest.raises(UnsupportedText):
        to_phones(text, lang)


def test_output_uses_only_the_shared_symbols():
    for lang, words in CASES.items():
        assert set("".join(to_phones(w, lang) for w in words)) <= SYMBOLS
