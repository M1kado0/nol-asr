import pytest

from nol_asr.alphabet import LANGUAGES, SYMBOLS, UnsupportedText, to_phones

# Expected sounds come from published pronunciations: WikiPron (Wiktionary) for most languages, the phonology
# pages of Tatar and Bashkir, and the Kabyle language page. The shared table then names the nearest symbol.
CASES = {
    # The owner, a Kazakh speaker, chose the readings of у, и, щ and the loans on 2026-12-25.
    "kk": {"қыз": "qɯz", "күн": "kyn", "су": "su", "оқу": "oqu", "келу": "kelu", "келуі": "keluwi", "сүю": "syju", "ел": "jel", "емес": "jemes", "әуе": "æwe", "жиен": "ʒijen", "уақыт": "waqɯt", "ауыл": "awɯl",
           "қуыс": "quwɯs", "қиын": "qɯjɯn", "киім": "kijim", "тіл": "til", "ұл": "ul", "ғылым": "ʁɯlɯm",
           "жаңа": "ʒaŋa", "қатты": "qatɯ", "аю": "aju", "цирк": "cijrk", "фильм": "fijlm", "этика": "etijka",
           "экономика": "ekonomɯjka", "университет": "ywnijversijtet", "компьютер": "kompjuter",
           "ащы": "aʃʃɯ", "тұщы": "tuʃʃɯ", "жаманға": "ʒamaŋʁa", "мінген": "miŋɡen", "сенбе": "sembe",
           "банк": "baŋk", "сенбі": "sembi"},
    "kaa": {"qız": "qɯz", "kún": "kyn", "suw": "suw", "ruwxındaǵı": "ruwχɯndaʁɯ", "quwıs": "quwɯs", "oqıw": "oqɯw", "waqıt": "waqɯt", "awıl": "awɯl", "jańa": "ʒaŋa",
            "ushın": "uʃɯn", "ǵárezsiz": "ʁærezsiz", "til": "til"},
    "ky": {"кыз": "qɯz", "күн": "kyn", "китеп": "kitep", "тоо": "to", "жок": "ǰoq", "агай": "aʁaj",
           "ел": "jel", "келди": "keldi", "өлкө": "ølkø"},
    "tt": {"кыз": "qɯz", "күл": "kyl", "вакыт": "waqɯt", "авыл": "awɯl", "тау": "taw", "җир": "ʒir",
           "дөнья": "dønjæ", "чәй": "ʃæj", "мәктәп": "mæktæp", "егет": "jeɡet", "су": "su", "кеше": "keʃe", "балаларга": "balalarʁa",
           "унбер": "umber", "менгеч": "meŋɡeʃ", "мәгънә": "mæʁnæ", "тәкъдим": "tæqdim"},
    "ba": {"ҡыҙ": "qɯð", "ваҡыт": "waqɯt", "һыу": "hɯw", "ауыл": "awɯl", "йыл": "jɯl", "аҫ": "aθ", "һауа": "hawa",
           "эт": "it", "ете": "jiti", "тимер": "timir", "ҡош": "quʃ", "тоҙ": "tuð", "һүҙ": "hyð", "көл": "køl", "янғын": "jaŋʁɯn",
           "сөнки": "søŋki"},
    "uz": {"qiz": "qɯz", "yo'q": "joq", "yoʻq": "joq", "bola": "balæ", "choy": "čaj", "og‘iz": "aʁɯz",
           "yangi": "jæŋi", "suv": "suv", "vaqt": "vaqt", "kitob": "kitab", "toʻngʻiz": "toŋʁɯz"},
    "ug": {"قىز": "qɯz", "ئىككى": "iki", "كىتاب": "kitap", "ب": "b", "ئۇد": "ut", "ئارخېولوگ": "arχeolok", "يول": "jol", "كۈن": "kyn", "ئۆي": "øj", "ياڭى": "jaŋi"},
    "tr": {"kız": "kɯz", "IŞIK": "ɯʃɯk", "İki": "iki", "ağaç": "ač", "çocuk": "čoǰuk", "gün": "ɡyn", "yok": "jok"},
    "ka": {"წყალი": "cqali", "ხე": "χe", "ღამე": "ʁame", "ჯარი": "ǰari", "ძმა": "dzma", "მხოლოდ": "mχolot", "ანგელოზი": "aŋɡelozi",
           "ავტორი": "aftori", "ხვალ": "χval"},
    "hu": {"szép": "sep", "magyar": "maɡar", "gyerek": "ɡerek", "kutya": "kuka", "hosszú": "hosu", "üzsi": "yʒi", "könyv": "kønjv", "csak": "čak", "király": "kiraj",
           "munka": "muŋka", "angol": "aŋɡol", "dobtam": "doptam", "képzés": "kebzeʃ", "teljes": "tejeʃ",
           "különb": "kylømb", "egyszer": "ekser", "mondja": "monjɡa", "játszik": "jacik", "cica": "cica"},
    "de": {"schön": "ʃøn", "Straße": "ʃtʁasɯ", "Zeit": "cajt", "Buch": "buχ", "Tag": "tak", "über": "yba",
           "deutsch": "dojč", "gehen": "ɡeɯn", "Haus": "haws", "sagen": "zaɡɯn", "rot": "ʁot", "bitte": "bitɯ",
           "wir": "via", "Kinder": "kinda", "arbeiten": "aʁbajtɯn", "andere": "andɯʁɯ", "gesagt": "ɡɯzakt",
           "bekommen": "bɯkomɯn", "gestern": "ɡestan", "Nation": "nacjon", "dreißig": "dʁajsiχ"},
    "et": {"õhtu": "ɯhtu", "jää": "jæ", "päev": "pæev", "pank": "paŋk", "sõna": "sɯna", "mõis": "mɯjs", "öö": "ø",
           "laud": "lawt", "tüdruk": "tytruk", "šokk": "ʃok", "kabi": "kapi", "pered": "peret", "ning": "niŋk"},
    "pl": {"książka": "kʃowʃka", "przy": "pʃɯ", "chleb": "χlep", "świat": "ʃfjat", "ręka": "reŋka", "ząb": "zomp",
           "niebo": "njebo", "cisza": "čiʃa", "żona": "ʒona", "dziecko": "ǰecko", "syn": "sɯn", "pięć": "pjenjč",
           "auto": "awto", "nauka": "nauka", "nauczyciel": "naučɯčel", "także": "taɡʒe", "prośba": "proʒba", "był": "bɯw"},
    "kab": {"Taqbaylit": "θaqbajliθ", "aẓru": "azru", "tamurt": "θamurθ", "yelli": "jɯli", "akal": "aχal",
            "ngeb": "ŋɡɯb", "angaẓ": "aŋɡaz", "ngedwi": "ŋɡɯðwi", "yettawi": "jɯcawi"},
    "cy": {"dydd": "dið", "llan": "lan", "chwech": "χweχ", "fawr": "vawr", "ffordd": "forð", "yn": "ɯn", "cwm": "kum"},
    "ta": {"அம்மா": "ama", "தமிழ்": "tamir", "பாட்டு": "patɯ", "மகன்": "maɡan", "வீடு": "vidɯ", "ஆறு": "arɯ", "மூன்று": "mundrɯ"},
}


@pytest.mark.parametrize("lang,word,want", [(l, w, p) for l, d in CASES.items() for w, p in d.items()])
def test_known_words(lang, word, want):
    assert to_phones(word, lang) == want


def test_every_language_is_tested():
    assert set(CASES) == set(LANGUAGES)


def test_one_sound_has_one_symbol_in_every_language():
    # The schwa-like vowel, the uvular fricative and the velar nasal used to depend on the letter.
    assert [to_phones(w, lang)[-1] for lang, w in (("de", "bitte"), ("ta", "ஆறு"), ("tr", "kapı"))] == ["ɯ"] * 3
    assert [to_phones(w, lang)[0] for lang, w in (("de", "rot"), ("ka", "ღამე"), ("kab", "ɣer"), ("uz", "g'isht"))] == ["ʁ"] * 4
    assert all("ŋk" in to_phones(w, lang) for lang, w in (("de", "Bank"), ("et", "pank"), ("pl", "bank"), ("ka", "ბანკი"), ("tr", "banka")))


def test_kazakh_assimilation_stops_at_word_boundaries():
    assert to_phones("сен кел", "kk") == "sen kel"


def test_punctuation_and_spaces_are_dropped():
    assert to_phones("  Қыз,  — күн! ", "kk") == "qɯz kyn"


@pytest.mark.parametrize("text,lang", [("2024 жыл", "kk"), ("COVID келди", "ky"), ("қыз", "kaa"), ("", "tt")])
def test_unreadable_text_is_rejected_not_guessed(text, lang):
    with pytest.raises(UnsupportedText):
        to_phones(text, lang)


def test_output_uses_only_the_shared_symbols():
    for lang, words in CASES.items():
        assert set("".join(to_phones(w, lang) for w in words)) <= SYMBOLS
