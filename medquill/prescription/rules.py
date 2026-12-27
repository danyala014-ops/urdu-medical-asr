"""Consultation transcript -> draft prescription (used by medquill/app/server.py for the web app).

Input: the consultation's lines, each labelled Doctor / Patient / "?" by medquill/asr/speakers.py.
Output, in prescription order:
  complaints   the patient's problems (symptoms; illnesses the patient mentions), from every line
  findings     what the doctor found ("آپ کا blood pressure کافی high ہے", "report normal ہے")
  diagnoses    illnesses the doctor names
  medicines    with dose and timing ("دن میں دو بار" -> twice a day)
  tests        investigations to have done
  diet         what to eat or avoid ("چینی بالکل بند کر دیں")
  lifestyle    exercise and habits ("روزانہ walk کریں", "سگریٹ چھوڑ دیں")
  followup     when to come back ("اگلے ہفتے دوبارہ چیک اپ کروائیں")
  suggestions  medicines only the patient mentioned (not added unless the doctor ticks them)
Everything except complaints comes from the Doctor's lines only. The doctor reviews and ticks
everything before saving, so this only has to be a good first draft.

Medical terms are the English terms the model was trained on (medquill/dataset/medical_sentences.py lists); advice
is kept as the doctor's own Urdu sentence, so nothing is lost in translation. It reads the model's
output; it never changes it.
"""

import difflib
import re

from medquill.dataset.medical_sentences import BRANDS, DISEASES, DIET, FORMS, MEDICINES, PK_TESTS, SYMPTOMS, TESTS

URDU_NUMBERS = {"ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6, "سات": 7, "آٹھ": 8,
                "نو": 9, "دس": 10, "گیارہ": 11, "بارہ": 12, "چودہ": 14, "پندرہ": 15, "بیس": 20, "پچیس": 25,
                "تیس": 30, "چالیس": 40, "پچاس": 50, "ساٹھ": 60, "ستر": 70, "پچھتر": 75, "اسی": 80, "نوے": 90}
NUMBER = "|".join(sorted(URDU_NUMBERS, key=len, reverse=True))

# ---------------------------------------------------------------- sentences
# The model writes no punctuation, so lines are split after the verbs that end Urdu sentences.
# A line end (a pause) also ends a sentence; an instruction cut off by a pause
# ("... augmentin لیں" | "پانچ دن تک") is joined back to its medicine in extract().
SENTENCE_END = {"ہے", "ہیں", "تھا", "تھی", "تھے", "ہوں", "ہو", "کریں", "کروائیں", "کرائیں", "کرائیے", "کیجئے",
                "کیجیے", "لیں", "کھائیں", "پیئیں", "پئیں", "پیجیے", "آئیں", "دیں", "رکھیں", "چھوڑیں", "جائیں",
                "بچیں", "سوئیں", "گا", "گی", "گے", "چاہیے", "چاہئے"}
LEADING_FILLERS = {"اور", "اچھا", "تو", "پھر", "ٹھیک", "اب", "بس", "جی", "ہاں", "دیکھیں", "so", "ok", "okay"}
QUESTION = re.compile(r"؟|\?|^(کیا|کب|کیوں|کتنا|کتنی|کتنے|کون|کیسی|کیسا|کیسے)\s|\s(کب سے|کتنے دن|کیسی ہے|کیسا ہے)")
NEGATION = re.compile(r"نہیں|(^|\s)نہ(\s|$)|(^|\s)مت(\s|$)|ضرورت نہیں")


def _sentences(text):
    out, words = [], []
    for w in re.sub(r"[۔،؟.,!?]", lambda m: f" {m.group()} ", text).split():
        if w in "۔،؟.,!?":
            if w in "؟?":
                words.append("؟")
            if words:
                out.append(words)
            words = []
            continue
        words.append(w)
        if w in SENTENCE_END:
            out.append(words)
            words = []
    if words:
        out.append(words)
    cleaned = []
    for ws in out:
        while ws and ws[0].lower() in LEADING_FILLERS:
            ws = ws[1:]
        if ws:
            cleaned.append(" ".join(ws))
    return cleaned


def _turns(lines):
    """Consecutive lines of the same speaker: [(is_doctor, [sentences])]."""
    labelled = any(l.get("role") in ("Doctor", "Patient") for l in lines)
    turns = []
    for line in lines:
        text = " ".join(line.get("text", "").split())
        if not text:
            continue
        doctor = line.get("role") == "Doctor" or not labelled  # unlabelled: all lines are the doctor's
        if turns and turns[-1][0] == doctor:
            turns[-1][1].extend(_sentences(text))
        else:
            turns.append((doctor, _sentences(text)))
    return turns


def doctor_sentences(lines):
    """The Doctor's sentences, in order, split exactly as extract() splits them."""
    out = []
    for doctor, sentences in _turns(lines):
        if doctor:
            out += [s for s in sentences if s not in out]
    return out


# ---------------------------------------------------------------- terms
def _english(terms):
    return sorted({en for en, _ in terms if re.search("[a-z]", en)}, key=len, reverse=True)


def _pattern(terms):
    return re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in terms) + r")(?![a-z0-9])", re.I)


MEDICINE_RE = _pattern(_english(MEDICINES + BRANDS))
TEST_RE = _pattern(_english(TESTS + PK_TESTS))
SYMPTOM_RE = _pattern(_english(SYMPTOMS))
DISEASE_RE = _pattern(_english(DISEASES))

# Urdu complaint words -> English label for the prescription.
URDU_COMPLAINTS = [
    (r"سینے میں درد|سینے کا درد", "chest pain"), (r"سر (میں )?درد|سر کا درد", "headache"),
    (r"پیٹ (میں )?درد", "abdominal pain"), (r"کمر (میں )?درد", "back pain"), (r"گلے (میں )?درد|گلا خراب", "sore throat"),
    (r"دانت (میں )?درد", "toothache"), (r"گردن (میں )?درد", "neck pain"), (r"جوڑوں (میں )?درد", "joint pain"),
    (r"گھٹن(ے|وں) (میں )?درد", "knee pain"), (r"ٹانگ(وں)? (میں )?درد", "leg pain"), (r"بازو (میں )?درد", "arm pain"),
    (r"کان (میں )?درد", "ear pain"), (r"بخار", "fever"), (r"کھانسی", "cough"), (r"نزلہ|زکام", "cold / runny nose"),
    (r"چکر", "dizziness"), (r"الٹی|الٹیاں|قے", "vomiting"), (r"متلی|دل خراب", "nausea"), (r"دست|پیچش", "diarrhea"),
    (r"قبض", "constipation"), (r"کمزوری", "weakness"), (r"تھکاوٹ|تھکن", "tiredness"), (r"جلن", "burning"),
    (r"خارش", "itching"), (r"سوجن", "swelling"), (r"سانس (پھول|لینے میں (تکلیف|مشکل))", "breathlessness"),
    (r"بھوک نہیں", "loss of appetite"), (r"پیاس", "excessive thirst"),
    (r"(بار بار|زیادہ) پیشاب|پیشاب (بار بار|زیادہ|میں جلن)", "frequent urination"), (r"ڈکار", "sour burps"),
    (r"گلہ خراب", "sore throat"), (r"نیند نہیں", "poor sleep"), (r"گھبراہٹ", "anxiety / palpitations"),
]
URDU_COMPLAINTS = [(re.compile(p), label) for p, label in URDU_COMPLAINTS]

# ---------------------------------------------------------------- advice cues
FOLLOWUP = re.compile(r"دوبارہ|follow ?up|ایمرجنسی|emergency|specialist|سپیشلسٹ|اسپیشلسٹ|ریفر|refer|اگلے (ہفتے|مہینے)|(\S+) (دن|ہفتے|ہفتوں|مہینے) (کے )?بعد|چیک ?اپ|چیکنگ|چیکک|"
                      r"معائنہ|(report|رپورٹ) (لے کر|دکھا)|واپس آ", re.I)
FOOD = re.compile(r"چینی|میٹھ|نمک|گھی|تیل|تلی|تلا|چکنائی|روغنی|چاول|مرچ|مصال|گوشت|دودھ|دہی|انڈ|پھل|سبزی|روٹی|"
                  r"چائے|کافی|بوتل|cold drink|fast food|junk|بیکری|ٹھنڈی چیز|پانی|diet|ڈائٹ|پرہیز|خوراک|غذا|"
                  r"salt|sugar free|oily|fried", re.I)
EAT = re.compile(r"کھان|کھائیں|کھاؤ|پیئیں|پئیں|پینا|پینی|پرہیز|diet|ڈائٹ|بند کر|کم کر|چھوڑ", re.I)
LIFESTYLE = re.compile(r"غرار|gargle|بھاپ|steam|walk|واک|سیر|چہل قدمی|ورزش|exercise|yoga|یوگا|jogging|جاگنگ|سائیکل|سگریٹ|smoking|نسوار|"
                       r"گٹکا|وزن|weight|آرام کر|rest|نیند|سوئیں|سونا|sleep|stress|ٹینشن|دھوپ|bed rest", re.I)
MEASURE = re.compile(r"blood pressure|bp|بی ?پی|بلڈ ?پریشر|گلا|گلہ|throat|sugar|شوگر|pulse|نبض|temperature|oxygen|ecg|echo|report|"
                     r"رپورٹ|x ?ray|ایکسرے|ultrasound|test|ٹیسٹ|hb|cholesterol|کولیسٹرول|heart|دل|chest|سینہ|"
                     r"پھیپھڑ|lungs?|liver|جگر|kidney|گردے|infection|انفیکشن|level", re.I)
STATE = re.compile(r"تبدیلی|change|infected|high|low|normal|ہائی|لو|نارمل|زیادہ|کم|ٹھیک|خراب|بڑھ|صاف|clear|کلیئر|کمزور|بہتر|کنٹرول|"
                   r"control|infection|انفیکشن|مسئلہ|problem|weak", re.I)
INSTRUCTION = re.compile(r"کروائیں|کرائیں|کریں|لیں|کھائیں|پیئیں|آئیں")
# Advice is an instruction: "walk کریں", "walk کرنی ہے", "سگریٹ چھوڑ دیں" -- not "آپ exercise کرتی ہیں".
FOLLOWUP_WHEN = re.compile(r"(\S+) (دن|ہفتے|ہفتوں|مہینے) (کے )?بعد|اگلے (ہفتے|مہینے)")
IMPERATIVE = re.compile(r"کریں|کرنی|کرنا|کیجئے|کیجیے|کیا کریں|چھوڑ|رکھیں|کھائیں|پیئیں|پئیں|بند|پرہیز|کم کر|سوئیں|آئیں|"
                        r"دکھائیں|کروائیں|کرائیں|لیں|ملیں|جائیں|avoid|stop|quit|do |take")
FOOD_MEAL = re.compile(r"(رات|دوپہر|صبح) کا کھانا|ناشتہ|dinner|breakfast")

# ---------------------------------------------------------------- medicine details
TIMING = [
    (r"دن میں (ایک|1) (بار|مرتبہ|دفعہ)|once a day|once daily", "once a day"),
    (r"دن میں (دو|2) (بار|مرتبہ|دفعہ)|twice a day", "twice a day"),
    (r"دن میں (تین|3) (بار|مرتبہ|دفعہ)|three times a day", "three times a day"),
    (rf"ہر ({NUMBER}|\d+) گھنٹے", None),  # every N hours (filled in below)
    (r"صبح\s*(،\s*)?(دوپہر|دو پہر|دوپیر|دو پیر|دپیر|دپہر)\s*(اور\s*)?شام", "morning, noon and evening"),
    (r"صبح\s*(اور\s*)?شام", "morning and evening"),
    (r"روزانہ|daily", "daily"), (r"ضرورت (پڑنے )?پر|when needed", "when needed"),
]
WHEN = [
    (r"رات کو سونے سے پہلے|سونے سے پہلے|at bedtime", "at bedtime"), (r"رات کو|رات میں", "at night"),
    (r"ناشتے سے پہلے", "before breakfast"), (r"ناشتے کے (ساتھ|بعد)", "with breakfast"), (r"خالی پیٹ", "empty stomach"),
    (r"کھانے کے بعد|after meals", "after meals"), (r"کھانے سے پہلے|before meals", "before meals"),
]
QUANTITY = [(r"آدھی گولی", "half tablet"), (r"(ایک|1) گولی", "1 tablet"), (r"(دو|2) گولیاں", "2 tablets"),
            (r"(ایک|1) چمچ", "1 spoon"), (r"(دو|2) چمچ", "2 spoons"), (r"(ایک|1) کیپسول", "1 capsule")]
COURSE = re.compile(rf"({NUMBER}|\d+)\s+(دن|ہفتے|ہفتوں|مہینے)\s+(تک|کے لیے|کیلئے)")
COURSE_UNITS = {"دن": "day", "ہفتے": "week", "ہفتوں": "week", "مہینے": "month"}
# A dose: digits or Urdu number words ("چھ سو پچیس" = 625), optionally with a unit.
_NUM_WORD = rf"(?:\d+(?:\.\d+)?|{NUMBER}|سو|ہزار)"
DOSE_ANY = re.compile(rf"(?<![\w])({_NUM_WORD}(?:\s+{_NUM_WORD})*)\s*(mg|ml|mcg|iu|g|ملی ?گرام|ملی ?لیٹر|گرام)?(?![\w])", re.I)
# ...but not a count of days, times, spoons or tablets ("پانچ دن تک", "دو بار", "ایک گولی").
NOT_DOSE = re.compile(r"^\s*(?:(?:دن|ہفتے|ہفتوں|مہینے|منٹ|گھنٹے|سال)\s+(?:تک|کے|بعد|سے)|بار|دفعہ|مرتبہ|چمچ|گولی|گولیاں|کپ|کیپسول|"
                      r"قطرے|times?|days?|weeks?)")
UNITS = {"ملی گرام": "mg", "ملیگرام": "mg", "ملی لیٹر": "ml", "ملیلیٹر": "ml", "گرام": "g"}


def _num(word):
    return int(word) if word.isdigit() else URDU_NUMBERS[word]


def _number(words):
    """"چھ سو پچیس" -> 625, "500" -> 500, "پانچ" -> 5."""
    total, current = 0, 0
    for w in words.split():
        if w == "سو":
            current = (current or 1) * 100
        elif w == "ہزار":
            total += (current or 1) * 1000
            current = 0
        elif re.fullmatch(r"\d+(\.\d+)?", w):
            current += float(w) if "." in w else int(w)
        else:
            current += URDU_NUMBERS.get(w, 0)
    return total + current


def _dose(window):
    """Dose said after a medicine name. If the doctor corrects it ("بیس ملی گرام ... نہیں چالیس
    ملی گرام"), the last dose with a unit wins; otherwise a number right after the name."""
    found = []
    for m in DOSE_ANY.finditer(window):
        if NOT_DOSE.match(window[m.end():]):
            continue
        n = _number(m.group(1))
        unit = UNITS.get(m.group(2), (m.group(2) or "").lower())
        found.append((m.start(), f"{n} {unit}".strip()))
    with_unit = [d for _, d in found if " " in d]
    if with_unit:
        return with_unit[-1]
    return found[0][1] if found and found[0][0] <= 2 else ""


def _details(text):
    """Quantity / how often / when / how long, from the sentence that names the medicine."""
    parts = [next((en for p, en in QUANTITY if re.search(p, text)), None)]
    timing = None
    for p, en in TIMING:
        if m := re.search(p, text, re.I):
            timing = en or f"every {_num(m.group(1))} hours"
            break
    parts.append(timing)
    parts.append(next((en for p, en in WHEN if re.search(p, text, re.I)), None)
                 or (None if timing and "morning" in timing else ("in the morning" if re.search(r"(^|\s)صبح(\s|$)", text) else None)))
    if m := COURSE.search(text):
        n = _num(m.group(1))
        parts.append(f"for {n} {COURSE_UNITS[m.group(2)]}{'s' if n > 1 else ''}")
    return [p for p in parts if p]


# ---------------------------------------------------------------- names written in many ways
# The model may write a medicine or test in English ("panadol"), in Urdu script ("پیناڈول"), or
# misspelled ("thyroxn", "اگمنٹن"). The term lists of medquill/dataset/medical_sentences.py give the English and
# Urdu spellings; near-misspellings of single words are matched too.
def _spellings(terms):
    out = {}
    for en, ur in terms:
        if re.search("[a-z]", en):
            out[en.lower()] = en.lower()
            out[ur] = en.lower()
    return out


# A medicine named only by its form ("ایک cream دے رہا ہوں") still goes on the prescription.
GENERIC_FORMS = [(en, ur) for en, ur in FORMS if en in {"cream", "drops", "inhaler", "syrup", "injection", "sachet"}]
MED_SPELLINGS = _spellings(MEDICINES + BRANDS + GENERIC_FORMS)
TEST_SPELLINGS = _spellings(TESTS + PK_TESTS)
# Ordinary words that look like a medicine or test name to a spelling matcher.
NOT_TERMS = {"report", "normal", "level", "sugar", "check", "checking", "tablet", "doctor", "patient", "medicine",
             "daily", "exercise", "specialist", "basically", "problem", "infected", "infection", "pressure", "blood"}
_URDU_WORD = re.compile(r"[\u0600-\u06ff]{5,}")
_LATIN_WORD = re.compile(r"[a-z][a-z0-9]{4,}", re.I)


def find_terms(text, spellings):
    """[(start, end, english name)] of the names in text, left to right, without overlaps."""
    latin = [k for k in spellings if re.search("[a-z]", k)]
    urdu = sorted((k for k in spellings if not re.search("[a-z]", k) and len(k) >= 3), key=len, reverse=True)
    spans = [(m.start(), m.end(), m.group(1).lower()) for m in _pattern(latin).finditer(text)]
    for sp in urdu:
        spans += [(m.start(), m.end(), spellings[sp]) for m in re.finditer(re.escape(sp), text)]
    for m in _LATIN_WORD.finditer(text):
        w = m.group().lower()
        if w not in spellings and w not in NOT_TERMS:
            close = difflib.get_close_matches(w, latin, n=1, cutoff=0.8)
            if close:
                spans.append((m.start(), m.end(), spellings[close[0]]))
    for m in _URDU_WORD.finditer(text):
        for c in difflib.get_close_matches(m.group(), urdu, n=3, cutoff=0.75):
            if m.group()[0].replace("آ", "ا") == c[0].replace("آ", "ا"):  # short/common words match by chance
                spans.append((m.start(), m.end(), spellings[c]))
                break
    out = []
    for sp in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if not out or sp[0] >= out[-1][1]:
            out.append(sp)
    return out


def _medicines(sentence):
    """[(name, dose, negated)] in one sentence."""
    found = find_terms(sentence, MED_SPELLINGS)
    out = []
    for i, (start, end, name) in enumerate(found):
        stop = found[i + 1][0] if i + 1 < len(found) else len(sentence)
        window = sentence[end:stop]
        # "X مت لیں" / "X کی ضرورت نہیں" right after the name; "نہیں چالیس" is a correction, not a no.
        near = " ".join(window.split()[:5])
        negated = bool(NEGATION.search(near)) and not re.search(rf"نہیں\s+{_NUM_WORD}", near)
        out.append((name, _dose(window), negated))
    return out


# Abbreviations written upper-case on the prescription (cbc -> CBC, dengue ns1 -> Dengue NS1).
UPPER = {"ecg", "cbc", "ct", "mri", "eeg", "lft", "rft", "hba1c", "esr", "crp", "ns1", "mp", "hbsag",
         "hcv", "pcr", "re", "tsh", "bsr", "bsf", "b12", "pt", "inr", "ett", "abgs", "ck", "mb", "hcg", "ors", "cac"}


def _display(term):
    return " ".join(w.upper() if w in UPPER else w.capitalize() for w in term.split())


# ---------------------------------------------------------------- vitals
# Only when the numbers are written as digits (the model often writes small numbers in Urdu words;
# the doctor fills in what is missing on the review screen).
VITALS = {
    "bp": re.compile(r"(?:bp|b p|blood pressure|بی ?پی|بلڈ ?پریشر)\D{0,25}?(\d{2,3})\s*(?:/|بٹا|over|اوور|by)\s*(\d{2,3})", re.I),
    "pulse": re.compile(r"(?:pulse|نبض|heart rate|ہارٹ ریٹ)\D{0,20}?(\d{2,3})", re.I),
    "temp": re.compile(r"(?:temperature|temp|ٹمپریچر|بخار)\D{0,20}?(\d{2,3}(?:\.\d)?)|(\d{2,3}(?:\.\d)?)\s*(?:degree|ڈگری|°)", re.I),
    "rr": re.compile(r"(?:respiratory rate|resp rate|rr|سانس کی رفتار)\D{0,15}?(\d{1,2})(?!\d)", re.I),
    "weight": re.compile(r"(?:weight|وزن)\D{0,20}?(\d{2,3}(?:\.\d)?)|(\d{2,3}(?:\.\d)?)\s*(?:kg|kilo|کلو)", re.I),
    "height": re.compile(r"(\d)\s*(?:feet|foot|ft|فٹ)\s*(?:(\d{1,2})\s*(?:inch|inches|in|انچ))?|(\d{3})\s*(?:cm|سینٹی میٹر)", re.I),
}


URDU_BP = re.compile(rf"(?:bp|b p|blood pressure|بی ?پی|بلڈ ?پریشر)\D{{0,15}}?((?:{NUMBER}|سو)(?:\s+(?:{NUMBER}|سو))*)\s+(?:بٹا|اوور|پر)\s+((?:{NUMBER}|سو)(?:\s+(?:{NUMBER}|سو))*)", re.I)


def _vitals(text):
    out = {}
    if m := URDU_BP.search(text):  # "بی پی ایک سو ساٹھ بٹا سو" -> 160/100
        out["bp"] = f"{_number(m.group(1))}/{_number(m.group(2))}"
    for key, pattern in VITALS.items():
        m = pattern.search(text)
        if not m:
            continue
        g = [x for x in m.groups() if x]
        if key == "bp":
            out[key] = f"{m.group(1)}/{m.group(2)}"
        elif key == "height":
            out[key] = f"{m.group(3)} cm" if m.group(3) else f"{m.group(1)} ft {m.group(2) or 0} in"
        elif key == "weight":
            out[key] = f"{g[0]} kg"
        else:
            out[key] = g[0]
    return out


# ---------------------------------------------------------------- extraction
def extract(lines):
    """lines: [{"role": "Doctor"|"Patient"|"?"|None, "text": str}] -> draft prescription dict."""
    complaints, findings, diagnoses, medicines, tests, vitals = {}, {}, {}, {}, {}, {}
    diet, lifestyle, followup, suggested = {}, {}, {}, {}

    def note(group, sentence):
        group.setdefault(sentence, {"name": sentence, "detail": ""})

    for doctor, sentences in _turns(lines):
        last_meds = []  # medicines of the previous sentence, for "... لیں، پانچ دن تک"
        for s in sentences:
            if doctor:
                for k, v in _vitals(s).items():
                    vitals.setdefault(k, v)
            asked = bool(QUESTION.search(s))
            negated = bool(NEGATION.search(s))

            # Complaints: from anyone, unless it is a question or denied ("بخار نہیں ہے").
            if not asked and not negated:
                for m in SYMPTOM_RE.finditer(s):
                    complaints.setdefault(m.group(1).lower(), None)
                for p, label in URDU_COMPLAINTS:
                    if p.search(s):
                        complaints.setdefault(label, None)
            for m in DISEASE_RE.finditer(s):
                if not asked and not negated:
                    (diagnoses if doctor else complaints).setdefault(m.group(1).lower(), None)

            meds = _medicines(s)
            if not doctor:
                for name, dose, _ in meds:
                    suggested.setdefault(name, {"name": _display(name), "detail": dose})
                continue
            if asked:
                last_meds = []
                continue

            # A short sentence with only an instruction belongs to the medicine just named.
            advice = FOLLOWUP.search(s) or LIFESTYLE.search(s) or (FOOD.search(s) and EAT.search(s))
            if not meds and last_meds and not advice:
                # The doctor corrects the dose in the next breath: "risek بیس ملی گرام لیں | نہیں چالیس ملی گرام"
                # Only when the sentence itself opens with the correction: a wrong dose is the worst
                # error on a prescription, and "<unrecognised medicine> بیس ملی گرام نہیں چالیس" must not
                # change the previous medicine's dose.
                corrects = re.match(rf"\s*(نہیں|بلکہ|یعنی|sorry|سوری)\b.*?{_NUM_WORD}", s)
                new_dose = _dose(s) if len(last_meds) == 1 and corrects else ""
                extra = _details(s) if len(s.split()) <= 10 else []
                if new_dose or extra:
                    for name in last_meds:
                        old = medicines[name]["detail"].split(" · ")
                        dose, how = (old[0], old[1:]) if old and DOSE_ANY.fullmatch(old[0].replace(" mg", "")) else ("", old)
                        dose = new_dose or dose
                        how = ", ".join(x for x in [*[h for h in how if h], *extra] if x)
                        medicines[name]["detail"] = " · ".join(x for x in [dose, how] if x)
                    continue
            last_meds = [name for name, _, neg in meds if not neg]

            if meds:
                how = ", ".join(_details(s))
                for name, dose, neg in meds:
                    if neg:
                        continue
                    detail = " · ".join(x for x in [dose, how] if x)
                    old = medicines.get(name)
                    if not old or len(detail) > len(old["detail"]):  # keep the most complete mention
                        medicines[name] = {"name": _display(name), "detail": detail}
            for _, _, t in find_terms(s, TEST_SPELLINGS):
                if not negated:
                    tests.setdefault(t, {"name": _display(t), "detail": ""})
            if meds:
                continue  # a medicine sentence ("کھانے کے بعد لیں") is not diet advice

            instruction = bool(IMPERATIVE.search(s))
            # "دو ہفتے کے بعد دوبارہ ..." is a follow-up even when the verb was misheard ("آئیں" -> "ہیں").
            if FOLLOWUP.search(s) and (instruction or FOLLOWUP_WHEN.search(s)):
                note(followup, s)
            elif (FOOD.search(s) or FOOD_MEAL.search(s)) and EAT.search(s) and instruction:
                note(diet, s)
            elif LIFESTYLE.search(s) and instruction:
                note(lifestyle, s)
            elif MEASURE.search(s) and STATE.search(s) and not INSTRUCTION.search(s):
                note(findings, s)

    for name in medicines:
        suggested.pop(name, None)
    # "x ray" is also inside "chest x ray": keep only the longer test.
    for t in list(tests):
        if any(t != o and re.search(rf"\b{re.escape(t)}\b", o) for o in tests):
            tests.pop(t)
    return {
        "complaints": [{"name": n, "detail": ""} for n in complaints],
        "findings": list(findings.values()),
        "diagnoses": [{"name": n, "detail": ""} for n in diagnoses],
        "medicines": list(medicines.values()),
        "tests": list(tests.values()),
        "diet": list(diet.values()),
        "lifestyle": list(lifestyle.values()),
        "followup": list(followup.values()),
        "suggestions": list(suggested.values()),
        "vitals": vitals,
    }


def terms(text):
    """Medical terms in one line, for the chips shown under it (e.g. ["chest pain", "Panadol 500 mg"])."""
    found = extract([{"role": None, "text": text}])
    return ([c["name"] for c in found["complaints"]]
            + [" ".join(x for x in [m["name"], m["detail"].split(" · ")[0] if m["detail"][:1].isdigit() else ""] if x)
               for m in found["medicines"]]
            + [t["name"] for t in found["tests"]])


if __name__ == "__main__":
    import json

    demo = [  # the author's test consultation from the web app (2026-10-22) + typical lines
        {"role": "Doctor", "text": "آپ کا کیا ہال چال ہے"},
        {"role": "Doctor", "text": "اچھا آپ ایسا کریں کہ آپ صبح دوپیر اور شام panadol کی گولی کھائیں"},
        {"role": "Doctor", "text": "اور روزانہ پانچ کھینٹے walk کریں"},
        {"role": "Doctor", "text": "اور اگلے ہفتے دوبارہ مجھے چیکک کروائیں"},
        {"role": "Patient", "text": "ڈاکٹر صاحب مجھے تین دن سے بخار ہے اور سر میں درد ہے میں نے خود brufen لی تھی"},
        {"role": "Doctor", "text": "آپ کا blood pressure کافی high ہے اور sugar بھی زیادہ ہے"},
        {"role": "Doctor", "text": "آپ کو hypertension ہے augmentin 625 دن میں دو بار کھانے کے بعد لیں پانچ دن تک"},
        {"role": "Doctor", "text": "cbc اور esr کروائیں چینی بالکل بند کر دیں اور تلی ہوئی چیزوں سے پرہیز کریں"},
        {"role": "Doctor", "text": "سگریٹ چھوڑ دیں اور report لے کر آئیں"},
        {"role": "Doctor", "text": "کیا آپ کو کھانسی ہے"},
        {"role": "Doctor", "text": "آپ کا bp 150/90 ہے pulse 72 اور وزن 79 کلو ہے قد 5 فٹ 4 انچ"},
    ]
    print(json.dumps(extract(demo), ensure_ascii=False, indent=1))
