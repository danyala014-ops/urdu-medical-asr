"""Real Pakistani medical speech from YouTube, for training (see docs/PROJECT_HANDOFF.md §10).

Finding channels:
    python -m medquill.dataset.youtube search      # search YouTube for Urdu health videos -> data_yt/search.tsv
    python -m medquill.dataset.youtube sample      # per doctor channel: 2 videos, 2 min each, transcribed by omni-ft
                                          # -> data_yt/samples/samples.json (does the channel mix Urdu + English?)
Building the dataset (data_yt/dataset/):
    python -m medquill.dataset.youtube collect     # list the videos of the chosen channels (DATASET_CHANNELS) -> videos.jsonl
    python -m medquill.dataset.youtube download 20 # download ~20 more hours: speech cut into 2-20 s clips -> clips/, clips.jsonl
    python -m medquill.dataset.youtube label       # Gemini transcripts, 700 clips (max 1.8 h) per request -> labels.jsonl (free daily
                                          # limit: when it is reached, run it again the next day)
    python -m medquill.dataset.youtube stats       # hours per channel, labelled / accepted / test
    python -m medquill.dataset.youtube view        # index.html: every clip with an audio player and its transcript
    python -m medquill.dataset.youtube terms       # Pakistani medicine / lab-test videos -> videos.jsonl ("terms")
    python -m medquill.dataset.youtube review      # http://localhost:8770: decide the clips the filters are unsure about
    python -m medquill.dataset.youtube topics      # topic tags per video -> topics.jsonl
    python -m medquill.dataset.youtube agree       # omni-ft second opinion on every label -> omni_ft.jsonl
    python -m medquill.dataset.youtube voices      # voiceprints + pitch per clip, then `speakers` -> speakers.jsonl
All commands with explanations: docs/COMMANDS.txt.

Clips are Ogg Opus, 16 kHz mono (~1.5 GB per 100 h; WAV would be ~11 GB). Whole channels are held out
as the test set (TEST_CHANNELS), so the test never contains a voice heard in training.
Everything is saved after each video / request, so an interrupted run continues where it stopped.
YouTube audio is copyrighted: data_yt/ is git-ignored and never published. Only this public audio is
sent to Gemini, never consultation or volunteer recordings.
"""

import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from medquill.paths import VOCAB, DATA_YT, VENV_BIN

DATA = DATA_YT
SEARCH = DATA / "search.tsv"
SAMPLES = DATA / "samples"
YT_DLP = [str(VENV_BIN / "yt-dlp"), "-q", "--no-warnings", "--js-runtimes", "node"]

TOPICS = [  # second search round (more channels): "<topic> ka ilaj urdu doctor" and "<topic> urdu doctor"
    "diabetes", "high bp", "low bp", "heart disease", "angina", "stroke", "fatty liver", "jaundice", "piles",
    "constipation", "diarrhea", "acidity", "h pylori", "ibs", "kidney failure", "urine infection", "prostate",
    "pcos", "periods problem", "pregnancy", "infertility", "breastfeeding", "baby vaccination", "child pneumonia",
    "child diarrhea", "anemia", "vitamin d deficiency", "vitamin b12", "joint pain", "arthritis", "gout uric acid",
    "osteoporosis", "sciatica", "neck pain", "headache", "epilepsy", "depression", "anxiety", "insomnia",
    "tb tuberculosis", "pneumonia", "covid", "flu", "sinus", "tonsils", "ear infection", "eye infection",
    "cataract", "acne", "eczema", "psoriasis", "hair fall", "dental pain", "obesity weight loss", "cancer",
    "breast cancer", "hepatitis b", "malaria", "allergy", "chest infection", "cough syrup", "painkiller",
    "blood test report", "ultrasound report", "ecg report", "cbc test",
]
NOT_DOCTOR = re.compile(r"hakeem|hakim|herbal|totk|wazif|ubqari|islam|quran|desi|dawakhana|homo?eo|qari|maulana|"
                        r"news|tv\b|geo|ary|samaa|dunya|express|bol|cooking|recipe|kitchen", re.I)
QUERIES = [
    "sugar ka ilaj urdu doctor", "blood pressure ka ilaj urdu doctor", "dengue fever symptoms urdu doctor",
    "typhoid ka ilaj urdu", "thyroid ka ilaj urdu doctor", "cholesterol kam karne ka tarika doctor urdu",
    "kidney stone ka ilaj urdu doctor", "asthma ka ilaj urdu doctor", "hepatitis c ka ilaj urdu",
    "heart attack symptoms urdu cardiologist", "pregnancy mein kya khayen gynecologist urdu",
    "bachon ka bukhar child specialist urdu", "gastric ulcer ka ilaj urdu", "migraine ka ilaj urdu doctor",
    "back pain ka ilaj urdu orthopedic", "skin allergy ka ilaj dermatologist urdu",
    "doctor patient consultation urdu pakistan", "health show urdu doctor pakistan",
    "medicine ke side effects urdu doctor", "antibiotics kab lena chahiye urdu doctor",
]
# Doctor channels found by `search` (herbal / spiritual channels left out).
CHANNELS = [
    "oladoc - Find The Best Doctors", "Marham Find A Doctor", "Dr. Muhammad Ibrahim", "Dr Rizwan Gohar -l- Child Specialist",
    "Professor Dr Javed Iqbal", "Health Care Hospital", "Gynae Solution", "Dr Sulman Feroz", "Dr. Saima Zaki - Gynecologist",
    "Dr. Irfan Azeem", "NephChat with Dr Shafiq Cheema", "Dr Aurangzeb Afzal Health TV", "Dr Asif Izhar",
    "dr afzal critical care medicine", "Dr. Muhammad Ateeq Azam", "Dr.Khalid Jamil Akhtar", "Dr. Bilquis Shaikh",
    "Dr.Abdul Basit", "Sehat Studio - The Urdu Health Channel", "QAS Health", "Health Point Pakistan",
]


def ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def search(queries=None, per_query=15, out=SEARCH):
    """Appends new results to search.tsv (or `out`); queries already searched are skipped."""
    DATA.mkdir(exist_ok=True)
    done_file = DATA / "searched.txt"
    done = set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()
    seen = {line.split("\t")[0] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    for q in queries or QUERIES:
        if q in done:
            continue
        wait = 120
        while True:
            res = subprocess.run(YT_DLP + ["--flat-playlist", "--print",
                                           "%(id)s\t%(channel)s\t%(channel_url)s\t%(duration)s\t%(title)s",
                                           f"ytsearch{per_query}:{q}"], capture_output=True, text=True, timeout=300)
            if res.stdout.strip() or not TEMPORARY.search(res.stderr):
                break
            print(f"  search blocked / offline; retrying in {wait // 60} min", flush=True)  # not marked done
            time.sleep(wait)
            wait = min(wait * 2, 3600)
        with out.open("a", encoding="utf-8") as f:
            for line in res.stdout.splitlines():
                if line.count("\t") >= 4 and line.split("\t")[0] not in seen:
                    seen.add(line.split("\t")[0])
                    f.write(line + "\n")
        with done_file.open("a", encoding="utf-8") as f:
            f.write(q + "\n")
        print(f"{len(seen):5d} videos  ({q})", flush=True)


# Medicine and lab-test videos (2026-10-27): Pakistani "<brand> tablet uses in Urdu" / "<test> kya hai" videos say
# brand and test names again and again in a Pakistani voice, which the doctor channels rarely do.
SEARCH_TERMS = DATA / "search_terms.tsv"
TERMS_HOURS_PER_CHANNEL = 2
URDU_TITLE = re.compile(r"urdu|[\u0600-\u06ff]|pakistan|\bdawai|\bdawa\b|\bkya hai\b|\bke fayde|\bka istemal", re.I)


def term_queries():
    import medquill.dataset.medical_sentences as m

    name = lambda x: x[0] if isinstance(x, (tuple, list)) else x
    return ([f"{name(b)} uses in urdu" for b in m.BRANDS] + [f"{name(t)} test in urdu" for t in m.PK_TESTS] +
            ["tablet uses in urdu", "syrup uses in urdu", "injection uses in urdu", "capsule uses in urdu",
             "cream uses in urdu", "eye drops uses in urdu", "medicine uses in urdu pakistan",
             "dawai ke fayde aur nuksan urdu", "antibiotic tablet uses in urdu", "painkiller tablet uses in urdu",
             "sugar ki dawai urdu", "blood pressure ki dawai urdu", "vitamin tablet uses in urdu",
             "cough syrup uses in urdu", "acidity ki dawai urdu", "allergy ki dawai urdu", "pharmacist urdu medicine",
             "blood test report kaise parhe urdu", "urine test report urdu", "lab test kyun karwaya jata hai urdu",
             "cbc report urdu", "lipid profile test urdu", "thyroid test report urdu", "ultrasound report urdu",
             "x ray report urdu", "ecg report urdu", "prescription kaise parhe urdu", "doctor ka nuskha urdu"])


def term_queries_2():
    """Second wording for every brand / test (user 2026-11-08: more medicine and test-name speech): finds the
    videos the first wording ("uses in urdu") did not return."""
    import medquill.dataset.medical_sentences as m

    name = lambda x: x[0] if isinstance(x, (tuple, list)) else x
    return ([f"{name(b)} ke fayde aur nuksan" for b in m.BRANDS] + [f"{name(t)} test kya hai urdu" for t in m.PK_TESTS] +
            ["dawai ka sahi istemal urdu", "medicine side effects urdu pakistan", "lab test normal range urdu",
             "test report samjhein urdu", "doctor ne kaunsi dawai likhi urdu", "tablet kab aur kaise khayen urdu",
             "khali pet test urdu", "blood test se pehle kya karein urdu", "generic aur brand dawai urdu",
             "pakistan medicine price urdu"])


def term_queries_3():
    """Third round (user 2026-11-16: "find videos that have more names of medicines and medical tests", new
    voices): generic (salt) names, tests / imaging / procedures with new wordings, and a third brand wording.
    Names in HELD_OUT (the unseen-term test set) are never searched."""
    import medquill.dataset.medical_sentences as m

    name = lambda x: x[0] if isinstance(x, (tuple, list)) else x
    held = {h.lower() for h in m.HELD_OUT}
    keep = lambda xs: [name(x) for x in xs if name(x).lower() not in held]
    return ([f"{g} uses in urdu" for g in keep(m.MEDICINES)] + [f"{g} tablet ke fayde urdu" for g in keep(m.MEDICINES)]
            + [f"{b} kis bimari ki dawa hai" for b in keep(m.BRANDS)]
            + [f"{t} report kaise samjhein urdu" for t in keep(m.PK_TESTS)]
            + [f"{t} kya hota hai urdu" for t in keep(m.TESTS) + keep(m.PROCEDURES)]
            + ["pharmacist medicine names urdu", "dawaiyon ke naam urdu", "medical store dawai urdu",
               "nurse injection names urdu", "lab technician test names urdu", "pathology lab urdu lecture",
               "pharmacology lecture urdu", "dispenser course urdu", "medicine classification urdu",
               "antibiotics names urdu", "blood test names urdu", "pakistani doctor prescription explain urdu"])


def term_queries_4():
    """Fourth round (user 2026-11-20: "as much medicine name and test name and illness name or medical condition
    name as possible"): illnesses and symptoms (never searched before) plus a new wording per brand and lab test.
    Names in HELD_OUT are never searched."""
    import medquill.dataset.medical_sentences as m

    name = lambda x: x[0] if isinstance(x, (tuple, list)) else x
    held = {h.lower() for h in m.HELD_OUT}
    keep = lambda xs: [name(x) for x in xs if name(x).lower() not in held]
    return ([f"{d} ka ilaj aur dawai urdu" for d in keep(m.DISEASES)]
            + [f"{d} ki alamat aur test urdu" for d in keep(m.DISEASES)]
            + [f"{s} ki wajah aur ilaj urdu" for s in keep(m.SYMPTOMS)]
            + [f"{b} dosage urdu" for b in keep(m.BRANDS)]
            + [f"{t} test kab karwana chahiye urdu" for t in keep(m.PK_TESTS)]
            + ["bimariyon ke naam urdu", "common diseases urdu lecture", "medical conditions urdu lecture",
               "doctor ne konsa test likha urdu", "nuskha samjhein dawai aur test urdu"])


def find_term_videos():
    """Searches term_queries(), keeps Urdu videos of 1-30 min (title says Urdu / Pakistan or is in Urdu script,
    no Hindi script, channel not excluded or herbal), at most TERMS_HOURS_PER_CHANNEL per channel, and adds
    them to videos.jsonl with "terms": true (downloaded right after the consultations, no channel cap)."""
    search(term_queries() + term_queries_2(), per_query=15, out=SEARCH_TERMS)
    search(term_queries_3(), per_query=20, out=SEARCH_TERMS)  # 2026-11-16: more names, new voices
    search(term_queries_4(), per_query=20, out=SEARCH_TERMS)  # 2026-11-20: illnesses, symptoms, new wordings
    known = {v["video"] for v in read_jsonl(VIDEOS)}
    per_channel, rows = defaultdict(float), []
    for v in read_jsonl(VIDEOS):  # a later search adds to a channel's earlier medicine videos, not a new 2 h
        if v.get("terms"):
            per_channel[v["channel"]] += v["seconds"]
    for line in SEARCH_TERMS.read_text(encoding="utf-8").splitlines():
        vid, ch, _, dur, title = line.split("\t", 4)
        dur = float(dur) if dur not in ("NA", "") else 0
        if (vid in known or not 60 <= dur <= 1800 or ch in ("", "NA") or excluded(ch) or NOT_DOCTOR.search(ch)
                or DEVANAGARI.search(title) or not URDU_TITLE.search(title)
                or per_channel[ch] + dur > TERMS_HOURS_PER_CHANNEL * 3600):
            continue
        known.add(vid)
        per_channel[ch] += dur
        split = "test" if ch in TEST_CHANNELS or TEST_DOCTORS.search(f"{ch} {title}") else "train"
        rows.append({"video": vid, "channel": ch, "title": title, "seconds": dur, "split": split, "terms": True})
    append_jsonl(VIDEOS, rows)
    print(f"{len(rows)} medicine/test videos added ({sum(r['seconds'] for r in rows) / 3600:.1f} h of video, "
          f"{len(per_channel)} channels)")
    return rows


def more_queries():
    return [f"{t} ka ilaj urdu doctor" for t in TOPICS] + [f"{t} urdu doctor pakistan" for t in TOPICS]


def candidate_channels(min_hits=2):
    """Channels in search.tsv that look like doctors (found at least min_hits times): name -> URL."""
    hits, urls = defaultdict(int), {}
    for line in SEARCH.read_text(encoding="utf-8").splitlines():
        _, ch, url, *_ = line.split("\t")
        if ch and ch != "NA" and not NOT_DOCTOR.search(ch):
            hits[ch] += 1
            urls[ch] = url
    return {ch: urls[ch] for ch, n in sorted(hits.items(), key=lambda x: -x[1]) if n >= min_hits or ch in CHANNELS}


class TemporaryError(Exception):
    """YouTube's "confirm you're not a bot" rate limit or no internet: wait and retry, the video is fine."""


TEMPORARY = re.compile(r"not a bot|Failed to resolve|timed out|Connection|Network is unreachable|"
                       r"Temporary failure|HTTP Error 429|Unable to download API page", re.I)


def audio_cut(vid, start, seconds, wav):
    """Downloads the video's audio track (~4 MB per 10 min) and keeps a 16 kHz mono piece."""
    res = subprocess.run(YT_DLP + ["-f", "bestaudio", "-o", str(wav.parent / f"{vid}.%(ext)s"),
                                   f"https://www.youtube.com/watch?v={vid}"],
                         timeout=900, capture_output=True, text=True)
    if res.stderr.strip():
        print(res.stderr.strip()[:300], flush=True)
    src = next((p for p in wav.parent.glob(f"{vid}.*") if p.suffix not in (".wav", ".part")), None)
    if not src:
        if TEMPORARY.search(res.stderr):
            raise TemporaryError(res.stderr.strip()[:120])
        return False
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(src), "-ss", str(start), "-t", str(seconds),
                    "-ar", "16000", "-ac", "1", str(wav)], check=True)
    src.unlink()
    return True


def sample(per_channel=1):
    """One 2-minute sample per candidate channel not sampled yet (the first 21 got two)."""
    import librosa

    from medquill.asr.engine import load_asr

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for p in SAMPLES.glob("*.part"):
        p.unlink()
    out_file = SAMPLES / "samples.json"
    rows = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
    sampled = {r["channel"] for r in rows}
    channels = [ch for ch in candidate_channels() if ch not in sampled]
    videos = defaultdict(list)
    for line in SEARCH.read_text(encoding="utf-8").splitlines():
        vid, ch, url, dur, title = line.split("\t", 4)
        try:
            dur = float(dur)
        except ValueError:
            continue
        if ch in channels and 180 <= dur <= 1800 and len(videos[ch]) < per_channel:
            videos[ch].append((vid, url, dur, title))
    print(f"{len(channels)} channels to sample", flush=True)
    asr = load_asr("omni-ft")
    for ch in channels:
        for vid, url, dur, title in videos[ch]:
            wav = SAMPLES / f"{vid}.wav"
            if not wav.exists() and not audio_cut(vid, max(20, dur * 0.3), 120, wav):
                print(f"download failed: {ch} {vid}", flush=True)
                continue
            audio = librosa.load(wav, sr=16000)[0]
            words = asr.transcribe(audio).split()
            latin = sum(bool(re.fullmatch(r"[a-z0-9']+", w)) for w in words)
            rows.append({"channel": ch, "url": url, "video": vid, "title": title, "minutes": round(dur / 60, 1),
                         "words_per_min": round(len(words) / (len(audio) / 16000 / 60)),
                         "english_share": round(latin / max(1, len(words)), 2), "text": " ".join(words)})
            out_file.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{ch[:34]:34s} {vid}  {rows[-1]['words_per_min']:4d} words/min  English {rows[-1]['english_share']:.0%}",
                  flush=True)


# ---------------------------------------------------------------- the dataset
DS = DATA / "dataset"
VIDEOS, CLIPS, LABELS = DS / "videos.jsonl", DS / "clips.jsonl", DS / "labels.jsonl"
# User 2026-11-30: gemini-3.8-flash answers only 503 "high demand" on the free tier since 11-21 -> labelling
# switched to gemini-3-flash-preview (WER 13.0% vs 17.1% on the 30 code-switched clips). Its labels go to a
# SEPARATE file the user rechecks before training; nothing that trains or uploads reads it. Clips in either
# file count as labelled. Back to 3.8 Flash: set LABEL_MODEL = "gemini-3.8-flash" (writes labels.jsonl again).
LABEL_MODEL = "gemini-3-flash-preview"
LABELS_PREVIEW = DS / "labels_preview.jsonl"


def label_file(model):
    return LABELS if model == "gemini-3.8-flash" else LABELS_PREVIEW
# Held out: test set only (a doctor's voice in the test set is never heard in training). Picked from
# the first sample round: clear Urdu + English medical speech, different specialities.
TEST_CHANNELS = {"NephChat with Dr Shafiq Cheema", "Dr Asif Izhar", "Dr. Saima Zaki - Gynecologist"}
# 2026-11-09 (user: bigger test, medicine / lab-test names): 12 medicine / lab-test channels from the second terms
# search, never trained on (none in the Round 7 data): pharmacists, doctors, lab teachers, 4 women's voices.
TEST_CHANNELS_TERMS = {"Dr. Bushra Official", "FIRST AID PHARMACY", "MLT WORLD 🌍", "FAWAD MLT ACADEMY", "SFN Medical",
                       "Doctor Rafia", "Ali Pharmacy Lifeline", "Shahzad Pharmacy", "Dr Zain The Healthier Pakistan",
                       "Dr Ali haider", "Memoona Pharmacist", "Dr.Sana(RPh)"}
TEST_CHANNELS |= TEST_CHANNELS_TERMS
# The test doctors may also be guests on other channels: such videos are never used for training.
TEST_DOCTORS = re.compile(r"shafiq\s*cheema|asif\s*izhar|saima\s*zaki", re.I)
MAX_HOURS_PER_CHANNEL = 15   # many voices matter more than many hours of one voice
MAX_TEST_HOURS_PER_CHANNEL = 2
# Speech actually downloaded per channel (2026-10-25: 122 channels x 3 h ~ 360 h, ~2.5 days of downloading;
# more voices beat more hours of one voice, and labelling is limited to ~5 h/day). The rest stays listed.
DOWNLOAD_HOURS_PER_CHANNEL = 3


# Reviewed by hand (2026-10-25): Indian channels (Hindi vocabulary, not Pakistani speech), homeopathy,
# and English-only channels.
EXCLUDE = {"SAAOL Heart Center", "Narayana Health", "Tata 1mg", "Dr Praveen Tripathi Psychiatry",
           "Doctors' Circle World's Largest Health Platform", "Dr Sahar Chawla", "Dr. Zee",
           "Homoeopathic Doctor Waqar Bhutta", "Dr Rizwan Saqib", "Health Wellness Pharmacist",
           "Haji Shahid Attari",
           # second review (2026-10-25, Fawad's subtitle check showed Indian channels in the download):
           "Apollo 24x7", "Fortis Healthcare", "Dr Himanshu Tyagi", "Dr. Amod Manocha", "Dr.Nitesh Raj",
           "RajNEET Medical Education", "Healthy Hamesha",
           # 2026-11-30 (user): Egyptian Arabic, found in the gemini-3-flash-preview labels
           "صحتك فى خمسة"}
EXCLUDE_PREFIX = ("Dr Piyush Ranjan",)


def excluded(channel):
    return channel in EXCLUDE or channel.startswith(EXCLUDE_PREFIX)


def dataset_channels():
    """Sampled channels where the sample is continuous speech in Urdu (with or without English), not
    pure English: channel -> URL. Rules, so new channels from more searches join by themselves."""
    rows = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for r in rows:
        by[r["channel"]].append(r)
    keep = {}
    for ch, rs in by.items():
        wpm = sum(r["words_per_min"] for r in rs) / len(rs)
        eng = sum(r["english_share"] for r in rs) / len(rs)
        if wpm >= 120 and eng <= 0.6 and not excluded(ch) and not NOT_DOCTOR.search(ch) \
                and not ch.startswith("Doctors' Circle"):
            keep[ch] = re.sub(r"/videos$", "", rs[0]["url"])
    return keep
MIN_VIDEO_S, MAX_VIDEO_S = 120, 2400
MIN_CLIP_S, MAX_CLIP_S = 2.0, 20.0


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, rows):
    with labels_lock(), path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@contextmanager
def labels_lock():
    """Labelling, cleanup and the review page run as separate programs: one writer at a time."""
    import fcntl

    with open(DATA / ".labels.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def normalize_if_free():
    """After a labelling request: clean all labels, unless another program has the labels file right now.
    20 parallel requests each waiting minutes to clean the whole file (2026-11-11) delayed saving new labels by
    over an hour; whoever cleans next includes these labels too."""
    import fcntl

    with open(DATA / ".labels.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("  labels file busy: cleanup left to the next run", flush=True)
            return
        _normalize_labels()


def collect():
    """All videos of the chosen channels (newest first), within MAX_HOURS_PER_CHANNEL."""
    DS.mkdir(parents=True, exist_ok=True)
    known = {v["video"] for v in read_jsonl(VIDEOS)}
    listed = {v["channel"] for v in read_jsonl(VIDEOS)}
    for ch, url in dataset_channels().items():
        if ch in listed:
            continue
        try:  # the newest 400 videos are plenty for MAX_HOURS_PER_CHANNEL (some channels have thousands)
            res = subprocess.run(YT_DLP + ["--flat-playlist", "--playlist-end", "400", "--print",
                                           "%(id)s\t%(duration)s\t%(title)s", url.rstrip("/") + "/videos"],
                                 capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            print(f"{ch[:40]:40s} listing timed out, skipped (try again later)", flush=True)
            continue
        rows, hours = [], 0.0
        limit = MAX_TEST_HOURS_PER_CHANNEL if ch in TEST_CHANNELS else MAX_HOURS_PER_CHANNEL
        for line in res.stdout.splitlines():
            vid, dur, title = (line.split("\t", 2) + ["", ""])[:3]
            try:
                dur = float(dur)
            except ValueError:
                continue
            if not MIN_VIDEO_S <= dur <= MAX_VIDEO_S or hours >= limit or (ch not in TEST_CHANNELS and TEST_DOCTORS.search(title)):
                continue
            hours += dur / 3600
            if vid not in known:
                rows.append({"video": vid, "channel": ch, "title": title, "seconds": dur,
                             "split": "test" if ch in TEST_CHANNELS else "train"})
        append_jsonl(VIDEOS, rows)
        print(f"{ch[:40]:40s} {len(rows):4d} new videos, {hours:5.1f} h", flush=True)


def speech_clips(audio, vad):
    """Silero VAD speech, joined into clips of MIN_CLIP_S..MAX_CLIP_S at natural pauses: [(start, end)]."""
    import torch
    from silero_vad import get_speech_timestamps

    segs = get_speech_timestamps(torch.from_numpy(audio), vad, sampling_rate=16000, min_silence_duration_ms=300,
                                 speech_pad_ms=150, max_speech_duration_s=MAX_CLIP_S)
    clips, cur = [], None
    for s in segs:
        a, b = s["start"] / 16000, s["end"] / 16000
        if cur and a - cur[1] < 1.0 and b - cur[0] <= 15.0:
            cur[1] = b
        else:
            if cur:
                clips.append(cur)
            cur = [a, b]
    if cur:
        clips.append(cur)
    return [(round(a, 2), round(b, 2)) for a, b in clips if MIN_CLIP_S <= b - a <= MAX_CLIP_S]


def download(hours):
    import librosa
    import soundfile as sf
    from silero_vad import load_silero_vad

    vad = load_silero_vad()
    done = {c["video"] for c in read_jsonl(CLIPS)} | {v["video"] for v in read_jsonl(DS / "failed.jsonl")}
    got = 0.0
    # Round-robin over channels, so a partial download already has many different voices.
    by_channel = defaultdict(list)
    for v in read_jsonl(VIDEOS):
        by_channel[v["channel"]].append(v)
    order = [v for rnd in range(max(map(len, by_channel.values()), default=0))
             for vs in by_channel.values() if rnd < len(vs) for v in [vs[rnd]]]
    # Real doctor-patient consultations (consult() below) are what the app hears: first, and no hour cap.
    order = ([v for v in order if v.get("consult")] + [v for v in order if v.get("terms")]
             + [v for v in order if not v.get("consult") and not v.get("terms")])
    have = defaultdict(float)  # speech already downloaded per channel
    for c in read_jsonl(CLIPS):
        have[c["channel"]] += c["seconds"]
    for v in order:
        capped = (have[v["channel"]] >= DOWNLOAD_HOURS_PER_CHANNEL * 3600
                  and not v.get("consult") and not v.get("terms"))  # terms: capped when found
        if v["video"] in done or got >= hours * 3600 or capped or excluded(v["channel"]):
            continue
        tmp = DS / "tmp"
        tmp.mkdir(exist_ok=True)
        wav = tmp / f"{v['video']}.wav"
        wait = 120
        while True:
            try:
                ok = audio_cut(v["video"], 0, v["seconds"] + 5, wav)
                break
            except TemporaryError as e:
                # 2 min, 4, 8 ... up to 1 h: the bot check lifted by itself on 2026-10-26 after ~1,200 failures
                print(f"  temporary ({e}); retrying in {wait // 60} min", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 3600)
            except Exception as e:
                ok = False
                print(f"  error: {e!r}", flush=True)
                break
        time.sleep(3)  # gentler on YouTube
        if not ok:
            append_jsonl(DS / "failed.jsonl", [{"video": v["video"]}])
            continue
        audio = librosa.load(wav, sr=16000)[0]
        wav.unlink()
        folder = DS / "clips" / v["video"]
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for n, (a, b) in enumerate(speech_clips(audio, vad), 1):
            cid = f"{v['video']}_{n:04d}"
            sf.write(folder / f"{cid}.ogg", audio[int(a * 16000):int(b * 16000)], 16000, format="OGG", subtype="OPUS")
            rows.append({"id": cid, "audio": f"clips/{v['video']}/{cid}.ogg", "seconds": round(b - a, 2),
                         "start_s": a, "end_s": b, "video": v["video"], "channel": v["channel"], "split": v["split"],
                         **({"consult": True} if v.get("consult") else {})})
        append_jsonl(CLIPS, rows)
        if not rows:  # music / text-slideshow video: no speech, don't retry it on every run
            append_jsonl(DS / "failed.jsonl", [{"video": v["video"], "reason": "no speech"}])
        speech = sum(r["seconds"] for r in rows)
        have[v["channel"]] += speech
        got += speech
        print(f"{v['channel'][:30]:30s} {v['video']}  {len(rows):4d} clips  {speech / 60:5.1f} min speech  "
              f"(this run {got / 3600:.2f} h)", flush=True)


# ---------------------------------------------------------------- doctor-patient consultations
# Two people talking about the patient's problem: closest to what the app hears. Rare on YouTube (privacy),
# so they are picked as single videos: a consultation-like title, then two voices confirmed with the
# project's speaker model (medquill/asr/speakers.py, TitaNet) on a 3-minute sample.
CONSULT_TITLE = re.compile(r"live\s*opd|\bopd\b|live consult|consultation of|patient interview|clinical interview|"
                           r"history taking|session with|first session|therapy session|counsell?ing session|"
                           r"sawal (apke|aap ke)|سوال آپ|live (call|q ?& ?a|sawal)|patient se baat|mareez se baat|"
                           r"real patient|live checkup|is live|call(er|s)?\b|کالز|caller|phone|فون|"
                           r"سوال جواب|sawal jawab|q ?& ?a|live program|live show|health show|sehat (time|program)|"
                           r"doctor'?s? (clinic|hour)|aap ka doctor|ask (the )?doctor|"
                           # 2026-11-20 (consult_queries): wider consultation wordings
                           r"consultation|\bosce\b|guftagu|گفتگو|mashwar|مشورہ|checkup|check up|examination|"
                           r"telemedicine|counsell?ing|therapy|doctor (and|aur|or) patient|patient (and|aur|or) doctor", re.I)
NOT_CONSULT = re.compile(r"mukal?ma|cartoon|funny|comedy|prank|song|nursery|learn (english|arabic|hindi)|"
                         r"hindi\b|india|news|khabar|بریکنگ|breaking|"
                         r"app\b|walkthrough|data entry|excel|#shorts", re.I)
# Title-only candidates (live-caller TV shows also take family and religious calls) must be about health.
MEDICAL_TITLE = re.compile(r"\bdr\b|\bdr\.|doctor|ڈاکٹر|disease|bimari|بیماری|symptom|alamat|ilaj|علاج|treatment|"
                           r"health|sehat|صحت|diabet|sugar|liver|kidney|heart|\bbp\b|pressure|cancer|dementia|"
                           r"bipolar|depression|anxiety|pregnan|aulad|weight|eye|skin|gynae|child|bachon|pain|dard|"
                           r"patient|mareez|مریض|clinic|clinical|\bosce\b|psycholog|therap|specialist|dentist|physio|"
                           r"medical|opd", re.I)
SEARCH_CONSULT = DATA / "search_consult.tsv"


def consult_queries():
    """Consultation-specific searches (user 2026-11-20: "download youtube videos that have patient and doctor
    consultation audios"). Real consultations are rare (privacy), so also live-caller health shows, therapy
    sessions and medical students' history-taking role plays (OSCE): two voices, doctor-patient wording."""
    return ["live opd pakistan doctor", "live opd urdu", "doctor patient consultation urdu",
            "doctor patient conversation urdu", "doctor aur mareez ki guftagu", "mareez se baat cheet doctor urdu",
            "doctor se mashwara live call", "live caller health program urdu", "sehat program live calls urdu",
            "doctor live sawal jawab urdu", "ask the doctor live urdu pakistan", "health show live calls pakistan",
            "psychologist therapy session urdu", "counselling session urdu pakistan",
            "child specialist live consultation urdu", "gynae doctor live call urdu",
            "skin specialist live q&a urdu", "eye specialist live session urdu", "dentist patient urdu",
            "physiotherapy session patient urdu", "patient history taking urdu", "history taking osce urdu",
            "medical student history taking pakistan", "osce station urdu", "clinical examination patient urdu",
            "doctor checkup video pakistan clinic", "telemedicine consultation urdu", "online doctor consultation urdu"]
CONSULT_CHANNELS = {  # channels with consultation-type videos found by search (2026-10-26)
    "Dr. Bilquis Shaikh", "Dr Raheel Shehzad Rathore", "Dr. Sabahat Khan", "Psycare Pakistan ",
    "Hafeez Haider Clinical Psychologist", "Care & Cure Wellness Centre", "Dr Hira Waseem", "IUGA Office",
    "learn with Rose"}


def count_speakers(audio, model, vad):
    """Speech share of the two biggest voices in a recording: greedy clustering of TitaNet voiceprints of
    VAD segments (cosine >= 0.5 = same voice). Returns (number of voices with >= 15% of the speech, shares)."""
    import numpy as np
    import torch
    from silero_vad import get_speech_timestamps

    segs = [s for s in get_speech_timestamps(torch.from_numpy(audio), vad, sampling_rate=16000)
            if s["end"] - s["start"] >= 1.5 * 16000]
    centroids, total = [], []
    for s in segs:
        try:
            e = model.voiceprint(audio[s["start"]:s["end"]])
        except RuntimeError:  # 2026-11-21: rare TitaNet ONNX error on one segment crashed consult_find; skip it
            continue
        dur = (s["end"] - s["start"]) / 16000
        sims = [float(e @ (c / np.linalg.norm(c))) for c in centroids]
        if sims and max(sims) >= 0.5:
            k = int(np.argmax(sims))
            centroids[k] = centroids[k] + e * dur
            total[k] += dur
        else:
            centroids.append(e * dur)
            total.append(dur)
    shares = sorted((t / sum(total) for t in total), reverse=True) if total else []
    return sum(x >= 0.15 for x in shares), [round(x, 2) for x in shares[:3]]


def consult(max_per_channel=400, add=True, new_search=False):
    """Finds consultation videos: titles in search results and in the CONSULT_CHANNELS' full video lists,
    checked for two voices; adds them to videos.jsonl with "consult": True (downloaded first, no cap).
    add=False only records the check in consult_checked.jsonl (review first, then consult_add(ids)).
    new_search=True first runs consult_queries() into search_consult.tsv."""
    import librosa
    from silero_vad import load_silero_vad

    import medquill.asr.speakers as speakers

    if new_search:
        search(consult_queries(), per_query=20, out=SEARCH_CONSULT)
    out_file = DS / "consult_checked.jsonl"
    checked = {r["video"] for r in read_jsonl(out_file)}
    known = {v["video"]: v for v in read_jsonl(VIDEOS)}
    cands, urls = {}, {}
    lines = SEARCH.read_text(encoding="utf-8").splitlines()
    if SEARCH_CONSULT.exists():
        lines += SEARCH_CONSULT.read_text(encoding="utf-8").splitlines()
    for line in lines:
        vid, ch, url, dur, title = (line.split("\t") + [""] * 5)[:5]
        urls[ch] = url
        if CONSULT_TITLE.search(title) and MEDICAL_TITLE.search(title) and not NOT_CONSULT.search(title) \
                and not excluded(ch):
            cands[vid] = (ch, title, dur)
    for ch in CONSULT_CHANNELS:
        if ch not in urls:
            continue
        res = subprocess.run(YT_DLP + ["--flat-playlist", "--playlist-end", str(max_per_channel), "--print",
                                       "%(id)s\t%(duration)s\t%(title)s", urls[ch].rstrip("/") + "/videos"],
                             capture_output=True, text=True, timeout=900)
        for line in res.stdout.splitlines():
            vid, dur, title = (line.split("\t", 2) + ["", ""])[:3]
            if CONSULT_TITLE.search(title) and not NOT_CONSULT.search(title):
                cands[vid] = (ch, title, dur)
    print(f"{len(cands)} consultation-like videos by title", flush=True)
    model, vad = speakers.VoiceprintModel(), load_silero_vad()
    tmp = DS / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for vid, (ch, title, dur) in cands.items():
        if vid in checked:
            continue
        try:
            dur = float(dur)
        except ValueError:
            continue
        if dur < 120:
            continue
        wav = tmp / f"consult_{vid}.wav"
        ok = audio_cut(vid, max(30, dur * 0.3), 180, wav)
        if not ok:
            continue
        n, shares = count_speakers(librosa.load(wav, sr=16000)[0], model, vad)
        wav.unlink()
        row = {"video": vid, "channel": ch, "title": title, "seconds": dur, "voices": n, "shares": shares}
        append_jsonl(out_file, [row])
        print(f"{'TWO+ ' if n >= 2 else 'one  '} {shares}  {ch[:28]:28s} {title[:70]}", flush=True)
        if n >= 2 and add:
            if vid in known:
                known[vid]["consult"] = True
            else:
                known[vid] = {"video": vid, "channel": ch, "title": title, "seconds": dur,
                              "split": "test" if ch in TEST_CHANNELS else "train", "consult": True}
            VIDEOS.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in known.values()),
                              encoding="utf-8")


def consult_add(video_ids):
    """Adds reviewed consultation videos (from consult_checked.jsonl) to videos.jsonl with "consult": True."""
    rows = {r["video"]: r for r in read_jsonl(DS / "consult_checked.jsonl")}
    known = {v["video"]: v for v in read_jsonl(VIDEOS)}
    for vid in video_ids:
        r = rows.get(vid)
        if r is None:
            print(f"  {vid}: not in consult_checked.jsonl, skipped")
            continue
        if vid in known:
            known[vid]["consult"] = True
        else:
            known[vid] = {"video": vid, "channel": r["channel"], "title": r["title"], "seconds": r["seconds"],
                          "split": "test" if r["channel"] in TEST_CHANNELS else "train", "consult": True}
    VIDEOS.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in known.values()), encoding="utf-8")
    print(f"{len(video_ids)} consultation videos marked")


# Gemini output that is not a usable label.
NOT_SPEECH = re.compile(r"^\W*(\[|\(|music|موسیقی|no speech|inaudible)", re.I)
DEVANAGARI = re.compile("[ऀ-ॿ]")


def check_label(text, seconds):
    """'ok' or the reason a label is rejected."""
    words = text.split()
    if not words:
        return "empty"
    if NOT_SPEECH.search(text):
        return "not speech"
    if DEVANAGARI.search(text):
        return "hindi script"
    cps = len(text.replace(" ", "")) / seconds
    if cps > 25 or cps < 2:
        return f"length does not fit the audio ({cps:.0f} letters/s)"
    if len(words) >= 8 and len(set(words)) / len(words) < 0.3:
        return "repeats itself"
    return "ok"


# Training labels follow the project's rule (medquill/dataset/medical_sentences.py): EVERY English word in English letters.
# The looser benchmark prompt (asr_engine.GEMINI_PROMPT) let Gemini write infection/pressure/pregnancy in
# Urdu script in some clips and in English in others; mixed labels would teach the model both.
LABEL_PROMPT = """Transcribe this audio verbatim. The speakers are Pakistani doctors and patients who mix Urdu and English.
- Write Urdu words in Urdu script (never Hindi/Devanagari, never Roman Urdu).
- Write EVERY English word in English letters, exactly as spoken, even very common ones and even when
  they are often written in Urdu script: infection, pressure, blood pressure, sugar, pregnancy,
  ultrasound, operation, surgery, laser, bacteria, system, report, test, doctor, patient, medicine,
  tablet, injection, problem, normal, check up. Brand and medicine names too (panadol, augmentin).
  Right: "آنکھ کا pressure بڑھ جاتا ہے اور laser سے surgery کی جاتی ہے"
  Wrong: "آنکھ کا پریشر بڑھ جاتا ہے اور لیزر سے سرجری کی جاتی ہے"
- Do not translate, correct, summarise or add anything. No Urdu diacritics (zer, zabar, pesh).
- Write numbers as they are spoken.
- Output only the transcript. If there is no speech, output an empty string."""


# Even with LABEL_PROMPT, Gemini writes the same English word in English in one run and in Urdu script
# in the next (infection / انفیکشن). The labels are therefore made consistent afterwards: known English
# words in Urdu script -> English letters. Gemini's own text is kept in labels.jsonl ("raw").
EXTRA_ENGLISH = """
پریشر=pressure|بلڈ پریشر=blood pressure|بیکٹیریا=bacteria|وائرس=virus|لیزر=laser|لیزرز=lasers|پریگنینسی=pregnancy
پریگننسی=pregnancy|الٹرا ساؤنڈ=ultrasound|الٹراساؤنڈ=ultrasound|الٹرا ساؤنڈز=ultrasounds|سسٹم=system|ٹیسٹ=test
ٹیسٹس=tests|ڈیمیج=damage|سینسیٹیو=sensitive|بریف=brief|انٹروڈکشن=introduction|سیکریشنز=secretions|سائنسز=sinuses
ٹریٹمنٹ=treatment|میڈیسن=medicine|میڈیسنز=medicines|ٹیبلٹ=tablet|ٹیبلٹس=tablets|انجیکشن=injection|انجکشن=injection
کیپسول=capsule|سیرپ=syrup|ڈوز=dose|پرابلم=problem|چیک اپ=check up|چیک=check|شوگر=sugar|کولیسٹرول=cholesterol
ہارٹ=heart|اٹیک=attack|ہارٹ اٹیک=heart attack|سٹروک=stroke|کینسر=cancer|ٹیومر=tumor|کلینک=clinic|ایمرجنسی=emergency
سپیشلسٹ=specialist|اسپیشلسٹ=specialist|سرجن=surgeon|پیشنٹ=patient|پیشنٹس=patients|ڈائیٹ=diet|ایکسرسائز=exercise
واک=walk|سٹارٹ=start|اسٹارٹ=start|سٹاپ=stop|ریزلٹ=result|ریزلٹس=results|رسک=risk|سائیڈ ایفیکٹس=side effects
سائیڈ ایفیکٹ=side effect|انفیکشنز=infections|فیور=fever|ڈینگی=dengue|ٹائیفائیڈ=typhoid|ملیریا=malaria
تھائیرائیڈ=thyroid|ہارمون=hormone|ہارمونز=hormones|وٹامن=vitamin|وٹامنز=vitamins|کیلشیم=calcium|پروٹین=protein
کیلوریز=calories|بی پی=bp|ای سی جی=ecg|سی بی سی=cbc|ایم آر آئی=mri|سی ٹی سکین=ct scan|سکین=scan|آپریشنز=operations
سرجریز=surgeries|ٹریٹ=treat|ڈائیگنوز=diagnose|ڈائیگنوسز=diagnosis|کنٹرول=control|لیول=level|لیولز=levels
ڈیلیوری=delivery|ہائی=high|آپریٹ=operate|ڈسچارج=discharge|ایڈمٹ=admit|وارڈ=ward|آئی سی یو=icu|او پی ڈی=opd
ڈائبٹیز=diabetes|ڈائبیٹیز=diabetes|سائنوسز=sinuses|امپورٹنٹ=important|پولپس=polyps|فیچر=feature|فوٹو=photo
لمیٹڈ=limited|ٹائم=time|فری=free|لنک=link|کمنٹ=comment|پنڈ کمنٹ=pinned comment|وزٹ=visit|وزٹس=visits|اول ڈاک=oladoc
اولڈاک=oladoc|فالو=follow|فالو اپ=follow up|بیبی=baby|بکنگ=booking|ڈائیگنوسس=diagnosis|ٹرائی=try|ٹرائے=try
پولوشن=pollution|ڈیلی=daily|ہیلتھ=health|ٹپس=tips|ایکسکلوسو=exclusive|آفرز=offers|چینل=channel|فزیکل=physical
برین=brain|پروپر=proper|باڈی=body|افیکٹ=effect|ایفیکٹ=effect|ایفیکٹس=effects|ارلی=early|ایڈوائس=advice
ویکسینیشن=vaccination|ویکسینیشنز=vaccinations|لاسٹ=last|بیکاز=because|پیرنٹس=parents|ٹائپ=type|ٹائپ ٹو=type two
بیٹا سیلز=beta cells|لائٹ=light|ادروائز=otherwise|ڈل=dull|اوپننگز=openings|ڈرین=drain|پریس=press|الرجک=allergic
فنگل=fungal|نیچرل=natural|ٹربینیٹس=turbinates|ییلو=yellow|گرین=green|پین=pain|سیلیا=cilia|آٹومیٹیکلی=automatically
واٹس ایپ=whatsapp|سپیشل=special|انٹریسٹ=interest|آپٹک نرو=optic nerve|پاور=power|کیبل=cable|کنیکٹ=connect
انفارمیشن=information|ٹریول=travel|منرلز=minerals|اوکر=occur|کاونسلنگ=counselling|کاؤنسلنگ=counselling
فیمل=female|فی میل=female|پریگننٹ=pregnant|پریگنینٹ=pregnant|چانسز=chances|کروموسومل=chromosomal
ڈیولپمنٹ=development|پیریڈ=period|پوزیٹو=positive|ملٹی=multi|بیسکلی=basically|بیسیکلی=basically|فرسٹ=first
لائن=line|بلڈ=blood|پروفائل=profile|پرابلمز=problems|ٹریٹمنٹس=treatments|گوئنگ=going|نیکسٹ=next|لیبز=labs
اکارڈنگلی=accordingly|سیف=safe|ڈیسائیڈ=decide|ٹاپک=topic|فیمیلز=families|اسکینز=scans|سکینز=scans|تھرو=through
ریزڈ=raised|ایونلی=evenly|سوسائٹی=society|کامن=common|یو=you|ہیونگ=having|فیملی=family|لائیک=like|لائک=like
امیڈیٹ=immediate|گرینڈ=grand|اٹس=its|ویری=very|سکرین=screen|سکریننگ=screening|ڈیفرنٹ=different|موسٹلی=mostly
پریڈکٹ=predict|موسٹ=most|کمپلیکیشنز=complications|کمپلیکیشن=complication|لانگ ٹرم=long term
امپلیکیشنز=implications|ہیلدی=healthy|تھینک یو=thank you|ڈسکس=discuss|ایز=as|پریکٹس=practice|فیکٹرز=factors
فیکٹر=factor|کاز=cause|کازز=causes|سینٹرل=central|اوبیسٹی=obesity|فیٹ=fat|کنٹینٹ=content|ڈیفیکٹ=defect
پینکریاز=pancreas|سٹریس=stress|اسٹریس=stress|ٹینشن=tension|ڈپریشن=depression|اینگزائٹی=anxiety|میڈیکل=medical
ڈیٹا=data|ریسرچ=research|سٹڈی=study|سٹڈیز=studies|پرسنٹ=percent|نارملی=normally|ایکچوئلی=actually|اوکے=ok
کورس=course|رائٹ=right|فوڈ=food|سائیکالوجسٹ=psychologist|شاٹ=shot|ویڈیو=video|سٹوڈنٹس=students|چانس=chance
ٹائمنگ=timing|لائف=life|ویسکولر=vascular|کارپٹ=carpet|پروگرام=program|پروگرامز=programs|فوکس=focus
پروڈیوس=produce|انرجی=energy|ٹینشنز=tensions|کنٹرولڈ=controlled|میسج=message|شفٹ=shift|لیفٹ=left
سیکنڈ=second|ایٹ لیسٹ=at least|شارٹ=short|پورشن=portion|شیئر=share|انٹرویو=interview|رسکی=risky|رزلٹ=result
ایشو=issue|چینج=change|سیزیرین=caesarean|شوز=shoes|پلاننگ=planning|آئیڈیا=idea|کائنڈلی=kindly|اینکل=ankle
ڈومینیٹ=dominate|سلپ=slip|کنفرم=confirm|گورنمنٹ=government|میٹنگ=meeting|گلاس=glass|ڈائٹ=diet|مساج=massage
ایکس رے=x ray|ایکسرے=x ray|ٹریننگ=training|مسلز=muscles|سٹائل=style|کچن=kitchen|گارڈننگ=gardening
مینٹین=maintain|بزی=busy|چیپٹر=chapter|کوآرڈینیٹر=coordinator|کارڈیک=cardiac|ایکٹیویٹی=activity
انگلینڈ=england|فاسٹ=fast|فاسٹ فوڈ=fast food|انکریز=increase|انجکشنز=injections|گیس=gas|بنڈل=bundle
آئل=oil|ائل=oil|اینٹی=anti|سائیڈ=side|کریش=crash|ڈائیٹنگ=dieting|بلیک=black|کڈنی=kidney|کڈنیز=kidneys|ڈیزیز=disease
روٹین=routine|پاؤڈر=powder|موبائل=mobile|اوور=over|گروپ=group|پوٹاشیم=potassium|بلیڈنگ=bleeding|مشین=machine
سمپل=simple|ایون=even|جوس=juice|جوسز=juices|فروٹ=fruit|فروٹس=fruits|سوشل=social|ایج=age|سوڈا=soda|ویڈیوز=videos
یورین=urine|یورن=urine|سائیکل=cycle|یوز=use|گلوکوز=glucose|فاسفورس=phosphorus|سکن=skin|اسکن=skin|ایٹنگ=eating
یوٹرس=uterus|ویلیو=value|ویلیوز=values|پوزیشن=position|ریلیکس=relax|بریدنگ=breathing|ایسٹروجن=estrogen
جنرل=general|جنرلی=generally|پلیٹ=plate|کپ=cup|مسل=muscle|وائٹ=white|تھری=three|فائبر=fiber|گلائسیمک=glycemic
انڈیکس=index|یوریا=urea|ہاسپٹل=hospital|ٹوتھ=tooth|شیمپو=shampoo|اسپیشلی=specially|ٹائر=tyre|میڈیا=media
پروٹینز=proteins|ریشو=ratio|سائنس=science|جم=gym|لیور=liver|سگنل=signal|ائرن=iron|بجٹ=budget|سوڈیم=sodium
سلو=slow|میٹر=meter|انٹرنیشنل=international|گائیڈ=guide|اوائڈ=avoid|اوائیڈ=avoid|سائز=size|آکسیجن=oxygen
ایسڈ=acid|پوائنٹ=point|پوائنٹس=points|بریڈ=bread|فیز=phase|کلاس=class|بیڈ=bed|تھیراپی=therapy|تھراپی=therapy
سکول=school|سپرم=sperm|سمپٹمز=symptoms|سبسکرائب=subscribe|وائف=wife|ڈیمج=damage|کاربوہائیڈریٹ=carbohydrate
کاربوہائیڈریٹس=carbohydrates|پیریڈز=periods|انٹیلیجنس=intelligence|اووریز=ovaries|اووری=ovary|سپورٹ=support
ٹیوب=tube|کلر=color|کاربونیٹ=carbonate|بیلنس=balance|بیلنسڈ=balanced|اویلیبل=available|مکس=mix|الکوحل=alcohol
ڈیفینیشن=definition|دیٹ=that|ایکشن=action|پوڈکاسٹ=podcast|پاڈکاسٹ=podcast|اینرجی=energy|ریپلیسمنٹ=replacement
انجوائے=enjoy|سیکشن=section|روم=room|برش=brush|پیسٹ=paste|کولڈ=cold|کوکونٹ=coconut|کوالٹی=quality|مارکیٹ=market
کمپنی=company|کمپنیز=companies|فنکشن=function|فنکشنز=functions|چینجز=changes|بریک=break|گروتھ=growth
میگنیشیم=magnesium|اومیگا=omega|سٹیج=stage|اسٹیج=stage|سٹیجز=stages|پروفیشنل=professional|کیک=cake|فش=fish
ہیوی=heavy|بورڈ=board|ایشوز=issues|فرائیڈ=fried|کنسلٹنٹ=consultant|پروسیس=process|پروسیسڈ=processed|موشن=motion
ہیلپ=help|ہربل=herbal|ایگ=egg|بیکنگ=baking|امپلانٹ=implant|ڈاؤن=down|ڈے=day|بیسک=basic|فزیشن=physician
سروائکل=cervical|ہومیوپیتھک=homeopathic|ہومیوپیتھی=homeopathy|ایلوپیتھک=allopathic|سپیشیلٹی=specialty|شو=show
سمیل=smell|سپون=spoon|ڈیپینڈ=depend|ڈیپینڈنگ=depending|سچویشن=situation|فار=for|سالٹ=salt|فزیکلی=physically
موڈ=mood|ٹرانسپلانٹ=transplant|میٹابولزم=metabolism|میٹابولائز=metabolize|پروڈکشن=production|فاسٹنگ=fasting
چکن=chicken|سنیکس=snacks|سٹول=stool|نوٹ=note|فیکٹری=factory|گیپ=gap|نیچر=nature|پراپرٹیز=properties
سپلیمنٹ=supplement|سپلیمنٹس=supplements|سپلیمنٹیشن=supplementation|گین=gain|ایسیڈیٹی=acidity|کیمیکلز=chemicals
کیمیکل=chemical|ٹائل=tile|سنڈروم=syndrome|جاب=job|ڈائریکٹ=direct|آرٹیفیشل=artificial|نوزیا=nausea|بونز=bones
بون=bone|ویکسین=vaccine|ڈینٹل=dental|ڈرنک=drink|ڈرنکس=drinks|پکچر=picture|کرنٹ=current|ٹچ=touch|لیٹر=liter
کالج=college|ایکٹیو=active|ایکٹو=active|سٹوڈنٹ=student|ڈیٹیل=detail|ٹارگٹ=target|لیئر=layer|ریلیٹڈ=related
فیٹی=fatty|فیٹی لیور=fatty liver|ٹپ=tip|کیلورک=caloric|امیونٹی=immunity|کانشس=conscious|فیٹس=fats
سوئمنگ=swimming|ریزسٹنس=resistance|بریسٹ=breast|لیکچر=lecture|کنڈیشنز=conditions|ریکمنڈ=recommend
ریکمنڈڈ=recommended|ریکمنڈیشن=recommendation|سلوشن=solution|ہاؤس=house|مائنڈ=mind|ود=with|نالج=knowledge
زیرو=zero|ہسبنڈ=husband|ہسبینڈ=husband|اماؤنٹ=amount|رپورٹس=reports|ریجیم=regime|ریجیمز=regimes|سٹون=stone
سٹونز=stones|ڈسٹرب=disturb|جنجر=ginger|موٹر=motor|ڈسکشن=discussion|فائر=fire|فریش=fresh|سٹرینتھ=strength
سپیڈ=speed|گائناکالوجسٹ=gynecologist|گائناکالوجیکل=gynecological|گائنی=gynae|ڈومین=domain|سپیسیفک=specific
یونٹس=units|یونٹ=unit|کمنٹس=comments|سیمپل=sample|بریتھ=breath|مینوپاز=menopause|مینوپازل=menopausal
ہائپوتھیلیمس=hypothalamus|ہائپوتھیلمس=hypothalamus|سینٹر=center|بیسٹ=best|پراپر=proper|پروفیسر=professor
سٹور=store|ہائٹ=height|نٹس=nuts|مینج=manage|مینیج=manage|پروڈکٹس=products|پوزیٹیو=positive|پازیٹو=positive
شیک=shake|میچور=mature|چیا=chia|فلو=flu|کرونک=chronic|الریڈی=already|ڈائٹس=diets|انٹیک=intake|تھائیرائڈ=thyroid
بوسٹر=booster|وائرل=viral|کینسرز=cancers|ٹیکسٹائل=textile|سیم=same|کمپیریزن=comparison|لیب=lab|فل=full
ملٹیپل=multiple|مینٹل=mental|مینٹلی=mentally|ریکویسٹ=request|سیلف=self|ڈیفیشنسی=deficiency|پیکٹ=packet|واش=wash
کمپیوٹر=computer|یوٹیوب=youtube|فیلئر=failure|فیلیر=failure|ڈائلیسز=dialysis|ٹائپس=types|فور=four|کلچر=culture
موو=move|مسنگ=missing|ڈائجیشن=digestion|سورس=source|ایڈوانس=advance|انجن=engine|میجر=major|ہاٹ=hot
ہاٹ فلیشز=hot flashes|پیٹرن=pattern|پیٹرنز=patterns|سٹیپ=step|سٹیپس=steps|میک=make|ٹیکنیک=technique
سیچوریٹڈ=saturated|کمپلیکس=complex|اکتوبر=october|سائنٹسٹس=scientists|اینٹیجن=antigen|جینڈر=gender|ابزورب=absorb
لوڈنگ=loading|آپشن=option|آپشنز=options|لوڈ=load|لوڈڈ=loaded|سیون=seven|براؤن=brown|فیلنگ=feeling|فیلنگز=feelings
ایجوکیشن=education|پائپ=pipe|آفس=office|کریئیٹ=create|سکس=six|سوٹ=suit|سیلینیم=selenium|بائیو=bio
نیفرولوجسٹ=nephrologist|ایگزمپل=example|الٹیمیٹلی=ultimately|رینج=range|فرینچ فرائیز=french fries|ایزیلی=easily
کمپلیٹ=complete|کمپلیٹلی=completely|یونیورسٹیز=universities|یونیورسٹی=university|کراس=cross|شوگری=sugary
سٹرانگ=strong|سٹرونگ=strong|گریڈ=grade|شرٹ=shirt|سوری=sorry|کیمسٹری=chemistry|ہنگر=hunger|پرفیکٹ=perfect
شیئرنگ=sharing|بینیفٹس=benefits|بینیفٹ=benefit|بینیفیشل=beneficial|کاؤنٹ=count|امپروو=improve|کلینیکل=clinical
انفارمیٹو=informative|ویلکم=welcome|انوائرمنٹ=environment|سلیپ=sleep|باکس=box|فین=fan|نیگیٹو=negative
نیگیٹیو=negative|کانسپٹ=concept|کانسیپٹ=concept|فائیو=five|سلیکٹ=select|ٹرین=train|ویجیٹیبل=vegetable
ایکسٹریم=extreme|سیٹریٹ=citrate|نیوٹریشن=nutrition|گلائیکوجن=glycogen|اتھینٹک=authentic|کمپلین=complain
ڈیسیژن=decision|ایسینشل=essential|گٹ=gut|ٹرسٹ=trust|ایکسرسائزز=exercises|کوئیک=quick|میٹل=metal|ہیرو=hero
ایکسٹینشن=extension|سپرچوئلٹی=spirituality|آرڈر=order|انفرٹیلٹی=infertility|انفرٹیلیٹی=infertility
پیپٹائڈ=peptide|لائنز=lines|ٹریمر=trimmer|بیوٹی=beauty|ڈومینینٹ=dominant|ٹیکس=tax|پروجیسٹن=progestin
فورٹیفائیڈ=fortified|مینٹیننس=maintenance|فرام=from|ہنڈرڈ=hundred|باتھ=bath|کنسلٹیشن=consultation|بلاک=block
کوارٹر=quarter|لیمن=lemon|ورک=work|جینیٹیکلی=genetically|لیڈی=lady|لیڈیز=ladies|فارمولا=formula|ہارمونل=hormonal
بینک=bank|انر=inner|سرکل=circle|کنکشن=connection|اگینسٹ=against|میلز=meals|لانگ ایکٹنگ=long acting
سڈن ڈیتھ=sudden death|لسٹ=list|ماسٹر=master|ڈائٹری=dietary|ڈیری=dairy|نیسیسری=necessary|پاپولر=popular
فلیورڈ=flavored|فلیور=flavor|ڈرائی=dry|انسٹنٹ=instant|نوڈلز=noodles|آیوڈین=iodine|یورینری=urinary|ہول=whole
انٹینسٹی=intensity|سائیکلنگ=cycling|پش=push|ماسک=mask|ٹاپ=top|مینجمنٹ=management|سینیئر=senior|سینئر=senior
واٹر=water|بیلیو=believe|اسٹیبلش=establish|سگنیچر=signature|بیکٹیریل=bacterial|ریپروڈکٹو=reproductive
ہیومن=human|ایئرز=years|یئرز=years|میڈیکیشن=medication|ایگزیکٹلی=exactly|پروفیشن=profession|لنچ=lunch|شٹ=shut
پروون=proven|مدر=mother|ہیڈ=head|اورنج=orange|کلیئر=clear|لوشن=lotion|اسکرین=screen|اوریجنل=original|مڈل=middle
ٹرانسفر=transfer|کنٹریز=countries|نیڈل=needle|سپلائی=supply|سمیلرلی=similarly|کیلوری=calorie|ڈراپ=drop
اگنور=ignore|پبلش=publish|ڈیز=days|اینڈوکرائنالوجی=endocrinology|جرنل=journal|پبلیکیشن=publication|ونڈو=window
کلوگرام=kilogram|ڈمبلز=dumbbells|فلٹر=filter|ماس=mass|ریزن=reason|فارماسیوٹیکل=pharmaceutical|کزن=cousin
سائنٹیفکلی=scientifically|سائیکولوجیکل=psychological|فیمیل=female|کیئر=care|اکانومی=economy|ٹرم=term
ہائپر=hyper|فریکچرز=fractures|کمبینیشن=combination|کریٹینائن=creatinine|ایکسٹینڈ=extend|سپر=super
ریکنسٹرکشن=reconstruction|ہز=his|انفورچونیٹلی=unfortunately|انفارچونیٹلی=unfortunately|پروٹوکول=protocol
پچوٹری=pituitary|ٹیم=team|ریفر=refer|جوائنٹس=joints|جوائنٹ=joint|ٹریگر=trigger|ٹریگرز=triggers|بسکٹس=biscuits
بسکٹ=biscuit|فریج=fridge|ایکسپوز=expose|فلورائیڈ=fluoride|یوگرٹ=yogurt|نرو=nerve|نروز=nerves|کولن=colon
اپڈیٹ=update|اپڈیٹس=updates|لیٹیسٹ=latest|پاپولیشن=population|سینسیٹو=sensitive|ٹاسک=task|کریمپ=cramp
بوٹاکس=botox|کارن=corn|بزنس=business|پاکٹ=pocket|اپینڈکس=appendix|لینس=lens|ریسیپٹر=receptor|ڈارک=dark
سکالرشپ=scholarship|فیشل=facial|ایپ=app|انٹرسٹنگ=interesting|ڈاٹ=dot|سٹنٹ=stent|پیور=pure|اسٹرکچر=structure
سٹرکچر=structure|ریلیز=release|فورم=forum|آپریٹر=operator|انڈسٹری=industry|چائنا=china|ساؤتھ=south
رجسٹرڈ=registered|نیٹ=net|پرفیوم=perfume|کنورٹ=convert|نیوٹرینٹس=nutrients|کارڈیالوجسٹ=cardiologist
ریڈیکلز=radicals|منرل=mineral|روسٹ=roast|کاپر=copper|پلیٹلیٹس=platelets|زنک=zinc|نائٹرک آکسائیڈ=nitric oxide
پلان=plan|انڈرسٹینڈنگ=understanding|پروٹیکٹ=protect|کنسیڈر=consider|لاس=loss|سیریلز=cereals|الموسٹ=almost
رائس=rice|جنک=junk|پیسٹریز=pastries|ٹیبل=table|مٹن=mutton|بیف=beef|اینزائمز=enzymes|ہیٹ=heat|بائیولوجی=biology
کلوٹنگ=clotting|کلاٹنگ=clotting|پلانٹ=plant|ماڈریٹ=moderate|چیئر=chair|ٹیٹنس=tetanus|کنسنٹریشن=concentration
سپرے=spray|افسرز=officers|ڈپٹی کمشنر=deputy commissioner|ٹرانسفارم=transform|اینٹر=enter|پوسٹ=post|وائبز=vibes
فرائی=fry|آئیڈینٹیٹی=identity|آئڈینٹیٹی=identity|ریسیپشنسٹ=receptionist|آرتھوپیڈکس=orthopedics|ٹرمز=terms
انٹرپٹ=interrupt|ایوارڈ=award|کیمرہ=camera|سپینڈ=spend|ملین=million|ڈیولپ=develop|فیکٹ=fact|ڈیجیٹل=digital
سیڈز=seeds|ماڈرن=modern|پاورفل=powerful|انفلیمیٹری=inflammatory|انفلامیٹری=inflammatory|کپیسٹی=capacity
مارکرز=markers|سجیسٹ=suggest|نائن=nine|پریوینشن=prevention|ایکسپیرینس=experience|ایکسپیرینسز=experiences
پرسنل=personal|ڈومیسٹک=domestic|کیٹیگریز=categories|پرٹیکولر=particular|ڈفرنٹ=different|ابزرو=observe
ڈسپلن=discipline|فائنینشلی=financially|فائنینشل=financial|ریلیجن=religion|ایڈریس=address|پریورٹائز=prioritize
پرائیرٹائز=prioritize|ایڈووکیٹ=advocate|یس=yes|اینیمیا=anemia|آئلی=oily|موڈیفیکیشنز=modifications|اویرنس=awareness
ڈنر=dinner|یور=your|برگرز=burgers|برگر=burger|انویسٹمنٹ=investment|فیوچر=future|سرکولیشن=circulation
اینڈومیٹریم=endometrium|ہینڈ=hand|نمبرز=numbers|کارنر=corner|امپیکٹ=impact|شوگرز=sugars|سینڈوچ=sandwich
سینڈوچز=sandwiches|ساؤنڈ=sound|سیریز=series|اکیوٹ=acute|سائن=sign|شیڈول=schedule|ایفیکٹو=effective
الٹرنیٹ=alternate|سیٹرک=citric|برننگ=burning|سیپٹک=septic|ہائپوگلائسیمیا=hypoglycemia|ایکٹ=act|رینل=renal
سیریس=serious|ینگ=young|کنفیوز=confuse|کیریئر=career|کوسچن=question|ایکسیپٹ=accept|میموری=memory|سیشن=session
پیزا=pizza|مووی=movie|ٹوپک=topic|ڈراما=drama|ایفرٹ=effort|ٹرینڈ=trend|انسٹیٹیوشن=institution|فیبرک=fabric
ٹیمپریری=temporary|کوانٹٹی=quantity|کمفرٹیبل=comfortable|آئٹمز=items|کارڈیو=cardio|سسٹک=cystic|امریکن=american
امیگریشن=immigration|کرائسس=crisis|منیمم=minimum|کوکنگ=cooking|اولیو=olive|فروکٹوز=fructose|ایوریج=average
انویسٹیگیشن=investigation|ٹولرینس=tolerance|مینو=menu|ایسیڈک=acidic|سلائس=slice|بلیچ=bleach|ایلوویرا=aloe vera
ٹرمینالوجی=terminology|مائلڈ=mild|ٹریفک=traffic|پیٹرنز=patterns|ریڈی=ready|اپرچونٹی=opportunity|لارجر=larger
پرپز=purpose|فرسٹریشن=frustration|آئیڈیلی=ideally|سٹیمولیٹ=stimulate|ایمبریو=embryo|رسپانسبیلٹی=responsibility
سٹیمنا=stamina|سمال=small|کریکرز=crackers|پلاک=plaque|کیویٹی=cavity|کامنلی=commonly|سینسیٹیوٹی=sensitivity
انڈیکیشنز=indications|نیوروپیتھی=neuropathy|ہاف=half|آرگن=organ|انڈیکیٹر=indicator|میوکس=mucus
پروٹیکٹو=protective|لائننگ=lining|ڈٹیکٹ=detect|لیبارٹریز=laboratories|پروٹان پمپ=proton pump|ٹرپل=triple
پائلز=piles|کیئرنگ=caring|ایکسپوژر=exposure|ٹیوشن=tuition|انٹرنل=internal|انکم=income|ریکوائرمنٹ=requirement
پریسکرپشن=prescription|کوگنیٹو=cognitive|بیہیورل=behavioral|ریموو=remove|ہسٹریکٹمی=hysterectomy
کمبائنڈ=combined|اپروو=approve|ڈیپریسنٹ=depressant|سیراٹونین=serotonin|انہیبیٹرز=inhibitors|سویئر=severe
تھاؤزنڈ=thousand|سٹوڈیو=studio|سائیکالوجی=psychology|ڈیزائرز=desires|ہائپر ٹینشن=hypertension
وارم=warm|لمپ=lump|لمپس=lumps|گلیسرائڈز=glycerides|ائلی=oily|انزائٹی=anxiety|انزائیٹی=anxiety|اینگزائیٹی=anxiety
پرائیویٹ=private|ریورس=reverse|آرتھرائیٹس=arthritis|ٹشو=tissue|ٹیشو=tissue|ٹیشوز=tissues|سکسیس=success
ایگزامینیشن=examination|ٹریولنگ=travelling|سینسٹو=sensitive|کولاجن=collagen|سیکٹر=sector|پرائمری=primary
سیکنڈری=secondary|ڈیوائیڈ=divide|ریڈیو=radio|کینسرس=cancers|ویجائنل=vaginal|ویجائنا=vagina|موسچرائزر=moisturizer
موئسچرائزر=moisturizer|موئسچرائز=moisturize|فنڈس=funds|کاٹن=cotton|پروسیجر=procedure|ڈائبیٹک=diabetic
آکسیڈنٹس=oxidants|اینٹی آکسیڈنٹس=antioxidants|ویکسینز=vaccines|انجیکشنز=injections|نائنٹی=ninety|پلیس=place
ڈویژن=division|سولڈ=sold|ہائیجین=hygiene|چوائس=choice|ویدر=weather|نروس=nervous|ہائیلورونک=hyaluronic
فریز=freeze|ایپل=apple|کیٹوجینک=ketogenic|اسٹیٹ=state|فارن=foreign|ڈیپریس=depress|ڈائپر=diaper|پروٹیکشن=protection
سٹریچ=stretch|سٹریچنگ=stretching|تھرمامیٹر=thermometer|پوڈ کاسٹ=podcast|ایپلیکیشن=application|آؤٹ=out|اؤٹ=out
انٹرنیٹ=internet|انوالو=involve|امپلانٹیشن=implantation|سرکیڈین=circadian|سٹریسر=stressor|ایریاز=areas
ایپل سائیڈر وینیگر=apple cider vinegar|سائیڈر=cider|وینیگر=vinegar|سیگمنٹل=segmental
گلومیرولوسکلیروسس=glomerulosclerosis|ایسوسی ایشن=association|ڈیزیزز=diseases|آڈینس=audience|کمپرومائز=compromise
انفیوزڈ=infused|ہیمسٹرنگ=hamstring|کلائنٹ=client|اونلی=only|واز=was|فائبرو=fibro|بینائن=benign|پرسن=person
لائبریری=library|لائبریرین=librarian|ہولڈ=hold|فرٹیلیٹی=fertility|ایکسیلنس=excellence|سپورٹس=sports
ریپیڈلی=rapidly|اکسیجن=oxygen|کواڈریسیپ=quadriceps|ڈائگنوز=diagnose|ڈیوریشن=duration|آرتھوپیڈک=orthopedic
پرووائیڈ=provide|فلیکس=flax|زون=zone|پورز=pores|شرنک=shrink|سیرم=serum|سیرمز=serums|ریٹینول=retinol|ہوم=home
تھاٹس=thoughts|کلورائیڈ=chloride|ایتھائل=ethyl|ڈیپریشن=depression|مائنس=minus|سرفیس=surface|اسٹریلیا=australia
فسیلیٹی=facility|منسٹری=ministry|میگنیٹیوڈ=magnitude|پائلٹ=pilot|گوگل=google|ریکوری=recovery|پوسچر=posture
ڈوپامین=dopamine|لوپ=loop|اویرنیس=awareness|سائیکلوجیکل=psychological|ٹاکسنز=toxins|ٹاکسن=toxin|ڈائیلوٹ=dilute
ڈرگ=drug|انٹرمٹنٹ=intermittent|کانٹیکٹ=contact|اسٹیم=steam|ہائیٹ=height|مائیوکارڈائٹس=myocarditis
شنگل=shingle|زوسٹر=zoster|کیلکولیٹ=calculate|کاپی=copy|سائنوویل=synovial|فٹنس=fitness|پرسسٹنٹ=persistent
ویسلز=vessels|منتھلی=monthly|پرمروز=primrose|پرفارمنس=performance|سٹل=still|باسکٹ=basket|سلیکشن=selection
کانفیڈنس=confidence|لبریگیٹ=lubricate|ٹائٹ=tight|فائبروسس=fibrosis|سپریڈ=spread|پروسٹیٹ=prostate|سالڈ=solid
سینیٹائزر=sanitizer|ڈیمنشیا=dementia|ہائپو=hypo|مینوپوز=menopause|ایڈینوما=adenoma|سسٹ=cyst|ایبسیس=abscess
کنٹینیوسلی=continuously|سائیکولوجسٹ=psychologist|اکارڈنگ=according|موڈریٹ=moderate|سیوئیر=severe|اپشن=option
اپشنز=options|مائیکرو=micro|کریکس=cracks|وزیبل=visible|سکنز=skins|اوپن=open|شاور=shower|ہیڈز=heads|ڈبل=double
میتھڈ=method|ڈیزولو=dissolve|لیمٹ=limit|ہائیڈرا=hydra|فلنیس=fullness|بریدھنگ=breathing|بریتھنگ=breathing
مونو انسیچوریٹڈ=monounsaturated|ایریکٹائل ڈسفنکشن=erectile dysfunction|کنسلٹ=consult|میڈیکیٹڈ=medicated
ورلڈ=world|میڈیم=medium|تھنگز=things|ڈیمانڈ=demand|سیکیورٹی=security|اشورنس=assurance|اکیڈمیز=academies
انجینئرنگ=engineering|گریجویٹ=graduate|گریجویشن=graduation|کنگ ایڈورڈ=king edward|فیلڈ=field|سکلز=skills
روڈ=road|پرایورٹی=priority|ڈیسک=desk|ایجوکیشنسٹ=educationist|اپرنٹس=apprentice|ٹیلنٹ=talent|ایگزام=exam
پریزینٹ=present|ٹراما=trauma|سروکس=cervix|ڈیویلپ=develop|سکار=scar|کیپلری=capillary|فرٹائل=fertile|ریٹس=rates
ارڈر=order|ریسیٹ=reset|ڈسکرپشن=description|پارکنگ=parking|سپیس=space|رسپانس=response|ناردرن=northern
کیرجز=carriages|سپوٹنگ=spotting|ٹریولز=travels|منتھس=months|گلومیرولر=glomerular|فلٹرز=filters|سکارنگ=scarring
نیفرون=nephron|ایڈیما=edema|مینیفیسٹ=manifest|اڈیوپیتھک=idiopathic|ہائپرفلٹریشن=hyperfiltration|ریفلکس=reflux
ٹیکرولمس=tacrolimus|لیکیج=leakage|ارٹیکل=article|آرٹیکل=article|ڈسکلیمر=disclaimer|ویجیٹیبلز=vegetables
اسٹڈیز=studies|انفیکٹ=infect|ایروسول=aerosol|انہلیشن=inhalation|چیسٹ=chest|ہسٹامینز=histamines|امپوزڈ=imposed
وائرسز=viruses|کارڈائٹس=carditis|ہرپیز=herpes|کیٹیگری=category|ریئر=rare|اسٹور=store|کلومیٹر=kilometer
ایگزرشن=exertion|اسٹرانگ=strong|سروائیول=survival|سوشیو=socio|ریٹین=retain|ریفلیکس=reflex|ڈیٹوکس=detox
ہائپوگلیسیمیا=hypoglycemia|ڈیلے=delay|بینڈ=band|کویسچن=question|ڈایافرام=diaphragm|نیورولوجیکل=neurological
پنک=pink|ایوری=every|میموگرام=mammogram|ایگزامن=examine|آرم=arm|ٹریٹیبل=treatable|ڈائیگنوزڈ=diagnosed
کنٹینیو=continue|پرولانگڈ=prolonged|ریفلیکٹس=reflects|ویئر=wear|ایموشنلی=emotionally|ڈاؤٹ=doubt|ڈکلائن=decline
پیڈز=pads|پمز=pimples|ویریفائی=verify|رجسٹریشن=registration|سیفٹی=safety|رائٹس=rights|یونیسیف=unicef
گراؤنڈز=grounds|اسکولنگ=schooling|بیڈمنٹن=badminton|ایمبیسی=embassy|بوائز=boys|تھنکنگ=thinking|اپڈیشن=updation
فروزن=frozen|ڈیڈیکیٹڈلی=dedicatedly|امبیلنس=ambulance|سموتھ=smooth|فریم=frame|پروسس=process|میکینزم=mechanism
میٹاسٹیسز=metastases|پلیٹلیٹ=platelet|ٹیومرز=tumors|لیمفوما=lymphoma|لیمف=lymph|کرایو=cryo|ایمبولائزیشن=embolization
پروٹیکٹیو=protective|کوٹنگ=coating|بیٹری=battery|پیکنگ=packing|گارگلز=gargles|رینڈم=random|پوسیبلٹی=possibility
کیور=cure|ڈائری=diary|چیٹ=chat|مینیسکس=meniscus|ٹیئر=tear|ٹیکسچر=texture|نیکروسس=necrosis|لائپوما=lipoma
ہیزیٹیشن=hesitation|سائیکوسوشل=psychosocial|سیڈنیس=sadness|ایلیمنٹ=element|سوشلی=socially|انوائرمنٹل=environmental
فرینڈ=friend|میوکوزا=mucosa|مینارک=menarche
میک اپ=make up|سیٹ اپ=set up|بیک اپ=backup|اپ ڈیٹ=update|اپڈیٹ=update|وارم اپ=warm up|پک اپ=pick up
ٹوٹل=total|کلینزر=cleanser|ریڈ کارڈ=red card|لیڈ=lead|فرم=firm|کارب=carb|ایریا=area|گراف=graph|ڈائیلاگس=dialogues
سنگل=single|چوائسز=choices|کیفین=caffeine|سافٹ=soft|انوائٹ=invite|سویٹ=sweet|گلینڈز=glands|لینگویج=language
شیوونگ=shaving|ٹیتھ=teeth|موئسچر=moisture|سیٹلڈ=settled|سیبم=sebum|گلیسرین=glycerin|کلینز=cleanse|کریمز=creams
ایجنگ=aging|ریٹینولز=retinols|پروفیشنلی=professionally|سٹارٹنگ=starting|نیئر=near|بیریئر=barrier
اٹومیٹکلی=automatically|ڈسکلریشن=discoloration|نیاسینامائیڈ=niacinamide|موسچرائز=moisturize|ورڈز=words
موئسچرائزرز=moisturizers|مائینڈز=minds|مالیکیول=molecule|ہارڈلی=hardly|پروفائلو=profhilo|فلر=filler
کلینزنگ=cleansing|بوسٹرز=boosters|انسرٹینیٹی=uncertainty|ریسنگ=racing|ایموشن=emotion|سٹیبلائزر=stabilizer
سیشنز=sessions|سپریس=suppress|لاجیکل=logical|پلپیٹیشنز=palpitations|سکیننگ=scanning|پروگریسو=progressive
کرنٹلی=currently|پوٹیشیم=potassium|ٹیسٹوسٹیرون=testosterone|سیلڈز=salads|کمانڈ=command|ڈیجٹ=digit
الومینیم=aluminum|پلیٹیلیٹس=platelets|مائنر=minor|فراڈ=fraud|انگریڈینٹس=ingredients|بورنگ=boring
ڈائریکشن=direction|فارورڈ=forward|سیمی ریکلائنڈ=semi reclined|ریکلائنڈ=reclined|پلوز=pillows|کمفرٹ=comfort
اٹیچ=attach|پوزیشنز=positions|ٹائٹل=title|بلڈنگ=building|کاسمیٹکس=cosmetics|یوتھ=youth|ویسٹرن=western
کنزیوم=consume|ریٹائر=retire|پنشن=pension|ورکر=worker|فارمل=formal|ورکشاپ=workshop|سپیریئر=superior
میٹرک=matric|ٹرانسپیرنسی=transparency|کمپیٹنسی=competency|پروفیشنز=professions|ہائیپرٹینسو=hypertensive
پریوینٹو=preventive|ایمرجنگ=emerging|کارپوریٹ=corporate|ٹینجیبل=tangible|ڈالر=dollar|فائیور=fiverr|سائٹس=sites
تھیٹر=theater|انستھیزیا=anesthesia|الیکٹرک=electric|اپریشن=operation|ویجز=wages|فرسٹریٹ=frustrate
اریٹیٹ=irritate|امیگرینٹس=immigrants|نگلیکٹ=neglect|شیلو=shallow|سپرفیشل=superficial|ڈیڈیکیٹڈ=dedicated
ایمپلائمنٹ=employment|فورس=force|انٹیلیجینشیا=intelligentsia|ریسرچرز=researchers|کوانٹیفائی=quantify
کریئیشنز=creations|کریئیشن=creation|شپ=ship|ماڈلنگ=modeling|نیشنلٹی=nationality|امپریشن=impression
برینز=brains|ٹیلنٹڈ=talented|کمپیٹنٹ=competent|ارگنائز=organize|سٹیک ہولڈرز=stakeholders|کالجز=colleges
پراسس=process|وائس=voice|ٹرپس=trips|امپورٹینس=importance|ڈیلیکیٹ=delicate|ریگریس=regress|ایکٹوپک=ectopic
کارنول=cornual|ببل=bubble|فیلیئر=failure|یوٹرائن=uterine|ارٹری=artery|ایڈنیکسا=adnexa|کنسلٹنٹس=consultants
ٹرامیٹک=traumatic|تھریٹنڈ=threatened|ویزوسپیزم=vasospasm|ہیومین بیئنگ=human being|ہیومین=human
ایکسیلینس=excellence|فوگ=fog|میلاٹونن=melatonin|سکرول=scroll|ایڈکشن=addiction|باؤنڈریز=boundaries
نیوروجینیسز=neurogenesis|پولیوشن=pollution|سموکنگ=smoking|پیسٹیسائیڈز=pesticides|ایکٹیویٹیز=activities
پریوینٹ=prevent|سجیشن=suggestion|ڈیٹس=dates|سٹی=city|ڈیکلیئر=declare|پبلک=public|ٹرانسپورٹ=transport
فسیلیٹیز=facilities|ٹورسٹ=tourist|پلیسز=places|ہاسپیٹلز=hospitals|ڈسٹنسز=distances|پلسینٹا=placenta
پریویا=previa|اوزیمپک=ozempic|مونجارو=mounjaro|لارج=large|فیول=fuel|سپائیک=spike|ڈائیلوٹڈ=diluted
نیفروپیتھی=nephropathy|سکیری=scary|ٹائنی=tiny|نیفرونز=nephrons|سکلیروسس=sclerosis|سیگمنٹس=segments
ڈائلیسس=dialysis|ڈائلسس=dialysis|سگنیفیکنٹ=significant|بلڈرز=builders|پلیئر=player|اوبیس=obese
ٹیسٹنگ=testing|میوٹیشن=mutation|امیونو=immuno|سپریسنٹس=suppressants|سٹیرائڈز=steroids|ڈیلٹا=delta
وائز=wise|امپاگلیفلوزن=empagliflozin|ڈائیوریٹک=diuretic|ٹرشری=tertiary|کیئرفل=careful
ٹرانسپلانٹڈ=transplanted|پلازما=plasma|پلازما فریسز=plasmapheresis|نیفرالوجی=nephrology|ارٹیکلز=articles
نیوٹریئنٹس=nutrients|جنرلز=journals|ونس=once|پبلیکیشنز=publications|جاما=jama|ریکمینڈ=recommend
ایفیکٹیو=effective|اسٹڈی=study|لیفی=leafy|سنسیٹیوٹی=sensitivity|روسٹڈ=roasted|ریزیزٹنس=resistance
کیکس=cakes|سرونگ=serving|پریفر=prefer|فلوئنٹلی=fluently|کنورسیشن=conversation|ٹرانسمٹ=transmit
ڈسپوز=dispose|مائیلجیا=myalgia|آرتھرلجیا=arthralgia|ہائیڈریشن=hydration|سائنوسائیٹس=sinusitis
گرینش=greenish|بیٹس=beats|کورونری=coronary|آرٹریز=arteries|ڈائریکٹلی=directly|ویریسیلا=varicella
بلسٹر=blister|شنگلز=shingles|اسٹیرائڈ=steroid|میلیتس=mellitus|ریسپریٹری=respiratory|میسنجر=messenger
الٹیمیٹ=ultimate|ڈینسٹی=density|لیپوپروٹین=lipoprotein|انلیس=unless|فینسی=fancy|کمپیئر=compare
کاربونیٹڈ=carbonated|ایجوکیشنلی=educationally|سپرچوئلی=spiritually|سروائیو=survive|پریپریشن=preparation
سٹینڈرڈ=standard|اسٹینڈرڈ=standard|انفیریورٹی=inferiority|سکیورٹی=security|ایٹیٹیوڈ=attitude|کزنز=cousins
فرینکنس=frankness|انکل=uncle|نائٹس=nights|نیچروپیتھ=naturopath|پریکٹیشنر=practitioner|پریزرو=preserve
برڈ=bird|انفلمیشن=inflammation|انفلامیشن=inflammation|پیورین=purine|اسٹائل=style|آسٹیو=osteo|ایڈاپٹ=adapt
کواڈریسیپس=quadriceps|اسٹیرائیڈ=steroid|لوبریکینٹ=lubricant|کارٹیلیج=cartilage|سائنٹیفک=scientific
سائنٹفک=scientific|ریمیڈیز=remedies|سچویشنز=situations|کنسرن=concern|کنسرنز=concerns|فینومینا=phenomena
ووکل کورڈز=vocal cords|فزی=fizzy|اسپائسی=spicy|ایکسائیٹمنٹ=excitement|سٹیروئڈز=steroids|مورفین=morphine
پریزرویٹوز=preservatives|پراسپیکٹیو=prospective|ٹوکسیفیکیشن=toxification|ایکشنز=actions|ایکسکریٹ=excrete
کلاٹس=clots|میٹرنل=maternal|یوورسیلف=yourself|یوور=your|اسیسمنٹس=assessments|ایگزیلا=axilla|پٹس=pits
ریڈنیس=redness|نپلز=nipples|انورژن=inversion|چینجیز=changes|امپورٹنس=importance|دیز=these
سروائیورز=survivors|فورٹی=forty|پریشس=precious|ٹرمینیٹ=terminate|ٹائملی=timely|ڈائیگنوزز=diagnoses
یوژول=usual|سیکنڈلی=secondly|میسٹالجیا=mastalgia|پراڈکٹ=product|اڈینوماز=adenomas|فائبرس=fibrous
انویسٹیگیٹ=investigate|اپارٹ=apart|کونسٹنٹ=constant|ریکی=reiki|ہیلر=healer|ہپنو تھیراپسٹ=hypnotherapist
ہاسپٹلز=hospitals|ڈفرنس=difference|یوزولی=usually|ایپیٹائیٹ=appetite|ایگزاسشن=exhaustion|سیٹنگ=setting
گیونگ=giving|گیٹنگ=getting|رزلٹس=results|پرولانگ=prolong|انٹرولز=intervals|انٹرول=interval|رائز=rise
وولٹ=volt|ایمپئیر=ampere|شیزوفرینیا=schizophrenia|پیٹرولیم=petroleum|ویزلین=vaseline|وائپ=wipe|پلین=plain
الرجز=allergies|سرٹیفیکیشن=certification|کرپشن=corruption|اسٹرکچرل=structural|کلئیر=clear|ایگزٹ=exit
ایکوپمنٹ=equipment|سپرچوئل=spiritual|اسکلز=skills|ایکیوٹ=acute|سرچ=search|ایناٹمی=anatomy
فزیالوجی=physiology|ریسٹ رومز=rest rooms|ریسٹ=rest|فلاسوفیکلی=philosophically|مشروم=mushroom|اسکولز=schools
فیڈرل=federal|فٹبال=football|کرکٹ=cricket|پچ=pitch|آڈیٹوریم=auditorium|ٹینس=tennis|ٹیچرز=teachers
گرومنگ=grooming|فیورٹ=favorite|ایمبیسیز=embassies|اسٹوڈنٹ=student|فارنرز=foreigners|ڈیلیگیٹس=delegates
ڈپلومیٹس=diplomats|ڈیبیٹس=debates|ڈیبیٹ=debate|پارٹیسپنٹ=participant|ڈرائنگ=drawing|پرائرٹی=priority
نیگلیجنس=negligence|سیکرٹری=secretary|ریگولرائز=regularize|اسپینڈ=spend|سائیکالوجیکل=psychological
سائیکیٹرسٹ=psychiatrist|سائیکائٹرسٹ=psychiatrist|سائیکائٹرک=psychiatric|گائناکالوجی=gynecology
ڈیفیسینٹ=deficient|کواڈینیٹر=coordinator|اپریٹ=operate|نائنٹیز=nineties|سینٹرز=centers|سیونٹی=seventy
انکریج=encourage|ہارش=harsh|کلینیکلی=clinically|پریزنٹ=present|کانفیڈینشلٹی=confidentiality|سٹریٹ=straight
کلیم=claim|انجیکٹ=inject|پریپیئر=prepare|ریسپٹیو=receptive|سنڈیز=sundays|سپروائز=supervise|پبلکلی=publicly
ہارڈ=hard|میتھڈز=methods|ہومیوسٹیسز=homeostasis|کنکشنز=connections|فلیکسیبلیٹی=flexibility
فلیکسیبیلیٹی=flexibility|رننگ=running|الاسٹک=elastic|ایکسیلیریٹر=accelerator|اسپیڈ=speed
اسٹریٹجی=strategy|ڈائنامک=dynamic|ایتھلیٹ=athlete|فٹبالر=footballer|موومنٹ=movement|ایکٹیوٹی=activity
سائیڈز=sides|ریپئیر=repair|ویٹس=weights|جمپنگ=jumping|مائکروسکوپک=microscopic|آٹو فیجی=autophagy
کروموزومز=chromosomes|سٹمک=systemic|اینرجیٹک=energetic|ریسنٹلی=recently|لانچ=launch|سٹیرائیڈل=steroidal
ایکٹیویشن=activation|الڈوسٹیرون=aldosterone|اوکسیڈیٹو=oxidative|مارکر=marker|اوورویو=overview|برن=burn
یوٹیلائز=utilize|ایویڈنس=evidence|سمرائز=summarize|انٹرسٹ=interest|فردر=further|سسٹمز=systems
واسکولر=vascular|ریسپیریٹری=respiratory|پرماننٹ=permanent|سیکس=sex|سیکشول=sexual|گونیڈز=gonads
ڈسٹنس=distance|ڈسٹنٹ=distant|بلیڈر=bladder|میٹاسٹاسائز=metastasize|سراؤنڈنگ=surrounding|پروگرامڈ=programmed
لمفوسائٹس=lymphocytes|لیوکو سائیٹ=leukocyte|ڈیفارمیشن=deformation|لیمفیٹکس=lymphatics|نوڈز=nodes|وائڈ=wide
کارسینوما=carcinoma|سرولینس=surveillance|پیریڈیکلی=periodically|سرجیکلی=surgically
کیموتھیراپیوٹک=chemotherapeutic|ایجنٹس=agents|کاٹری=cautery|کیمو=chemo|فیمیلئیل=familial|انڈسٹریز=industries
ریڈیالوجی=radiology|گوگلز=goggles|سوٹس=suits|ڈیفینٹلی=definitely|الارمنگ=alarming|سٹورز=stores
تھرمامیٹرز=thermometers|ریلائیبل=reliable|ریلائبل=reliable|فبرائل=febrile|سپنجنگ=sponging|ریپلیس=replace
اوورڈوز=overdose|پیمپر=pamper|بلب=bulb|سیچوریشن=saturation|ریپڈ=rapid|سٹرین=strain|ریسپریٹرز=respirators
ماسکس=masks|ائیڈیا=idea|ایکوریٹ=accurate|ریلسٹک=realistic|اینٹاگونسٹس=antagonists|کوموربیڈیٹیز=comorbidities
اگریسیولی=aggressively|مارجن=margin|اپائنٹمنٹ=appointment|الزائمر=alzheimer|سینائل=senile|یوزڈ=used
فادر=father|ڈائڈ=died|اباوٹ=about|ریمائنڈ=remind|گلائسیمیا=glycemia|ڈائبیٹکس=diabetics|سنسیشنز=sensations
ٹوئیلو=twelve|اوسٹیوپوروٹک=osteoporotic|سٹک=stick|واکر=walker|واکنگ=walking|چیلنجز=challenges
فسیلیٹیٹ=facilitate|ہربز=herbs|ہربولوجی=herbology|ٹربل=trouble|آکسیڈنٹ=oxidant
ڈیٹوکسیفیکیشن=detoxification|ٹوئنٹی=twenty|لبریگیشن=lubrication|لبریکیشن=lubrication|فلیٹ=flat
ڈائگنوسس=diagnosis|سٹیٹسٹکس=statistics|جینیٹکس=genetics|بریسٹس=breasts|لمپینس=lumpiness|ٹینڈرنس=tenderness
فائبروسسٹک=fibrocystic|ہارم=harm|ربری=rubbery|ماؤس=mouse|سرفس=surface|فیڈنگ=feeding|ڈکٹس=ducts
ڈرینج=drainage|سوفٹ=soft|ایجز=edges|ارریگولر=irregular|کلاسیکل=classical|ایکسکلوڈ=exclude|مرر=mirror
آرمز=arms|فنگر=finger|سرکیولر=circular|کالر=collar|ارینج=arrange|بایوپسی=biopsy|ایکسپیرینسڈ=experienced
ایگزیکٹ=exact|میموگرامز=mammograms|ڈیٹیکشن=detection|ڈیپریسڈ=depressed|انوائرنمنٹل=environmental
اینزائٹی=anxiety|انوائیٹ=invite|لیزی=lazy|کرائیٹیریا=criteria|پرفارم=perform|کیٹاگری=category
کونسلر=counselor|سیزنل=seasonal|سیزنز=seasons|تھراپیز=therapies|بیہیویر=behavior|ریلیکسیشن=relaxation
کمیونیکیشن=communication|ڈاؤنز=downs|فائٹ=fight|ڈیمانڈنگ=demanding|سکارز=scars|ایریٹیشن=irritation
لیکوریا=leucorrhea|ریزنز=reasons|آئز=eyes|میڈم=madam|ایڈولیسینٹ=adolescent|مینسچوریشن=menstruation
ریزنیبل=reasonable|ٹریننگز=trainings|الہولک=alcoholic|تھیوری=theory|اسٹول=stool|بینچ=bench|ایکنی=acne
شیو=shave|موڈیفیکیشن=modification|انسرٹینٹی=uncertainty
آئسولیشن=isolation|آئلز=oils|آئیڈیل=ideal|آئیڈیلائز=idealize|آئس=ice|آرٹ=art|آرجنین=arginine|آرگنز=organs|آفٹر=after
افٹر=after|آکسیڈائز=oxidize|آکوپیشنل=occupational|آگزلیٹ=oxalate|آلموسٹ=almost|آوٹ=out|ائٹمز=items|ائیرپورٹ=airport
اباؤٹ=about|ابجیکٹ=object|ابزرویشن=observation|ابنارمل=abnormal|ایبنارمل=abnormal|اپٹیک=uptake|اپسیٹ=upset
اپلائی=apply|اپلوڈ=upload|اپون=upon|اٹریکٹ=attract|اٹریکشن=attraction|اٹوپسی=autopsy|اچیو=achieve
اچیومنٹ=achievement|اڈاپٹ=adapt|ارتھوپیڈک=orthopedic|ارتھوپیڈکس=orthopedics|ارگنز=organs|ارگینک=organic
ارنڈ=earned|ارننگ=earning|اروما=aroma|اریٹیبیلیٹی=irritability|اریگولریٹیز=irregularities|اریگولیرٹی=irregularity
اسپیکٹ=aspect|ایسپیکٹ=aspect|اسٹرونگ=strong|اسٹریپٹوکوکس=streptococcus|اسٹک=stick|اسٹیبلشڈ=established
اسٹیل=steel|اسکیمک=ischemic|اسکین=scan|افورڈ=afford|اکسیڈنٹ=accident|اکسیڈنٹس=accidents|اکنامک=economic
اکیڈمی=academy|اکیمولیٹ=accumulate|اگین=again|الائن=align|الائنمنٹ=alignment|الارم=alarm|الاسٹن=elastin
البیومن=albumin|الٹرا=ultra|الفا=alpha|الگوریتھم=algorithm|اللیگل=illegal|المونیم=aluminum|النیسس=illnesses
الیکٹرولائٹ=electrolyte|امپروومنٹ=improvement|امپریشنز=impressions|امیجن=imagine|امیجیٹ=immediate|امیزنگ=amazing
امیون=immune|ایمیون=immune|انٹاگونسٹ=antagonist|انٹرفئیر=interfere|انٹرنلی=internally|انٹروڈیوس=introduce
انٹل=until|انٹلیکٹ=intellect|انٹو=into|انٹوکسیکیشن=intoxication|انجری=injury|انجیکٹیبل=injectable
انجینئرز=engineers|انچ=inch|انچارج=incharge|انڈر=under|انڈرسٹینڈ=understand|انڈیپینڈنٹ=independent
انڈیکیٹڈ=indicated|انرجیز=energies|انزائم=enzyme|انسر=answer|انسولینیمیا=insulinemia|انسیسٹرز=ancestors
انشور=insure|انشورنس=insurance|انفیریئر=inferior|انفیوژن=infusion|انکلوڈ=include|انکمفرٹیبل=uncomfortable
انگریڈینٹ=ingredient|انگلش=english|انگیج=engage|انہیبٹر=inhibitor|انہیبٹرز=inhibitors|انوائرنمنٹ=environment
انوویشنز=innovations|انیشیٹو=initiative|اوبسٹیٹریشن=obstetrician|اوپس=oops|اوپینین=opinion|اوسٹیو=osteo
اوکسیڈنٹ=oxidant|اولڈ=old|اونسٹ=honest|اونیسٹ=honest|اونکالوجی=oncology|اووا=ova|اوورال=overall
اوورسیز=overseas|اوورلوڈ=overload|اووسائٹس=oocytes|اووسائیٹ=oocyte|اویلیبلٹی=availability|ایبل=able|ایپس=apps
ایتھلیٹس=athletes|ایتھنیسٹی=ethnicity|ایتھیکل=ethical|ایٹلیسٹ=at least|ایجیکولیٹ=ejaculate|ایڈجسٹ=adjust
ایڈجسٹمنٹ=adjustment|ایڈوکیٹ=advocate|ایڈیبل=edible|ایڈیٹوز=additives|ایڈیشنل=additional|ایروبک=aerobic
ایزی=easy|ایستھیٹک=aesthetic|ایستھیٹکس=aesthetics|ایسٹیمیٹڈ=estimated|ایسڈز=acids|ایشینز=asians|ایکٹنگ=acting
ایکٹیوٹیز=activities|ایکٹیویٹ=activate|ایکچولی=actually|ایکسپریس=express|ایکسپلینڈ=explained
ایکسپلینیشن=explanation|ایکسٹرا=extra|ایکسٹریکٹ=extract|ایکسیوسو=excessive|ایکوجینک=echogenic|ایگز=eggs
ایگس=eggs|ایگزسٹ=exist|ایگزسٹنس=existence|ایگو=ego|ایلوپیتھی=allopathy|ایلیمنٹس=elements|ایمبولزم=embolism
ایمبولینس=ambulance|ایمپل=ample|ایموشنز=emotions|ایموشنل=emotional|ایموشنلیٹی=emotionality|اینالوگ=analogue
اینالیسس=analysis|اینٹیٹی=entity|اینشنٹ=ancient|اینیمل=animal|ایور=ever|ایونٹس=events|ایوننگ=evening
ایویڈینس=evidence|بائل=bile|بائیک=bike|بائیوٹکس=biotics|بائیولوجیکل=biological|باٹل=bottle|باڈیز=bodies
باربی=barbie|بارڈر=border|بٹر=butter|برانچ=branch|برانڈ=brand|برانڈز=brands|برینڈ=brand|برتھ=birth|برٹل=brittle
برڈن=burden|برسک=brisk|بروسز=bruises|برونکو=broncho|بریکنگ=breaking|بریگیڈ=brigade|بلاکرز=blockers|بلڈر=builder
بلڈوزر=bulldozer|بلیم=blame|بمبارڈمنٹ=bombardment|بوائل=boil|بوسٹ=boost|بونس=bonus|بیریبل=bearable|بیریز=berries
بیزی=busy|بیسڈ=based|بیسز=bases|بیسس=basis|بیفور=before|بیکری=bakery|بیلیف=belief|بینڈز=bands|بینکرز=bankers
بیہیو=behave|بیوروکریٹس=bureaucrats|بیونڈ=beyond|پاتھ=path|پارٹ=part|پارٹیسیپیٹ=participate|پارک=park
پارلر=parlor|پارلیمنٹ=parliament|پازل=puzzle|پاستا=pasta|پالیسی=policy|پرائس=price|پرائیورٹی=priority
پراپرلی=properly|پراسیسڈ=processed|پرافٹ=profit|پرسنلی=personally|پرمیشن=permission|پرنسپل=principal
پروبلم=problem|پروجیسٹرون=progesterone|پروجیسٹیرون=progesterone|پروڈکٹ=product|پروف=proof|پروگریس=progress
پرووائڈ=provide|پرووائیڈڈ=provided|پریسکرائب=prescribe|پریسکرپشنز=prescriptions|پریفربلی=preferably
پریکٹشنر=practitioner|پریکٹیشنرز=practitioners|پریکٹیکل=practical|پلاسٹک=plastic|پلس=plus|پلمونری=pulmonary
پلوشن=pollution|پلینگ=playing|پمپکن=pumpkin|پنچ=punch|پوٹینشل=potential|پورٹرے=portray|پوسیبل=possible
پیپر=paper|پیتھولوجیکل=pathological|پیٹرول=petrol|پٹرول=petrol|پیٹیز=patties|پیڈ=pad|پیسز=pieces|پیکٹس=packets
پیکڈ=packed|پیلپیٹیشن=palpitation|پڈنگ=pudding|تھائیز=thighs|تھائیموکوئنون=thymoquinone|تھاٹ=thought
تھرٹی=thirty|تھرڈ=third|تھرموسٹیٹ=thermostat|تھنر=thinner|تھنک=think|ٹاؤن=town|ٹائلز=tiles|ٹائمز=times
ٹاپکس=topics|ٹارٹر=tartar|ٹارگٹڈ=targeted|ٹاک=talk|ٹالرینس=tolerance|ٹاول=towel|ٹرائل=trial
ٹرائیگلیسرائڈ=triglyceride|ٹرالی=trolley|ٹرانسمیشن=transmission|ٹرک=truck|ٹریڈ=trade|ٹریکٹر=tractor
ٹرینڈز=trends|ٹرینر=trainer|ٹشوز=tissues|ٹف=tough|ٹوئٹر=twitter|ٹوٹلی=totally|ٹوسٹ=toast|ٹوکسیسٹی=toxicity
ٹوکسیکوسس=toxicosis|ٹولریٹ=tolerate|ٹیچر=teacher|ٹیکنالوجی=technology|ٹیکنیکس=techniques|ٹیکنیکل=technical
ٹیکنیکلی=technically|ٹینڈنسی=tendency|جابز=jobs|جاگنگ=jogging|جنریشن=generation|جنیٹک=genetic|جینیٹک=genetic
جوائن=join|جونیئر=junior|جونیئرز=juniors|جوک=joke|جیلسی=jealousy|جیولرز=jewellers|جیولری=jewelry|چارج=charge
چپس=chips|چیلنج=challenge|چوز=choose|ڈائٹنگ=dieting|ڈائٹیشن=dietitian|ڈائلیسسز=dialysis|ڈائیلاسز=dialysis
ڈائلیما=dilemma|ڈائیلیما=dilemma|ڈائیبیٹک=diabetic|ڈائیبیٹیز=diabetes|ڈائیگنوسٹک=diagnostic|ڈائیلاگ=dialogue
ڈائیلاگز=dialogues|ڈائیورٹ=divert|ڈپازٹ=deposit|ڈپریس=depress|ڈرائیڈ=dried|ڈرگز=drugs|ڈسپلیزیا=dysplasia
ڈسٹ=dust|ڈسٹربڈ=disturbed|ڈسٹرکٹ=district|ڈسٹریس=distress|ڈسٹورٹ=distort|ڈسٹونیا=dystonia|ڈسکلوز=disclose
ڈسلیپیڈیمیا=dyslipidemia|ڈسیژن=decision|ڈفرنسز=differences|ڈفرینشل=differential|ڈوزز=doses|ڈومینیشن=domination
ڈونٹ=don't|ڈونر=donor|ڈویلپ=develop|ڈویلپمنٹ=development|ڈیپ=deep|ڈیپارٹمنٹ=department|ڈیپتھ=depth
ڈیپریویشن=deprivation|ڈیپوزیشن=deposition|ڈیپینڈنٹ=dependent|ڈیتھ=death|ڈیٹاکس=detox|ڈیٹیکٹ=detect
ڈیزائریبل=desirable|ڈیفائن=define|ڈیفنس=defense|ڈیفیشنٹ=deficient|ڈیفینیٹلی=definitely|ڈیکسا=dexa
ڈیکیڈز=decades|ڈیل=deal|ڈیلیور=deliver|ڈینٹسٹ=dentist|ڈینجرس=dangerous|ڈیورنگ=during|رئیلائز=realize
رائٹر=writer|رائٹرز=writers|رائٹنگ=writing|راکٹ=rocket|ربڑ=rubber|ردم=rhythm|رسٹ=wrist|رولز=rules
ریپلائی=reply|ریپیئر=repair|ریپیر=repair|ریٹ=rate|ریڈیولوجسٹ=radiologist|ریس=race|ریسپانسبیلٹی=responsibility
ریسپانسیبلٹی=responsibility|ریسپٹر=receptor|ریسپریٹر=respirator|ریسرچز=researches|ریسکیو=rescue
ریسیپٹرز=receptors|ریفائنڈ=refined|ریفریشنگ=refreshing|ریفرینسز=references|ریکارڈ=record|ریکارڈنگ=recording
ریکٹم=rectum|ریکروشن=recreation|ریکوئسٹ=request|ریکوائرڈ=required|ریکوائرمنٹس=requirements|ریکور=recover
ریگولر=regular|ریگولیٹ=regulate|ریلیٹو=relative|ریلیشن=relation|ریلیف=relief|ریلیکسنٹ=relaxant|ریوائز=revise
ریوارڈ=reward|ریورٹ=revert|سائٹ=site|سائٹرک=citric|سائنٹسٹ=scientist|سائیکو=psycho|سائیکی=psyche|ساسز=sauces
ساشے=sachet|سبسٹینس=substance|سپائس=spice|سپائسی=spicy|سپرمز=sperms|سپرمین=superman|سپرنکل=sprinkle
سپریشن=suppression|سپوز=suppose|سپیسفک=specific|سپیشلٹی=specialty|سپیشیلٹیز=specialties|سٹاف=staff
سٹرابیریز=strawberries|سٹروما=stroma|سٹف=stuff|سٹیبلائز=stabilize|سٹیٹ=state|سٹیٹس=status|سٹیٹسمین=statesman
سٹیرائڈ=steroid|سٹیرائیڈز=steroids|سٹیف=stiff|سٹیفنس=stiffness|سٹیمولیشن=stimulation|سچوئیشن=situation
سیچویشن=situation|سڈن=sudden|سرٹیفائیڈ=certified|سرکمسٹانشل=circumstantial|سرنج=syringe|سروائیکل=cervical
سروس=service|سروسز=services|سسپنشن=suspension|سفیشنٹ=sufficient|سکپ=skip|سکل=skill|سکواٹنگ=squatting
سکیجول=schedule|سگریٹ=cigarette|سگنلز=signals|سلوپ=slope|سلیکٹیو=selective|سمپٹومیٹک=symptomatic|سمپلی=simply
سمودھی=smoothie|سموگ=smog|سمیلیرٹیز=similarities|سنامن=cinnamon|سنٹر=center|سنڈے=sunday|سنسٹو=sensitive
سنسیئر=sincere|سنیک=snack|سوئنگز=swings|سوپ=soup|سوپرا=supra|سودنگ=soothing|سوسائٹیز=societies|سولو=solo
سومرسالٹ=somersault|سویٹنس=sweetness|سیٹسفائی=satisfy|سیٹل=settle|سیچرڈے=saturday|سیرپس=syrups
سیریسلی=seriously|سیزن=season|سیفلی=safely|سیکریٹ=secret|سیکنڈز=seconds|سیکوئنس=sequence|سیلڈ=salad
سیمپلز=samples|سینس=sense|سینسٹیوٹی=sensitivity|سینسٹیویٹی=sensitivity|سینسیشن=sensation|شاپ=shop|شاپر=shopper
شاپنگ=shopping|شوٹنگ=shooting|شوڈ=should|شیپ=shape|شیڈیول=schedule|شیزوفرینک=schizophrenic|شیکس=shakes|شیل=shell
شیلڈ=shield|شیمپوز=shampoos|فئیر=fair|فیئر=fair|فاؤنڈیشن=foundation|فائبرائڈز=fibroids|فائنلائز=finalize
فارماسسٹ=pharmacist|فارمیشن=formation|فالس=false|فرائر=fryer|فرانزک=forensic|فرٹیلٹی=fertility|فرکٹوز=fructose
فرنیچر=furniture|فریکوئینٹ=frequent|فزیالوجیکل=physiological|فزیشنز=physicians|فزیکلٹی=physicality|ففتھ=fifth
ففٹی=fifty|فکس=fix|فکسڈ=fixed|فگر=figure|فلاسفر=philosopher|فلاور=flower|فلپ=flip|فلشنگ=flushing|فلوئڈز=fluids
فلیکسر=flexor|فلیکسیبل=flexible|فلیکسیبلٹی=flexibility|فلیورز=flavors|فنگس=fungus|فوڈز=foods|فورتھ=fourth
فورمز=forms|فوکل=focal|فولڈ=fold|فولیٹ=folate|فون=phone|فونز=phones|فیزیو=physio|فیسلٹی=facility|فیل=fail
فیلوز=fellows|فیملیز=families|کاربز=carbs|کاربس=carbs|کاربن=carbon|کارڈیالوجی=cardiology|کاسٹک=caustic
کالڈ=called|کالز=calls|کالونوسکوپی=colonoscopy|کانفیڈنٹ=confident|کپل=couple|کتھارسس=catharsis
کرائنالوجی=criminology|کراپ=crop|کرونا=corona|کورونا=corona|کریٹیکل=critical|کریمینلیٹی=criminality|کرین=crane
کلاسز=classes|کلاک=clock|کلرک=clerk|کلو=kilo|کلیئرنس=clearance|کلیریکل=clerical|کلین=clean|کلینکل=clinical
کمانڈوز=commandos|کمپاؤنڈ=compound|کمپاؤنڈز=compounds|کمپاونڈ=compound|کمپلینٹ=complaint|کمپوننٹس=components
کمپیٹ=compete|کمرشل=commercial|کنٹروورسی=controversy|کنٹروورشل=controversial|کنٹری=country
کنٹریبیوشن=contribution|کنٹریکٹ=contract|کنڈکٹر=conductor|کنزرو=conserve|کنزرویشن=conservation
کنسسٹنٹ=consistent|کنسلٹنسی=consultancy|کنسیڈریبل=considerable|کنفیوزنگ=confusing|کنفیوژ=confuse
کنفیوژن=confusion|کنکلوڈ=conclude|کنونس=convince|کوئریز=queries|کوئسچن=question|کواڈرپل=quadruple|کورڈ=cord
کوکٹیل=cocktail|کولیجن=collagen|کولیگز=colleagues|کوموربڈ=comorbid|کونسلنگ=counseling|کونسیپٹ=concept|کیپ=cap
کیپر=keeper|کیپیسٹی=capacity|کیٹیگرائز=categorize|کیچ=catch|کیس=case|کیسز=cases|کیسٹر=castor|کیش=cash
کیمسٹ=chemist|کینڈیڈیٹ=candidate|کینڈیز=candies|گائنکالوجسٹ=gynecologist|گاڈ=god|گارڈ=guard|گارڈین=guardian
گراؤنڈ=ground|گرائنڈ=grind|گرلڈ=grilled|گریجولی=gradually|گریک=greek|گرینز=greens|گلوبل=global
گلیسرائیڈ=glyceride|گلیمرس=glamorous|گلینڈ=gland|گوئٹر=goiter|گولڈ=gold|گیپس=gaps|گیٹ=gate|گیٹس=gates
گیجٹس=gadgets|گیزر=geyser|گیسٹروانٹرولوجسٹ=gastroenterologist|گیم=game|گینگلیا=ganglia|لاؤنج=lounge
لائٹڈ=lighted|لائٹس=lights|لائٹنگ=lighting|لائسنس=license|لاجک=logic|لاز=laws|لانگ=long|لرن=learn|لرننگ=learning
لگژری=luxury|لنگز=lungs|لوکل=local|لوکلی=locally|لیبلز=labels|لیبلنگ=labeling|لیبیڈو=libido|لیٹسٹ=latest
لیڈنگ=leading|لیکچرار=lecturer|لیکوڈ=liquid|لیکوڈز=liquids|لیگل=legal|لیگنینز=lignans|لینڈ=land|لینز=lens
مائیک=mic|مائیکروفون=microphone|ماڈل=model|مارننگ=morning|ماسٹرز=masters|مانیٹرنگ=monitoring|مٹیریل=material
مٹیریلزم=materialism|مٹیریلسٹک=materialistic|مرکری=mercury|مسٹ=must|مسٹیکس=mistakes|مکسڈ=mixed|مکسر=mixer
مکینزم=mechanism|میکانزم=mechanism|ممبر=member|مناپلی=monopoly|منتھ=month|منٹس=minutes|موٹیلیٹی=motility
موڈیفائی=modify|میٹابولک=metabolic|میٹالک=metallic|میٹنگز=meetings|میچ=match|میچورٹی=maturity
میچوریشن=maturation|میڈل=medal|میڈیکلی=medically|میڈیکیشنز=medications|میریڈ=married|میسجز=messages|میکر=maker
میکرو=macro|میکسمم=maximum|میکسیمم=maximum|میگرین=migraine|میگنیٹ=magnet|میلائٹس=myelitis|میلانن=melanin
مینوفیکچر=manufacture|میوٹن=mutton|نائٹ=night|نائٹروجن=nitrogen|نائنتھ=ninth|نائنٹین=nineteen
نارملائز=normalize|نارملیٹی=normality|نتھنگ=nothing|نرچر=nurture|نوز=nose|نیچرلی=naturally|نیشنل=national
نیلز=nails|نینو=nano|نیوٹرلائز=neutralize|نیوٹریشنسٹ=nutritionist|نیوٹریشنل=nutritional|نیورو=neuro
نیوروپیتھیز=neuropathies|نیوروکائنین=neurokinin|نیورونز=neurons|ہائڈرو=hydro|ہائیڈرو=hydro|ہائیڈریٹ=hydrate
ہائیڈریٹڈ=hydrated|ہائیڈریٹنگ=hydrating|ہارن=horn|ہال=hall|ہپ=hip|ہربالوجی=herbology|ہوپ=hope|ہوٹل=hotel
ہومیو=homeo|ہیپی=happy|ہیپینس=happiness|ہیڈڈ=headed|ہیروئن=heroin|ہیروز=heroes|ہیلتھی=healthy
ہیموکرومیٹوسس=hemochromatosis|وائر=wire|وائلٹ=violet|وائیڈ=wide|والنٹیرلی=voluntarily|والو=valve|والوز=valves
والیوم=volume|وانٹ=want|وانٹس=wants|ورائٹی=variety|ورڈ=word|ورکنگ=working|ونڈوز=windows|وومن=woman|ویب=web
ویزا=visa|ویزوڈائلیٹیشن=vasodilatation|ویزوڈائلیشن=vasodilation|ویزوموٹر=vasomotor|ویسٹنگ=wasting|ویکلی=weekly
وینٹیلیٹر=ventilator|وینٹیلیشن=ventilation|وینز=veins|ویو=view|ویورز=viewers|ویوز=views|یلو=yellow
یورولوجی=urology|یورینیشن=urination|یوزفل=useful|یوزلی=usually|یوژولی=usually|یوگا=yoga|یونیفارم=uniform|ییلڈ=yield
"""
# Urdu-script spellings that are also ordinary Urdu words: never changed. ڈاکٹر / نرس / ہسپتال are part of
# Urdu (the synthetic data writes ڈاکٹر صاحب in Urdu too). بیٹا = son, گرے = fell, پنڈ = village, از = from,
# کار as in طریقہ کار, ویک = week or weak, ایٹ = at or eight, فٹ = fit or feet, اپ = up or app, پن, رول, فارم.
NOT_ENGLISH = {"کف", "ریش", "ویٹ", "لو", "ڈاکٹر", "نرس", "ہسپتال", "بیٹا", "گرے", "پنڈ", "از", "کار", "ویک", "ایٹ",
               "فٹ", "اپ", "پن", "رول", "فارم", "سیلز", "آف"}
# ...but next to certain English words their meaning is clear (2026-10-26 scan): "warm اپ", "sugar لو",
# "ویٹ gain", "important رول". A bare اپ is usually آپ without its madd ("اپ swimming کریں"), so only these.
_E = r"(?<![A-Za-z])"
ENGLISH_NEIGHBOURS = [
    (rf"{_E}(warm|make|set|back|pick|build|catch|step|speed|pop|top|line|sign|start|wake|level|grow|cool|mix) اپ(?!\w)", r"\1 up"),
    (rf"{_E}(lights?|switch|turn|cut|days?) آف(?!\w)", r"\1 off"),
    (rf"{_E}([A-Za-z]+) آف (?=[A-Za-z])", r"\1 of "),
    (rf"{_E}plate فارم(?!\w)", "platform"),
    (rf"{_E}(tablet|syrup|suspension|capsule|cream|injection|powder|liquid|gel|drops?|spray|oral|consent|admission|registration|application) فارم(?!\w)", r"\1 form"),
    (rf"{_E}(sugar|pressure|bp|blood|energy|mood) لو(?!\w)", r"\1 low"),
    (r"(?<!\w)لو (bp|carb|carbs|fat|calorie|calories|salt|sugar|pressure|blood|energy|grade|dose|slow)(?![A-Za-z])", r"low \1"),
    (r"(?<!\w)ویٹ (gain|loss|lifting|training|management|control|reduction)(?![A-Za-z])", r"weight \1"),
    (rf"{_E}(light|over|body|heavy|under|birth|ideal|normal|gain|lose|lost|healthy) ویٹ(?!\w)", r"\1 weight"),
    (rf"{_E}whole ویٹ(?!\w)", "whole wheat"),
    (rf"{_E}(important|key|major|big|main|vital|active|crucial|significant|positive|negative) رول(?!\w)", r"\1 role"),
    (rf"{_E}link پن(?!\w)", "link pin"),
    # 2026-11-09 word check: fixed phrases first, then words that are English only next to an English word.
    (r"(?<!\w)first ایڈ(?!\w)", "first aid"),
    (rf"{_E}(test|testing|pregnancy|first aid|ovulation|diagnostic|glucose|strip) کٹ(?!\w)", r"\1 kit"),
    (r"(?<!\w)کونٹرا (indications?)(?![A-Za-z])", r"contra\1"),
    (r"(?<!\w)سینٹی (meters?|grade)(?![A-Za-z])", r"centi\1"),
    (r"(?<!\w)انٹرا (muscular|venous|uterine|abdominal|cranial|ocular|cellular|vaginal|articular|dermal)(?![A-Za-z])", r"intra\1"),
    (r"(?<!\w)ایس او پیز(?!\w)", "SOPs"),
    (r"(?<!\w)جی ایف آر(?!\w)", "GFR"),
    (r"(?<!\w)آئی وی(?!\w)", "IV"),
    (r"(?<!\w)ایم ایل(?!\w)", "ml"),
    (r"(?<!\w)ملی گرامز(?!\w)", "milligrams"),
    (r"(?<!\w)ملی گرام(?!\w)", "milligram"),
]
# Words that are also Urdu (or another English word), changed only on the side named: "مین reason" (main),
# "brand نیم" (name), "breast ملک" (milk). Checked against the label contexts on 2026-11-09.
_NEXT_EN = {"بٹ": "but", "مین": "main", "لوز": "loose", "نان": "non", "دین": "then", "اٹ": "it", "ریڈ": "red",
            "میل": "male", "لیٹ": "late", "ایئر": "air", "ائیر": "air", "روٹ": "root", "لنگ": "lung", "لیس": "less",
            "ویسٹ": "waste", "نیل": "nail", "بائے": "by", "اینی": "any", "کاسٹ": "cost", "ڈیڈ": "dead",
            "لیگ": "leg", "کین": "can", "ٹیک": "take", "بیل": "bell", "انٹر": "inter", "ہیل": "heel", "ٹون": "tone",
            "مور": "more", "بیٹر": "better", "ڈو": "do", "بلو": "blue", "لپ": "lip", "نون": "non", "ایکس": "x",
            "کول": "cool", "واٹ": "what", "کیری": "carry", "پرو": "pro", "آٹو": "auto", "ڈیو": "due", "بران": "bran",
            "بگ": "big", "ریل": "real", "وری": "worry", "ٹرن": "turn", "بومن": "Bowman", "ہیب": "hep", "ریر": "rare",
            "سرل": "Searle", "بلر": "blur", "مونو": "mono", "ٹیلی": "tele", "فیس": "face", "ملک": "milk"}
_PREV_EN = {"نیم": "name", "ایڈ": "add", "ڈائی": "dye", "بیٹ": "beat", "کلرز": "killers", "پینز": "pains",
            "ریز": "rays", "پالسی": "palsy", "لوس": "loss", "پاکس": "pox", "لوب": "lobe", "لڈ": "lid",
            "آئیز": "eyes", "ملک": "milk", "ویل": "well", "ناؤ": "now", "ریڈ": "read", "سیل": "cell"}
_BOTH_EN = {"جینز": "genes", "فلور": "floor", "ہائر": "higher", "ہنی": "honey", "سڑپ": "syrup", "کوما": "coma"}
# One regex per side (70 separate ones made to_english() 4 ms per label).
_NEXT_ALL, _PREV_ALL = {**_NEXT_EN, **_BOTH_EN}, {**_PREV_EN, **_BOTH_EN}
_NEXT_RX = re.compile(r"(?<![\w'])(" + "|".join(sorted(_NEXT_ALL, key=len, reverse=True)) + r")(?= [A-Za-z])")
_PREV_RX = re.compile(r"(?<=[A-Za-z] )(" + "|".join(sorted(_PREV_ALL, key=len, reverse=True)) + r")(?![\w'])")
# Each pattern needs its Urdu word in the text: checked first with "in" (scanning every label with every
# pattern took 1.4 ms per label).
ENGLISH_NEIGHBOURS = [(re.compile(p, re.I), r, max(re.findall("[\u0600-\u06ff]+", p), key=len, default=""))
                      for p, r in ENGLISH_NEIGHBOURS]
# Short English words Gemini writes in Urdu script inside English sentences ("because اف you آر having آ
# family history"); changed only with an English word on both sides (کو / کا / اور / ان stay Urdu there too).
SANDWICHED = {"آر": "are", "دا": "the", "از": "is", "اے": "a", "آ": "a", "سیڈ": "seed", "ون": "one", "بی": "be",
              "ری": "re", "آئی": "I", "اوے": "away", "ہیو": "have", "سو": "so", "اف": "of", "ٹو": "to"}
PRONOUNS = {"you", "we", "they", "i", "he", "she", "it", "there", "your", "the"}
COUNTED = {"stage", "type", "grade", "day", "step", "class", "level", "phase", "number", "one", "lh", "fsh"}


def _sandwiched(text):
    words = text.split()
    latin = [bool(re.search("[A-Za-z]", w)) for w in words]
    for i in range(1, len(words) - 1):
        word = words[i].rstrip("،۔؟,.?!")
        # A neighbour may itself be one of these words ("booking visit از دا basically"), but not the same
        # word: بی بی is baby, ون ٹو ٹو a number.
        side = lambda j: latin[j] or words[j].rstrip("،۔؟,.?!") in SANDWICHED
        repeated = word in (words[i - 1].rstrip("،۔؟,.?!"), words[i + 1].rstrip("،۔؟,.?!"))
        if word in SANDWICHED and not repeated and side(i - 1) and side(i + 1) and (latin[i - 1] or latin[i + 1]):
            before, after = words[i - 1].lower().strip("،۔؟,.?!"), words[i + 1].lower().strip("،۔؟,.?!")
            english = ("if" if word == "اف" and after in PRONOUNS else
                       "two" if word == "ٹو" and before in COUNTED else SANDWICHED[word])
            words[i] = english + words[i][len(word):]
            latin[i] = True
    return " ".join(words)
# Hesitation sounds: the model drops them too (asr_engine.FILLER_WORDS).
FILLERS = re.compile(r"(?<![\w'])(uh+|um+|hmm+|ہمم|اممم)(?![\w'])\s*", re.I)


def english_spellings():
    import medquill.dataset.medical_sentences as m

    pairs = {}
    for items in m.SLOTS.values():
        for en, ur in items:
            if re.search("[a-z]", en) and ur != en:
                pairs[ur] = en
    for tpl in m.TEMPLATES:
        for en, ur in re.findall(r"\[([^|\]]+)\|([^\]]+)\]", tpl):
            pairs[ur] = en
    # Words from the term lists: single short ones collide with Urdu too easily (multi-word terms are safe).
    pairs = {ur: en for ur, en in pairs.items() if " " in ur or len(ur) >= 4}
    # The hand-checked extra list is used as it is.
    for item in EXTRA_ENGLISH.replace("\n", "|").split("|"):
        if "=" in item:
            ur, en = item.split("=")
            pairs[ur.strip()] = en.strip()
    # 2026-11-09: the hand check of the YouTube test clips found ~1 English word in Urdu script per 30 words,
    # so every Urdu-script word occurring 9+ times in the labels was checked: vocab/urdu_script_english.txt.
    extra = VOCAB / "urdu_script_english.txt"
    if extra.exists():
        for line in extra.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                ur, en = line.split("=", 1)
                pairs[ur.strip()] = en.strip()
    return {ur: en for ur, en in pairs.items() if ur not in NOT_ENGLISH}


_SPELLINGS = None


def to_english(text):
    """Known English words written in Urdu script -> English letters (longest first, whole words)."""
    global _SPELLINGS
    letter = "\u0621-\u063a\u0641-\u064a\u0671-\u06d3"
    if _SPELLINGS is None:
        sp = english_spellings()
        # Phrases (several words) by one regex, longest first; single words by a plain lookup of each run of
        # Urdu letters (one regex with ~3,000 alternatives took 13 ms per label).
        phrases = sorted((u for u in sp if re.search(f"[^{letter}]", u)), key=len, reverse=True)
        pattern = "|".join(re.escape(u) for u in phrases)
        # Neighbouring Urdu *letters* make it part of a longer word; Urdu punctuation (۔ ، ؟) does not.
        _SPELLINGS = (sp, re.compile(rf"(?<![{letter}])({pattern})(?![{letter}])"), re.compile(f"[{letter}]+"))
    sp, rx, word = _SPELLINGS
    text = rx.sub(lambda m: sp[m.group(1)], text)
    text = word.sub(lambda m: sp.get(m.group(0), m.group(0)), text)
    for pattern, english, urdu in ENGLISH_NEIGHBOURS:
        if urdu in text:
            text = pattern.sub(english, text)
    text = _NEXT_RX.sub(lambda m: _NEXT_ALL[m.group(1)], text)
    text = _PREV_RX.sub(lambda m: _PREV_ALL[m.group(1)], text)
    return " ".join(FILLERS.sub("", _sandwiched(text)).split())


# One spelling per Urdu word (2026-10-26). Gemini often drops the madd (اپ 1,629× next to آپ 3,845×) and mixes
# لئے/لیے, کیجئے/کیجیے. Only words whose madd-less form is not another Urdu word: اٹھ/آٹھ, او/آؤ, ان/آن, اس/آس,
# اب/آب, انا, اگ, ام, ال, اڑ, انی, اول stay as written. Spellings follow medquill/dataset/medical_sentences.py (لیے).
URDU_SPELLING = dict(item.split("=") for item in """
اپ=آپ|اپس=آپس|اج=آج|اتا=آتا|اتی=آتی|اتے=آتے|اہستہ=آہستہ|ائے=آئے|ائی=آئی|ائیں=آئیں|ائیے=آئیے|اگے=آگے|ایا=آیا
اسان=آسان|اسانی=آسانی|انے=آنے|ارام=آرام|انکھ=آنکھ|انکھوں=آنکھوں|انکھیں=آنکھیں|اخر=آخر|اخری=آخری|ادمی=آدمی
ادھا=آدھا|ادھی=آدھی|ادھے=آدھے|انت=آنت|انتوں=آنتوں|انتیں=آنتیں|اٹا=آٹا|اٹے=آٹے|اواز=آواز|اباد=آباد|قران=قرآن
ارہی=آرہی|ارہے=آرہے|ارہا=آرہا|اگاہی=آگاہی|اگئی=آگئی|اگئے=آگئے|اگیا=آگیا|اجاتی=آجاتی|اجاتا=آجاتا|اجاتے=آجاتے
اجائیں=آجائیں|اجائے=آجائے|اؤ=آؤ|ائندہ=آئندہ|انسو=آنسو|اغاز=آغاز|ازمانے=آزمانے|امدنی=آمدنی|اٹھویں=آٹھویں
ائینے=آئینے|ائینہ=آئینہ|کارامد=کارآمد|اسمان=آسمان|ازاد=آزاد|اکسیجن=آکسیجن|الو=آلو
لئے=لیے|لیئے=لیے|کئے=کیے|کیئے=کیے|دیئے=دیے|چاہئے=چاہیے|چاہیئے=چاہیے|چاہئیں=چاہییں|چاہیئں=چاہییں
کیجئے=کیجیے|کیجیئے=کیجیے|لیجئے=لیجیے|لیجیئے=لیجیے|دیجئے=دیجیے|دیجیئے=دیجیے|کیلئے=کے لیے|کیلیے=کے لیے
""".replace("\n", "|").strip("|").split("|"))
# Joined helper verbs are spaced as Gemini usually writes them (ہو جاتا 1,011× vs ہوجاتا 4×).
JOINED = re.compile(r"(?<![\u0621-\u063a\u0641-\u064a\u0671-\u06d3])(ہو)(جا|سک|گا|گی|گے|گئ|گیا)|(?<![\u0621-\u063a\u0641-\u064a\u0671-\u06d3])(آ)(جا|گیا|گئ|سک)"
                    r"|(?<![\u0621-\u063a\u0641-\u064a\u0671-\u06d3])(کر)(سک|لی|لے|لو|دی|دے|دو)|(?<![\u0621-\u063a\u0641-\u064a\u0671-\u06d3])(جا)(سک)")
ARABIC_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ۃ", "ـ": None, "\u200c": None,
                                "\u200d": None, **{chr(0x06F0 + i): str(i) for i in range(10)},
                                **{chr(0x0660 + i): str(i) for i in range(10)}})


# English spelling (2026-10-26 check of every English word against a dictionary): American spelling as in
# medquill/dataset/medical_sentences.py (anemia, tumor, center), Gemini's few typos, split compounds joined where the joined
# word is the normal spelling, hyphens as spaces (synthetic data: "x ray", "follow up").
ENGLISH_SPELLING = dict(item.split("=") for item in """
colour=color|colours=colors|counselling=counseling|parlour=parlor|labour=labor|gynaecologist=gynecologist
gynaecologists=gynecologists|gynaecology=gynecology|ageing=aging|aluminium=aluminum|anaemia=anemia
haemoglobin=hemoglobin|oestrogen=estrogen|diarrhoea=diarrhea|tumour=tumor|tumours=tumors|centre=center
centres=centers|fibre=fiber|behaviour=behavior|orthopaedic=orthopedic|oesophagus=esophagus|litre=liter
litres=liters|paediatric=pediatric|foetus=fetus|favourite=favorite|programme=program|haemorrhoids=hemorrhoids
ejacultate=ejaculate|infrecuently=infrequently|targetted=targeted|sequelie=sequelae|solidfy=solidify
thymas=thymus|anti biotics=antibiotics|anti biotic=antibiotic|over eating=overeating|multi vitamins=multivitamins
multi vitamin=multivitamin|over sensitive=oversensitive|re action=reaction|re actions=reactions
anti septic=antiseptic|anti depressant=antidepressant|anti depressants=antidepressants
anti histamines=antihistamines|anti histamine=antihistamine|over thinking=overthinking|anti viral=antiviral
post operative=postoperative|anti bodies=antibodies|anti body=antibody|hyper active=hyperactive
ultra violet=ultraviolet|over night=overnight|under graduate=undergraduate|under arm=underarm
hypo glycemia=hypoglycemia|anti oxidant=antioxidant|anti oxidants=antioxidants|anti bacterial=antibacterial
""".replace("\n", "|").strip("|").split("|"))
_EN_RX = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, ENGLISH_SPELLING), key=len, reverse=True))
                    + r")(?![A-Za-z])", re.I)


def standard_english(text):
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text)
    return _EN_RX.sub(lambda m: ENGLISH_SPELLING[m.group(1).lower()], text)


def standard_urdu(text):
    text = text.translate(ARABIC_LETTERS)
    # A lone ا before رہا / جاتی / سکتے / گئی is آ without its madd ("خون بھی ا سکتا ہے"; 2026-11-09).
    text = re.sub(r"(?<![ء-غف-يٱ-ۓ])ا(?= (?:رہ|جا|سک|گئ|گیا|گے|گی|کے|کر|چک))", "آ", text)
    text = JOINED.sub(lambda m: " ".join(g for g in m.groups() if g), text)
    letter = "\u0621-\u063a\u0641-\u064a\u0671-\u06d3"  # Urdu letters, not ، ۔ ؟
    return re.sub(rf"(?<![{letter}])[{letter}]+(?![{letter}])", lambda m: URDU_SPELLING.get(m.group(0), m.group(0)), text)


REPEATED = "repeated in 3+ videos (ad / intro)"
# Letters used by Sindhi (ڻ ڪ ٿ ٻ ...) or Pashto (ډ ړ ږ ښ ځ څ ې ...) but not by Urdu: 130 such labels on 2026-11-09,
# mostly from 8 videos ("مان وری ٻڌایان ٿو"). Not Urdu, so not used for training.
OTHER_LANGUAGE = "other language (Sindhi / Pashto)"
OTHER_SCRIPT = re.compile("[ڻڪڏٿڀڄڃڇڙڌڍڊڱڳڦٻډړږښځڅېۍټګڼ]")
PROMO_STATUS = "promotion / intro / outro"
# Channel talk, not health content: subscribe/like/share, contact/appointment/WhatsApp/booking, links and
# comments, the speaker introducing themselves, "in today's video ... / see you in the next video", app and
# platform plugs. Whole clips are dropped (a clip is only 2-20 s). Tuned on 3,110 labels (2026-10-26) so
# that medical uses stay ("potassium channel blockers", "these tips follow کریں", "خزانے ... ملتے ہیں").
PROMO = re.compile("|".join([
    r"subscribe", r"سبسکرائب", r"bell icon", r"گھنٹی کا", r"(like|share)\s*(کریں|کیجیے|کیجئے|کرنا|کر دیں)",
    r"(میرے|ہمارے|اس|اپنے)\s+(youtube\s+)?channel", r"channel\s*(کو|پر|پہ|subscribe|join)", r"youtube",
    r"(دیکھ رہے ہیں|watching)\s+\S*\s*\S*\s*channel", r"چینل", r"\blink\b", r"description", r"ڈسکرپشن",
    r"\bcomments?\b\s*(میں|section|box)", r"کمنٹ", r"whatsapp", r"واٹس ?ایپ", r"\bcontact\b", r"رابطہ",
    r"appointment", r"ا?پوائنٹمنٹ", r"اپائنٹمنٹ", r"booking\s*(کریں|کروائیں|کرائیں|کیجیے|کے لیے|کر لیں)", r"helpline", r"ہیلپ ?لائن",
    r"(نمبر|number)\s*(پر|پہ)\s*(call|کال|رابطہ|میسج|message)", r"\bcall\b\s*(کریں|کر)",
    r"(clinic|کلینک|hospital|ہسپتال)\s*(کا|کی)?\s*(address|ایڈریس|پتہ)", r"\.pk\b|\.com\b",
    r"میرا نام ڈاکٹر", r"میرا نام \S+ \S+ ہے (اور )?میں", r"میں ہوں ڈاکٹر", r"my name is", r"this is (dr|doctor)",
    r"(آج|اج) کی (اس )?videos?", r"اس video (میں|سے|کو)", r"(اگلی|next) video", r"video اچھی لگی", r"video (پسند|کو)",
    r"\bvideos?\b\s*(دیکھیں|دیکھتے|بنائی)", r"تب تک (کے لیے )?اللہ حافظ", r"ملتے ہیں\s*(ان شا|انشا|اگلی|next)",
    r"\bapp\b", r"\bdownload", r"oladoc|marham|healthwire|instacare", r"discount", r"\boffers\b",
    r"free consultation", r"online consultation", r"follow\s*(کریں|کیجیے|کیجئے)\s*(ہمیں|ہمارے|مجھے)",
    r"(ہمیں|مجھے|ہمارے page کو)\s*follow", r"\b(instagram|facebook|tiktok|website)\b", r"ویب ?سائٹ",
    r"\bpodcast\b", r"پوڈکاسٹ",
]), re.I)


def _phrases(text, n=4):
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def normalize_labels():
    """Re-applies to_english() to every label (after the word list grows): text = to_english(raw), and
    marks clips that mostly repeat what is said in 3+ other videos: a channel's own ads ("oladoc کے نئے
    feature…"), intros and outros ("اگر video اچھی لگی ہے تو like کریں"). Those are recorded into the videos
    (not YouTube's ads, which are never downloaded) and would be heavily over-represented in training.
    A clip counts as repeated when at least half of its 4-word phrases occur in 3+ different videos; the
    exact wording and cut differ every time, so whole-sentence matching misses them."""
    with labels_lock():
        return _normalize_labels()


def _normalize_labels():
    rows = read_jsonl(LABELS)
    video = {c["id"]: c["video"] for c in read_jsonl(CLIPS)}
    videos_per_phrase = defaultdict(set)
    for r in rows:
        r.setdefault("raw", r["text"])
        r["text"] = standard_urdu(standard_english(to_english(r["raw"])))
        for g in _phrases(r["text"]):
            videos_per_phrase[g].add(video.get(r["id"]))
    decided = decisions()
    for r in rows:
        # "auto" = what the filters say, "status" = what training uses (the user's review decision wins).
        auto = r.get("auto", r["status"])
        if auto in ("ok", REPEATED, PROMO_STATUS, OTHER_LANGUAGE):
            g = _phrases(r["text"])
            common = sum(len(videos_per_phrase[x]) >= 3 for x in g)
            auto = (REPEATED if len(g) >= 3 and common / len(g) >= 0.5
                    else PROMO_STATUS if PROMO.search(r["text"])
                    else OTHER_LANGUAGE if len(OTHER_SCRIPT.findall(r["text"])) >= 2 else "ok")
        r["auto"] = auto
        r["status"] = DECISIONS[decided[r["id"]]] if r["id"] in decided else auto
    LABELS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


# User (2026-11-06): every Gemini key in .env takes its turn: request 1 -> first key, request 2 -> second,
# ... then the first again. A key that hits its limit (429) hands the same request to the next key.
NEXT_KEY = DS / "next_key.txt"  # the turn counter, shared by parallel runs (label.sh)


KEY_LIMITS = DS / "key_limits.json"  # key -> when (epoch s) its daily limit resets, from Gemini's own retryDelay


def _limits():
    """Keys Gemini said are at their daily limit, and not reset yet."""
    try:
        d = json.loads(KEY_LIMITS.read_text())
    except (OSError, ValueError):
        d = {}
    return {k: t for k, t in d.items() if t > time.time()}


def _mark_daily_limit(name, err):
    import fcntl

    m = re.search(r'"retryDelay":\s*"(\d+)(?:\.\d+)?s"', err)
    until = time.time() + (int(m[1]) if m else 3600)
    with open(DATA / ".key.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        d = _limits()
        d[name] = until
        KEY_LIMITS.write_text(json.dumps(d))
    print(f"  {name} is at its daily limit until {time.strftime('%H:%M', time.localtime(until))}: skipped till then",
          flush=True)


def key_wait():
    """Seconds until a key may be used again (0: one is free now). label.sh waits this long."""
    from medquill.asr.engine import gemini_keys

    limited = _limits()
    if any(name not in limited for name, _ in gemini_keys()):
        return 0
    return max(1, int(min(limited.values()) - time.time()) + 1)


def _key_order(keys):
    """Free keys in turn, starting with the one after the key used last; advances the shared counter."""
    import fcntl

    limited = _limits()
    with open(DATA / ".key.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            first = int(NEXT_KEY.read_text()) % len(keys)
        except (OSError, ValueError):
            first = 0
        order = [(first + k) % len(keys) for k in range(len(keys))]
        order = [i for i in order if keys[i][0] not in limited]
        if order:
            NEXT_KEY.write_text(str((order[0] + 1) % len(keys)))
    return [keys[i] for i in order]


def _post_rotating(gem, parts, schema):
    """One request, sent with the free key whose turn it is; on a 429 the next free keys are tried in order.
    A key Gemini says is at its daily limit is skipped until its reset (key_limits.json)."""
    from medquill.asr.engine import gemini_keys

    order = _key_order(gemini_keys())
    if not order:
        gem.key_name = "all keys"
        raise RuntimeError("Gemini API 429: every key is at its daily limit (PerDay), none sent")
    for k, (name, gem.key) in enumerate(order):
        gem.key_name = name
        print(f"  sending with {name}", flush=True)
        try:
            return gem._post(parts, schema=schema, retries=1)
        except RuntimeError as e:
            if "Gemini API 429" in str(e) and _limit_kind(e) == "daily limit":
                _mark_daily_limit(name, str(e))
            if k == len(order) - 1 or "Gemini API 429" not in str(e):
                raise
            print(f"Gemini said ({name}):", str(e), "\n  -> trying the next key", flush=True)
            log_attempt(f"{_limit_kind(e)} ({name})")


def _limit_kind(e):
    return ("minute limit" if re.search(r"PerMinute", str(e))  # 250k input tokens/min (2026-11-05)
            else "daily limit" if re.search(r"retry in \d+h|per day|PerDay|quota", str(e), re.I) else "busy")


# Every labelling request and its outcome (time in PKT): to learn when Gemini's free tier is least busy.
ATTEMPTS = DATA / "gemini_attempts.tsv"


def log_attempt(outcome):
    from datetime import datetime

    with ATTEMPTS.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}\t{outcome}\n")


BLOCKED = DS / "blocked.jsonl"  # clips of batches Gemini refused (promptFeedback blockReason), with the batch size
MISMATCHED = DS / "mismatched.jsonl"  # first clip of each batch whose answers did not match (2nd time -> BLOCKED)
# An empty answer means a refusal when the prompt was blocked or the answer stopped for a content reason.
REFUSED = re.compile(r"blockReason|finish reason (SAFETY|PROHIBITED_CONTENT|BLOCKLIST|SPII|RECITATION|OTHER|IMAGE_SAFETY)")


# Gemini's answer is cut off at 65,536 tokens and grows with the audio (~0.27 answer tokens per audio token):
# 700 clips = 1.89 h of speech -> 58.3k tokens (test 2026-11-01). Batches also stop at this much speech.
MAX_BATCH_HOURS = 1.8


CLAIMS = DS / "claims.jsonl"  # clips a running labeller has sent and still waits for (--one runs in parallel)


def _claimed():
    """Clip ids claimed by labellers that are still running (a crashed one's claim simply lapses)."""
    alive = []
    for r in read_jsonl(CLAIMS):
        try:
            os.kill(r["pid"], 0)
            alive.append(r)
        except OSError:
            pass
    return alive


# Gemini's free tier takes 250,000 input tokens per minute and one batch is ~165-215k (its own 429 answer,
# 2026-11-06): parallel runs leave at least this long between their sends, however long each took to prepare.
SEND_GAP = 65  # user 2026-11-06: 65 s between sends (with 0 s, 20 at once hit the per-minute limit), next key each time
LAST_SEND = DS / "last_send.txt"


def _wait_send_slot():
    import fcntl

    with open(DATA / ".send.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # one run at a time decides its send time
        last = float(LAST_SEND.read_text()) if LAST_SEND.exists() else 0
        time.sleep(max(0, last + SEND_GAP - time.time()))
        LAST_SEND.write_text(str(time.time()))


def _release_claim():
    with labels_lock():
        rows = [r for r in _claimed() if r["pid"] != os.getpid()]
        CLAIMS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def label(batch=None, model=None, retry_blocked=False, one=False):
    """Gemini labels for unlabelled clips, `batch` clips per request. A batch Gemini refuses as a whole
    (blockReason: one clip's content trips Google's filter) is put aside in blocked.jsonl and the next batch
    follows; `retry_blocked` labels the set-aside clips again in batches of 100, then 25, 5, 1 (and is used by itself
    when no new clips are left), so in the end
    only the clips that really cause the block stay unlabelled.
    `one`: send a single request for clips no other running labeller has claimed, so several runs can wait
    for Gemini's answers at the same time (label.sh, user 2026-11-05: 2 requests per minute in parallel)."""
    from medquill.asr.engine import GeminiASR, gemini_keys

    model = model or LABEL_MODEL
    # 2026-11-30: gemini-3-flash-preview thinks (~30k tokens) before answering; ~500-clip batches then hit the
    # 65k output cap (MAX_TOKENS, cut-off JSON, 5 of 6 first requests lost). 250 clips fit and keep the model
    # exactly as benchmarked (no thinking change).
    batch = batch or (700 if model == "gemini-3.8-flash" else 250)
    # User (2026-10-28): no local guess about the daily limit or busy pauses; every run sends a request
    # and prints Gemini's own answer. The key is chosen per request (_post_rotating).
    gem = GeminiASR(model, prompt=LABEL_PROMPT, key_name=gemini_keys()[0][0])
    if key_wait():
        print("Every Gemini key is at its daily limit: nothing sent.", flush=True)
        return
    if one:
        with labels_lock():
            claims = _claimed()
            groups = _label_groups(batch, retry_blocked, {i for r in claims for i in r["ids"]})
            groups = groups[:1]
            claims += [{"pid": os.getpid(), "ids": [c["id"] for c in groups[0]]}] if groups else []
            CLAIMS.write_text("".join(json.dumps(r) + "\n" for r in claims), encoding="utf-8")
        try:
            if groups:
                _wait_send_slot()
            _send_groups(gem, groups, model)
        finally:
            _release_claim()
        return
    _send_groups(gem, _label_groups(batch, retry_blocked), model)


def _label_groups(batch, retry_blocked, claimed=frozenset()):
    done = {r["id"] for r in read_jsonl(LABELS)} | {r["id"] for r in read_jsonl(LABELS_PREVIEW)} | claimed
    blocked = {}
    for r in read_jsonl(BLOCKED):
        blocked[r["id"]] = r["batch"]  # the smallest batch size it was blocked in (rows appended in that order)
    todo = [c for c in read_jsonl(CLIPS) if c["id"] not in done and not excluded(c["channel"])]
    if retry_blocked:
        # next smaller size: any batch over 100 -> 100 -> 25 -> 5 -> 1; clips blocked alone stay out for good
        # (2026-11-15: batches were blocked at sizes like 515, which the old fixed table skipped)
        def smaller(b):
            return next((s for s in (100, 25, 5, 1) if s < b), None)

        todo = [c for c in todo if c["id"] in blocked and smaller(blocked[c["id"]])]
        if not todo:
            print("No set-aside clips left to retry.")
            return []
        batch = max(smaller(blocked[c["id"]]) for c in todo)  # biggest batches first (most clips per request)
        todo = [c for c in todo if smaller(blocked[c["id"]]) == batch]
    else:
        todo = [c for c in todo if c["id"] not in blocked]
        # user 2026-11-15: no new clips left -> retry the set-aside ones instead of sending nothing; a trickle
        # from the running download (< 100 clips) waits until enough have collected, so no request is wasted on 11 clips
        if len(todo) < 100:
            retry = _label_groups(batch, True, claimed)
            if retry:
                print(f"Only {len(todo)} new clips: retrying set-aside clips first.", flush=True)
                return retry
    # User (2026-11-08): medicine / lab-test videos (and consultations) are labelled first: the brand and test
    # names are what the model is weakest at. Stable sort keeps the old order inside each group.
    first = {v["video"] for v in read_jsonl(VIDEOS) if v.get("terms") or v.get("consult")}
    # 2026-11-09: the new held-out medicine channels before everything (the hand-corrected test sets need them)
    todo.sort(key=lambda c: (c["channel"] not in TEST_CHANNELS_TERMS, c["video"] not in first))
    print(f"{len(todo)} clips to label ({sum(c['seconds'] for c in todo) / 3600:.1f} h)", flush=True)
    groups, group = [], []
    for c in todo:
        if group and (len(group) == batch or sum(g["seconds"] for g in group) + c["seconds"] > MAX_BATCH_HOURS * 3600):
            groups.append(group)
            group = []
        group.append(c)
    groups += [group] if group else []
    return groups


def _send_groups(gem, groups, model):
    import base64
    import urllib.error

    from datetime import datetime

    total = sum(len(g) for g in groups)
    i, added = 0, False
    for group in groups:
        start, i = i, i + len(group)
        parts = [{"text": gem.prompt + f"\n\nThere are {len(group)} separate clips, numbered 1 to {len(group)}. "
                  "Transcribe each one on its own and answer with a JSON list with one entry per clip, in order: "
                  '{"clip": <its number>, "text": <its transcript>} (text "" for a clip without speech).'}]
        for k, c in enumerate(group, 1):
            parts += [{"text": f"Clip {k}:"},
                      {"inline_data": {"mime_type": "audio/ogg",
                                       "data": base64.b64encode((DS / c["audio"]).read_bytes()).decode()}}]
        schema = {"type": "array", "items": {"type": "object", "required": ["clip", "text"],
                                             "properties": {"clip": {"type": "integer"}, "text": {"type": "string"}}}}
        try:
            # Every retry counts against the free tier's 20 requests a day: on 2026-10-27 the default 20 retries
            # spent the whole day's quota on one overloaded batch. One try per run; the loop comes back after 30 s.
            gem.last_finish = ""
            reply = _post_rotating(gem, parts, schema)
            if not reply.strip() and REFUSED.search(gem.last_finish):
                print(f"  batch at clip {start}: Gemini refused it ({gem.last_finish[:120]}); "
                      f"set aside, the next batch follows", flush=True)
                append_jsonl(BLOCKED, [{"id": c["id"], "batch": len(group)} for c in group])
                log_attempt("blocked")
                continue
            answer = json.loads(reply)
        except RuntimeError as e:
            # User (2026-10-31): show only Gemini's own answer, in full, no message of ours
            print("Gemini said:", str(e), flush=True)
            log_attempt(f"{_limit_kind(e)} ({getattr(gem, 'key_name', '?')})")
            break
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"No answer from Gemini (connection error): {e!r}", flush=True)
            log_attempt("no answer")
            break
        except json.JSONDecodeError:
            answer = []
            (DS / "tmp").mkdir(exist_ok=True)  # keep it to see why (cut off? not JSON?)
            (DS / "tmp" / f"bad_answer_{datetime.now():%m%d_%H%M}.txt").write_text(reply, encoding="utf-8")
            print(f"  Gemini's answer was {'empty' if not reply.strip() else 'not valid JSON'} "
                  f"({len(reply)} characters): {getattr(gem, 'last_finish', '')}"[:600], flush=True)
        # With 100 clips per answer, one skipped clip would shift every later transcript onto the wrong
        # audio: the clip numbers must be exactly 1..N.
        if not isinstance(answer, list) or [a.get("clip") for a in answer if isinstance(a, dict)] != list(range(1, len(group) + 1)):
            nums = [a.get("clip") for a in answer if isinstance(a, dict)] if isinstance(answer, list) else []
            # A batch that fails twice is set aside like a refused one, so it is not sent first on every run
            # and does not eat the day's requests (26-28 Oct: one refused batch was retried ~10 times).
            first = group[0]["id"]
            if any(r["first"] == first for r in read_jsonl(MISMATCHED)):
                print(f"  batch at clip {start}: answers do not match the clips again; set aside in blocked.jsonl "
                      f"(retry with: label --blocked)", flush=True)
                append_jsonl(BLOCKED, [{"id": c["id"], "batch": len(group)} for c in group])
                log_attempt("blocked")
                continue
            append_jsonl(MISMATCHED, [{"first": first, "batch": len(group)}])
            print(f"  batch at clip {start}: answers do not match the clips, skipped (retried once next run): "
                  f"{len(nums)} answers for {len(group)} clips, numbers {nums[:3]}...{nums[-3:]}", flush=True)
            log_attempt("mismatch")
            continue
        texts = [a.get("text", "") for a in answer]
        rows = []
        for c, t in zip(group, texts):
            raw = gem._clean(str(t))
            t = to_english(raw)
            rows.append({"id": c["id"], "text": t, "raw": raw, "status": check_label(t, c["seconds"]), "model": model})
        append_jsonl(label_file(model), rows)
        ok = sum(r["status"] == "ok" for r in rows)
        print(f"  {i:6d}/{total}  {ok}/{len(group)} accepted  ({gem.last_finish[:200]})", flush=True)
        log_attempt("ok")
        added = True
    if added and label_file(model) == LABELS:  # (preview labels: cleaned after the user's recheck) takes the labels lock for a while: parallel runs that got no labels must not queue for it
        normalize_if_free()  # repeated ads / intros need all labels to be seen together


OMNI = DS / "omni_ft.jsonl"


def _letters(text):
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def agree(threads=3):
    """Second opinion on every accepted label: omni-ft transcribes the clip (dataset/omni_ft.jsonl, resumes)
    and `cer` = character error rate of omni-ft against the Gemini label (both cleaned with to_english).
    omni-ft alone has ~21% CER, so a few hundred percent or near 100% means the label and the audio
    disagree: Gemini skipped or invented speech, music/noise, another language. Runs at low priority."""
    import os

    import jiwer
    import librosa

    from medquill.asr.engine import OmnilingualASR

    os.nice(10)
    done = {r["id"] for r in read_jsonl(OMNI)}
    labels = {r["id"]: r for r in read_jsonl(LABELS) if r["status"] == "ok"}
    todo = [c for c in read_jsonl(CLIPS) if c["id"] in labels and c["id"] not in done]
    print(f"{len(todo)} clips to check ({sum(c['seconds'] for c in todo) / 3600:.1f} h)", flush=True)
    asr = OmnilingualASR("omni-ft", num_threads=threads)
    rows = []
    for i, c in enumerate(todo, 1):
        omni = to_english(asr.transcribe(librosa.load(DS / c["audio"], sr=16000)[0]))
        ref = _letters(labels[c["id"]]["text"])
        rows.append({"id": c["id"], "omni": omni,
                     "cer": round(jiwer.cer(ref, _letters(omni) or "-"), 3) if ref else 1.0})
        if i % 50 == 0 or i == len(todo):
            append_jsonl(OMNI, rows)
            rows = []
            print(f"  {i}/{len(todo)}", flush=True)


TOPICS_FILE = DS / "topics.jsonl"
# Medical topic of a video from its title and channel name (English, Roman Urdu, Urdu). A video can have
# several; none -> "general health"; NON_MEDICAL -> "non-medical" (news, trading, politics on kept channels).
TOPICS = {
    "women's health & pregnancy": r"pregnan|gyn|miscarr|\bivf\b|infertil|pcos|ovar|uter|periods?\b|menstru|menopaus|"
        r"delivery|c.?section|breast ?feed|ham[ae]l|haml|bachedani|leucorr|likoria|\bamh\b|embryo|womb|zachgi|"
        r"حمل|بچہ دانی|ماہواری|حاملہ|ماں کا دودھ|maa ka doodh|caesarean|antenatal|vaginal|lactat",
    "diabetes & hormones": r"diabet|sugar|insulin|thyroid|hormon|cortisol|endocrin|شوگر|ذیابیطس|تھائیرائیڈ|glucose",
    "heart & blood pressure": r"heart|cardi|blood pressure|\bbp\b|hypertens|cholesterol|\bpulse|\bdil\b|eecp|angio|"
        r"دل|بلڈ پریشر|کولیسٹرول|stent|bypass",
    "digestion & liver": r"liver|hepat|stomach|gastr|meday|maid[ae]|qab[a]?z|constipat|piles|bawas[ie]e?r|\bibs\b|"
        r"acid|dyspeps|jigar|bowel|crohn|colitis|\bpet\b|معدے|معدہ|جگر|قبض|بواسیر|ulcer|h\.? ?pylori|fatty liver|gall",
    "kidney & urology": r"kidney|gurd[ae]|urin|peshab|prostat|nephr|dialys|pathri|stone|bladder|uti\b|گردے|پیشاب|"
        r"nephchat",
    "skin, hair & cosmetic": r"skin|hair|\bbaal|acne|pimple|aesthet|botox|filler|glow|whiten|dermat|wrinkl|laser|"
        r"minoxidil|alopec|scabies|kharish|kh?aarish|جلد|بال|چہرے|eczema|psoria|melasma|cosmetic|sunscreen|\bface\b(?! problems)|"
        r"hives|chhapaaki|rash|itch|rosacea",
    "mental health": r"\bmental|depress|anxiet|stress|psych|schizo|narciss|\bocd\b|bipolar|suicid|therap|counsel|"
        r"ذہنی|ڈپریشن|panic|phobia|addict|nasha|نشہ|parenting|villan|father|relationship",
    "child health": r"child|\bbab(y|ies)\b|\bbach(on|ay|ay|e|ey|a)\b|infant|newborn|pediatr|paediatr|\bkids?\b|بچوں|"
        r"بچے|نومولود|vaccin",
    "bones, joints & physiotherapy": r"bone|hadd?i|joint|knee|ghut|back ?pain|kamar|arthrit|gathiya|osteopor|"
        r"shoulder|physio|posture|nerve|sciatic|spine|\bneck|ہڈی|جوڑ|گھٹن|کمر|exercise|frozen|muscle|ortho",
    "nutrition, diet & weight": r"\bdiet|weight|wazan|\bfat\b|charbi|\bfood|khana|khan[ae]|nutri|vitamin|iftar|"
        r"ramadan|ginger|seeds?\b|meetha|overeat|belly|obes|protein|calori|وزن|غذا|خوراک|ڈائیٹ|breakfast|fasting",
    "brain & nerves": r"neuro|epilep|mirgi|stroke|migrain|headache|sar ?dard|brain|dima[a]?gh|paralys|falij|"
        r"دماغ|مرگی|فالج|سر درد|dementia|alzheimer|memory|vertigo|chakkar",
    "eyes": r"\beyes?\b|aa?nkh|vision|nazar|glaucoma|cataract|motia|retina|آنکھ|نظر|موتیا|lasik|squint",
    "ear, nose, throat & lungs": r"sinus|nazl[ae]|zukam|throat|\bgal[ae]\b|\bears?\b|\bkaan|\bnose\b|\bnaak|asthma|"
        r"lung|pneumon|cough|khan?s[ie]|smog|breath|\btb\b|tubercul|نزلہ|زکام|دمہ|کھانسی|سانس|allerg|tonsil",
    "infections & fever": r"dengue|malaria|typhoid|corona|covid|\bflu\b|infection|fever|bukhar|virus|بخار|"
        r"ڈینگی|ٹائیفائیڈ|hepatitis|antibiotic",
    "sexual health": r"sexual|erect|\btiming\b|sperm|mardana|glans|libido|testosteron|premature ej|\bsex\b|"
        r"مردانہ|marital|honeymoon|newlywed|shadi",
    "teeth & mouth": r"dental|teeth|daa?nt|tooth|\bgums?\b|oral|mouth|دانت|منہ",
    "cancer": r"cancer|tumou?r|oncolog|chemo|کینسر|رسولی|lump",
    "medicines": r"tablets?\b|injections?\b|syrup|capsule|\buses\b|side effects?|dosage|\bdrugs?\b|\bmg\b|lotion|"
        r"sachet|pharmac|steroid",
    "home & herbal remedies": r"nuskh|totk|desi ilaj|gharelu|herbal|home remed|hakee?m|hakim|hijama|unani|\btibb|"
        r"qahwa|نسخہ|ٹوٹکے|حجامہ",
    "healthcare & medical education": r"mdcat|mbbs|admissions?\b|lecture|medical students?|conference|symposium|"
        r"healthcare|nursing|class 11|biology|microbiology|career in medical",
}
TOPICS = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
NON_MEDICAL = re.compile(r"trading|forex|challan|politic|cricket|executed|forecast|election|\bnews\b|crypto|"
                         r"punjabi language|viral video|times square|warden|imran khan|nawaz|army|court", re.I)


NEWS_CHANNELS = {"Suno Pakistan", "Lahore Rang", "UrduPoint.com"}  # their medical items are tagged by hand


def topics():
    """dataset/topics.jsonl: {video, title, topics} for every downloaded video."""
    have = {c["video"] for c in read_jsonl(CLIPS)}
    # Videos the keywords left as "general health" were tagged by reading their titles (2026-10-26).
    manual = {r["video"]: r["topics"] for r in read_jsonl(DS / "topics_manual.jsonl")}
    rows = []
    for v in read_jsonl(VIDEOS):
        if v["video"] not in have:
            continue
        text = f"{v.get('title', '')} | {v['channel']}"
        found = [t for t, rx in TOPICS.items() if rx.search(v.get("title", ""))]
        if not found:  # the channel name tells the specialty ("Gynae Solution", "Neuro & Epilepsy Clinic")
            found = [t for t, rx in TOPICS.items() if rx.search(v["channel"])]
        if (NON_MEDICAL.search(text) and not found) or v["channel"] in NEWS_CHANNELS:
            found = ["non-medical"]
        rows.append({"video": v["video"], "title": v.get("title", ""),
                     "topics": manual.get(v["video"]) or found or ["general health"]})
    TOPICS_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


VOICES = DS / "voiceprints"          # <video>.npz: clip ids, TitaNet voiceprints, median pitch (Hz)
SPEAKERS = DS / "speakers.jsonl"     # one row per speaker: channel, hours, suggested gender / role, samples
CLIP_SPEAKERS = DS / "clip_speakers.jsonl"
SPEAKER_REVIEW = DS / "speaker_review.jsonl"
SAME_VOICE = 0.5   # cosine similarity of voiceprints: same speaker (as in count_speakers)
FEMALE_HZ = 165    # median pitch above this: suggested female (adult voices: men ~85-155, women ~165-255 Hz)


def voices(threads=2):
    """Voiceprint + median pitch of every downloaded clip (middle 10 s), per video; resumes. Low priority."""
    import os

    import librosa
    import numpy as np

    import medquill.asr.speakers as spk

    os.nice(10)
    VOICES.mkdir(exist_ok=True)
    by_video = defaultdict(list)
    for c in read_jsonl(CLIPS):
        by_video[c["video"]].append(c)
    todo = [v for v in by_video if not (VOICES / f"{v}.npz").exists()]
    print(f"{len(todo)} videos to do", flush=True)
    model = spk.VoiceprintModel(num_threads=threads)
    for i, v in enumerate(todo, 1):
        ids, embs, f0s = [], [], []
        for c in by_video[v]:
            audio = librosa.load(DS / c["audio"], sr=16000)[0]
            mid = max(0, len(audio) // 2 - 5 * 16000)
            audio = audio[mid:mid + 10 * 16000]
            # yin on the louder 40% of frames (voiced speech): ~20x faster than pyin, within ~5 Hz of it
            f0 = librosa.yin(audio, fmin=60, fmax=400, sr=16000, frame_length=1024)
            rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0][:len(f0)]
            ids.append(c["id"])
            embs.append(model.voiceprint(audio))
            f0s.append(float(np.median(f0[rms >= np.percentile(rms, 60)])) if len(audio) > 2048 else np.nan)
        np.savez(VOICES / f"{v}.npz", ids=np.array(ids), emb=np.array(embs, dtype=np.float16), f0=np.array(f0s))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} videos", flush=True)


def find_speakers():
    """Groups clips into speakers per channel (average-linkage clustering of voiceprints, cosine >= SAME_VOICE),
    names them <channel number>_spk<n> (n = 1 for the most speech), suggests gender from pitch and a role
    (the main voice of a doctor's channel = doctor), and checks that no test speaker's voice is in training."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage

    clips = {c["id"]: c for c in read_jsonl(CLIPS)}
    channels = sorted({c["channel"] for c in clips.values()})
    per_channel = defaultdict(lambda: ([], [], []))
    for f in sorted(VOICES.glob("*.npz")):
        d = np.load(f)
        for cid, e, f0 in zip(d["ids"], d["emb"], d["f0"]):
            if str(cid) in clips:
                ids, embs, f0s = per_channel[clips[str(cid)]["channel"]]
                ids.append(str(cid)), embs.append(e.astype(np.float32)), f0s.append(f0)
    speakers, clip_rows = [], []
    for ch, (ids, embs, f0s) in per_channel.items():
        embs = np.array(embs)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        groups = (fcluster(linkage(embs, "average", metric="cosine"), 1 - SAME_VOICE, "distance")
                  if len(ids) > 1 else np.array([1]))
        seconds = defaultdict(float)
        for cid, g in zip(ids, groups):
            seconds[g] += clips[cid]["seconds"]
        order = sorted(seconds, key=lambda g: -seconds[g])
        doctor_channel = re.search(r"\bdr\b|dr\.|doctor|prof\b|clinic|hospital|health|sehat|medic|gyn|neuro|derma",
                                   ch, re.I) and not excluded(ch)
        for n, g in enumerate(order, 1):
            members = [i for i, x in zip(range(len(ids)), groups) if x == g]
            name = f"ch{channels.index(ch) + 1:03d}_spk{n}"
            pitch = float(np.nanmedian([f0s[i] for i in members])) if members else float("nan")
            longest = sorted(members, key=lambda i: -clips[ids[i]]["seconds"])
            speakers.append({
                "speaker": name, "channel": ch, "split": clips[ids[members[0]]]["split"],
                "hours": round(seconds[g] / 3600, 3), "clips": len(members),
                "videos": len({clips[ids[i]]["video"] for i in members}),
                "pitch_hz": None if np.isnan(pitch) else round(pitch),
                "gender_auto": "unknown" if np.isnan(pitch) else "female" if pitch > FEMALE_HZ else "male",
                "role_auto": "doctor" if n == 1 and doctor_channel else "other",
                "samples": [clips[ids[i]]["audio"] for i in longest[:3]],
                "centroid": embs[members].mean(0).round(4).tolist()})
            clip_rows += [{"id": ids[i], "speaker": name} for i in members]
    # Voice leakage check: a held-out (test) speaker who also speaks in training data.
    big = [s for s in speakers if s["hours"] >= 0.05]
    test = [s for s in big if s["split"] == "test"]
    train = [s for s in big if s["split"] == "train"]
    if test and train:
        cent = lambda rows: np.array([r["centroid"] for r in rows]) / np.linalg.norm(
            [r["centroid"] for r in rows], axis=1, keepdims=True)
        sims = cent(test) @ cent(train).T
        for i, t in enumerate(test):
            j = int(sims[i].argmax())
            t["closest_train"] = {"speaker": train[j]["speaker"], "channel": train[j]["channel"],
                                  "similarity": round(float(sims[i, j]), 3)}
    for s in speakers:
        s.pop("centroid")
    SPEAKERS.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in speakers), encoding="utf-8")
    CLIP_SPEAKERS.write_text("".join(json.dumps(r) + "\n" for r in clip_rows), encoding="utf-8")
    return speakers


REVIEW = DS / "review.jsonl"
# The user's own decisions win over every automatic filter (normalize_labels applies them last).
DECISIONS = {"ok": "ok", "promotion": "promotion (checked by hand)", "irrelevant": "irrelevant (checked by hand)",
             "mismatch": "text does not match audio (checked by hand)"}
# PROMO hits that are certainly channel talk; clips caught only by the other PROMO patterns (appointment,
# contact, call, app, "my name is", "آج کی video"...) are shown for review.
SURE_PROMO = re.compile(r"subscribe|سبسکرائب|bell icon|گھنٹی کا|like|share|channel|چینل|youtube|link|description|"
                        r"ڈسکرپشن|comment|کمنٹ|whatsapp|واٹس|oladoc|marham|healthwire|instacare|discount|offers|"
                        r"podcast|پوڈکاسٹ|instagram|facebook|tiktok|website|ویب|\.pk|\.com", re.I)
MISMATCH_CER = 0.5  # omni-ft alone: ~0.21 CER; far above that the label probably does not fit the audio


def decisions():
    return {r["id"]: r["decision"] for r in read_jsonl(REVIEW)}  # the last decision per clip wins


def review_candidates():
    """Clips whose status the filters are unsure about, with the reason they are shown."""
    clips = {c["id"]: c for c in read_jsonl(CLIPS)}
    omni = {r["id"]: r for r in read_jsonl(OMNI)}
    out = []
    for r in read_jsonl(LABELS):
        why, status = None, r.get("auto", r["status"])
        if status == PROMO_STATUS:
            weak = sorted({m.group(0) for m in PROMO.finditer(r["text"]) if not SURE_PROMO.search(m.group(0))})
            if weak and not SURE_PROMO.search(r["text"]):
                why = "marked promotion because of: " + ", ".join(weak)
        elif status == REPEATED and not SURE_PROMO.search(r["text"]):
            why = "marked as repeated in 3+ videos (ad / intro?)"
        elif status.startswith("length does not fit"):
            why = "rejected: " + status
        elif status == "ok" and omni.get(r["id"], {}).get("cer", 0) > MISMATCH_CER:
            why = f"Gemini and omni-ft disagree ({omni[r['id']]['cer']:.0%} different)"
        if why and r["id"] in clips:
            c = clips[r["id"]]
            out.append({"id": r["id"], "why": why, "t": r["text"], "o": omni.get(r["id"], {}).get("omni", ""),
                        "a": c["audio"], "s": c["seconds"], "ch": c["channel"], "st": r["status"]})
    return out


def review(port=8770):
    """Local page for checking the unsure clips by ear: http://localhost:8770 (Ctrl+C to stop).
    Every click is saved at once to dataset/review.jsonl; labels get the decisions on the next cleanup."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    normalize_labels()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(DS), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/review"):
                return super().do_GET()
            data = json.dumps({"clips": review_candidates(), "done": decisions()}, ensure_ascii=False)
            body = REVIEW_HTML.replace("__DATA__", data.replace("</", "<\\/")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if row.get("decision") in DECISIONS:
                append_jsonl(REVIEW, [{"id": row["id"], "decision": row["decision"]}])
            self.send_response(204)
            self.end_headers()

    print(f"Review page: http://localhost:{port}  (Ctrl+C to stop; decisions are saved as you click)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        normalize_labels()
        print("decisions applied to labels.jsonl")


REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clip review</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--ink2:#6b6b66;--line:#e2e2dc;--en:#1d5fd1;--ok:#1b7f3b;--bad:#b3261e;--warn:#9a5b00}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecece8;--ink2:#a0a09a;--line:#33332f;--en:#7fb0ff;--ok:#5cc47e;--bad:#ff7b72;--warn:#e0a84f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:20px 16px 60px}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--ink2);margin:0 0 14px}
.tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
select,input,button{font:inherit;min-height:40px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
button{cursor:pointer}#count{color:var(--ink2);margin-left:auto}
.clip{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px}
.clip.done{opacity:.6}.meta{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:12px;color:var(--ink2);margin-bottom:4px}
.why{color:var(--warn);font-size:13px;margin-bottom:6px}audio{width:100%;height:36px}
.t{direction:rtl;text-align:right;font-family:"Noto Naskh Arabic","Noto Sans Arabic",serif;font-size:19px;line-height:1.9;unicode-bidi:plaintext}
.t .en{color:var(--en);font-family:system-ui,sans-serif;font-size:15px;unicode-bidi:isolate}
.o{font-size:16px;color:var(--ink2)}.lab{font-size:12px;color:var(--ink2);margin-top:6px}
.btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.btns button.on{color:#fff;border-color:transparent}
.btns button.on[data-d=ok]{background:var(--ok)}.btns button.on:not([data-d=ok]){background:var(--bad)}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:14px}#goto{width:5em;text-align:center}
</style></head><body><main>
<h1>Clip review</h1>
<p class="sub">Clips the automatic filters are unsure about. Listen, then choose. Every click is saved immediately;
your choice overrides the filters. Only clips marked OK are used for training.</p>
<div class="tools"><select id="show"><option value="todo">Not checked yet</option><option value="all">All</option>
<option value="done">Checked</option></select><select id="why"><option value="">All reasons</option></select>
<span id="count"></span></div>
<div id="list"></div>
<div class="pager"><button id="prev">← Previous</button><label>Page <input id="goto" type="number" min="1"
inputmode="numeric" aria-label="Page number"> of <span id="pages"></span></label><button id="next">Next →</button></div>
</main><script>
const {clips:D, done:DONE}=__DATA__, PER=30; let page=0, rows=D;
const CHOICES=[["ok","OK – keep for training"],["promotion","Promotion / ad"],["irrelevant","Irrelevant"],["mismatch","Text doesn't match audio"]];
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const en=s=>esc(s).replace(/[A-Za-z][A-Za-z0-9'.%-]*(?:[ ,]+[A-Za-z0-9][A-Za-z0-9'.%-]*)*/g,m=>`<span class="en">${m}</span>`);
const kind=w=>w.split(/[:(]/)[0].trim();
const sel=document.getElementById('why');
[...new Set(D.map(r=>kind(r.why)))].forEach(k=>sel.add(new Option(`${k} (${D.filter(r=>kind(r.why)==k).length})`,k)));
function filter(){const s=document.getElementById('show').value, k=sel.value;
 rows=D.filter(r=>(!k||kind(r.why)==k)&&(s=='all'||(s=='done')==(r.id in DONE))); page=0; render();}
function render(){const n=Math.max(1,Math.ceil(rows.length/PER)); page=Math.min(page,n-1);
 document.getElementById('count').textContent=`${Object.keys(DONE).filter(id=>D.some(r=>r.id==id)).length} of ${D.length} checked`;
 document.getElementById('goto').value=page+1; document.getElementById('goto').max=n; document.getElementById('pages').textContent=n;
 document.getElementById('list').innerHTML=rows.slice(page*PER,page*PER+PER).map(r=>`<div class="clip${r.id in DONE?' done':''}" id="c-${esc(r.id)}">
 <div class="meta"><span>${esc(r.id)}</span><span>${r.s.toFixed(1)} s</span><span>${esc(r.ch)}</span></div>
 <div class="why">${esc(r.why)}</div><audio controls preload="none" src="${esc(r.a)}"></audio>
 <div class="lab">Gemini label</div><div class="t">${en(r.t)||'<i>empty</i>'}</div>
 ${r.o?`<div class="lab">omni-ft heard</div><div class="t o">${en(r.o)}</div>`:''}
 <div class="btns">${CHOICES.map(([d,l])=>`<button data-id="${esc(r.id)}" data-d="${d}" class="${DONE[r.id]==d?'on':''}">${l}</button>`).join('')}</div></div>`).join('')
 || '<p class="sub">Nothing here.</p>';}
document.getElementById('list').onclick=async e=>{const b=e.target.closest('button[data-d]'); if(!b)return;
 const id=b.dataset.id, d=b.dataset.d;
 const res=await fetch('/decide',{method:'POST',body:JSON.stringify({id,decision:d})}).catch(()=>null);
 if(!res||!res.ok){alert('Not saved: is the review program still running in the terminal?');return}
 DONE[id]=d; const card=document.getElementById('c-'+id); card.classList.add('done');
 card.querySelectorAll('button[data-d]').forEach(x=>x.classList.toggle('on',x.dataset.d==d));
 document.getElementById('count').textContent=`${Object.keys(DONE).filter(i=>D.some(r=>r.id==i)).length} of ${D.length} checked`;};
document.getElementById('show').onchange=filter; sel.onchange=filter;
document.getElementById('goto').onchange=e=>{const n=Math.ceil(rows.length/PER), p=parseInt(e.target.value,10);
 if(p>=1){page=Math.min(p,n)-1;render();scrollTo(0,0)}else render();};
document.getElementById('prev').onclick=()=>{if(page>0){page--;render();scrollTo(0,0)}};
document.getElementById('next').onclick=()=>{if((page+1)*PER<rows.length){page++;render();scrollTo(0,0)}};
filter();
</script></body></html>
"""


def summary():
    clips = read_jsonl(CLIPS)
    labels = {r["id"]: r for r in read_jsonl(LABELS)}
    per = defaultdict(lambda: {"clips": 0, "hours": 0.0, "labelled": 0.0, "accepted": 0.0, "split": "train",
                               "videos": set()})
    for c in clips:
        p = per[c["channel"]]
        p["clips"] += 1
        p["hours"] += c["seconds"] / 3600
        p["split"] = c["split"]
        p["videos"].add(c["video"])
        lab = labels.get(c["id"])
        if lab:
            p["labelled"] += c["seconds"] / 3600
            p["accepted"] += c["seconds"] / 3600 if lab["status"] == "ok" else 0
    return clips, labels, per


def stats():
    clips, labels, per = summary()
    print(f"{'channel':40s} {'split':5s} {'videos':>6s} {'clips':>6s} {'hours':>6s} {'labelled':>8s} {'accepted':>8s}")
    for ch, p in sorted(per.items(), key=lambda x: -x[1]["hours"]):
        print(f"{ch[:40]:40s} {p['split']:5s} {len(p['videos']):6d} {p['clips']:6d} {p['hours']:6.1f} "
              f"{p['labelled']:8.1f} {p['accepted']:8.1f}")
    for split in ("train", "test"):
        ps = [p for p in per.values() if p["split"] == split]
        print(f"{'TOTAL ' + split:46s} {sum(len(p['videos']) for p in ps):6d} {sum(p['clips'] for p in ps):6d} "
              f"{sum(p['hours'] for p in ps):6.1f} {sum(p['labelled'] for p in ps):8.1f} {sum(p['accepted'] for p in ps):8.1f}")
    size = sum(f.stat().st_size for f in (DS / "clips").rglob("*.ogg")) if (DS / "clips").exists() else 0
    print(f"audio on disk: {size / 1e9:.2f} GB")


def status_html():
    """The progress page's top box: are the jobs running, and how did today's Gemini requests go."""
    from datetime import datetime, timedelta
    from html import escape

    running = lambda pattern: subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
    now = datetime.now()
    day_start = now.replace(hour=12, minute=0, second=0, microsecond=0)  # Gemini's day: 12:00 PKT
    if now < day_start:
        day_start -= timedelta(days=1)
    attempts = [line.split("\t") for line in ATTEMPTS.read_text(encoding="utf-8").splitlines()] if ATTEMPTS.exists() else []
    today = [a for a in attempts if datetime.strptime(a[0], "%Y-%m-%d %H:%M") >= day_start]
    ok = sum(a[1] == "ok" for a in today)
    dot = lambda on: '<b class="ok">● running</b>' if on else '<b class="bad">● stopped</b>'
    last = ", ".join(f"{a[0][11:]} {a[1]}" for a in attempts[-6:]) or "none yet"
    return (f'<div class="status"><div>Page made {now:%d %b %H:%M}</div>'
            f'<div>Download: {dot(running("[m]edquill.dataset.youtube download"))}</div>'
            f'<div>Labelling: {dot(running("[r]un_dataset.sh loop"))} · today {ok} of 20 batches done '
            f'(~{ok * 250} clips; the limit resets at 12:00)</div>'
            f'<div class="sub">Last Gemini requests: {escape(last)}</div>'
            '<div class="sub">If something says stopped: run ./progress.sh again (it starts the jobs).</div></div>')


def view():
    """data_yt/dataset/index.html: open it in Firefox (or VS Code Live Preview)."""
    clips, labels, per = summary()
    data = [{"id": c["id"], "a": c["audio"], "s": c["seconds"], "ch": c["channel"], "sp": c["split"],
             "t": labels.get(c["id"], {}).get("text", ""), "st": labels.get(c["id"], {}).get("status", "not labelled")}
            for c in clips]
    channels = [{"ch": ch, "split": p["split"], "videos": len(p["videos"]), "clips": p["clips"], "hours": round(p["hours"], 2),
                 "labelled": round(p["labelled"], 2), "accepted": round(p["accepted"], 2)}
                for ch, p in sorted(per.items(), key=lambda x: -x[1]["hours"])]
    html = VIEW_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")) \
                    .replace("__CHANNELS__", json.dumps(channels, ensure_ascii=False).replace("</", "<\\/")) \
                    .replace("__STATUS__", status_html())
    (DS / "index.html").write_text(html, encoding="utf-8")
    print(f"open {DS / 'index.html'}  (Firefox: firefox {DS / 'index.html'})")


VIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>YouTube speech dataset</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--ink2:#6b6b66;--line:#e2e2dc;--en:#1d5fd1;--ok:#1b7f3b;--bad:#b3261e;--test:#7a4bd1}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecece8;--ink2:#a0a09a;--line:#33332f;--en:#7fb0ff;--ok:#5cc47e;--bad:#ff7b72;--test:#b59bff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--ink2);margin:0 0 18px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}.card b{display:block;font-size:24px}.card span{color:var(--ink2);font-size:13px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-bottom:18px;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:500}
.tools{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}select,input{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);min-height:40px}
input{flex:1;min-width:180px}.clip{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:8px}
.meta{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:12px;color:var(--ink2);margin-bottom:6px}.tag{padding:1px 8px;border-radius:99px;border:1px solid currentColor}
.ok{color:var(--ok)}.bad{color:var(--bad)}.testc{color:var(--test)}audio{width:100%;height:36px}
.t{direction:rtl;text-align:right;font-family:"Noto Naskh Arabic","Noto Sans Arabic",serif;font-size:19px;line-height:1.9;margin-top:4px;unicode-bidi:plaintext}
.t .en{color:var(--en);font-family:system-ui,sans-serif;font-size:15px;unicode-bidi:isolate}.none{color:var(--ink2);font-style:italic;font-size:14px;direction:ltr;text-align:left}
#goto{font:inherit;width:5em;min-height:40px;padding:4px 8px;text-align:center;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:14px}button{font:inherit;min-height:40px;padding:6px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.status{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:12px;display:grid;gap:2px}
.status .sub{margin:0;font-size:13px}
@media (max-width:600px){th:nth-child(3),td:nth-child(3),th:nth-child(4),td:nth-child(4){display:none}}
</style></head><body><main>
<h1>YouTube speech dataset</h1><p class="sub">Real Pakistani medical speech. Clips cut at pauses; transcripts by Gemini (teacher). Test channels are never used for training.</p>
__STATUS__
<div class="cards" id="cards"></div>
<table><thead><tr><th>Channel</th><th>Split</th><th>Videos</th><th>Clips</th><th>Hours</th><th>Labelled h</th><th>Accepted h</th></tr></thead><tbody id="chs"></tbody></table>
<div class="tools"><select id="fch"><option value="">All channels</option></select>
<select id="fst"><option value="">Any status</option><option>ok</option><option value="rej">rejected</option><option>not labelled</option></select>
<input id="q" placeholder="Search transcripts…"></div>
<p class="sub" id="count"></p><div id="list"></div>
<div class="pager"><button id="prev">← Previous</button><label>Page <input id="goto" type="number" min="1" inputmode="numeric" aria-label="Page number"> of <span id="pages"></span></label><button id="next">Next →</button></div>
</main><script>
const D=__DATA__, C=__CHANNELS__, PER=50; let page=0, rows=D;
const h=x=>x.toFixed(1), esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const sum=(a,k)=>a.reduce((n,x)=>n+x[k],0);
const card=(v,l)=>`<div class="card"><b>${v}</b><span>${l}</span></div>`;
const tr=C.filter(c=>c.split=='train'), te=C.filter(c=>c.split=='test');
document.getElementById('cards').innerHTML=card(h(sum(C,'hours'))+' h','speech collected')+card(D.length.toLocaleString(),'clips')+
 card(h(sum(C,'accepted'))+' h','labelled and accepted')+card(h(sum(tr,'accepted'))+' h','for training')+card(h(sum(te,'hours'))+' h','test (held out)')+card(C.length,'channels');
document.getElementById('chs').innerHTML=C.map(c=>`<tr><td>${esc(c.ch)}</td><td class="${c.split=='test'?'testc':''}">${c.split}</td><td>${c.videos}</td><td>${c.clips}</td><td>${h(c.hours)}</td><td>${h(c.labelled)}</td><td>${h(c.accepted)}</td></tr>`).join('');
const fch=document.getElementById('fch'); C.forEach(c=>fch.add(new Option(c.ch,c.ch)));
const text=t=>t?esc(t).replace(/[A-Za-z0-9][A-Za-z0-9'.\\-]*(?:\\s+[A-Za-z0-9][A-Za-z0-9'.\\-]*)*/g,m=>`<span class="en" dir="ltr">${m}</span>`):'<span class="none">not labelled yet</span>';
function render(){const n=Math.max(1,Math.ceil(rows.length/PER)); page=Math.min(page,n-1);
 document.getElementById('count').textContent=`${rows.length.toLocaleString()} clips · ${h(sum(rows,'s')/3600)} h`;
 document.getElementById('goto').value=page+1; document.getElementById('goto').max=n; document.getElementById('pages').textContent=n;
 document.getElementById('list').innerHTML=rows.slice(page*PER,page*PER+PER).map(r=>`<div class="clip"><div class="meta"><span>${esc(r.id)}</span><span>${r.s.toFixed(1)} s</span><span>${esc(r.ch)}</span>
 ${r.sp=='test'?'<span class="tag testc">test</span>':''}<span class="tag ${r.st=='ok'?'ok':r.st=='not labelled'?'':'bad'}">${esc(r.st)}</span></div>
 <audio controls preload="none" src="${r.a}"></audio><div class="t" dir="rtl">${text(r.t)}</div></div>`).join('');}
function filter(){const ch=fch.value, st=document.getElementById('fst').value, q=document.getElementById('q').value.trim().toLowerCase();
 rows=D.filter(r=>(!ch||r.ch==ch)&&(!st||(st=='rej'?(r.st!='ok'&&r.st!='not labelled'):r.st==st))&&(!q||r.t.toLowerCase().includes(q))); page=0; render();}
['fch','fst'].forEach(id=>document.getElementById(id).onchange=filter); document.getElementById('q').oninput=filter;
document.getElementById('goto').onchange=e=>{const n=Math.ceil(rows.length/PER), p=parseInt(e.target.value,10);
 if(p>=1){page=Math.min(p,n)-1;render();scrollTo(0,0)}else render();};
document.getElementById('prev').onclick=()=>{if(page>0){page--;render();scrollTo(0,0)}};
document.getElementById('next').onclick=()=>{if((page+1)*PER<rows.length){page++;render();scrollTo(0,0)}};
render();
</script></body></html>
"""


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "search":
        search()
        search(more_queries(), per_query=30)
    elif step == "sample":
        sample()
    elif step == "consult":
        consult()
    elif step == "consult_find":  # 2026-11-20: new consultation search + two-voice check, nothing added yet
        consult(add=False, new_search=True)
    elif step == "consult_add":  # consult_add <video id> ...: reviewed consultations -> videos.jsonl (downloaded first)
        consult_add(sys.argv[2:])
    elif step == "collect":
        collect()
    elif step == "download":
        download(float(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif step == "keywait":  # label.sh: seconds until a Gemini key is free again (0 = now)
        print(key_wait())
    elif step == "label":
        size = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else None
        label(batch=size, retry_blocked="--blocked" in sys.argv, one="--one" in sys.argv)
    elif step == "agree":
        agree()
    elif step == "review":
        review()
    elif step == "topics":
        topics()
    elif step == "terms":
        find_term_videos()
    elif step == "voices":
        voices()
    elif step == "speakers":
        find_speakers()
    elif step == "stats":
        stats()
    elif step == "view":
        view()
    else:
        sys.exit(__doc__)
