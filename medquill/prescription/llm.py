"""Consultation transcript -> draft prescription with a small local LLM (llama.cpp, CPU, offline).

Why: the keyword rules in medquill/prescription/rules.py miss real speech (Urdu-script or misspelled medicine
names, a dose the doctor corrects, advice phrased in many ways). A small instruction-tuned model
reads the whole conversation and fills the same sections. Everything stays on the laptop.

Safety: the model answers in a fixed JSON format (enforced by llama.cpp's JSON-schema grammar),
and every item must name the transcript line it comes from. Items pointing at a line that does
not exist, or prescriptions pointing at a Patient's line, are dropped. Medicine names are tidied
with the term lists of medquill/dataset/medical_sentences.py (پیناڈول -> Panadol). The transcript is never changed,
and the doctor reviews every item before saving.

    llm = LocalLLM("models/llm/Qwen3.5-2B-Q4_K_M.gguf")   # starts llama-server (~2-5 s)
    extract(lines, llm)                                     # same shape as prescription.extract()
"""

import difflib
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import medquill.prescription.rules as prescription
from medquill.dataset.medical_sentences import BRANDS, DISEASES, MEDICINES, PK_TESTS, TESTS
from medquill.paths import MODELS

LLM_DIR = MODELS / "llm"

SYSTEM = """You turn a doctor-patient consultation (Pakistan) into a draft prescription.
The transcript comes from speech recognition: Urdu in Urdu script mixed with English words, no
punctuation, many spelling mistakes. Medicine and test names may be written in Urdu script or
misspelled; write them in their correct English spelling. Lines are numbered and labelled
Doctor or Patient. Names recognised from a medical word list are shown after a line in ⟨ ⟩;
trust them for spelling, but still decide from the words whether the Doctor prescribes it.

Rules:
- Only use what is said in THIS transcript. Never add anything that is not said.
- medicines: only medicines the Doctor tells the patient to take or keep taking. If the Doctor
  says not to take a medicine, leave it out. If the Doctor corrects a dose, use the new dose.
  dose = strength as said; how = when, how often and how long, as said. Empty string if not said.
- A question from the Doctor is not advice.
- findings, diagnoses, diet, lifestyle, followup, advice: short English phrases.
  findings = what the Doctor observed or measured. followup = when to come back or whom to see.
- vitals: only numbers that are said; otherwise leave the field out.
- Every item is an array that starts with the number of the line it comes from:
  medicines [line, name, dose, how]; tests [line, name]; the others [line, text].
- Keep every list short; an empty list is fine."""

# Compact answer: every item is a short array [line, ...] instead of an object with named keys, so
# the model writes about half as many tokens (the answer length decides the time on a CPU).
# Lists and strings are capped: a small model sometimes repeats itself until it runs out of tokens.
# Complaints and the patient's own medicine requests are left to the rules (medquill/prescription/rules.py): in
# medquill/evaluation/benchmark_rx.py the model invented complaints and the rules were better at both. Not asking for
# them also saves time.
FIELDS = {"findings": ["text"], "diagnoses": ["text"], "medicines": ["name", "dose", "how"],
          "tests": ["name"], "diet": ["text"], "lifestyle": ["text"], "followup": ["text"], "advice": ["text"]}
_str = {"type": "string", "maxLength": 80}


def _rows(n):
    return {"type": "array", "maxItems": 8, "items": {"type": "array", "prefixItems": [{"type": "integer", "minimum": 1}] + [_str] * n,
                                                      "minItems": n + 1, "maxItems": n + 1}}


SCHEMA = {
    "type": "object",
    "properties": {**{k: _rows(len(f)) for k, f in FIELDS.items()},
                   "vitals": {"type": "object", "properties": {k: {"type": "string", "maxLength": 20}
                                                               for k in ["bp", "pulse", "temp", "rr", "height", "weight"]},
                              "additionalProperties": False}},
    "required": [*FIELDS, "vitals"],
    "additionalProperties": False,
}


def find_server_binary():
    found = sorted(LLM_DIR.glob("llama.cpp/*/llama-server"))
    if not found:
        raise FileNotFoundError(f"llama-server not found under {LLM_DIR / 'llama.cpp'}")
    return found[-1]


def _die_with_parent():
    """Linux: the model server stops when the program that started it stops, even if that one is
    killed (otherwise an orphaned llama-server keeps several GB of memory). Linux ties this to the
    starting *thread*, so it is only used when started from the main thread (see LocalLLM._start)."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalLLM:
    """A llama-server process for one GGUF model, used through its OpenAI-style chat endpoint."""

    def __init__(self, model_path, threads=None, ctx=8192):
        self.model_path = Path(model_path)
        self.name = self.model_path.stem
        self.threads = threads or max(1, (os.cpu_count() or 4) // 2)  # physical cores: hyper-threads slow it down
        self.ctx = ctx
        self.log_path = LLM_DIR / "llama-server.log"
        self._lock = threading.Lock()
        self._start()

    def _start(self):
        self.port = _free_port()
        cmd = [str(find_server_binary()), "-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(self.port),
               "-c", str(self.ctx), "-t", str(self.threads), "-tb", str(os.cpu_count() or self.threads),
               "--reasoning", "off", "--no-webui", "-np", "1"]
        main = threading.current_thread() is threading.main_thread()
        # The log goes to a file: an unread pipe fills up and then blocks the model server.
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                         preexec_fn=_die_with_parent if main else None)
        self._wait_ready()

    def ensure_running(self):
        """Start the model server again if it has stopped (crash, killed, out of memory)."""
        with self._lock:
            if self.proc.poll() is not None:
                self._start()

    def _wait_ready(self, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-2000:] if self.log_path.exists() else ""
                raise RuntimeError(f"llama-server exited: {tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not start")

    def chat_json(self, system, user, schema, max_tokens=1200):
        self.ensure_running()
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object", "schema": schema},
        }
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.load(r)
        self.last_usage = out.get("usage", {})
        self.last_timings = out.get("timings", {})
        return json.loads(out["choices"][0]["message"]["content"])

    def memory_mb(self):
        try:
            for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
        except OSError:
            pass
        return None

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# ---------------------------------------------------------------- tidy names with the term lists
def _canon(terms):
    """lower-case spelling (English or Urdu script) -> English term."""
    out = {}
    for en, ur in terms:
        if re.search("[a-z]", en):
            out[en.lower()] = en
            out[ur] = en
    return out


MED_NAMES = _canon(MEDICINES + BRANDS)
TEST_NAMES = _canon(TESTS + PK_TESTS)
DISEASE_NAMES = _canon(DISEASES)


def _tidy(name, table):
    """Closest known spelling, if close enough; otherwise the model's own spelling."""
    key = " ".join(name.lower().split())
    if key in table:
        return prescription._display(table[key])
    match = difflib.get_close_matches(key, list(table), n=1, cutoff=0.8)
    return prescription._display(table[match[0]]) if match else name.strip()


# ---------------------------------------------------------------- extraction
def known_terms(text):
    """Medicine / test names recognised in a line (Urdu-script spellings, misspellings), as hints for
    the model: {English name: "medicine" | "test"}."""
    found = {}
    for spellings, kind in [(prescription.MED_SPELLINGS, "medicine"), (prescription.TEST_SPELLINGS, "test")]:
        for _, _, en in prescription.find_terms(text, spellings):
            found.setdefault(en, kind)
    return found


def _transcript(lines):
    out = []
    for i, l in enumerate(lines):
        text = " ".join(l.get("text", "").split())
        terms = known_terms(text)
        hint = f"   ⟨{', '.join(f'{prescription._display(en)} = {kind}' for en, kind in terms.items())}⟩" if terms else ""
        out.append(f"[{i + 1}] {l.get('role') or 'Doctor'}: {text}{hint}")
    return "\n".join(out)


def extract(lines, llm):
    """Same output shape as prescription.extract(lines)."""
    lines = [l for l in lines if l.get("text", "").strip()]
    if not lines:
        return prescription.extract([])
    raw = llm.chat_json(SYSTEM, "Transcript:\n" + _transcript(lines), SCHEMA)
    raw = {k: ([dict(zip(["line", *FIELDS[k]], row)) for row in v if isinstance(row, list)] if k in FIELDS else v)
           for k, v in raw.items()}
    labelled = any(l.get("role") in ("Doctor", "Patient") for l in lines)

    def ok(item, doctor_only):
        n = item.get("line")
        if not isinstance(n, int) or not 1 <= n <= len(lines):
            return False  # points at a line that does not exist: invented
        return not doctor_only or not labelled or lines[n - 1].get("role") == "Doctor"

    def texts(key, doctor_only=True):
        seen, out = set(), []
        for it in raw.get(key, []):
            t = " ".join(str(it.get("text", "")).split())
            if t and t.lower() not in seen and ok(it, doctor_only):
                seen.add(t.lower())
                out.append({"name": t, "detail": ""})
        return out

    medicines, seen = [], set()
    for m in raw.get("medicines", []):
        name = _tidy(str(m.get("name", "")), MED_NAMES)
        if name and name.lower() not in seen and ok(m, True):
            seen.add(name.lower())
            detail = " · ".join(x for x in [str(m.get("dose", "")).strip(), str(m.get("how", "")).strip()] if x)
            medicines.append({"name": name, "detail": detail})
    tests = []
    for t in raw.get("tests", []):
        name = _tidy(str(t.get("name", "")), TEST_NAMES)
        if name and name.lower() not in {x["name"].lower() for x in tests} and ok(t, True):
            tests.append({"name": name, "detail": ""})
    diagnoses = [{"name": _tidy(d["name"], DISEASE_NAMES).lower(), "detail": ""} for d in texts("diagnoses")]
    vitals = {k: str(v).strip() for k, v in (raw.get("vitals") or {}).items() if str(v).strip()}

    return {
        "complaints": [],  # from the rules: see FIELDS
        "findings": texts("findings"),
        "diagnoses": diagnoses,
        "medicines": medicines,
        "tests": tests,
        "diet": texts("diet"),
        "lifestyle": texts("lifestyle"),
        "followup": texts("followup"),
        "advice": texts("advice"),
        "suggestions": [],  # from the rules: see FIELDS
        "vitals": vitals,
    }


# ---------------------------------------------------------------- rules + LLM together
def combine(rules_out, llm_out):
    """The best of both (medquill/evaluation/benchmark_rx.py): the rules decide which medicines go on the prescription
    (they handle "X مت لیں" and doctor-only lines reliably) and the LLM fills in a medicine's missing
    details; complaints come from the rules; in the other sections the LLM adds what the rules missed.
    Results: see medquill/evaluation/benchmark_rx.py and docs/PROJECT_DOCUMENTATION.md."""
    out = {"vitals": {**llm_out.get("vitals", {}), **rules_out.get("vitals", {})}}
    out["complaints"] = rules_out.get("complaints", [])  # the model invented complaints; the rules did better
    for key in ["findings", "diagnoses", "tests", "diet", "lifestyle", "followup", "advice"]:
        items = list(rules_out.get(key, []))
        names = [i["name"].lower() for i in items]
        for i in llm_out.get(key, []):
            n = i["name"].lower()
            # Same advice in the other language ("روزانہ walk کریں" / "walk daily"): shared English word.
            words = set(re.findall(r"[a-z]{4,}", n))
            if not any(n in x or x in n or words & set(re.findall(r"[a-z]{4,}", x)) for x in names):
                items.append(i)
                names.append(n)
        out[key] = items
    llm_meds = {m["name"].lower(): m for m in llm_out.get("medicines", [])}
    out["medicines"] = [{"name": m["name"], "detail": m["detail"] or llm_meds.get(m["name"].lower(), {}).get("detail", "")}
                        for m in rules_out.get("medicines", [])]
    out["suggestions"] = rules_out.get("suggestions", [])
    return out


# ---------------------------------------------------------------- label the doctor's own sentences
# Faster and safer than letting the model write the prescription: the model only puts a label on
# each of the doctor's sentences (about 4 tokens each), and the prescription shows the doctor's own
# sentence, so the model cannot invent text. The rules still find medicines, doses, tests and
# complaints. medquill/app/server.py labels each sentence while the consultation is still going on, so
# almost nothing is left to do when it ends.
LABELS = ["medicine", "test", "finding", "diet", "lifestyle", "followup", "advice", "question", "other"]
# "advice" (any other instruction) is still a label the model can choose, but its sentences are not
# added: in medquill/evaluation/benchmark_rx.py it was the label behind most wrong additions (4B: precision 0.63 -> 0.78
# without it; held-out F1 2B 0.83 -> 0.84, 4B 0.75 -> 0.83).
SECTION_LABELS = {"finding": "findings", "diet": "diet", "lifestyle": "lifestyle", "followup": "followup"}

LABEL_SYSTEM = """You label the sentences a doctor says during a consultation in Pakistan. The text comes
from speech recognition: Urdu in Urdu script mixed with English words, no punctuation, spelling
mistakes. Give each numbered sentence exactly one label:
- medicine: take, stop or change a medicine
- test: have a test, scan or investigation done
- finding: what the doctor found or measured (blood pressure is high, the throat is infected)
- diet: what to eat or drink, or not eat or drink
- lifestyle: exercise, rest, sleep, smoking, weight, work and other daily habits
- followup: when to come back, bring reports, see a specialist, or go to emergency
- advice: any other instruction to the patient
- question: the doctor asks something
- other: greetings, explanations, small talk, anything else
Answer with one label per sentence, in order."""

_label_cache = {}  # (model, sentence) -> label
_label_lock = threading.Lock()  # one model call at a time: it uses all CPU cores


def label_sentences(sentences, llm, context="", batch=10):
    """Label for each sentence (cached, so sentences labelled during the consultation are free)."""
    with _label_lock:
        todo = [s for s in dict.fromkeys(sentences) if (llm.name, s) not in _label_cache]
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            n = len(part)
            schema = {"type": "object", "properties": {"labels": {"type": "array", "items": {"enum": LABELS},
                                                                   "minItems": n, "maxItems": n}},
                      "required": ["labels"], "additionalProperties": False}
            user = (f"Said just before: {context}\n" if context and i == 0 else "") + "Sentences:\n" + \
                "\n".join(f"[{k + 1}] {s}" for k, s in enumerate(part))
            try:
                labels = llm.chat_json(LABEL_SYSTEM, user, schema, max_tokens=8 * n + 30)["labels"]
            except Exception:
                labels = ["other"] * n  # never block the prescription: the rules' draft still stands
            for s, lab in zip(part, labels):
                _label_cache[(llm.name, s)] = lab if lab in LABELS else "other"
        return [_label_cache[(llm.name, s)] for s in sentences]


def add_labelled(rules_out, labelled, veto=False):
    """Rules draft + the doctor's sentences the model labelled as finding/diet/lifestyle/followup/advice
    that the rules did not place. veto=True also removes a rules item the model calls a question."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in rules_out.items()}
    out.setdefault("advice", [])
    placed = {i["name"] for k in SECTION_LABELS.values() for i in out.get(k, [])}
    for sentence, label in labelled:
        if veto and label == "question" and sentence in placed:
            for k in SECTION_LABELS.values():
                out[k] = [i for i in out.get(k, []) if i["name"] != sentence]
            continue
        section = SECTION_LABELS.get(label)
        if section and sentence not in placed and len(sentence.split()) >= 2:
            out[section].append({"name": sentence, "detail": ""})
            placed.add(sentence)
    return out
