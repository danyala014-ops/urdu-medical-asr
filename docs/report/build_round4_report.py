"""Build docs/report/Urdu_Medical_ASR_Round4_Report.pdf (Round 4 results + Doctor/Patient voice labels).

    .venv-linux/bin/python docs/report/build_round4_report.py

All numbers are copied from medquill/evaluation/benchmark.py results, the Round 4 Kaggle log and the speaker-model
tests (see docs/PROJECT_DOCUMENTATION.md sections 8 and 9a). Charts are drawn as SVG, the page with
WeasyPrint (HTML -> PDF).
"""

import html
from pathlib import Path

from weasyprint import HTML

OUT = Path(__file__).parent / "Urdu_Medical_ASR_Round4_Report.pdf"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GREY, LIGHT_BLUE, BLUE = "#a9a79f", "#86b6ef", "#2a78d6"


def bar_path(x, y, w, h, r=4):
    """Bar with rounded data-end (top), square at the baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def grouped_bars(groups, series, values, ymax, ystep, width=680, height=250, unit="%", title=""):
    """Vertical grouped bars. values[g][s]; None = not measured."""
    left, right, top, bottom = 36, 10, 30, 46
    pw, ph = width - left - right, height - top - bottom
    gw = pw / len(groups)
    bw = min(34, gw * 0.75 / len(series))
    gap = 2
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif">']
    # legend (top-left)
    lx = left
    for name, color in series:
        out.append(f'<rect x="{lx}" y="6" width="10" height="10" rx="2" fill="{color}"/>'
                   f'<text x="{lx + 14}" y="15" font-size="10" fill="{INK2}">{html.escape(name)}</text>')
        lx += 22 + 6.2 * len(name)
    for v in range(0, ymax + 1, ystep):
        y = top + ph - ph * v / ymax
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
                   f'<text x="{left - 6}" y="{y + 3:.1f}" font-size="9" text-anchor="end" fill="{INK2}">{v}</text>')
    for gi, gname in enumerate(groups):
        x0 = left + gi * gw + (gw - len(series) * (bw + gap)) / 2
        for si, (_, color) in enumerate(series):
            v = values[gi][si]
            x = x0 + si * (bw + gap)
            if v is None:
                out.append(f'<text x="{x + bw / 2:.1f}" y="{top + ph - 4}" font-size="8" text-anchor="middle" fill="{INK2}">n/a</text>')
                continue
            h = ph * v / ymax
            out.append(f'<path d="{bar_path(x, top + ph - h, bw, h)}" fill="{color}"/>'
                       f'<text x="{x + bw / 2:.1f}" y="{top + ph - h - 4:.1f}" font-size="9" text-anchor="middle" '
                       f'fill="{INK}">{v:g}{unit}</text>')
        for li, line in enumerate(gname.split("\n")):
            out.append(f'<text x="{left + gi * gw + gw / 2:.1f}" y="{top + ph + 15 + li * 12}" font-size="9.5" '
                       f'text-anchor="middle" fill="{INK2}">{html.escape(line)}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{top + ph}" y2="{top + ph}" stroke="{INK2}" stroke-width="1"/>')
    if title:
        out.append(f'<text x="{width - right}" y="15" font-size="9" text-anchor="end" fill="{INK2}">{html.escape(title)}</text>')
    out.append("</svg>")
    return "".join(out)


def hbars(rows, xmax, width=680, height=150, unit="%"):
    """Horizontal single-series bars: rows = [(label, value, color, note)]."""
    left, right, top = 190, 60, 8
    rh = (height - top - 18) / len(rows)
    bh = min(20, rh * 0.62)
    pw = width - left - right
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif">']
    for v in range(0, xmax + 1, 20):
        x = left + pw * v / xmax
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height - 18}" stroke="{GRID}"/>'
                   f'<text x="{x:.1f}" y="{height - 5}" font-size="9" text-anchor="middle" fill="{INK2}">{v}</text>')
    for i, (label, v, color, note) in enumerate(rows):
        y = top + i * rh + (rh - bh) / 2
        w = pw * v / xmax
        r = min(4, bh / 2)
        out.append(f'<path d="M{left},{y:.1f} H{left + w - r:.1f} Q{left + w:.1f},{y:.1f} {left + w:.1f},{y + r:.1f} '
                   f'V{y + bh - r:.1f} Q{left + w:.1f},{y + bh:.1f} {left + w - r:.1f},{y + bh:.1f} H{left} Z" fill="{color}"/>'
                   f'<text x="{left - 8}" y="{y + bh / 2 + 3.5:.1f}" font-size="10" text-anchor="end" fill="{INK}">{html.escape(label)}</text>'
                   f'<text x="{left - 8}" y="{y + bh / 2 + 14:.1f}" font-size="8" text-anchor="end" fill="{INK2}">{html.escape(note)}</text>'
                   f'<text x="{left + w + 5:.1f}" y="{y + bh / 2 + 3.5:.1f}" font-size="10" fill="{INK}">{v:g}{unit}</text>')
    out.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{height - 18}" stroke="{INK2}"/></svg>')
    return "".join(out)


fig_wer = grouped_bars(
    ["Own voice, set 1\n(15 medical sentences)", "Own voice, set 2\n(13 newer sentences)",
     "Everyday Urdu + English\n(30 UrduSpeech clips)", "Formal pure Urdu\n(30 FLEURS clips)"],
    [("Stock model + Urdu rules", GREY), ("Round 3", LIGHT_BLUE), ("Round 4", BLUE)],
    [[24.6, 8.8, 9.4], [31.4, 13.5, 10.3], [58.0, 38.7, 35.8], [34.6, 35.7, 35.1]],
    ymax=60, ystep=10, height=245)

fig_terms = grouped_bars(
    ["Trained medical terms\n(150 sentences)", "Terms never trained on\n(28 terms, 100 sentences)"],
    [("Stock model", GREY), ("Round 4", BLUE)],
    [[0, 89], [5, 16]], ymax=100, ystep=20, width=330, height=215)

fig_eng = grouped_bars(
    ["Real English medical speech\n(150 clips, many speakers)"],
    [("Stock model", GREY), ("Round 4", BLUE)],
    [[39.3, 23.7]], ymax=50, ystep=10, width=330, height=215)

fig_spk = hbars([
    ("NVIDIA TitaNet-Small (chosen)", 91.1, BLUE, "39 MB · 70 ms per sentence"),
    ("3D-Speaker CAM++", 80.0, GREY, "27 MB · 70 ms"),
    ("WeSpeaker ResNet34", 57.8, GREY, "26 MB · 166 ms"),
    ("3D-Speaker ERes2Net", 44.4, GREY, "38 MB · 239 ms"),
], xmax=100, height=160)

CSS = """
@page { size: A4; margin: 15mm 16mm 16mm;
  @bottom-center { content: "Urdu Medical ASR - Round 4 report - page " counter(page) " of " counter(pages);
                   font-family: 'DejaVu Sans', sans-serif; font-size: 7.5pt; color: #888; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 8.8pt; line-height: 1.42; color: #1b1b1b; }
h1 { font-size: 19pt; line-height: 1.15; margin: 0 0 4px; }
.sub { color: #52514e; font-size: 9pt; margin: 0 0 10px; }
.sub a { color: #2a78d6; text-decoration: none; }
h2 { font-size: 12pt; margin: 13px 0 5px; padding-bottom: 3px; border-bottom: 1px solid #ddd; }
p { margin: 4px 0; }
.tiles { display: flex; gap: 8px; margin: 6px 0 4px; }
.tile { flex: 1; border: 1px solid #ddd; border-radius: 6px; padding: 7px 9px; }
.tile b { display: block; font-size: 15pt; line-height: 1.2; }
.tile span { font-size: 7.6pt; color: #52514e; }
figure { margin: 6px 0 2px; }
figcaption { font-size: 7.6pt; color: #52514e; margin-top: 1px; }
.figtitle { font-size: 8.8pt; font-weight: bold; margin: 8px 0 0; }
.row { display: flex; gap: 14px; }
.row > div { flex: 1; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 4px 0; break-inside: avoid; }
th, td { border-bottom: 1px solid #e4e3df; padding: 3px 5px; text-align: left; vertical-align: top; }
th { background: #f4f3ef; }
.ur { font-family: 'Noto Naskh Arabic', serif; font-size: 9.5pt; direction: rtl; text-align: right; }
.ur .en { font-family: 'DejaVu Sans', sans-serif; font-size: 8pt; color: #2a78d6; }
.ok { color: #1a7f1a; font-weight: bold; } .bad { color: #c03030; font-weight: bold; }
ol, ul { margin: 3px 0; padding-left: 18px; } li { margin: 1px 0; }
.note { font-size: 7.8pt; color: #52514e; }
"""


def ur(text):
    """Urdu line (right-to-left); words in **...** are English, shown in blue."""
    parts = text.split("**")
    return "".join(f'<span class="en" dir="ltr">{html.escape(p)}</span>' if i % 2 else html.escape(p)
                   for i, p in enumerate(parts))


BODY = f"""
<h1>Urdu Medical Speech Recognition: Round 4 Report</h1>
<p class="sub">Round 4 fine-tune of Meta Omnilingual ASR (300M) and Doctor/Patient voice labels ·
Danyal Ahmad · Final Year Project · status as of 21 October 2026 ·
<a href="https://github.com/danyala014-ops/urdu-medical-asr">github.com/danyala014-ops/urdu-medical-asr</a></p>

<div class="tiles">
 <div class="tile"><b>13.5% → 10.3%</b><span>word error rate on 13 new doctor-patient sentences
  (own voice), Round 3 → Round 4</span></div>
 <div class="tile"><b>39.3% → 23.7%</b><span>word error rate on real English medical speech by many
  speakers, stock model → Round 4</span></div>
 <div class="tile"><b>93%</b><span>of sentences correctly labelled Doctor or Patient by voice
  (simulated consultations)</span></div>
</div>

<h2>1. Summary</h2>
<p>The goal is a small model that runs offline on a laptop CPU and writes doctor-patient speech with
<b>Urdu in Urdu script and English medical words in English letters</b>. Round 4 trained the same
365&nbsp;MB model on more medical vocabulary (264 terms), a second (English) synthetic voice and real
English medical speech. It is better than Round 3 on new medical sentences and on everyday
Urdu-English speech, equal on formal Urdu, and about one word worse on the first own-voice set, so it
is now the installed model. A new <b>Doctor/Patient label</b> marks who said each sentence, so that
medicines and tests can later be taken from the doctor's words only.</p>

<p class="figtitle">Figure 1. Word error rate on four test sets (lower is better)</p>
<figure>{fig_wer}<figcaption>Same test sets and scoring (medquill/evaluation/benchmark.py) for all models. "Stock model +
Urdu rules" is the earlier pipeline that converts the stock model's Hindi-script output to Urdu by
hand-written rules. No test clip was used for training.</figcaption></figure>

<h2>2. What changed in Round 4</h2>
<table>
<tr><th></th><th>Round 3</th><th>Round 4</th></tr>
<tr><td>Real Urdu/English speech (UrduSpeech)</td><td>8,000 clips, 13.1 h</td><td>same 8,000 clips</td></tr>
<tr><td>Synthetic medical sentences</td><td>2,500, Urdu voice, 127 terms</td>
    <td>6,500: 5,000 Urdu voice + 1,500 English voice, 264 terms (28 held out)</td></tr>
<tr><td>Real English medical speech</td><td>none</td><td>269 clips (+150 for testing)</td></tr>
<tr><td>Training</td><td>4 epochs, 2,628 steps, 79 min</td><td>4 epochs, ~3,696 steps; whole run 3 h 5 min (Kaggle T4)</td></tr>
<tr><td>Saved for next round</td><td>small int8 model only</td><td>int8 model + full model, so Round 5 continues from Round 4</td></tr>
</table>

<div class="row">
 <div><p class="figtitle">Figure 2. Medical terms written exactly right (higher is better)</p>
  <figure>{fig_terms}</figure></div>
 <div><p class="figtitle">Figure 3. Real English medical speech, word error rate (lower is better)</p>
  <figure>{fig_eng}</figure></div>
</div>
<p class="note">Figures 2 and 3 were measured on Kaggle during training. Synthetic sentences use the same
computer voices as training, so Figure 2 is optimistic. Round 3 also reached 89% on trained terms.</p>

<p class="figtitle">Example (own voice, set 2)</p>
<table>
<tr><th style="width:62px">Correct</th><td class="ur">{ur("مریض کو **pericarditis** ہے اور اسے **colchicine** دی جا رہی ہے۔ ہمیں اس کا **spirometry** اور **thyroid profile** کروانا ہے۔ اس کی **knee replacement surgery** اگلے ہفتے ہے۔")}</td></tr>
<tr><th>Round 3</th><td class="ur">{ur("مریض کو پہری **car ditas** ہے اور اسے کالل کی سائن دی جا رہی ہے ہمیں اس کا **spyrometry** اور **thyrit profile** کروانا ہے اس کی نیری **placemnt surgery** اگلے ہفتے ہے")}</td></tr>
<tr><th>Round 4</th><td class="ur">{ur("مریض کو **pericardites** ہے اور اسے **cal** کی **sign** دی جا رہی ہے ہمیں اس کا **spirometry** اور **thyrid profile** کروانا ہے اس کی **knee replacement surgery** اگلے ہفتے ہے")}</td></tr>
</table>
<p>Round 4 now writes <span class="ok">spirometry</span> and <span class="ok">knee replacement</span>
correctly. Words it never heard in training are spelled by sound (<span class="bad">pericardites</span>,
<span class="bad">cal</span> for colchicine): only 16% of unseen terms are exactly right (Figure 2).</p>

<h2>3. Doctor / Patient labels by voice</h2>
<p><b>Why.</b> Patients often name medicines themselves ("I already took Panadol, please give me
Augmentin"). If medicines are extracted from the whole conversation, a patient's suggestion could end up
in the prescription. Labelling each sentence with its speaker lets the next step use only the doctor's
sentences.</p>
<p><b>How it works.</b></p>
<ol>
 <li>The doctor registers once by reading a short Urdu/English passage (about 30 seconds). A speaker
  model turns the voice into a "voiceprint" (192 numbers), stored only on the laptop.</li>
 <li>During a consultation every sentence gets its own voiceprint. If it is similar enough to the doctor's
  (score 0.40 or more) it is labelled <b>Doctor</b>, otherwise <b>Patient</b>; sentences under 1 second
  are marked "?".</li>
 <li>The transcript is saved with the labels, e.g. "Doctor: ..." / "Patient: ...".</li>
</ol>

<p class="figtitle">Figure 4. Doctor's sentences recognised when no other speaker may be called Doctor (higher is better)</p>
<figure>{fig_spk}<figcaption>Four small open speaker models compared on 45 of the author's sentences and 67
sentences from 60 other speakers (FLEURS, UrduSpeech). For each model the cutoff was set just above the
highest score of any other speaker. TitaNet-Small recognised the most doctor sentences, had the lowest
equal error rate (4.5% vs 6.3-8.9%) and is among the fastest.</figcaption></figure>

<table>
<tr><th>Test</th><th>Result</th></tr>
<tr><td>10 simulated consultations, 85 sentences (author as doctor, dataset speakers as patients)</td>
    <td><b>93% correct</b>, 2 too short ("?"); every error was a short doctor sentence labelled Patient</td></tr>
<tr><td>Full test through the live app (5 alternating turns)</td><td><b>5 of 5 correct</b></td></tr>
<tr><td>Speed and size</td><td>about 70-90 ms per sentence on the laptop CPU; 39 MB model</td></tr>
</table>
<p>The cutoff errs on the safe side: an unclear sentence becomes Patient, so a patient is not mistaken for
the doctor; at worst a doctor's sentence is missed and the doctor adds it when reviewing. A version that
adapted the voiceprints during a consultation had the same accuracy but sometimes called a patient
"Doctor", so it was not kept.</p>

<h2>4. Limitations and next steps</h2>
<ul>
 <li>All own-voice tests and the doctor-voice tests use one speaker (the author). Next: recordings by
  volunteers (<i>medquill/dataset/record_test_set.py</i>), including a real two-person consultation.</li>
 <li>Medical words never heard in training are rarely spelled exactly. Round 5 adds Pakistani brand names
  (Panadol, Augmentin, Risek, ...), local lab tests (LFT, HbA1c, Typhidot, ...), doses and diet advice to the
  training sentences and continues training from Round 4.</li>
 <li>Next feature: take medicines, tests and advice from the Doctor sentences only, list the patient's own
  suggestions separately, and let the doctor confirm the final prescription.</li>
 <li>Synthetic speech comes from Meta MMS voices (CC-BY-NC-4.0), so the trained model is for
  non-commercial use. No patient or hospital audio is used; everything runs offline.</li>
</ul>
"""

if __name__ == "__main__":
    page = f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{BODY}</body></html>'
    HTML(string=page).write_pdf(OUT)
    print(f"written {OUT}")
