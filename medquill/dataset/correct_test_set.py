"""Hand-corrected test sets from held-out YouTube channels (user 2026-11-09: test on more data).

    python -m medquill.dataset.correct_test_set prepare   # (re)fill the two folders below from the labelled test-channel clips
    python -m medquill.dataset.correct_test_set serve     # http://localhost:8771: listen, fix the text, save  (./correct.sh)

eval_sets/youtube_heldout/  up to 300 clips of held-out doctors / pharmacists, spread over as many videos as possible
                        (at most 150 from the 3 original test channels, the rest from the 12 medicine channels)
eval_sets/youtube_terms/    up to 150 held-out clips in which a medicine brand or lab-test name is spoken

Each clip is <name>.wav plus, once a person has checked it, <name>.txt (the format medquill/evaluation/benchmark.py reads), so only
hand-corrected clips are ever scored. Gemini's label is only the starting text (drafts.jsonl). Clips marked
unusable (music, two people at once, not Urdu/English...) are listed in skipped.txt and never shown again.
Both folders are git-ignored: the audio is YouTube's, not ours to publish.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from medquill.paths import EVAL_SETS

FOLDERS = {"youtube_heldout": 300, "youtube_terms": 150}
MIN_S, MAX_S = 3, 20


def term_pattern():
    import medquill.dataset.medical_sentences as m

    name = lambda x: x[0] if isinstance(x, (tuple, list)) else x
    terms = sorted({name(t).lower() for t in list(m.BRANDS) + list(m.PK_TESTS)}, key=len, reverse=True)
    terms = [t for t in terms if len(t) > 2]  # "lh", "ors" match ordinary words too often
    return re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b")


def spread(clips, n, seed):
    """n clips, one per video in turn (round-robin), so the set has as many voices / topics as possible."""
    by_video = defaultdict(list)
    for c in clips:
        by_video[c["video"]].append(c)
    rng = random.Random(seed)
    for v in by_video.values():
        rng.shuffle(v)
    videos = sorted(by_video)
    rng.shuffle(videos)
    out = []
    while len(out) < n and any(by_video.values()):
        for v in videos:
            if by_video[v] and len(out) < n:
                out.append(by_video[v].pop())
    return out


def prepare():
    import librosa
    import soundfile as sf

    import medquill.dataset.youtube as y

    labels = {r["id"]: r for r in y.read_jsonl(y.LABELS) if r.get("status") == "ok"}
    test = [c for c in y.read_jsonl(y.CLIPS)
            if c["split"] == "test" and c["id"] in labels and MIN_S <= c["seconds"] <= MAX_S]
    pat = term_pattern()
    pools = {"youtube_heldout": test,
             "youtube_terms": [c for c in test if pat.search(labels[c["id"]]["text"].lower())]}
    used = set()
    for folder, target in FOLDERS.items():
        d = EVAL_SETS / folder
        d.mkdir(parents=True, exist_ok=True)
        drafts = {r["id"]: r for r in y.read_jsonl(d / "drafts.jsonl")} if (d / "drafts.jsonl").exists() else {}
        used |= set(drafts)
        pool = [c for c in pools[folder] if c["id"] not in used]
        new = spread(pool, max(0, target - len(drafts)), seed=len(drafts))
        if folder == "youtube_heldout":  # at most half from the 3 original test channels: the rest from the 12
            old = sum(r["channel"] not in y.TEST_CHANNELS_TERMS for r in drafts.values())  # medicine channels
            keep = []
            for c in new:
                if c["channel"] not in y.TEST_CHANNELS_TERMS:
                    if old >= target // 2:
                        continue
                    old += 1
                keep.append(c)
            new = keep
        for c in new:
            audio = librosa.load(y.DS / c["audio"], sr=16000)[0]
            sf.write(d / f"{c['id']}.wav", audio, 16000, subtype="PCM_16")
            drafts[c["id"]] = {"id": c["id"], "draft": labels[c["id"]]["text"], "channel": c["channel"],
                               "seconds": c["seconds"]}
            used.add(c["id"])
        (d / "drafts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in drafts.values()),
                                        encoding="utf-8")
        done = sum((d / f"{i}.txt").exists() for i in drafts)
        print(f"{folder}: {len(drafts)}/{target} clips ({len(new)} new, {len(pool)} were available), "
              f"{done} hand-corrected, {len({r['channel'] for r in drafts.values()})} channels")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Correct test clips</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--line:#e7e5e4;--acc:#0f766e}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--acc:#2dd4bf}}
body{background:var(--bg);color:var(--fg);font:16px system-ui,sans-serif;max-width:900px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-top:12px}
textarea{width:100%;box-sizing:border-box;min-height:120px;font:22px/1.7 "Noto Naskh Arabic","Noto Sans Arabic",sans-serif;
 background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px}
button{font-size:16px;padding:8px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.main{background:var(--acc);color:#fff;border-color:var(--acc)}
.mut{color:var(--mut);font-size:14px} audio{width:100%;margin:10px 0} select{font-size:16px;padding:6px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
</style></head><body>
<h2>Correct test clips</h2>
<div class="row"><select id="folder"></select><span id="prog" class="mut"></span></div>
<p class="mut">Listen, then make the text exactly what is said: Urdu words in Urdu script, English words in English
letters (American medical spelling), medicine and test names spelled correctly, no diacritics. Ctrl+Enter = save.</p>
<div id="box"></div>
<script>
let S={};const box=document.getElementById('box'),sel=document.getElementById('folder');
async function load(){S=await (await fetch('/state')).json();
 sel.innerHTML=Object.keys(S).map(f=>`<option ${f==sel.value?'selected':''}>${f}</option>`).join('');show();}
function show(){const f=sel.value||Object.keys(S)[0],st=S[f],todo=st.clips.filter(c=>!c.done&&!c.skip);
 document.getElementById('prog').textContent=`${st.clips.filter(c=>c.done).length} of ${st.clips.length} corrected, ${st.clips.filter(c=>c.skip).length} skipped`;
 if(!todo.length){box.innerHTML='<div class="card">All clips in this set are done. Thank you!</div>';return}
 const c=todo[0];box.innerHTML=`<div class="card"><div class="mut">${c.channel} · ${c.seconds.toFixed(1)} s · ${c.id}</div>
 <audio controls autoplay src="/audio/${f}/${c.id}.wav"></audio>
 <textarea id="t" dir="rtl" lang="ur"></textarea><div class="row" style="margin-top:10px">
 <button class="main" onclick="save('${f}','${c.id}')">Save</button>
 <button onclick="skip('${f}','${c.id}')">Unusable (music, overlap, other language)</button></div></div>`;
 const t=document.getElementById('t');t.value=c.draft;t.focus();
 t.onkeydown=e=>{if(e.ctrlKey&&e.key=='Enter')save(f,c.id)};}
async function post(u,b){await fetch(u,{method:'POST',body:JSON.stringify(b)});await load();}
function save(f,id){const t=document.getElementById('t').value.trim();if(t)post('/save',{folder:f,id,text:t})}
function skip(f,id){post('/skip',{folder:f,id})}
sel.onchange=show;load();
</script></body></html>"""


def serve(port=8771):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def folder(name):
        if name not in FOLDERS:
            raise ValueError(name)
        return EVAL_SETS / name

    def state():
        out = {}
        for name in FOLDERS:
            d = folder(name)
            if not (d / "drafts.jsonl").exists():
                continue
            skipped = set((d / "skipped.txt").read_text().split()) if (d / "skipped.txt").exists() else set()
            clips = [json.loads(line) for line in (d / "drafts.jsonl").read_text(encoding="utf-8").splitlines()]
            for c in clips:
                c["done"], c["skip"] = (d / f"{c['id']}.txt").exists(), c["id"] in skipped
            out[name] = {"clips": clips}
        return out

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self.send(json.dumps(state(), ensure_ascii=False).encode(), "application/json")
            elif self.path.startswith("/audio/"):
                _, _, name, clip = self.path.split("/", 3)
                path = folder(name) / Path(clip).name
                self.send(path.read_bytes(), "audio/wav")
            else:
                self.send_error(404)

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            d, cid = folder(b["folder"]), Path(b["id"]).name
            if self.path == "/save":
                (d / f"{cid}.txt").write_text(" ".join(b["text"].split()) + "\n", encoding="utf-8")
            elif self.path == "/skip":
                with (d / "skipped.txt").open("a") as f:
                    f.write(cid + "\n")
            self.send(b"ok", "text/plain")

    print(f"Correcting test clips: http://localhost:{port}  (Ctrl+C to stop; every save is kept at once)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    {"prepare": prepare, "serve": serve}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
