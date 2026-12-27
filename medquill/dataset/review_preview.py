"""Recheck the gemini-3-flash-preview labels before they are used for training (user 2026-11-30).

    python -m medquill.dataset.review_preview          # http://localhost:8772  (./review_preview.sh opens it)

The preview labels (data_yt/dataset/labels_preview.jsonl) are never changed here. Every decision is appended at
once to data_yt/dataset/preview_review.jsonl as {"id", "decision", "text"}; the last row per clip wins:
    ok      the label is right as it is
    fixed   the label was corrected; "text" is the corrected version
    reject  unusable (music, wrong language, two people at once, text far from the audio ...)
Keyboard only (user 2026-11-30: "less clicks, submit without the mouse"): one clip at a time, it plays by itself;
Enter = correct -> next, E = fix (type, Enter saves), R = reject, Space play/pause, Left replay, Up = back.
Unchecked clips come in a fixed shuffled order (spread over channels and videos), so checking only the first few
hundred already gives a fair picture of the whole set; the page shows the label word error from the fixes.
Merging into labels.jsonl is a separate step, done when the user says the check is finished.
"""
import hashlib
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import medquill.dataset.youtube as y

DECISIONS = y.DS / "preview_review.jsonl"


def page_data():
    clips = {c["id"]: c for c in y.read_jsonl(y.CLIPS)}
    rows = []
    for r in y.read_jsonl(y.LABELS_PREVIEW):
        c = clips.get(r["id"])
        if c and not y.excluded(c["channel"]):  # excluded channels (e.g. the Arabic one) are never trained on
            # English words our spelling list put in (Gemini wrote them in Urdu script): shown green to check
            raw = set(r.get("raw", "").split())
            conv = sorted({w for w in r["text"].split() if w not in raw and re.search("[A-Za-z]", w)})
            rows.append({"id": r["id"], "t": r["text"], "a": c["audio"], "s": c["seconds"], "ch": c["channel"],
                         "st": r["status"], "cv": conv})
    rows.sort(key=lambda r: hashlib.md5(r["id"].encode()).hexdigest())  # stable shuffle: same order every load
    done = {}
    for d in y.read_jsonl(DECISIONS) if DECISIONS.exists() else []:
        done[d["id"]] = {"d": d["decision"], "t": d.get("text", "")}
    return {"clips": rows, "done": done}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(y.DS), **kwargs)  # audio: clips/<video>/<id>.ogg

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.split("?")[0] != "/":
            if not self.path.startswith("/clips/"):
                return self.send_error(404)
            return super().do_GET()
        data = json.dumps(page_data(), ensure_ascii=False).replace("</", "<\\/")
        body = PAGE.replace("__DATA__", data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/decide" or b.get("decision") not in ("ok", "fixed", "reject", "undo"):
            return self.send_error(400)
        row = {"id": b["id"], "decision": b["decision"]}
        if b["decision"] == "fixed":
            row["text"] = " ".join(str(b.get("text", "")).split())
        y.append_jsonl(DECISIONS, [row])
        self.send_response(204)
        self.end_headers()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preview label check</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--ink2:#6b6b66;--line:#e2e2dc;--en:#1d5fd1;--ok:#1b7f3b;--fix:#9a5b00;--bad:#b3261e;--key:#ecece6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecece8;--ink2:#a0a09a;--line:#33332f;--en:#7fb0ff;--ok:#5cc47e;--fix:#e0a84f;--bad:#ff7b72;--key:#2c2c29}}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:900px;margin:0 auto;padding:18px 16px 40px}
.top{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:baseline;color:var(--ink2);font-size:14px}
.top b{color:var(--ink);font-size:16px}.bar{height:6px;background:var(--line);border-radius:3px;margin:8px 0 16px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--ok);width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.meta{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;color:var(--ink2)}
.was{font-size:13px;font-weight:600;margin-top:4px}.was.ok{color:var(--ok)}.was.fixed{color:var(--fix)}.was.reject{color:var(--bad)}
.play{display:flex;align-items:center;gap:10px;margin:12px 0 6px;font-size:14px;color:var(--ink2)}
.play .st{font-weight:600;color:var(--ink);min-width:6.5em}.prog{flex:1;height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.prog i{display:block;height:100%;width:0;background:var(--en)}
.t,textarea{direction:rtl;text-align:right;unicode-bidi:plaintext;font-family:"Noto Naskh Arabic","Noto Sans Arabic",serif;font-size:26px;line-height:2}
.t{min-height:3.2em;padding:6px 2px}.t .en{color:var(--en);font-family:system-ui,sans-serif;font-size:21px;unicode-bidi:isolate}
.t .cv,.cvnote .cv{color:var(--ok);font-weight:700;text-decoration:underline dotted}.cvnote{font-size:13px;color:var(--ink2);margin-top:2px}
textarea{width:100%;min-height:150px;padding:8px 12px;border:2px solid var(--fix);border-radius:10px;background:var(--card);color:var(--ink);resize:vertical}
.mode{font-size:13px;font-weight:600;color:var(--fix);margin-top:8px}
.keys{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px;margin-top:14px}
.k{display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px;font-size:14px}
kbd{display:inline-block;min-width:2.2em;text-align:center;padding:3px 7px;border-radius:6px;background:var(--key);border:1px solid var(--line);border-bottom-width:3px;font:600 13px system-ui,sans-serif;color:var(--ink)}
.k.ok b{color:var(--ok)}.k.fix b{color:var(--fix)}.k.bad b{color:var(--bad)}
.flash{position:fixed;left:50%;top:22px;transform:translateX(-50%);padding:8px 18px;border-radius:20px;color:#fff;font-weight:600;opacity:0;transition:opacity .25s;pointer-events:none}
.flash.show{opacity:1}.stats{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:16px;font-size:13px;color:var(--ink2)}.stats b{color:var(--ink)}
.done{text-align:center;padding:40px 10px;color:var(--ink2)}
</style></head><body><main>
<div class="top"><span><b id="n1">0</b> of <b id="n2">0</b> checked</span><span id="left"></span></div>
<div class="bar"><i id="barfill"></i></div>
<div class="card" id="card"></div>
<div class="keys" id="keys"></div>
<div class="stats" id="stats"></div>
<div class="flash" id="flash"></div>
<audio id="au" preload="auto"></audio>
</main><script>
const {clips:D, done:DONE}=__DATA__;
for(const id in DONE) if(DONE[id].d=='undo') delete DONE[id];
const byId=Object.fromEntries(D.map(r=>[r.id,r])), $=id=>document.getElementById(id), au=$('au');
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const en=(s,cv)=>esc(s).replace(/[A-Za-z][A-Za-z0-9'.%-]*(?:[ ,]+[A-Za-z0-9][A-Za-z0-9'.%-]*)*/g,m=>`<span class="en">${m}</span>`)
 .replace(/<span class="en">([^<]*)<\/span>/g,(x,m)=>`<span class="en">${m.split(/( )/).map(w=>cv&&cv.includes(w)?`<span class="cv" title="was in Urdu script">${w}</span>`:w).join('')}</span>`);
const words=s=>s.trim().split(/\s+/).filter(Boolean);
function edits(a,b){a=words(a);b=words(b);let p=[...Array(b.length+1).keys()];
 for(let i=1;i<=a.length;i++){const q=[i];for(let j=1;j<=b.length;j++)q[j]=Math.min(p[j]+1,q[j-1]+1,p[j-1]+(a[i-1]==b[j-1]?0:1));p=q}return p[b.length]}
// queue: unchecked clips in the server's fixed mixed order; hist: clips decided in this session (for Back)
let queue=D.filter(r=>!(r.id in DONE)).map(r=>r.id), hist=[], cur=null, editing=false, started=false;
const VIEW_KEYS=[['ok','Enter','<b>Correct</b> → next'],['fix','E','<b>Fix</b> the text'],['bad','R','<b>Reject</b> (unusable)'],
 ['','Space','Play / pause'],['','←','Replay from start'],['','↑','Back to previous clip']];
const EDIT_KEYS=[['fix','Enter','<b>Save fix</b> → next'],['','Esc','Cancel the edit'],['','Tab','Play / pause'],['','Shift+Tab','Replay from start']];
function keys(){ $('keys').innerHTML=(editing?EDIT_KEYS:VIEW_KEYS).map(([c,k,t])=>`<div class="k ${c}"><kbd>${k}</kbd><span>${t}</span></div>`).join('') }
function stats(){const ids=Object.keys(DONE).filter(i=>byId[i]); const n=k=>ids.filter(i=>DONE[i].d==k).length;
 let ref=0,err=0; ids.forEach(i=>{const d=DONE[i]; if(d.d=='ok')ref+=words(byId[i].t).length; else if(d.d=='fixed'){ref+=words(d.t).length;err+=edits(byId[i].t,d.t)}});
 $('n1').textContent=ids.length; $('n2').textContent=D.length; $('barfill').style.width=(100*ids.length/Math.max(1,D.length))+'%';
 $('left').textContent=`${queue.length} left`;
 $('stats').innerHTML=`<span>correct <b>${n('ok')}</b></span><span>fixed <b>${n('fixed')}</b></span><span>rejected <b>${n('reject')}</b></span>`+
  `<span>label word error <b>${ref?(100*err/ref).toFixed(1)+'%':'–'}</b></span><span>rejected share <b>${ids.length?(100*n('reject')/ids.length).toFixed(1)+'%':'–'}</b></span>`}
function flash(text,color){const f=$('flash'); f.textContent=text; f.style.background=color; f.classList.add('show'); clearTimeout(flash.t); flash.t=setTimeout(()=>f.classList.remove('show'),700)}
function show(id){cur=id; editing=false; keys(); stats();
 if(!id){au.pause(); $('card').innerHTML='<div class="done"><b>All labelled clips are checked.</b><br>Reload the page later for newly labelled clips.</div>'; return}
 const r=byId[id], d=DONE[id], text=d&&d.d=='fixed'?d.t:r.t;
 const was=d?`<div class="was ${d.d}">Already marked: ${{ok:'correct',fixed:'fixed',reject:'rejected'}[d.d]} — choose again to change it</div>`:'';
 $('card').innerHTML=`<div class="meta"><span>${esc(r.ch)}</span><span>${r.s.toFixed(1)} s</span><span>${esc(r.id)}</span></div>${was}
  <div class="play"><span class="st" id="st">${started?'▶ playing':'Press Space to start'}</span><div class="prog"><i id="pf"></i></div></div>
  <div class="t" id="tv">${en(text,r.cv)||'<i>(empty)</i>'}</div>
  ${r.cv&&r.cv.length?`<div class="cvnote"><span class="cv">green</span> = Gemini wrote it in Urdu script, changed to English: check it is right</div>`:''}`;
 au.src=r.a; au.playbackRate=1; if(started)au.play().catch(()=>{})}
au.ontimeupdate=()=>{const p=$('pf'); if(p)p.style.width=(100*au.currentTime/(au.duration||1))+'%'};
au.onplay=()=>{const s=$('st'); if(s)s.textContent='▶ playing'}; au.onpause=()=>{const s=$('st'); if(s)s.textContent=au.ended?'■ finished':'❚❚ paused'};
function toggle(){started=true; au.paused?au.play().catch(()=>{}):au.pause()}
function replay(){started=true; au.currentTime=0; au.play().catch(()=>{})}
function startEdit(){const r=byId[cur], d=DONE[cur]; editing=true; keys();
 $('tv').outerHTML=`<div class="mode">Editing — Enter saves, Esc cancels</div><textarea id="ta" dir="rtl" aria-label="Corrected text">${esc(d&&d.d=='fixed'?d.t:r.t)}</textarea>`;
 const t=$('ta'); t.focus(); t.setSelectionRange(t.value.length,t.value.length)}
async function decide(decision,text){const id=cur, body={id,decision}; if(decision=='fixed')body.text=text;
 const res=await fetch('/decide',{method:'POST',body:JSON.stringify(body)}).catch(()=>null);
 if(!res||!res.ok){alert('Not saved: is ./review_preview.sh still running in the terminal?');return}
 DONE[id]={d:decision,t:decision=='fixed'?words(text).join(' '):''};
 queue=queue.filter(x=>x!=id); if(hist[hist.length-1]!=id)hist.push(id);
 flash({ok:'✓ correct',fixed:'✎ fixed',reject:'✗ rejected'}[decision],{ok:'var(--ok)',fixed:'var(--fix)',reject:'var(--bad)'}[decision]);
 show(queue[0]||null)}
function back(){ // previous decided clip; Enter/E/R on it changes the decision
 const i=cur&&hist.includes(cur)?hist.indexOf(cur)-1:hist.length-1; if(i<0)return; show(hist[i])}
document.addEventListener('keydown',e=>{if(!cur)return;
 if(editing){
  if(e.key=='Enter'&&!e.shiftKey){e.preventDefault(); const t=$('ta').value, orig=DONE[cur]&&DONE[cur].d=='fixed'?DONE[cur].t:byId[cur].t;
   if(!words(t).length)return flash('Empty: press Esc, then R to reject','var(--bad)');
   words(t).join(' ')==words(byId[cur].t).join(' ')?decide('ok'):decide('fixed',t)}
  else if(e.key=='Escape'){e.preventDefault(); show(cur)}
  else if(e.key=='Tab'){e.preventDefault(); e.shiftKey?replay():toggle()}
  return}
 if(e.ctrlKey||e.altKey||e.metaKey)return;
 const k=e.key.length==1?e.key.toLowerCase():e.key;
 if(k=='Enter'){e.preventDefault(); decide('ok')}
 else if(k=='e'||k=='Tab'){e.preventDefault(); startEdit()}
 else if(k=='r'){e.preventDefault(); decide('reject')}
 else if(k==' '){e.preventDefault(); toggle()}
 else if(k=='ArrowLeft'){e.preventDefault(); replay()}
 else if(k=='ArrowUp'||k=='Backspace'){e.preventDefault(); back()}
 else if(k=='ArrowDown'&&!queue.includes(cur)){e.preventDefault(); show(queue[0]||null)}});
show(queue[0]||null);
</script></body></html>
"""

if __name__ == "__main__":
    port = 8772
    print(f"Preview label check: http://localhost:{port}  (Ctrl+C to stop; every click is saved at once)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
