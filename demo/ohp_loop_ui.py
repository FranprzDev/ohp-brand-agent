"""Local browser UI for the OHP feedback loop.

Serves one page on http://127.0.0.1:7861: start a batch, accept or reject each
candidate with a reason, refit the patch, see the new order. The model loads
once at startup, so a refit is seconds of CPU work instead of a process per
click. Same loop as worker/ohp_loop.py, no extra stack.
"""

import argparse, contextlib, io, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "worker"))
import ohp_loop as L  # noqa: E402
import ohp_worker as W  # noqa: E402

PATCH = os.environ.get("OHP_PATCH", os.path.join(ROOT, "worker", "artifacts", "patch.npz"))
DATA = os.environ.get("OHP_DATA", os.path.join(ROOT, "data", "taglines.jsonl"))
WORK = os.path.join(ROOT, ".ohp-loop")
STATE = os.path.join(WORK, "ui-state.json")
FEEDBACK = os.path.join(WORK, "ui-feedback.json")
OUT = os.path.join(WORK, "ui-patch.npz")
PORT = int(os.environ.get("PORT", "7861"))

PATCH_DATA = np.load(PATCH)
MODEL_ID = str(PATCH_DATA["model"])  # a patch only means something on its own model
print("loading %s ..." % MODEL_ID, flush=True)
TOK, MODEL = W.load_model(MODEL_ID)
W.load_model = lambda *a, **k: (TOK, MODEL)  # the loop reuses the one loaded model
LOCK = threading.Lock()


def run(fn, ns):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(ns)
    out = buf.getvalue().strip().splitlines()
    return json.loads(out[-1]) if out else {"error": "no output"}


def start(n, carry):
    os.makedirs(WORK, exist_ok=True)
    ns = argparse.Namespace(data=DATA, patch=PATCH, state=STATE, n=n, exclude=[],
                            carry=STATE if carry else None)
    res = run(L.cmd_start, ns)
    res["model"] = MODEL_ID
    return res


def feedback(items):
    json.dump(items, open(FEEDBACK, "w"))
    ns = argparse.Namespace(state=STATE, json=FEEDBACK, out=OUT)
    res = run(L.cmd_feedback, ns)
    res["patch"] = OUT
    return res


PAGE = """<!doctype html><meta charset="utf-8"><title>OHP feedback loop</title>
<style>
 body{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f1115;color:#e8eaed}
 main{max-width:860px;margin:0 auto;padding:28px 20px 60px}
 h1{font-size:20px;margin:0 0 4px} p.sub{color:#9aa0a6;margin:0 0 22px}
 button{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid #2d3138;background:#1b1f26;color:#e8eaed;cursor:pointer}
 button:hover{background:#232833} button.primary{background:#2f6fed;border-color:#2f6fed}
 button:disabled{opacity:.45;cursor:default}
 .card{border:1px solid #232833;border-radius:10px;padding:14px;margin:10px 0;background:#151920}
 .row{display:flex;gap:10px;align-items:flex-start}
 .t{flex:1} .z{color:#9aa0a6;font-variant-numeric:tabular-nums;font-size:13px}
 input[type=text]{width:100%;margin-top:8px;padding:6px 9px;border-radius:6px;border:1px solid #2d3138;background:#0f1115;color:#e8eaed}
 label{font-size:13px;color:#c7cbd1;margin-right:12px;cursor:pointer}
 .ok{border-color:#2f6f4f} .no{border-color:#7a2f35}
 #log{color:#9aa0a6;font-size:13px;min-height:20px;margin:14px 0}
 .rank{color:#6ea8fe;font-variant-numeric:tabular-nums;margin-right:8px}
</style>
<main>
 <h1>OHP feedback loop</h1>
 <p class="sub">Start a batch, say which ones you would not ship and why, and the patch refits on your words.</p>
 <button id="start" class="primary">Start a batch</button>
 <button id="next" disabled>Next batch</button>
 <div id="log"></div>
 <div id="list"></div>
 <div id="out"></div>
</main>
<script>
const $=s=>document.querySelector(s); let cands=[]; let round=0;
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function log(m){$('#log').textContent=m}
function render(list){
  $('#list').innerHTML=list.map((c,i)=>`<div class="card" id="c${i}">
    <div class="row"><div class="t">${esc(c.tagline)}</div><div class="z">${c.z_patched}</div></div>
    <div style="margin-top:8px">
      <label><input type="radio" name="v${i}" value="accept"> keep</label>
      <label><input type="radio" name="v${i}" value="reject"> reject</label>
    </div>
    <input type="text" id="r${i}" placeholder="why? (required when you reject)">
  </div>`).join('') + `<div style="margin-top:16px"><button id="refit" class="primary">Refit the patch</button></div>`;
  $('#refit').onclick=refit;
}
async function startBatch(carry){
  $('#start').disabled=true; $('#next').disabled=true; log('scoring a batch on CPU, a few seconds...');
  const r=await fetch('/api/start',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({n:8,carry})});
  const j=await r.json(); cands=j.candidates||[]; render(cands);
  log(j.error? ('error: '+j.error) : ('round '+j.round+' · '+cands.length+' candidates · model '+j.model));
  $('#start').disabled=false; $('#start').textContent='Start a new batch';
}
async function refit(){
  const items=cands.map((c,i)=>{
    const v=document.querySelector(`input[name=v${i}]:checked`);
    return v? {tagline:c.tagline, verdict:v.value, reason:$('#r'+i).value}:null;
  }).filter(Boolean);
  if(!items.length){log('pick keep or reject on at least one candidate');return}
  $('#refit').disabled=true; log('refitting on your labels, about half a minute on CPU...');
  const r=await fetch('/api/feedback',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({items})});
  const j=await r.json();
  if(j.error){log('error: '+j.error+(j.issues? ' · '+JSON.stringify(j.issues):''));$('#refit').disabled=false;return}
  const before=cands.map(c=>c.tagline);
  const moved=(j.candidates||[]).map((c,i)=>{
    const was=before.indexOf(c.tagline);
    return `<div class="card ${c.was_rejected?'no':(c.was_kept?'ok':'')}"><div class="row">
      <div class="rank">#${i+1}</div><div class="t">${esc(c.tagline)}</div><div class="z">${c.z_patched}</div></div>
      <div class="z">${was<0?'new':('was #'+(was+1))}${c.was_rejected?' · you rejected it':''}${c.was_kept?' · you kept it':''}</div></div>`;
  }).join('');
  const d = j.decision || {};
  const decision = d.action ? (d.action + (d.question ? ': ' + d.question : d.reason ? ': ' + d.reason : d.next ? ': ' + d.next : '')) : '';
  $('#out').innerHTML=`<h2 style="font-size:16px;margin:24px 0 6px">New order, round ${j.round}</h2>
    <div class="z">human AUC ${j.auc_human_before} → ${j.auc_human_after} · leave-one-out ${j.human_auc_loo} · kept above rejected by ${j.kept_above_rejected_by} · order changed: ${j.order_changed}</div>
    <div class="z">loop says: ${esc(String(decision))}${j.note? ' · '+esc(j.note):''}</div>${moved}`;
  log('refit done, patch written to '+j.patch_out);
  $('#next').disabled=false; $('#refit').disabled=false;
}
$('#start').onclick=()=>startBatch(false);
$('#next').onclick=()=>{$('#out').innerHTML='';startBatch(true)};
</script>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            with LOCK:
                if self.path == "/api/start":
                    return self._send(200, json.dumps(start(int(body.get("n", 8)), bool(body.get("carry")))))
                if self.path == "/api/feedback":
                    return self._send(200, json.dumps(feedback(body.get("items") or [])))
        except Exception as exc:  # keep the page alive and show the reason
            return self._send(200, json.dumps({"error": str(exc)}))
        self._send(404, json.dumps({"error": "not found"}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("open http://127.0.0.1:%d" % PORT, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
