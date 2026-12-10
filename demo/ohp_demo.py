import json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = os.environ.get("OHP_MODEL", "unsloth/gemma-3-270m-it")
PATCH_PATH = os.environ.get("OHP_PATCH", os.path.join(HERE, "..", "worker", "artifacts", "patch.npz"))
DATA_PATH = os.environ.get("OHP_DATA", os.path.join(HERE, "..", "data", "taglines.jsonl"))
PORT = int(os.environ.get("PORT", "7860"))
QUESTION = ('SaaS landing page tagline: "{t}"\nIs this a high-quality tagline: clear, '
            'differentiated, memorable, and about value rather than just a product category? '
            'Answer Yes or No.')

LABELS = {}
REF_GOOD, REF_BAD = [], []
if os.path.exists(DATA_PATH):
    with open(DATA_PATH) as fh:
        for line in fh:
            row = json.loads(line)
            q, t = row.get("quality"), row["tagline"].strip()
            if q in (1, 2):
                LABELS[t] = "bad"
                REF_BAD.append(t)
            elif q in (4, 5):
                LABELS[t] = "good"
                REF_GOOD.append(t)

DEFAULT = REF_GOOD[:3] + REF_BAD[:3]
REF = {"ready": False}
LOCK = threading.Lock()

print("loading model %s ..." % MODEL_ID, flush=True)
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).eval()
patch = np.load(PATCH_PATH)
W = patch["w"].astype(np.float32)
Y = int(patch["Y"])
N = int(patch["N"])
DIR = (model.lm_head.weight[Y].detach().float().numpy()
       - model.lm_head.weight[N].detach().float().numpy()).astype(np.float32)


def margins(text):
    msgs = [{"role": "user", "content": QUESTION.format(t=text)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    b = tok(p, return_tensors="pt")
    with torch.no_grad():
        out = model.model(**b, output_hidden_states=True)
    h = out.hidden_states[-1][0, -1].float().numpy().astype(np.float32)
    z = float(h @ DIR)
    return z, z + float(h @ W)


def rows_for(texts):
    out = []
    for t in texts:
        zb, zp = margins(t)
        out.append({"text": t, "base": zb, "patched": zp, "label": LABELS.get(t.strip(), "")})
    return out


def rank(texts):
    rows = rows_for(texts)
    base = sorted(rows, key=lambda r: -r["base"])
    patched = sorted(rows, key=lambda r: -r["patched"])
    def good3(order):
        known = [r["label"] for r in order[:3] if r["label"]]
        return [sum(1 for l in known if l == "good"), len(known)]
    return {"base": base, "patched": patched, "base_top3": good3(base), "patched_top3": good3(patched)}


def build_ref():
    rows = rows_for(REF_GOOD + REF_BAD)
    tb = sorted(rows, key=lambda r: -r["base"])[:8]
    tp = sorted(rows, key=lambda r: -r["patched"])[:8]
    REF.update({"ready": True, "base": tb, "patched": tp,
                "good_base": sum(1 for r in tb if r["label"] == "good"),
                "good_patched": sum(1 for r in tp if r["label"] == "good"),
                "n": len(rows)})
    print("reference panel ready: base %d good, patched %d good" % (REF["good_base"], REF["good_patched"]), flush=True)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OHP demo: base ranking vs patched ranking</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0b1020;color:#e8ecf8;font:16px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:820px;margin:0 auto;padding:26px 18px 60px}
h1{font-size:23px;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 4px}
p.sub{color:#93a0c0;margin:0 0 20px;font-size:15px}
textarea{width:100%;box-sizing:border-box;min-height:130px;padding:12px;border-radius:10px;border:1px solid #2a3556;background:#131a2e;color:#e8ecf8;font:15px/1.5 inherit}
button{border:0;border-radius:10px;padding:12px 18px;font-size:16px;font-weight:600;background:#3d7bfd;color:#fff;cursor:pointer}
button:disabled{opacity:.55}
.row{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0 0}
.card{flex:1 1 320px;background:#131a2e;border:1px solid #2a3556;border-radius:12px;padding:14px 16px}
.card h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:#93a0c0;margin:0 0 10px;font-weight:600}
ol{margin:0;padding-left:22px}
li{margin:0 0 10px;font-size:15px}
.tag{font-size:11px;font-weight:700;letter-spacing:.04em;padding:2px 7px;border-radius:6px;margin-left:6px;vertical-align:1px}
.tag.good{background:#123a2c;color:#4fe0b0}
.tag.bad{background:#3a1620;color:#ff8a9b}
.note{color:#93a0c0;font-size:14px;margin-top:18px;border-top:1px solid #2a3556;padding-top:14px}
.sum{font-size:14px;color:#c9d4ee;margin-top:10px}
.err{color:#ff8a8a}
</style></head><body><main>
<h1>One model, two rankings</h1>
<p class="sub">Six taglines go in. The base model ranks them by its own Yes/No judgement; the OHP-patched model ranks the same six with the patch written into two rows of its output head. Labels come from the rated set the patch was fitted on.</p>
<textarea id="t">__DEFAULT__</textarea>
<div class="row"><button id="go">Rank them</button></div>
<div class="row">
<div class="card"><h3>Base model</h3><ol id="bo"></ol><div class="sum" id="bs"></div></div>
<div class="card"><h3>With OHP patch</h3><ol id="po"></ol><div class="sum" id="ps"></div></div>
</div>
<h2>The same two models on the whole rated set</h2>
<p class="sub" id="refsub">Computing on CPU, about a minute...</p>
<div class="row">
<div class="card"><h3>Base model, top 8</h3><ol id="rbo"></ol></div>
<div class="card"><h3>With OHP patch, top 8</h3><ol id="rpo"></ol></div>
</div>
<div class="note">Order comes from the model's Yes-minus-No margin for each tagline: no fine-tuning, no sampling, the same base weights. The patch adds a fixed vector learned from the rated set, so it moves the order without touching anything else. Labels come from the judge that rated the set, not from people.</div>
</main>
<script>
function list(el, rows){
  el.innerHTML = '';
  rows.forEach(function(r){
    const li = document.createElement('li');
    li.appendChild(document.createTextNode(r.text));
    if(r.label){
      const s = document.createElement('span');
      s.className = 'tag ' + r.label;
      s.textContent = r.label === 'good' ? 'GOOD' : 'BAD';
      li.appendChild(s);
    }
    el.appendChild(li);
  });
}
async function run(){
  const btn = document.getElementById('go');
  const texts = document.getElementById('t').value.split('\\n').map(function(s){return s.trim();}).filter(Boolean);
  if(texts.length < 2) return;
  btn.disabled = true; btn.textContent = 'Ranking...';
  try{
    const r = await fetch('/rank', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({lines: texts})});
    const d = await r.json();
    if(d.error) throw new Error(d.error);
    list(document.getElementById('bo'), d.base);
    list(document.getElementById('po'), d.patched);
    document.getElementById('bs').textContent = 'good in top 3: ' + d.base_top3[0] + ' of ' + d.base_top3[1] + ' labelled';
    document.getElementById('ps').textContent = 'good in top 3: ' + d.patched_top3[0] + ' of ' + d.patched_top3[1] + ' labelled';
  }catch(e){
    document.getElementById('bs').textContent = 'error: ' + e.message;
  }finally{
    btn.disabled = false; btn.textContent = 'Rank them';
  }
}
async function pollRef(){
  try{
    const d = await (await fetch('/ref')).json();
    if(!d.ready){
      setTimeout(pollRef, 3000);
      return;
    }
    list(document.getElementById('rbo'), d.base);
    list(document.getElementById('rpo'), d.patched);
    document.getElementById('refsub').textContent = 'Top 8 of the ' + d.n + ' rated taglines. ' + d.good_base + ' of the base model\\'s top 8 are rated good, ' + d.good_patched + ' of the patched model\\'s are.';
  }catch(e){ setTimeout(pollRef, 3000); }
}
document.getElementById('go').onclick = run;
run();
pollRef();
</script></body></html>
"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__DEFAULT__", "\n".join(DEFAULT)), "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, json.dumps({"ok": True, "model": MODEL_ID}), "application/json")
        elif self.path == "/ref":
            self._send(200, json.dumps(REF), "application/json")
        else:
            self._send(404, json.dumps({"error": "not found"}), "application/json")

    def do_POST(self):
        if self.path != "/rank":
            self._send(404, json.dumps({"error": "not found"}), "application/json")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n) or b"{}")
            lines = [l.strip() for l in (data.get("lines") or []) if l.strip()]
            if len(lines) < 2:
                self._send(400, json.dumps({"error": "send at least two taglines"}), "application/json")
                return
            if len(lines) > 12:
                self._send(400, json.dumps({"error": "up to 12 taglines"}), "application/json")
                return
            with LOCK:
                self._send(200, json.dumps(rank(lines)), "application/json")
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}), "application/json")


if __name__ == "__main__":
    threading.Thread(target=build_ref, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print("OHP demo ready: http://localhost:%d" % PORT, flush=True)
    srv.serve_forever()
