#!/usr/bin/env python3
"""Zero-dependency web dashboard for llama-server (Qwen4 engine).

Serves a dark, auto-refreshing page at :8090 that polls the upstream
llama-server endpoints (/health, /props, /slots, /metrics) and shows:
status, model/context, slot activity, prompt/decode token counters and a
live tokens/s sparkline. No third-party packages required.

Env: LLAMA_URL (default http://127.0.0.1:8080), DASH_PORT (8090),
     POLL_SECONDS (2).
"""
import json
import os
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080").rstrip("/")
DASH_PORT = int(os.environ.get("DASH_PORT", "8090"))
POLL = float(os.environ.get("POLL_SECONDS", "2"))

state = {"ts": 0, "ok": False, "error": None, "health": None, "props": None,
         "slots": [], "metrics": {}, "decode_tps": [], "prompt_tps": [],
         "counters": {"prompt": 0, "decode": 0}, "prev": None}
lock = threading.Lock()


def fetch(path, timeout=3):
    req = urllib.request.Request(LLAMA_URL + path, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body


def parse_metrics(text):
    out = {}
    if not isinstance(text, str):
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def poll_loop():
    while True:
        try:
            health = fetch("/health")
            props = fetch("/props")
            slots = fetch("/slots")
            metrics = parse_metrics(fetch("/metrics"))
            prompt_total = sum(v for k, v in metrics.items()
                               if "prompt" in k and "total" in k)
            decode_total = sum(v for k, v in metrics.items()
                               if ("predicted" in k or "decode" in k) and "total" in k)
            now = time.time()
            with lock:
                prev = state["prev"]
                if prev:
                    dt = max(now - prev[0], 1e-6)
                    dp = prompt_total - prev[1]
                    dd = decode_total - prev[2]
                    if dp > 0:
                        state["prompt_tps"].append((now, dp / dt))
                    if dd > 0:
                        state["decode_tps"].append((now, dd / dt))
                state["prev"] = (now, prompt_total, decode_total)
                state["counters"] = {"prompt": prompt_total, "decode": decode_total}
                for key in ("decode_tps", "prompt_tps"):
                    state[key] = state[key][-60:]
                state.update({"ts": now, "ok": True, "error": None, "health": health,
                              "props": props, "slots": slots, "metrics": metrics})
        except Exception as exc:  # noqa: BLE001 - dashboard should never die
            with lock:
                state.update({"ts": time.time(), "ok": False, "error": str(exc)})
        time.sleep(POLL)


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 engine dashboard</title>
<style>
:root{--bg:#0f1117;--card:#171a23;--fg:#e8eaf0;--dim:#9aa0ad;--ok:#3ecf8e;--bad:#ef5b5b;--accent:#5aa9ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans SC",sans-serif}
header{display:flex;align-items:center;gap:12px;padding:18px 24px;border-bottom:1px solid #232838}
h1{font-size:18px;margin:0;font-weight:650}.pill{padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600}
.on{background:rgba(62,207,142,.16);color:var(--ok)}.off{background:rgba(239,91,91,.16);color:var(--bad)}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;padding:24px}
.card{background:var(--card);border:1px solid #232838;border-radius:14px;padding:16px}
.card h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:0 0 10px}
.big{font-size:30px;font-weight:700}.unit{font-size:13px;color:var(--dim);margin-left:4px}
table{width:100%;border-collapse:collapse}td{padding:4px 0;border-bottom:1px solid #202634;font-size:13px}
td:last-child{text-align:right;color:var(--dim)}canvas{width:100%;height:90px;display:block}
footer{color:var(--dim);padding:0 24px 24px;font-size:12px}
</style></head><body>
<header><h1>Qwen4-35B-A3B engine</h1><span id="status" class="pill off">connecting…</span>
<span id="model" style="color:var(--dim)"></span></header>
<main>
 <section class="card"><h2>Decode</h2><div><span id="dps" class="big">—</span><span class="unit">tok/s</span></div>
  <canvas id="chart" width="600" height="90"></canvas></section>
 <section class="card"><h2>Prompt</h2><div><span id="pps" class="big">—</span><span class="unit">tok/s</span></div>
  <table><tr><td>prompt tokens</td><td id="ptot">—</td></tr><tr><td>decoded tokens</td><td id="dtot">—</td></tr></table></section>
 <section class="card"><h2>Runtime</h2><table>
  <tr><td>context</td><td id="ctx">—</td></tr><tr><td>slots busy</td><td id="busy">—</td></tr>
  <tr><td>backend</td><td id="backend">—</td></tr></table></section>
 <section class="card"><h2>Slots</h2><table id="slots"></table></section>
</main>
<footer>auto-refresh 2s · upstream <span id="up"></span> · tokens/s measured from /metrics counters</footer>
<script>
const $=id=>document.getElementById(id);
function fmt(n){return n==null||isNaN(n)?'—':(n>=100?(Math.round(n)).toLocaleString():n.toFixed(1))}
function draw(points){
  const c=$('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
  x.strokeStyle='#202634';x.lineWidth=1;for(let i=1;i<4;i++){const y=c.height*i/4;x.beginPath();x.moveTo(0,y);x.lineTo(c.width,y);x.stroke();}
  if(!points.length)return;const max=Math.max(...points,1);
  x.strokeStyle='#5aa9ff';x.lineWidth=2;x.beginPath();
  points.forEach((v,i)=>{const px=points.length<2?0:i*(c.width/(points.length-1));const py=c.height-(v/max)*(c.height-8)-4;i?x.lineTo(px,py):x.moveTo(px,py);});
  x.stroke();
}
async function tick(){
  try{
    const r=await fetch('/api/state',{cache:'no-store'});const s=await r.json();
    $('status').textContent=s.ok?'online':'offline';$('status').className='pill '+(s.ok?'on':'off');
    $('up').textContent=s.upstream||'';
    const p=s.props||{};const model=(p.model_path||'').split('/').pop();
    $('model').textContent=model?('· '+model):'';
    $('ctx').textContent=p.n_ctx||'—';
    $('backend').textContent=(p.devices&&p.devices[0]&&p.devices[0].name)||'—';
    const slots=s.slots||[];const busy=slots.filter(x=>x.is_processing).length;
    $('busy').textContent=busy+' / '+slots.length;
    $('slots').innerHTML=slots.map((x,i)=>`<tr><td>slot ${i}</td><td>${x.is_processing?'busy':'idle'} · n_ctx ${x.n_ctx??'—'}</td></tr>`).join('')||'<tr><td>no slots</td><td>—</td></tr>';
    const dt=s.decode_tps||[],pt=s.prompt_tps||[];
    $('dps').textContent=dt.length?fmt(dt[dt.length-1]):'—';
    $('pps').textContent=pt.length?fmt(pt[pt.length-1]):'—';
    $('ptot').textContent=fmt(s.counters?.prompt);$('dtot').textContent=fmt(s.counters?.decode);
    draw(dt.map(x=>x[1]));
    if(!s.ok)$('status').title=s.error||'';
  }catch(e){$('status').textContent='dashboard error';$('status').className='pill off';}
}
setInterval(tick,2000);tick();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/api/state":
            with lock:
                out = dict(state)
            out["upstream"] = LLAMA_URL
            return self._send(200, json.dumps(out))
        if self.path == "/healthz":
            return self._send(200, b"ok", "text/plain")
        return self._send(404, b"not found", "text/plain")

    def log_message(self, *args):  # quiet
        pass


def main():
    threading.Thread(target=poll_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", DASH_PORT), Handler)
    print(f"dashboard: http://0.0.0.0:{DASH_PORT}  upstream {LLAMA_URL}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
