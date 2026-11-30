"""Read-only live progress and result views, served without external assets."""
from __future__ import annotations

from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dynamic MPE experiments</title>
<style>
:root{font-family:system-ui,-apple-system,sans-serif;color:#172438;background:#f5f7fa;font-size:14px}
*{box-sizing:border-box}body{margin:0}main{max-width:1300px;margin:auto;padding:30px 34px}
header{display:flex;align-items:flex-start;justify-content:space-between;gap:20px;border-bottom:1px solid #d6dce5;padding-bottom:22px}
h1{font-size:25px;font-weight:650;margin:4px 0 8px}h2{font-size:18px;font-weight:600;margin:0 0 16px}
p{line-height:1.55;margin:5px 0;color:#536176}small,.muted{color:#64748b}.status{font-size:12px;text-transform:uppercase;letter-spacing:.08em;background:#e6edf6;padding:8px 12px;white-space:nowrap}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:24px;margin:28px 0 15px}.value{font-size:27px;font-weight:600;margin:6px 0}
.bar{height:7px;background:#dce4ef;overflow:hidden}.bar div{background:#285da3;height:100%;transition:width .4s}
section{margin:32px 0}table{border-collapse:collapse;width:100%;font-size:12px}th{text-align:left;font-weight:600;color:#4c5c72}
td,th{padding:10px 12px;border-bottom:1px solid #dfe5ed;font-variant-numeric:tabular-nums}td:first-child,th:first-child{padding-left:0}
.panel{background:#fff;border:1px solid #dce3ec;padding:20px}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:22px}
.worker{border-left:3px solid #8ba6cb;padding:5px 15px;margin:10px 0}.worker b{font-weight:600}.bad{color:#a03131}
a{color:#285da3;text-decoration:none}a:hover{text-decoration:underline}.links{display:flex;gap:22px;font-size:12px}
select{border:1px solid #bfcbd9;background:white;padding:6px 10px;color:inherit;margin-bottom:14px}
svg{width:100%;height:auto}code{font-size:11px;word-break:break-all}.foot{border-top:1px solid #d6dce5;padding-top:16px;font-size:12px}
.pill{display:inline-block;margin:0 10px 4px 0;font-size:12px}button{cursor:pointer}
@media(max-width:750px){main{padding:20px}.stats{grid-template-columns:repeat(2,1fr)}.twocol{grid-template-columns:1fr}.scroll{overflow:auto}}
</style></head><body><main>
<header><div><small>REPRODUCIBLE SIMULATION STUDY</small><h1 id="name">Dynamic marginal policy effects</h1>
<p>Live progress, out-of-fold estimator comparisons, and saved paper outputs.</p></div><span id="state" class="status">Loading run</span></header>
<div id="progress"></div><div id="reference"></div><section id="workers"></section>
<section><h2>Configurations</h2><div class="scroll"><table><thead><tr><th>Design</th><th>Horizon T</th><th>n</th><th>Dimension</th><th>Completed / planned</th><th>Failed</th></tr></thead><tbody id="configs"></tbody></table></div></section>
<div id="results"></div><section id="events"></section><p class="foot" id="footer"></p>
</main><script>
const colors={direct:'#64748b',srw:'#bc7843',asrw:'#285da3',asrw_oracle_score:'#242f40'};
const labels={direct:'Direct',srw:'SRW',asrw:'ASRW',asrw_oracle_score:'ASRW (oracle score)'};
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const duration=x=>x==null?'—':x<60?Math.round(x)+'s':x<3600?Math.round(x/60)+' min':(x/3600).toFixed(1)+' h';
let payload={},selection='';
function chart(rows){
 const methods=['direct','srw','asrw','asrw_oracle_score'];const pts=rows.filter(r=>Number.isFinite(r.rmse));
 if(!pts.length)return '';
 const W=640,H=290,L=65,R=15,T=25,B=48, xs=pts.map(r=>+(r.T??r.horizon)),ys=pts.map(r=>r.rmse);
 let xmin=Math.min(...xs),xmax=Math.max(...xs),ymax=Math.max(...ys)*1.1;if(xmin==xmax){xmin-=1;xmax+=1}if(ymax===0)ymax=1;
 const x=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R),y=v=>H-B-v/ymax*(H-T-B);
 let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="RMSE by decision horizon">';
 for(let j=0;j<=4;j++){let v=ymax*j/4;s+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#e4e9f0"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" font-size="11" text-anchor="end" fill="#64748b">'+v.toFixed(2)+'</text>'}
 for(const v of [...new Set(xs)].sort((a,b)=>a-b))s+='<text x="'+x(v)+'" y="'+(H-B+20)+'" font-size="11" text-anchor="middle" fill="#64748b">'+v+'</text>';
 for(const m of methods){let rs=pts.filter(r=>r.method===m).sort((a,b)=>(a.T??a.horizon)-(b.T??b.horizon));
 if(!rs.length)continue;s+='<polyline fill="none" stroke="'+colors[m]+'" stroke-width="2" points="'+rs.map(r=>x(r.T??r.horizon)+','+y(r.rmse)).join(' ')+'"/>';
 for(const r of rs)s+='<circle cx="'+x(r.T??r.horizon)+'" cy="'+y(r.rmse)+'" r="3.2" fill="'+colors[m]+'"/>';}
 return s+'<text x="'+(W/2)+'" y="'+(H-5)+'" font-size="12" text-anchor="middle" fill="#536176">Decision horizon T (stages)</text><text transform="translate(16 '+(H/2)+') rotate(-90)" font-size="12" text-anchor="middle" fill="#536176">RMSE (welfare derivative units)</text></svg>';
}
function renderResults(rows){
 const node=document.getElementById('results');if(!rows.length){node.innerHTML='';return}
 const groups=[...new Set(rows.map(r=>JSON.stringify([r.design,r.n??r.sample_size,r.p??r.dimension,r.gamma])))];
 if(!groups.includes(selection))selection=groups[0];
 const selected=rows.filter(r=>JSON.stringify([r.design,r.n??r.sample_size,r.p??r.dimension,r.gamma])===selection);
 node.innerHTML='<section class="panel"><h2>Estimator RMSE across horizons</h2><select id="panel">'+groups.map(k=>{let a=JSON.parse(k);return '<option value="'+esc(k)+'" '+(k===selection?'selected':'')+'>'+esc(a[0])+' · n='+a[1]+' · p='+a[2]+' · γ='+a[3]+'</option>'}).join('')+'</select>'+chart(selected)+
 Object.keys(labels).map(m=>'<span class="pill" style="color:'+colors[m]+'">● '+labels[m]+'</span>').join('')+
 '<p><small>Source: completed replications in this run. These are interim estimates; paper figures include Monte Carlo uncertainty.</small></p></section>'+
 '<section><h2>Saved estimator summaries</h2><div class="links"><a href="/artifact/tables/summary.csv">Summary CSV</a><a href="/artifact/tables/summary.tex">LaTeX table</a><a href="/artifact/tables/paired_comparisons.csv">Paired comparisons</a></div><div class="scroll"><table><thead><tr><th>Design</th><th>T</th><th>n</th><th>Estimator</th><th>R valid</th><th>Bias</th><th>RMSE</th><th>Empirical SD</th><th>Mean SE</th><th>Coverage</th></tr></thead><tbody>'+
 rows.map(r=>'<tr><td>'+esc(r.design)+'</td><td>'+(r.T??r.horizon)+'</td><td>'+(r.n??r.sample_size)+'</td><td>'+esc(labels[r.method]??r.method)+'</td><td>'+r.n_valid+'</td><td>'+fmt(r.bias)+'</td><td>'+fmt(r.rmse)+'</td><td>'+fmt(r.empirical_sd)+'</td><td>'+fmt(r.mean_se)+'</td><td>'+fmt(r.coverage,2)+'</td></tr>').join('')+'</tbody></table></div></section>';
 document.getElementById('panel').onchange=e=>{selection=e.target.value;renderResults(payload.summary||[])};
}
function render(data){payload=data;const p=data.progress||{};document.getElementById('name').textContent=p.name||data.manifest?.name||'Dynamic marginal policy effects';
 document.getElementById('state').textContent=(p.state||'starting').replaceAll('_',' ');
 const done=(p.completed||0)+(p.failed||0),total=p.total||0;
 document.getElementById('progress').innerHTML='<div class="stats">'+[['Completed',p.completed??0],['Planned',total],['Active workers',p.active??0],['Elapsed',duration(p.elapsed_seconds)],['Estimated remaining',duration(p.eta_seconds)]].map(a=>'<div><small>'+a[0]+'</small><div class="value">'+a[1]+'</div></div>').join('')+'</div><div class="bar"><div style="width:'+(total?100*done/total:0)+'%"></div></div>';
 document.getElementById('reference').innerHTML=p.reference?'<p>Reference derivative: '+esc(p.reference.phase)+' · '+esc(p.reference.completed??'')+' / '+esc(p.reference.total??'')+' trajectories</p>':'';
 const active=(data.workers||[]).filter(w=>p.state==='running'&&w.state==='running');
 document.getElementById('workers').innerHTML=active.length?'<h2>Current training</h2>'+active.map(w=>'<div class="worker"><b>'+esc(w.config_id)+' · replication '+w.replication+'</b><p>'+esc(w.phase)+(w.nuisance?' · '+esc(w.nuisance):'')+(w.fold!=null?' · fold '+w.fold:'')+(w.stage!=null?' · stage '+w.stage:'')+(w.epoch!=null?' · epoch '+w.epoch:'')+' · '+duration(w.elapsed_seconds)+'</p></div>').join(''):'';
 document.getElementById('configs').innerHTML=(p.configurations||[]).map(c=>'<tr><td>'+esc(c.design)+'</td><td>'+c.horizon+'</td><td>'+c.sample_size+'</td><td>'+c.dimension+'</td><td>'+c.completed+' / '+c.total+'</td><td class="'+(c.failed?'bad':'')+'">'+c.failed+'</td></tr>').join('');
 renderResults(data.summary||[]);
 const events=(data.events||[]).slice(-8).reverse();document.getElementById('events').innerHTML=events.length?'<h2>Recent progress</h2>'+events.map(e=>'<p><small>'+esc(e.timestamp)+' · '+esc(e.event||e.state||e.phase)+' '+esc(e.config_id||'')+(e.replication!=null?' · replication '+e.replication:'')+(e.error?' · '+esc(e.error):'')+'</small></p>').join(''):'';
 document.getElementById('footer').textContent='Read-only dashboard · refreshed '+new Date().toLocaleTimeString()+' · exact configurations, seeds, per-replication contributions and failures are retained. Small pilots do not establish estimator dominance.';
}
async function update(){try{const response=await fetch('/api/status',{cache:'no-store'});render(await response.json())}catch(e){document.getElementById('state').textContent='Connection unavailable'}}update();setInterval(update,2500);
</script></body></html>"""


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, run_dir: Path, **kwargs):
        self.run_dir = run_dir
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send(HTML.encode(), "text/html; charset=utf-8")
        elif path == "/api/status":
            events = []
            try:
                with (self.run_dir / "events.jsonl").open("rb") as stream:
                    stream.seek(0, 2)
                    size = stream.tell()
                    stream.seek(max(0, size - 32000))
                    for line in stream.read().splitlines():
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            except OSError:
                pass
            payload = {
                "progress": _read_json(self.run_dir / "progress.json", {}),
                "manifest": _read_json(self.run_dir / "manifest.json", {}),
                "summary": _read_json(self.run_dir / "summary.json", []),
                "workers": [_read_json(path, {}) for path in (self.run_dir / "workers").glob("*.json")],
                "events": events[-20:],
            }
            self._send(json.dumps(payload, allow_nan=False).encode(), "application/json")
        elif path.startswith("/artifact/"):
            target = (self.run_dir / unquote(path[len("/artifact/"):])).resolve()
            if not target.is_relative_to(self.run_dir) or not target.is_file():
                self.send_error(404)
                return
            self._send(target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        else:
            self.send_error(404)

    def _send(self, body: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def serve_dashboard(run_dir: Path, port: int = 8765):
    run_dir = run_dir.resolve()
    handler = partial(DashboardHandler, run_dir=run_dir)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Dashboard: http://127.0.0.1:{server.server_port}  (read only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
