#!/usr/bin/env python
"""A 3D preview of a map session in the browser, from any bar, with the song (docs/TOOLKIT_PLAN.md v0.2).

`session.py <id> preview 33` writes `<session>/preview.html` beside the session's `song.ogg` and prints
its path; open it in any browser (file:// works, no server). The page draws the track from the player's
seat: notes fly in at the difficulty's jump speed and distance, coloured by hand with their cut arrows,
plus bombs, walls, arcs and chains. Controls: play/pause (space), start bar, speed, ←/→ = one bar.

It is a picture for checking readability and motion, not the game: no sabers, no lighting, and the
note approach is a straight line at constant speed (the game's jump curve is close but not identical).
"""

from __future__ import annotations

import json
import pathlib


def jump(njs: float, bpm: float, offset: float) -> tuple[float, float]:
    """(half-jump duration in beats, jump distance in metres), as the game computes them."""
    spb = 60.0 / bpm
    half = 4.0
    while njs * spb * half > 17.999:
        half /= 2
    half = max(half + offset, 0.25)
    return half, njs * spb * half * 2


def payload(s) -> dict:
    m = s.map()
    spb = s.spb
    hjd, jd = jump(float(s.meta["njs"]), float(s.meta["bpm"]), float(s.meta.get("offset", 0.0)))
    d = m.dat
    try:
        sw = s.swings()
    except (FileNotFoundError, RuntimeError):       # the analyzer isn't built, or there is no note yet: no sabers
        sw = []
    return {
        "warp": s.meta.get("warp") or [], "id": s.id, "bpm": s.meta["bpm"], "spb": spb, "off": s.off, "njs": s.meta["njs"], "hjd": hjd, "jd": jd,
        "notes": [[n["b"] * spb, n["x"], n["y"], n["c"], n["d"]] for n in sorted(d["colorNotes"], key=lambda n: n["b"])],
        "bombs": [[o["b"] * spb, o["x"], o["y"]] for o in d["bombNotes"]],
        "walls": [[o["b"] * spb, o["d"] * spb, o["x"], o.get("y", 0), o.get("w", 1), o.get("h", 5)] for o in d["obstacles"]],
        "arcs": [[a["b"] * spb, a["x"], a["y"], a["d"], a["tb"] * spb, a["tx"], a["ty"], a["tc"], a["c"], a.get("mu", 1)]
                 for a in d["sliders"]],
        "chains": [[c["b"] * spb, c["x"], c["y"], c["tb"] * spb, c["tx"], c["ty"], c["sc"], c["c"]] for c in d["burstSliders"]],
        "lights": [[e["b"] * spb, e["et"], e["i"], e.get("f", 1.0)] for e in d.get("basicBeatmapEvents", [])
                   if e["et"] in (0, 1, 2, 3, 4)],
        "swings": [[[x["b"] * spb, *x["entry"], *x["exit"]] for x in sorted(sw, key=lambda x: x["b"]) if x["c"] == c] for c in (0, 1)],
        "boost": [[e["b"] * spb, bool(e["o"])] for e in d.get("colorBoostBeatmapEvents", [])],
        "pal": s.meta.get("palette") or {"left": "#ff3b3b", "right": "#3b8bff", "env_left": "#c81414",
                                         "env_right": "#288ed2", "walls": "#ff3030",
                                         "boost_left": "#ff1f8f", "boost_right": "#00c8ff"},
        "env": s.meta.get("env", "DefaultEnvironment"),
    }


def sheet(s, a: int, b: int, tw: int = 400, motion: bool = False) -> str:
    """A PNG of the player's view, zoomed on the grid, one still per beat of bars a..b (a bar per row), via headless Chrome.
    motion: eight stills a bar with both sabers and the path they travelled since the still before."""
    import shutil
    import subprocess
    write(s, a)
    chrome = next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        return "no Chrome/Chromium found: open preview.html?sheet=a-b in a browser instead"
    out = s.dir / "sheets" / f"{'motion' if motion else 'bars'}_{a:03d}-{b:03d}.png"
    if hasattr(s, "src"):
        out = out.with_name(f"{s.id}_{out.name}")            # other people's maps share one folder
    out.parent.mkdir(exist_ok=True)
    n, th = (8, round(tw * 0.8)) if motion else (4, round(tw * 0.62))
    url = (s.dir / "preview.html").resolve().as_uri() + f"?sheet={a}-{b}&tw={tw}" + ("&motion=1" if motion else "")
    r = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--autoplay-policy=no-user-gesture-required", f"--window-size={tw * n},{th * (b - a + 1)}",
                        f"--screenshot={out}", "--virtual-time-budget=4000", url],
                       capture_output=True, text=True, timeout=120)
    if not out.exists():
        return f"sheet failed: {(r.stderr or r.stdout)[-400:]}"
    if motion:
        return f"{out}  (bars {a}-{b}: a still on every eighth; dot = saber tip now, line = its path since the last still, thick where it cuts; solid = just cut, outline = next)"
    return f"{out}  (bars {a}-{b}: one still per beat, taken when that beat's notes are 1.5 m away)"


def write(s, bar: int = 1) -> str:
    p = payload(s)
    html = PAGE.replace("__DATA__", json.dumps(p)).replace("__BAR__", str(int(bar)))
    out = s.dir / "preview.html"
    out.write_text(html)
    return (f"{out}\n(open in a browser; jump distance {p['jd']:.1f} m, half-jump {p['hjd']:g} beats, "
            f"NJS {p['njs']}; starts at bar {bar})")


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Map preview</title>
<style>
 body{margin:0;background:#0b0d12;color:#cfd6e4;font:14px system-ui,sans-serif;overflow:hidden}
 #bar{position:fixed;left:0;right:0;top:0;padding:8px 12px;background:#12151cdd;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 button,input,select{background:#1c212c;color:#e6ebf5;border:1px solid #333b4c;border-radius:6px;padding:4px 10px;font:inherit}
 #pos{font-variant-numeric:tabular-nums;min-width:170px}
 canvas{display:block}
</style></head><body>
<div id="bar"><button id="play">▶ play</button>
 <label>from bar <input id="from" type="number" min="1" value="__BAR__" style="width:5em"></label>
 <label>speed <select id="rate"><option>0.5</option><option>0.75</option><option selected>1</option></select></label>
 <span id="pos"></span><span id="info" style="opacity:.7"></span></div>
<canvas id="c"></canvas>
<audio id="a" src="song.ogg" preload="auto"></audio>
<script>
const D=__DATA__, au=document.getElementById('a');
let cv=document.getElementById('c'), g=cv.getContext('2d'), ZOOM=1, CY=0.55;   // camera zoom and horizon (sheet mode zooms in)
const LANE=0.6, LAYER=[0.35,0.95,1.55], EYE=1.55, BACK=1.3, VIEW=D.jd/2+2;
const COL=[D.pal.left,D.pal.right], ANG={0:180,1:0,2:90,3:270,4:135,5:225,6:45,7:315};
document.getElementById('info').textContent=`${D.id} · ${D.bpm.toFixed(2)} BPM · NJS ${D.njs} · JD ${D.jd.toFixed(1)} m · ${D.notes.length} notes · ${D.lights.length} lights · ${D.env}`;
// lights: the latest event per group decides its colour and brightness (on = steady, flash = bright then
// settles, fade = dies out over a second); boost swaps in the boost colours. A sketch of the stage, not the game's.
function hexA(h,a){const n=parseInt(h.slice(1),16);return `rgba(${n>>16&255},${n>>8&255},${n&255},${Math.max(0,Math.min(1,a)).toFixed(3)})`;}
function lastBefore(arr,t,pred){let lo=0,hi=arr.length-1,r=-1;while(lo<=hi){const m=(lo+hi)>>1;if(arr[m][0]<=t){r=m;lo=m+1;}else hi=m-1;}
 for(let i=r;i>=0;i--)if(pred(arr[i]))return arr[i];return null;}
function groupLight(grp,now){const e=lastBefore(D.lights,now,x=>x[1]===grp);if(!e||e[2]===0)return null;
 const v=e[2],dt=now-e[0],side=(v>=5&&v<=8)?0:1,f=e[3];let a;
 const m=v%4;if(m===2)a=f*(1+Math.max(0,0.6-dt*2));else if(m===3)a=f*Math.max(0,1-dt);else a=f;
 const b=lastBefore(D.boost,now,()=>true),boost=b&&b[1];
 const col=v>=9?'#ffffff':side===0?(boost?D.pal.boost_left:D.pal.env_left):(boost?D.pal.boost_right:D.pal.env_right);return [col,a];}
function stage(now){const W=cv.width,H=cv.height,hz=H*0.55;
 let L=groupLight(0,now);if(L){const gr=g.createLinearGradient(0,0,0,hz);gr.addColorStop(0,hexA(L[0],0.55*L[1]));gr.addColorStop(1,hexA(L[0],0));g.fillStyle=gr;g.fillRect(0,0,W,hz);}
 L=groupLight(1,now);if(L){g.strokeStyle=hexA(L[0],0.8*L[1]);g.lineWidth=6*devicePixelRatio;g.beginPath();g.ellipse(W/2,hz-H*0.12,W*0.22,H*0.16,0,0,7);g.stroke();}
 for(const [grp,x0] of [[2,0],[3,1]]){L=groupLight(grp,now);if(!L)continue;g.strokeStyle=hexA(L[0],0.75*L[1]);g.lineWidth=5*devicePixelRatio;
  for(let k=0;k<3;k++){g.beginPath();g.moveTo(x0?W*(0.98-k*0.05):W*(0.02+k*0.05),H);g.lineTo(x0?W*(0.62-k*0.04):W*(0.38+k*0.04),hz*0.1);g.stroke();}}
 L=groupLight(4,now);if(L){const gr=g.createRadialGradient(W/2,H*0.85,0,W/2,H*0.85,W*0.45);gr.addColorStop(0,hexA(L[0],0.45*L[1]));gr.addColorStop(1,hexA(L[0],0));g.fillStyle=gr;g.fillRect(0,hz,W,H-hz);}}
function resize(){cv.width=innerWidth*devicePixelRatio;cv.height=innerHeight*devicePixelRatio;}
addEventListener('resize',resize);resize();
// the notes live on the song's even clock; a band that wanders has its own (tempomap.py): S = recording to even, R = back
const bend=(t,a,b)=>{const w=D.warp;if(!w.length)return t;let i=1;while(i<w.length-1&&w[i][a]<t)i++;const p=w[i-1],q=w[i];return p[b]+(t-p[a])*(q[b]-p[b])/(q[a]-p[a]);};
const S=t=>bend(t,0,1),R=t=>bend(t,1,0);
const tBar=b=>(D.off+(b-1)*4)*D.spb, barOf=t=>(t/D.spb-D.off)/4+1;
function seekBar(b){au.currentTime=Math.max(0,R(tBar(b)-D.hjd*D.spb));}   // the bar's first notes just spawning
au.addEventListener('loadedmetadata',()=>seekBar(+document.getElementById('from').value));
const q=new URLSearchParams(location.search);if(q.has('bar'))document.getElementById('from').value=q.get('bar');
if(q.has('ahead'))au.addEventListener('loadedmetadata',()=>{au.currentTime+=+q.get('ahead');});   // for screenshots
document.getElementById('from').onchange=e=>seekBar(+e.target.value);
document.getElementById('rate').onchange=e=>au.playbackRate=+e.target.value;
const pb=document.getElementById('play');
pb.onclick=()=>{au.paused?au.play():au.pause();};
au.onplay=()=>pb.textContent='❚❚ pause'; au.onpause=()=>pb.textContent='▶ play';
addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();pb.click();}
 if(e.code==='ArrowRight')seekBar(Math.floor(barOf(S(au.currentTime)))+1);
 if(e.code==='ArrowLeft')seekBar(Math.max(1,Math.floor(barOf(S(au.currentTime)))-1));});
// world: x right, y up, z ahead of the player (m). Notes travel at constant speed: z = (t-now)*speed.
const speed=()=> (D.jd/2)/(D.hjd*D.spb);
function P(x,y,z){const W=cv.width,H=cv.height,f=H*0.5*ZOOM;const zz=z+BACK;if(zz<0.05)return null;
 return [W/2+x*f/zz, H*CY-(y-EYE)*f/zz, f/zz];}
function X(i){return (i-1.5)*LANE;}
function quad(pts,fill,stroke){g.beginPath();pts.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();
 if(fill){g.fillStyle=fill;g.fill();} if(stroke){g.strokeStyle=stroke;g.stroke();}}
function floor(now){g.strokeStyle='#263042';g.lineWidth=1*devicePixelRatio;
 for(let i=0;i<=4;i++){const a=P((i-2)*LANE,0,0),b=P((i-2)*LANE,0,VIEW);if(a&&b){g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke();}}
 const sp=speed();
 for(let b=Math.ceil(now/D.spb-D.off);;b++){const t=(D.off+b)*D.spb,z=(t-now)*sp;if(z>VIEW)break;if(z<0)continue;
  const a=P(-2*LANE,0,z),c=P(2*LANE,0,z);if(!a||!c)continue;g.strokeStyle=(b%4===0)?'#3b4a66':'#1d2535';
  g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(c[0],c[1]);g.stroke();}}
function note(n,now,sp){const [t,x,y,c,d]=n;const z=(t-now)*sp;if(z<-0.3||z>VIEW)return;
 const p=P(X(x),LAYER[y],z);if(!p)return;const s=0.42*p[2]/2;
 g.save();g.translate(p[0],p[1]);g.globalAlpha=z<0?0.25:1;
 g.fillStyle=COL[c];g.strokeStyle='#0008';g.lineWidth=2;g.beginPath();g.roundRect(-s,-s,2*s,2*s,s*0.25);g.fill();g.stroke();
 g.fillStyle='#fff';
 if(d===8){g.beginPath();g.arc(0,0,s*0.28,0,7);g.fill();}
 else{g.rotate(ANG[d]*Math.PI/180);g.beginPath();g.moveTo(-s*0.65,s*0.45);g.lineTo(s*0.65,s*0.45);g.lineTo(0,s*0.85);g.closePath();g.fill();}
 g.restore();}
function bomb(o,now,sp){const z=(o[0]-now)*sp;if(z<-0.3||z>VIEW)return;const p=P(X(o[1]),LAYER[o[2]],z);if(!p)return;
 g.fillStyle='#3a3d44';g.strokeStyle='#9aa3b5';g.beginPath();g.arc(p[0],p[1],0.2*p[2]/2,0,7);g.fill();g.stroke();}
function wall(o,now,sp){const [t,d,x,y,w,h]=o;let z0=(t-now)*sp,z1=(t+d-now)*sp;if(z1<0||z0>VIEW)return;z0=Math.max(z0,0);z1=Math.min(z1,VIEW);
 const x0=X(x)-LANE/2,x1=X(x+w-1)+LANE/2,y0=y===0?0:LAYER[Math.min(y,2)]-0.3,y1=Math.min(y0+h*0.4,2.2);
 const f=[P(x0,y0,z0),P(x1,y0,z0),P(x1,y1,z0),P(x0,y1,z0)],b=[P(x0,y0,z1),P(x1,y0,z1),P(x1,y1,z1),P(x0,y1,z1)];
 if(f.some(q=>!q)||b.some(q=>!q))return;g.lineWidth=2;
 const wc=D.pal.walls;quad(b,hexA(wc,0.1),hexA(wc,0.4));quad([f[0],f[3],b[3],b[0]],hexA(wc,0.13),null);quad([f[1],f[2],b[2],b[1]],hexA(wc,0.13),null);
 quad([f[3],f[2],b[2],b[3]],hexA(wc,0.13),null);quad(f,hexA(wc,0.19),hexA(wc,0.8));}
function curve(pts,col,w){g.strokeStyle=col;g.lineWidth=w;g.beginPath();let on=false;
 for(const q of pts){const p=P(...q);if(!p){on=false;continue;}on?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]);on=true;}g.stroke();}
function arc(a,now,sp){const [t,x,y,d,tt,tx,ty,tc,c,mu]=a;if((tt-now)*sp<0||(t-now)*sp>VIEW)return;
 const pts=[];for(let i=0;i<=24;i++){const u=i/24,z=((t+(tt-t)*u)-now)*sp;if(z<0||z>VIEW)continue;
  const ux=X(x)+(X(tx)-X(x))*u, uy=LAYER[y]+(LAYER[ty]-LAYER[y])*u+Math.sin(u*Math.PI)*0.35*mu;pts.push([ux,uy,z]);}
 curve(pts,COL[c]+'aa',4*devicePixelRatio);}
function chain(o,now,sp){const [t,x,y,tt,tx,ty,n,c]=o;for(let i=1;i<n;i++){const u=i/(n-1),tm=t+(tt-t)*u,z=(tm-now)*sp;if(z<-0.3||z>VIEW)continue;
 const p=P(X(x)+(X(tx)-X(x))*u,LAYER[y]+(LAYER[ty]-LAYER[y])*u,z);if(!p)continue;const s=0.14*p[2]/2;
 g.fillStyle=COL[c];g.fillRect(p[0]-s*1.6,p[1]-s*0.5,s*3.2,s);}}
// the sabers: each tip runs entry to exit through its cut and flows on into the next one (a curve that keeps its speed, so it
// follows through and comes back). A model of the path the cuts ask for, not a recording of a player.
function tip(c,t){const w=D.swings[c];if(!w.length)return null;let i=lastIdx(w,t);
 const half=k=>Math.min(0.06,0.3*Math.min(k>0?w[k][0]-w[k-1][0]:1,k<w.length-1?w[k+1][0]-w[k][0]:1));
 const seg=k=>{const h=half(k),s=w[k];return{a:s[0]-h,b:s[0]+h,p:[s[1],s[2]],q:[s[3],s[4]],v:[(s[3]-s[1])/(2*h),(s[4]-s[2])/(2*h)]};};
 if(i>=0&&t<=seg(i).b||i+1<w.length&&t>=seg(i+1).a){const s=seg(i>=0&&t<=seg(i).b?i:i+1),u=(t-s.a)/(s.b-s.a);return[s.p[0]+(s.q[0]-s.p[0])*u,s.p[1]+(s.q[1]-s.p[1])*u+LAYER[0],1];}
 const rest=[c?0.3:-0.3,0.6];const A=i>=0?seg(i):null,B=i+1<w.length?seg(i+1):null;
 const t0=A?A.b:B.a-0.5,t1=B?B.a:A.b+0.5,p0=A?A.q:rest,p1=B?B.p:rest,T=t1-t0,k=Math.min(T,0.22),u=Math.max(0,Math.min(1,(t-t0)/T));
 const m0=A?A.v.map(x=>x*k):[0,0],m1=B?B.v.map(x=>x*k):[0,0],a=2*u**3-3*u**2+1,b=u**3-2*u**2+u,e=-2*u**3+3*u**2,f=u**3-u**2;
 return[0,1].map(j=>a*p0[j]+b*m0[j]+e*p1[j]+f*m1[j]+(j?LAYER[0]:0)).concat(0);}
function lastIdx(w,t){let lo=0,hi=w.length-1,r=-1;while(lo<=hi){const m=(lo+hi)>>1;if(w[m][0]<=t){r=m;lo=m+1;}else hi=m-1;}return r;}
let TRAIL=0.14, SABERS=true;
function sabers(now){for(const c of [0,1]){const q=tip(c,now);if(!q)continue;
  let last=null;for(let i=16;i>=0;i--){const a=tip(c,now-TRAIL*i/16),p=P(a[0],a[1],0);if(last&&p){g.strokeStyle=hexA(COL[c],(a[2]?0.95:0.45)*(1-i/22));g.lineWidth=(a[2]?7:3)*devicePixelRatio;g.beginPath();g.moveTo(last[0],last[1]);g.lineTo(p[0],p[1]);g.stroke();}last=p;}
  const hx=(c?0.28:-0.28)*0.6+q[0]*0.4,hy=0.95*0.6+q[1]*0.4,h=P(hx,hy,-0.55),p=P(q[0],q[1],0.1);
  if(h&&p){g.lineCap='round';g.strokeStyle=COL[c];g.lineWidth=9*devicePixelRatio;g.beginPath();g.moveTo(h[0],h[1]);g.lineTo(p[0],p[1]);g.stroke();
   g.strokeStyle='#ffffffcc';g.lineWidth=3*devicePixelRatio;g.stroke();g.lineCap='butt';}}}
function draw(now){const sp=speed();g.clearRect(0,0,cv.width,cv.height);stage(now);floor(now);
 const lo=now-0.4,hi=now+VIEW/sp;
 D.walls.forEach(o=>wall(o,now,sp));D.arcs.forEach(a=>arc(a,now,sp));
 const vis=D.notes.filter(n=>n[0]>lo&&n[0]<hi).sort((a,b)=>b[0]-a[0]);
 D.bombs.filter(o=>o[0]>lo&&o[0]<hi).forEach(o=>bomb(o,now,sp));D.chains.forEach(o=>chain(o,now,sp));vis.forEach(n=>note(n,now,sp));if(SABERS)sabers(now);}
function frame(){const at=au.currentTime,now=S(at);draw(now);
 const b=barOf(now),bi=Math.floor(b),bt=Math.floor((b-bi)*4)+1;
 document.getElementById('pos').textContent=`bar ${bi}.${bt} · ${Math.floor(at/60)}:${(at%60).toFixed(1).padStart(4,'0')}`;
 requestAnimationFrame(frame);}
// sheet mode (?sheet=a-b): one still per beat of bars a..b, a bar per row, zoomed on the grid and taken when
// that beat's notes are 1.5 m from the player (the next beat or so shows behind them); the label is the beat. For reviewing a whole passage in 3D at once (session.py <id> sheet a-b).
// the grid seen straight on: notes cut since the last still (solid) and the next ones (outline), both tips' paths since then
function front(t0,t1){const W=cv.width,H=cv.height,k=W/3.5,XX=x=>W/2+x*k,YY=y=>H*0.93-y*k*1.0;
 g.strokeStyle='#2a3346';g.lineWidth=1;for(let i=0;i<4;i++)for(let j=0;j<3;j++)g.strokeRect(XX(X(i)-0.3),YY(LAYER[j]+0.3),0.6*k,0.6*k);
 const box=(n,fill)=>{const s=0.2*k;g.save();g.translate(XX(X(n[1])),YY(LAYER[n[2]]));if(n[4]!==8)g.rotate(ANG[n[4]]*Math.PI/180);
  g.globalAlpha=fill?0.55:0.8;g.strokeStyle=g.fillStyle=COL[n[3]];g.lineWidth=1.5;fill?g.fillRect(-s,-s,2*s,2*s):g.strokeRect(-s,-s,2*s,2*s);
  g.fillStyle=fill?'#fff':COL[n[3]];g.beginPath();if(n[4]===8)g.arc(0,0,s*0.3,0,7);else{g.moveTo(-s*0.6,s*0.35);g.lineTo(s*0.6,s*0.35);g.lineTo(0,s*0.85);}g.fill();g.restore();};
 // a chain's links, from its head to the tail cell
 const links=(o,fill)=>{const [t,x,y,tt,tx,ty,n,c]=o,s=0.13*k;g.globalAlpha=fill?0.9:0.7;g.strokeStyle=g.fillStyle=COL[c];g.lineWidth=1.5;const a=Math.atan2(YY(LAYER[ty])-YY(LAYER[y]),XX(X(tx))-XX(X(x)))+Math.PI/2;
  for(let i=1;i<n;i++){const u=i/(n-1);g.save();g.translate(XX(X(x)+(X(tx)-X(x))*u),YY(LAYER[y]+(LAYER[ty]-LAYER[y])*u));g.rotate(a);fill?g.fillRect(-s,-s*0.22,2*s,s*0.44):g.strokeRect(-s,-s*0.22,2*s,s*0.44);g.restore();}g.globalAlpha=1;};
 const e=0.03,st=t1-t0;D.notes.forEach(n=>{if(n[0]>t1+e&&n[0]<=t1+st+e)box(n,false);});
 D.chains.forEach(o=>{if(o[0]>t0+e&&o[0]<=t1+e)links(o,true);else if(o[0]>t1+e&&o[0]<=t1+st+e)links(o,false);});D.notes.forEach(n=>{if(n[0]>t0+e&&n[0]<=t1+e)box(n,true);});
 for(const c of [0,1]){let last=null;const N=40;g.lineCap='round';for(let i=0;i<=N;i++){const a=tip(c,t0+e+(t1-t0)*i/N);if(!a)break;const p=[XX(a[0]),YY(a[1])];
   if(last){g.strokeStyle=hexA(COL[c],0.35+0.65*i/N);g.lineWidth=(a[2]?6:1.5)*W/230;g.beginPath();g.moveTo(...last);g.lineTo(...p);g.stroke();}last=p;}
  if(last){g.fillStyle='#fff';g.beginPath();g.arc(last[0],last[1],3.4*W/230,0,7);g.fill();g.fillStyle=COL[c];g.beginPath();g.arc(last[0],last[1],2.2*W/230,0,7);g.fill();}g.lineCap='butt';}}
// &motion=1: eight stills a bar, taken just after each eighth
if(q.has('sheet')){const MO=q.has('motion'),N=MO?8:4,[a,b]=q.get('sheet').split('-').map(Number),TW=+(q.get('tw')||400),TH=Math.round(TW*(MO?0.8:0.62));SABERS=MO;TRAIL=D.spb/2;
 removeEventListener('resize',resize);document.getElementById('bar').style.display='none';const main=cv,mg=g;main.width=TW*N;main.height=TH*(b-a+1);
 main.style.width=main.width+'px';main.style.height=main.height+'px';mg.fillStyle='#0b0d12';mg.fillRect(0,0,main.width,main.height);
 const off=document.createElement('canvas');off.width=TW;off.height=TH;
 for(let bar=a;bar<=b;bar++)for(let bt=0;bt<N;bt++){const t=(D.off+(bar-1)*4+bt*4/N)*D.spb-(MO?0:1.5/speed());
  cv=off;g=off.getContext('2d');g.fillStyle='#0b0d12';g.fillRect(0,0,TW,TH);if(MO)front(t-D.spb/2,t);else{ZOOM=2.4;CY=0.3;draw(t);ZOOM=1;CY=0.55;}cv=main;g=mg;
  const x=bt*TW,y=(bar-a)*TH;mg.drawImage(off,x,y);mg.strokeStyle='#333b4c';mg.strokeRect(x+0.5,y+0.5,TW-1,TH-1);
  mg.fillStyle='#e6ebf5';mg.font='bold 22px system-ui';mg.fillText(MO?`${bar}.${(bt>>1)+1}.${bt%2*2}`:`${bar}.${bt+1}`,x+10,y+28);}
 document.title='sheet-ready';}
else frame();
</script></body></html>
"""
