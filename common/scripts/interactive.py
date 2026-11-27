"""
Interactive pyvis pages, restyled as a gallery piece.

* Uses the exact same layouts + palette as the posters (physics is OFF by default, so the page
  opens already composed; flip "Physics" to make it breathe).
* Dark / paper theme toggle, glowing nodes, curved gradient edges, styled tooltips.
* Click a node to trace its connections, click a legend swatch to isolate a batch,
  zoom in to reveal every label.
* "Download SVG" exports exactly what is on screen (current positions, theme) as a vector file.
"""
import html as _html
import json
import math

from pyvis.network import Network

from art_common import (BATCH_ORDER, COPY, THEMES, batch_color, first_name, quad_curve,
                        radial_tree_layout)
from common import ROOT_ID

TREE_SCALE, FRIEND_SCALE = 330, 820
FONT_STACK = "Inter, 'Helvetica Neue', Helvetica, Arial, system-ui, sans-serif"


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def _tip(name, ident, batch, color, rows):
    body = "".join(f"<div class='r'><span>{_html.escape(k)}</span><b>{_html.escape(str(v))}</b></div>" for k, v in rows)
    return (f"<div class='tt'><div class='n'>{_html.escape(name)}</div>"
            f"<div class='i'><i style='background:{color}'></i>{_html.escape(ident)} · {_html.escape(batch)}</div>{body}</div>")


# ─────────────────────────────────────────────────────────────────────────────
# spec builders  (node/edge dicts consumed by _write_page)
# ─────────────────────────────────────────────────────────────────────────────
def tree_specs(G_ref):
    pos, depth, theta = radial_tree_layout(G_ref)
    out = dict(G_ref.out_degree())
    nodes, edges = [], []
    for n, d in G_ref.nodes(data=True):
        b = d.get("batch", "Other / External")
        r = 30 if n == ROOT_ID else 7 + 4.6 * math.sqrt(out[n])
        nm = first_name(d.get("name"), n)
        rows = [("Referrals made", out[n]), ("Generation", depth[n])]
        if d.get("pors") and d["pors"] != "None":
            rows.append(("PoRs", d["pors"][:70]))
        nodes.append(dict(id=n, x=pos[n][0] * TREE_SCALE, y=-pos[n][1] * TREE_SCALE, r=r, batch=b,
                          label=nm if n != ROOT_ID else "ORIGIN", hub=out[n] > 0,
                          tip=_tip(nm if n != ROOT_ID else "Origin", n, b, batch_color("dark", b), rows)))
    for i, (u, v) in enumerate(G_ref.edges()):
        edges.append(dict(id=f"e{i}", **{"from": u, "to": v}, w=1.5 if u != ROOT_ID else 1.0,
                          op=0.85 if u != ROOT_ID else 0.62, round=0.10))
    return nodes, edges


def friend_specs(G_friend, pos):
    indeg = dict(G_friend.in_degree())
    nodes, edges = [], []
    for n, d in G_friend.nodes(data=True):
        b = d.get("batch", "Other / External")
        resp = bool(d.get("respondent"))
        r = (3.6 + 2.6 * math.sqrt(indeg[n])) * (1 if resp else 0.8)
        nm = first_name(d.get("name"), n)
        rows = [("Named as a friend by", indeg[n]), ("Responded", "yes" if resp else "no")]
        nodes.append(dict(id=n, x=pos[n][0] * FRIEND_SCALE, y=-pos[n][1] * FRIEND_SCALE, r=r, batch=b,
                          label=nm, hub=indeg[n] >= 4, dim=not resp,
                          tip=_tip(nm, n, b, batch_color("dark", b), rows)))
    for i, (u, v) in enumerate(G_friend.edges()):
        mutual = G_friend.has_edge(v, u)
        edges.append(dict(id=f"e{i}", **{"from": u, "to": v}, w=1.6 if mutual else 0.8,
                          op=0.9 if mutual else 0.55, round=0.13))
    return nodes, edges


def overlay_specs(G_friend, G_ref, pos):
    ref_out = dict(G_ref.out_degree())
    tx = [(u, v) for u, v in G_ref.edges() if u != ROOT_ID and u in pos and v in pos]
    tx_pairs = {frozenset(e) for e in tx}
    friend_pairs = {frozenset(e) for e in G_friend.edges()}
    meta = lambda n: G_friend.nodes.get(n) or G_ref.nodes.get(n) or {}
    nodes, edges = [], []
    for n in (set(G_friend.nodes()) | set(G_ref.nodes())) - {ROOT_ID}:
        if n not in pos:
            continue
        d = meta(n)
        b = d.get("batch", "Other / External")
        nm = first_name(d.get("name"), n)
        rows = [("Referrals made", ref_out.get(n, 0)), ("Named as a friend by", G_friend.in_degree(n) if n in G_friend else 0)]
        nodes.append(dict(id=n, x=pos[n][0] * FRIEND_SCALE, y=-pos[n][1] * FRIEND_SCALE, r=4.2 + 4.8 * math.sqrt(ref_out.get(n, 0)),
                          batch=b, label=nm, hub=ref_out.get(n, 0) >= 2,
                          tip=_tip(nm, n, b, batch_color("dark", b), rows)))
    i = 0
    for u, v in G_friend.edges():
        if frozenset((u, v)) in tx_pairs:
            edges.append(dict(id=f"e{i}", **{"from": u, "to": v}, w=3.2, op=0.95, round=0.13, kind="strong"))
        else:
            edges.append(dict(id=f"e{i}", **{"from": u, "to": v}, w=0.9, op=1.0, round=0.13, kind="base"))
        i += 1
    for u, v in tx:
        if frozenset((u, v)) not in friend_pairs:
            edges.append(dict(id=f"e{i}", **{"from": u, "to": v}, w=2.6, op=0.95, round=0.10, kind="weak", dashes=True))
            i += 1
    return nodes, edges


# ─────────────────────────────────────────────────────────────────────────────
# page writer
# ─────────────────────────────────────────────────────────────────────────────
def _edge_colors(kind_edge, a, theme, u_hex=None, v_hex=None):
    T = THEMES[theme]
    if kind_edge == "strong":
        c = T["strong"]
    elif kind_edge == "weak":
        c = T["weak"]
    elif kind_edge == "base":
        c = T["edge_base"]
        a = 0.30 if theme == "dark" else 0.40
    else:
        return {"inherit": "both", "opacity": a}
    return {"color": c, "highlight": c, "hover": c, "inherit": False, "opacity": a}


def _write_page(kind, nodes, edges, stats, size_note, out_path, extra_key=""):
    title, subtitle = COPY[kind]
    net = Network(height="100vh", width="100%", directed=True, bgcolor="#05070D", cdn_resources="in_line")
    net.set_options(json.dumps({
        "nodes": {"shape": "dot", "borderWidth": 1.6, "borderWidthSelected": 3,
                  "font": {"face": FONT_STACK, "size": 15, "color": "#EEF1F8", "strokeWidth": 5, "strokeColor": "#05070D"}},
        "edges": {"smooth": {"enabled": True, "type": "curvedCW", "roundness": 0.13},
                  "arrows": {"to": {"enabled": True, "scaleFactor": 0.32}},
                  "selectionWidth": 0, "hoverWidth": 0, "chosen": False},
        "interaction": {"hover": True, "tooltipDelay": 40, "zoomSpeed": 0.55, "selectConnectedEdges": False,
                        "navigationButtons": False, "keyboard": {"enabled": True}, "multiselect": False},
        "physics": {"enabled": False, "stabilization": False,
                    "barnesHut": {"gravitationalConstant": -3500, "centralGravity": 0.3, "springLength": 95,
                                  "springConstant": 0.05, "damping": 0.88}},
        "layout": {"improvedLayout": False},
    }))

    node_meta, edge_meta, counts = {}, {}, {}
    for n in nodes:
        cd, cl = batch_color("dark", n["batch"]), batch_color("light", n["batch"])
        node_meta[n["id"]] = dict(batch=n["batch"], cd=cd, cl=cl, label=n["label"], hub=n["hub"], r=round(n["r"], 2),
                                  dim=n.get("dim", False))
        if n["id"] != ROOT_ID:
            counts[n["batch"]] = counts.get(n["batch"], 0) + 1
        glow = _rgba(cd, 0.55)
        net.add_node(
            n["id"], label=n["label"] if n["hub"] else " ", x=round(n["x"], 2), y=round(n["y"], 2), size=n["r"],
            title=n["tip"], physics=True,
            color={"background": cd, "border": "#05070D", "highlight": {"background": cd, "border": "#fff"},
                   "hover": {"background": cd, "border": "#fff"}},
            opacity=0.62 if n.get("dim") else 1.0,
            shadow={"enabled": True, "color": glow, "size": round(n["r"] * 1.8 + 8), "x": 0, "y": 0},
            font={"size": 17 if n["id"] == ROOT_ID or n["r"] > 14 else 13},
            borderWidth=2.2 if n["id"] == ROOT_ID else 1.6,
        )
    for e in edges:
        dark = _edge_colors(e.get("kind", "grad"), e["op"], "dark")
        light = _edge_colors(e.get("kind", "grad"), min(e["op"] + 0.08, 1) if e.get("kind", "grad") == "grad" else e["op"], "light")
        edge_meta[e["id"]] = dict(w=e["w"], dark=dark, light=light, round=e["round"], dashes=e.get("dashes", False),
                                  kind=e.get("kind", "grad"))
        net.add_edge(e["from"], e["to"], id=e["id"], width=e["w"], color=dark,
                     smooth={"enabled": True, "type": "curvedCW", "roundness": e["round"]},
                     dashes=[2, 7] if e.get("dashes") else False)

    legend = [dict(batch=b, label=("Origin" if b == "Origin" else "External" if b == "Other / External" else b.replace("Batch ", "")),
                   cd=batch_color("dark", b), cl=batch_color("light", b), n=counts.get(b, 0))
              for b in BATCH_ORDER if counts.get(b) or (b == "Origin" and ROOT_ID in node_meta)]
    cfg = dict(kind=kind, title=title, subtitle=subtitle, stats=stats, sizeNote=size_note, extra=extra_key,
               nodes=node_meta, edges=edge_meta, legend=legend,
               themes={k: {x: THEMES[k][x] for x in ("bg_center", "bg_edge", "text", "muted", "accent", "halo")} for k in THEMES},
               font=FONT_STACK)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(out_path), notebook=False)
    page = out_path.read_text(encoding="utf-8")
    page = page.replace("</head>", HEAD_INJECT + "</head>", 1)
    page = page.replace("</body>", BODY_INJECT.replace("__CFG__", json.dumps(cfg)) + "</body>", 1)
    out_path.write_text(page, encoding="utf-8")


def render_transmission(G_ref, out_dir):
    nodes, edges = tree_specs(G_ref)
    out = dict(G_ref.out_degree())
    direct = out.get(ROOT_ID, 0)
    n_resp = sum(1 for _, d in G_ref.nodes(data=True) if d.get("respondent"))
    stats = f"{n_resp} participants · {direct} direct from origin · {G_ref.number_of_edges() - direct} peer-to-peer"
    _write_page("transmission", nodes, edges, stats, "referrals made", out_dir / "transmission_network.html")


def render_friendship(G_friend, pos, out_dir):
    nodes, edges = friend_specs(G_friend, pos)
    mutual = sum(1 for u, v in G_friend.edges() if G_friend.has_edge(v, u)) // 2
    n_resp = sum(1 for _, d in G_friend.nodes(data=True) if d.get("respondent"))
    stats = f"{n_resp} respondents · {G_friend.number_of_nodes()} people · {G_friend.number_of_edges()} friendships · {mutual} mutual"
    _write_page("friendship", nodes, edges, stats, "friends who named them", out_dir / "friend_network.html")


def render_overlay(G_friend, G_ref, pos, out_dir):
    nodes, edges = overlay_specs(G_friend, G_ref, pos)
    weak = sum(1 for e in edges if e.get("kind") == "weak")
    strong = sum(1 for e in edges if e.get("kind") == "strong")
    n_tx = weak + strong
    stats = f"{n_tx} peer transmissions · {strong} along friendships ({strong / max(n_tx, 1):.0%}) · {weak} across weak ties ({weak / max(n_tx, 1):.0%})"
    _write_page("overlay", nodes, edges, stats, "referrals made", out_dir / "propagation_on_friendship.html",
                extra_key="red: along a friendship · violet dotted: across a weak tie")


# ─────────────────────────────────────────────────────────────────────────────
# HTML / CSS / JS injected into the pyvis page
# ─────────────────────────────────────────────────────────────────────────────
HEAD_INJECT = """
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{--bg0:#111A33;--bg1:#04060C;--text:#EEF1F8;--muted:#8D97AE;--accent:#F2C879;--glass:rgba(12,17,34,.58);--line:rgba(255,255,255,.12)}
body.light{--bg0:#FBF8F1;--bg1:#E9E1D0;--text:#1A1E2B;--muted:#6A6E7B;--accent:#9A6B1F;--glass:rgba(255,252,245,.72);--line:rgba(0,0,0,.14)}
html,body{margin:0;height:100%;overflow:hidden;color:var(--text);font-family:Inter,'Helvetica Neue',Arial,system-ui,sans-serif;
  background:radial-gradient(ellipse 75% 62% at 50% 46%,var(--bg0),var(--bg1)) fixed !important}
.card{border:0 !important;background:transparent !important;width:100% !important;margin:0 !important;border-radius:0 !important}
#mynetwork{position:fixed !important;inset:0;width:100% !important;height:100% !important;border:0 !important;background:transparent !important}
body::after{content:"";position:fixed;inset:14px;border:1px solid var(--accent);opacity:.38;pointer-events:none;z-index:5}
body::before{content:"";position:fixed;inset:19px;border:1px solid var(--accent);opacity:.18;pointer-events:none;z-index:5}
.ui{position:fixed;z-index:10;pointer-events:none}.ui *{pointer-events:auto}
#ttl{left:46px;top:40px}
#ttl h1{margin:0;font-weight:300;font-size:clamp(20px,3vw,38px);letter-spacing:.3em;text-transform:uppercase}
#ttl p{margin:10px 0 0;color:var(--muted);font-size:clamp(11px,1.2vw,14px);letter-spacing:.02em}
#ttl i{display:block;width:62px;height:2px;background:var(--accent);margin-top:16px}
#tools{right:44px;top:40px;display:flex;gap:8px}
.btn{font:500 11.5px Inter,system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:var(--text);background:var(--glass);
  border:1px solid var(--line);padding:9px 13px;border-radius:999px;cursor:pointer;backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:.18s}
.btn:hover{border-color:var(--accent);color:var(--accent)}.btn.on{border-color:var(--accent);color:var(--accent)}
#leg{left:46px;bottom:62px;display:flex;flex-wrap:wrap;gap:6px;max-width:calc(100vw - 92px)}
.sw{display:flex;align-items:center;gap:8px;font:500 12px Inter,system-ui;color:var(--text);background:var(--glass);border:1px solid var(--line);
  padding:7px 12px;border-radius:999px;cursor:pointer;backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:.18s}
.sw:hover{border-color:var(--accent)}.sw.sel{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent) inset}
.sw i{width:10px;height:10px;border-radius:50%;display:block}.sw span{color:var(--muted);font-weight:400}
#foot{left:46px;bottom:34px;font-size:11.5px;color:var(--muted);letter-spacing:.03em}
#foot b{color:var(--text);font-weight:500}
#hint{right:46px;bottom:34px;font-size:11px;color:var(--muted);text-align:right}
.vis-tooltip{background:var(--glass) !important;color:var(--text) !important;border:1px solid var(--line) !important;border-radius:12px !important;
  padding:12px 14px !important;font:400 12px Inter,system-ui,sans-serif !important;backdrop-filter:blur(14px);box-shadow:0 12px 40px rgba(0,0,0,.35) !important;max-width:280px;white-space:normal !important}
.tt .n{font-size:15px;font-weight:600;margin-bottom:3px}.tt .i{color:var(--muted);display:flex;align-items:center;gap:7px;margin-bottom:8px}
.tt .i i{width:8px;height:8px;border-radius:50%;display:inline-block}
.tt .r{display:flex;justify-content:space-between;gap:18px;padding:3px 0;border-top:1px solid var(--line)}.tt .r span{color:var(--muted)}
@media(max-width:700px){#hint{display:none}#ttl{left:28px;top:30px}#tools{right:26px;top:auto;bottom:112px;flex-wrap:wrap;justify-content:flex-end}#leg{left:28px;bottom:70px}#foot{left:28px}}
</style>
"""

BODY_INJECT = r"""
<div class="ui" id="ttl"><h1></h1><p></p><i></i></div>
<div class="ui" id="tools">
  <button class="btn" id="bFit">Fit</button><button class="btn on" id="bLab">Labels</button><button class="btn" id="bPhys">Physics</button>
  <button class="btn" id="bTheme">Paper</button><button class="btn" id="bSvg">Download SVG</button>
</div>
<div class="ui" id="leg"></div>
<div class="ui" id="foot"></div>
<div class="ui" id="hint">Scroll to zoom · drag to move · click a node to trace it · click a batch to isolate it</div>
<script>
(function(){
const CFG = __CFG__;
let dark = true, physics = false, labelsOn = true, labelsAll = false, focusId = null, focusBatch = null, fitScale = 1;
const $ = s => document.querySelector(s);
document.title = CFG.title + " — network";
$("#ttl h1").textContent = CFG.title; $("#ttl p").textContent = CFG.subtitle;
$("#foot").innerHTML = "<b>" + CFG.stats + "</b><br>node size = " + CFG.sizeNote + (CFG.extra ? " · " + CFG.extra : "");

// tooltips arrive as strings -> real elements (vis-network renders HTML only from elements)
const toEl = h => { const d = document.createElement("div"); d.innerHTML = h; return d; };
nodes.update(nodes.get().map(n => ({id:n.id, title: toEl(n.title)})));
const initial = network.getPositions();

// legend
const leg = $("#leg");
CFG.legend.forEach(L => {
  const b = document.createElement("div"); b.className = "sw"; b.dataset.b = L.batch;
  b.innerHTML = `<i style="background:${L.cd}"></i>${L.label}` + (L.batch==="Origin" ? "" : ` <span>${L.n}</span>`);
  b.onclick = () => { focusBatch = (focusBatch === L.batch) ? null : L.batch; focusId = null; applyFocus(); };
  leg.appendChild(b);
});
function paintLegend(){ document.querySelectorAll(".sw").forEach(b => { const L = CFG.legend.find(x=>x.batch===b.dataset.b);
  b.querySelector("i").style.background = dark ? L.cd : L.cl; b.classList.toggle("sel", focusBatch === L.batch); }); }

// theme
function applyTheme(){
  document.body.classList.toggle("light", !dark);
  const T = CFG.themes[dark ? "dark" : "light"], N = CFG.nodes;
  network.setOptions({nodes:{font:{color:T.text, strokeColor:T.halo}}});
  nodes.update(nodes.getIds().map(id => { const m = N[id], c = dark ? m.cd : m.cl;
    return {id, color:{background:c, border:T.halo, highlight:{background:c,border:T.text}, hover:{background:c,border:T.text}},
            shadow:{enabled:dark, color:c+"8C", size:Math.round(m.r*1.8+8), x:0, y:0}}; }));
  $("#bTheme").textContent = dark ? "Paper" : "Midnight";
  applyFocus(); paintLegend();
}
function edgeCol(id, mult){ const m = CFG.edges[id], base = dark ? m.dark : m.light;
  return Object.assign({}, base, {opacity: Math.min(1, base.opacity * mult)}); }

// focus (node trace / batch isolate)
function applyFocus(){
  const N = CFG.nodes; let keep = null;
  if (focusId !== null){ keep = new Set(network.getConnectedNodes(focusId)); keep.add(focusId); }
  else if (focusBatch){ keep = new Set(Object.keys(N).filter(k => N[k].batch === focusBatch)); }
  nodes.update(nodes.getIds().map(id => ({id, opacity: keep ? (keep.has(id) ? 1 : 0.10) : (N[id].dim ? 0.62 : 1),
    shadow:{enabled: dark && (!keep || keep.has(id)), color:(dark?N[id].cd:N[id].cl)+"8C", size:Math.round(N[id].r*1.8+8), x:0, y:0}})));
  edges.update(edges.getIds().map(id => { const e = edges.get(id), m = CFG.edges[id];
    let on = true, mult = 1;
    if (focusId !== null){ on = (e.from === focusId || e.to === focusId); }
    else if (focusBatch){ on = keep.has(e.from) && keep.has(e.to); }
    if (keep) mult = on ? 1.4 : 0.07;
    return {id, color: edgeCol(id, mult), width: (keep && on ? m.w*1.5 : m.w)}; }));
  paintLegend();
}
network.on("click", p => { focusId = p.nodes.length ? p.nodes[0] : null; if (focusId !== null) focusBatch = null; applyFocus(); });

// labels: hubs always, everyone once zoomed in
function refreshLabels(){ nodes.update(nodes.getIds().map(id => ({id, label: (labelsOn && (labelsAll || CFG.nodes[id].hub)) ? CFG.nodes[id].label : " "}))); }
network.on("zoom", () => { const want = network.getScale() > fitScale * 1.7; if (want === labelsAll) return; labelsAll = want; if (labelsOn) refreshLabels(); });
$("#bLab").onclick = e => { labelsOn = !labelsOn; e.target.classList.toggle("on", labelsOn); refreshLabels(); };

// buttons
function fit(anim){ network.fit({animation: anim ? {duration:900, easingFunction:"easeInOutQuad"} : false});
  const s = network.getScale() * 0.84; network.moveTo({scale:s, animation: anim ? {duration:300} : false}); fitScale = s; }
$("#bFit").onclick = () => { focusId = focusBatch = null; applyFocus(); Object.keys(initial).forEach(id => network.moveNode(id, initial[id].x, initial[id].y)); fit(true); };
$("#bPhys").onclick = e => { physics = !physics; e.target.classList.toggle("on", physics); network.setOptions({physics:{enabled:physics}}); };
$("#bTheme").onclick = () => { dark = !dark; applyTheme(); };
$("#bSvg").onclick = exportSVG;

// ───────── SVG export: exactly what is on screen (positions + theme), as vector ─────────
function exportSVG(){
  const T = CFG.themes[dark ? "dark" : "light"], pos = network.getPositions(), N = CFG.nodes, esc = s => String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;");
  let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;
  Object.keys(pos).forEach(id => { const r = N[id].r * 2.4, p = pos[id]; x0=Math.min(x0,p.x-r); x1=Math.max(x1,p.x+r); y0=Math.min(y0,p.y-r); y1=Math.max(y1,p.y+r); });
  const gw = x1-x0, gh = y1-y0, pad = Math.max(gw,gh)*0.08, headH = gh*0.16, footH = gh*0.17;
  const W = gw + pad*2, H = gh + pad*2 + headH + footH, ox = -x0 + pad, oy = -y0 + pad + headH;
  const u = W/1800;                                   // typographic unit
  let defs = `<radialGradient id="bg" cx="50%" cy="46%" r="75%"><stop offset="0" stop-color="${T.bg_center}"/><stop offset="1" stop-color="${T.bg_edge}"/></radialGradient>`
           + `<filter id="glow" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="${(7*u).toFixed(2)}"/></filter>`;
  let eSvg = "";
  edges.get().forEach(e => { const a = pos[e.from], b = pos[e.to], m = CFG.edges[e.id]; if (!a || !b) return;
    const ax=a.x+ox, ay=a.y+oy, bx=b.x+ox, by=b.y+oy, k=0.5*m.round+0.5, oo=bx-ax, rr=ay-by, dd=Math.hypot(oo,rr), g=Math.atan2(rr,oo)+k*Math.PI,
      cx=ax+k*dd*Math.sin(g), cy=ay+k*dd*Math.cos(g);       // vis-network's own curvedCW control point
    const col = dark ? m.dark : m.light; let stroke, op = col.opacity;
    if (col.inherit){ const ca = dark ? N[e.from].cd : N[e.from].cl, cb = dark ? N[e.to].cd : N[e.to].cl, gid = "g"+e.id;
      defs += `<linearGradient id="${gid}" gradientUnits="userSpaceOnUse" x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}"><stop offset="0" stop-color="${ca}"/><stop offset="1" stop-color="${cb}"/></linearGradient>`;
      stroke = `url(#${gid})`; } else stroke = col.color;
    eSvg += `<path d="M${ax.toFixed(1)} ${ay.toFixed(1)}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${bx.toFixed(1)} ${by.toFixed(1)}" fill="none" stroke="${stroke}" stroke-opacity="${op}" stroke-width="${m.w*1.1}" stroke-linecap="round"${m.dashes?` stroke-dasharray="${m.w*0.4} ${m.w*2.6}"`:""}/>`; });
  let glowS = "", nS = "", lS = "";
  nodes.get().forEach(n => { const p = pos[n.id], m = N[n.id], c = dark ? m.cd : m.cl, x = p.x+ox, y = p.y+oy, op = (n.opacity===undefined?1:n.opacity);
    if (dark) glowS += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(m.r*2.1).toFixed(1)}" fill="${c}" opacity="${(0.34*op).toFixed(2)}"/>`;
    nS += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${m.r}" fill="${c}" fill-opacity="${op}" stroke="${T.halo}" stroke-width="${Math.max(1.2, m.r*0.14).toFixed(1)}"/>`;
    if (dark) nS += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(m.r*0.3).toFixed(1)}" fill="#fff" opacity="${(0.55*op).toFixed(2)}"/>`;
    const show = labelsOn && (labelsAll || m.hub) && m.label.trim();
    if (show) lS += `<text x="${x.toFixed(1)}" y="${(y - m.r - 6*u).toFixed(1)}" text-anchor="middle" font-size="${(m.hub?13:11)*u*1.15}" font-weight="${m.hub?600:500}" fill="${T.text}" stroke="${T.halo}" stroke-width="${3.2*u}" stroke-opacity=".85" paint-order="stroke" stroke-linejoin="round">${esc(m.label)}</text>`; });
  const fx = pad, ff = esc(CFG.font).replace(/"/g,"'");
  let legS = "", lx = fx;
  CFG.legend.forEach(L => { const c = dark ? L.cd : L.cl, t = L.label + (L.batch==="Origin" ? "" : "  " + L.n);
    legS += `<circle cx="${lx+6*u}" cy="${H-footH+36*u}" r="${6*u}" fill="${c}"/><text x="${lx+18*u}" y="${H-footH+40*u}" font-size="${13*u}" fill="${T.text}">${esc(t)}</text>`; lx += (t.length*8.2 + 52)*u; });
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W.toFixed(0)} ${H.toFixed(0)}" width="${W.toFixed(0)}" height="${H.toFixed(0)}" font-family="${ff}">`
    + `<defs>${defs}</defs><rect width="100%" height="100%" fill="url(#bg)"/>`
    + `<rect x="${22*u}" y="${22*u}" width="${W-44*u}" height="${H-44*u}" fill="none" stroke="${T.accent}" stroke-opacity=".5" stroke-width="${1.4*u}"/>`
    + `<text x="${fx}" y="${pad*0.55 + 30*u}" font-size="${44*u}" font-weight="300" letter-spacing="${12*u}" fill="${T.text}">${esc(CFG.title)}</text>`
    + `<text x="${fx}" y="${pad*0.55 + 66*u}" font-size="${17*u}" fill="${T.muted}">${esc(CFG.subtitle)}</text>`
    + `<rect x="${fx}" y="${pad*0.55 + 84*u}" width="${70*u}" height="${2.4*u}" fill="${T.accent}"/>`
    + `<g>${eSvg}</g><g filter="url(#glow)">${glowS}</g><g>${nS}</g><g>${lS}</g>${legS}`
    + `<line x1="${fx}" x2="${W-fx}" y1="${H-footH+70*u}" y2="${H-footH+70*u}" stroke="${T.muted}" stroke-opacity=".35" stroke-width="${u}"/>`
    + `<text x="${fx}" y="${H-footH+100*u}" font-size="${14*u}" font-weight="500" fill="${T.text}">${esc(CFG.stats.toUpperCase())}</text>`
    + `<text x="${fx}" y="${H-footH+124*u}" font-size="${12*u}" fill="${T.muted}">node size = ${esc(CFG.sizeNote)}${CFG.extra ? " · " + esc(CFG.extra) : ""}</text></svg>`;
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([svg], {type:"image/svg+xml"}));
  a.download = CFG.kind + (dark ? "_dark" : "_light") + ".svg"; document.body.appendChild(a); a.click(); a.remove();
}

applyTheme(); fit(false);
})();
</script>
"""
