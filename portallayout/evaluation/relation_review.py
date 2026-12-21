"""Blind RGB review of predicted portal pairs. No annotation files are read.

Distribute only index.html and images/. The manifest (including the hidden
decisions) stays with the evaluator. Save the browser's review.json beside it.
"""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portallayout.evaluation.benchmark_cases import ZIND, save, sha


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def candidates(case, graph, pred):
    """One candidate per proposed pair. Keep private scores out of the UI."""
    if case["dataset"] != "zind":
        return []
    records = {v["observation_id"]: v for vs in case["rooms"].values() for v in vs}

    def array(k):
        return graph[k].detach().cpu().numpy()

    walls, origins, rays = array("portals"), array("origins"), array("rays")
    xy = array("xy")
    u = xy[array("next")[walls]] - xy[walls]
    n = u[:, ::-1] * [1.0, -1.0]
    depths = np.einsum("ij,ij->i", xy[walls] - origins, n)[:, None] / np.einsum("ijk,ik->ij", rays, n)
    centers = origins + (rays * depths[:, :, None]).mean(1)

    def side(k):
        entry = graph["portal_meta"][k]
        record = records[entry["observation_id"]]
        return dict(
            observation_id=entry["observation_id"],
            start=entry["start"],
            end=entry["end"],
            rgb_path=record["rgb_path"],
            sha256=record["sha256"],
            center=centers[k].round(4).tolist(),
        )

    return [
        dict(
            group=case["group"],
            accepted=bool(pred["portal_prob"][e].item() > 0),
            score=float(pred["portal_score"][e].item()),
            sides=[side(i), side(j)],
        )
        for e, (i, j) in enumerate(graph["portal_pairs"].tolist())
    ]


def _same(a, b):
    # Predicted entity proxy, never a claim of verified physical identity.
    def close(x, y):
        return np.linalg.norm(np.subtract(x["center"], y["center"])) <= 0.30

    return any(
        all(close(x, y) for x, y in zip(a["sides"], sides)) for sides in (b["sides"], b["sides"][::-1])
    )


def _sample(rows, split):
    """Deduplicate across decisions, then draw round-robin across households."""
    unique = defaultdict(list)
    for r in sorted(rows, key=lambda x: (not x["accepted"], _digest([split, x]))):
        cohort = unique[r["group"]]
        if not any(_same(r, other) for other in cohort):
            cohort.append(r)
    chosen = []
    for accepted, count in [(True, 40), (False, 20)]:
        by_house = defaultdict(list)
        for group, records in unique.items():
            for r in records:
                if r["accepted"] == accepted:
                    by_house[group.split("/")[0]].append(r)
        ranked = []
        for house, records in by_house.items():
            ordered = sorted(records, key=lambda r: _digest([split, r]))
            ranked.extend((i, _digest([house, accepted, split]), r) for i, r in enumerate(ordered))
        chosen.extend(r for _, _, r in sorted(ranked)[:count])
    return sorted(chosen, key=lambda r: _digest(["display", split, r]))


def _render(record, path):
    src = Path(record["rgb_path"])
    if src.is_absolute() or ".." in src.parts or sha(ZIND / src) != record["sha256"]:
        raise ValueError("Panorama outside manifest or image digest mismatch")
    with Image.open(ZIND / src) as image:
        im = image.convert("RGB")
    width, height = im.size
    arc = ((record["end"] - record["start"]) % 256 + 1) / 256.0
    midpoint = (record["start"] / 256.0 + arc / 2.0) % 1.0
    # Centre even seam-crossing candidates, using a circular shift only.
    offset = round((0.5 - midpoint) * width)
    shifted = Image.fromarray(np.roll(np.asarray(im), offset, axis=1))
    resize = getattr(Image, "Resampling", Image).LANCZOS
    overview = shifted.resize((1024, 512), resize)
    draw = ImageDraw.Draw(overview)
    draw.rectangle(
        [round(512 - arc * 512), 35, round(512 + arc * 512), 476], outline="#ffcd43", width=4
    )
    span = min(1.0, max(0.22, arc * 1.85))
    w = round(width * span)
    crop = shifted.crop(((width - w) // 2, 0, (width + w) // 2, height))
    crop.thumbnail((1024, 768), resize)
    overview.save(path.with_name(path.name + "-full.jpg"), quality=88)
    crop.save(path.with_name(path.name + "-detail.jpg"), quality=93)


_PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>跨房间开口复核</title>
<style>
body{background:#132128;color:#f5f6f6;font:16px/1.5 system-ui;margin:1rem auto;max-width:1260px;padding:0 1rem}
header,nav,section{display:flex;gap:1em;align-items:center;flex-wrap:wrap}
main{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
img{display:block;width:100%;height:24vh;object-fit:contain;background:#0a1418;margin:6px auto}
.detail{height:29vh}button,select{padding:.6em;border-radius:5px;font-size:1rem}
button{background:#bae6db;border:none;cursor:pointer}p{color:#ccdddf}
h1{font-size:1.2rem}nav{margin:1rem 0}label{display:grid;gap:.25em}b{color:#ffcd43}
</style><header><h1>跨房间开口复核</h1><b id="progress"></b></header>
<p>上方是旋转后的全景，黄框标出待核对的位置。下方是未画框的局部。只根据可见画面作答，无法确认时选“未知”。可点击图片查看原尺寸。</p>
<main id="photos"></main><section id="fields"></section>
<nav><button id="prev">上一组</button><button id="next">下一组</button>
<button id="download">下载复核记录</button><span id="note"></span></nav>
<script>
const fingerprint='__HASH__', ids=__IDS__, el=id=>document.getElementById(id);
const fields={same:['是否为同一处开口','是','否'],visible:['是否两侧均可辨认','是','否'],
kind:['开口状态','打开的门','通口','关闭的门','其他']};
const codes={same:['yes','no'],visible:['yes','no'],kind:['open','passage','closed','other']};
let pos=0, answers={};
try{answers=JSON.parse(localStorage.getItem(fingerprint)||'{}')}catch(e){}
for(const [k,values] of Object.entries(fields)){
 let label=document.createElement('label');label.append(values[0]); let input=document.createElement('select');
 input.id=k;input.add(new Option('请选择',''));
 values.slice(1).forEach((x,i)=>input.add(new Option(x,codes[k][i])));
 input.add(new Option('未知','unknown'));label.append(input);el('fields').append(label);
 input.onchange=()=>{answers[ids[pos]]=Object.fromEntries(Object.keys(fields).map(k=>[k,el(k).value]));
 try{localStorage.setItem(fingerprint,JSON.stringify(answers))}catch(e){el('note').innerText='请保持页面开启，完成后下载。'}
 progress()};
}
function complete(id){return Object.keys(fields).every(k=>answers[id]?.[k])}
function progress(){
 el('progress').innerText=ids.length ? (pos+1)+' / '+ids.length+'　已完成 '+ids.filter(complete).length : '无可复核样本';
 el('prev').disabled=pos===0;el('next').disabled=pos>=ids.length-1;
 el('download').disabled=!ids.length||!ids.every(complete);
}
function render(){
 progress();if(!ids.length)return;el('photos').replaceChildren();
 for(const s of ['a','b']){
 let box=document.createElement('div');box.append(s==='a'?'视图甲':'视图乙');
 for(const level of ['full','detail']){
  let file='images/'+ids[pos]+'-'+s+'-'+level+'.jpg',link=document.createElement('a');
  link.href=file;link.target='_blank';let image=new Image();image.src=file;image.className=level;
  link.append(image);box.append(link);
 }el('photos').append(box)}
 for(const k of Object.keys(fields))el(k).value=answers[ids[pos]]?.[k]||'';
}
el('prev').onclick=()=>{pos--;render()};el('next').onclick=()=>{pos++;render()};
el('download').onclick=()=>{
 const link=document.createElement('a');link.download='review.json';
 link.href=URL.createObjectURL(new Blob([JSON.stringify({fingerprint,answers},null,2)],{type:'application/json'}));
 link.click();el('note').innerText='请将下载的 review.json 交给实验负责人。'
};render();
</script></html>"""


def export(rows, out, split):
    """Export a blinded page and a separate, private evaluator manifest."""
    if split not in ("calibration", "test"):
        raise ValueError("Only calibration or test may be reviewed")
    out = Path(out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    chosen = _sample(rows, split)
    entries = {_digest(["pair", split, r])[:20]: r for r in chosen}
    basis = dict(version=1, split=split, entries=entries, pool=_digest(sorted(map(_digest, rows))))
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text())
        if any(v != old.get(k) for k, v in basis.items()):
            raise ValueError("Review candidates changed. Choose another output folder.")
        return gate(out)
    files = {}
    for uid, row in entries.items():
        for tag, view in zip("ab", row["sides"]):
            _render(view, images / (uid + "-" + tag))
            for level in ("full", "detail"):
                name = uid + "-" + tag + "-" + level + ".jpg"
                files[name] = sha(images / name)
    basis["files"] = files
    fingerprint = _digest(basis)
    page = _PAGE.replace("__HASH__", fingerprint).replace("__IDS__", json.dumps(list(entries)))
    (out / "index.html").write_text(page, encoding="utf-8")
    save(out / "manifest.json", dict(basis, fingerprint=fingerprint))
    return gate(out)


def _wilson(hits, n):
    if not n:
        return None
    z = 1.95996398454
    middle = (hits + z * z / 2) / (n + z * z)
    half = z * math.sqrt(hits * (1 - hits / n) + z * z / 4) / (n + z * z)
    return [max(0.0, middle - half), min(1.0, middle + half)]


def _stats(values):
    known = [x for x in values if x is not None]
    hits = sum(known)
    return dict(
        n=len(values),
        clear=len(known),
        unknown=len(values) - len(known),
        correct=hits,
        positive_rate=hits / len(known) if known else None,
        wilson95=_wilson(hits, len(known)),
    )


def gate(folder):
    """Only a complete, matching calibration review can enable inference."""
    folder = Path(folder)
    if not (folder / "manifest.json").exists():
        return dict(enabled=False, status="pending")
    manifest = json.loads((folder / "manifest.json").read_text())
    fingerprint = manifest.pop("fingerprint")
    if _digest(manifest) != fingerprint:
        raise ValueError("Review manifest fingerprint mismatch")
    entries = manifest["entries"]
    result = dict(
        enabled=False,
        status="pending",
        split=manifest["split"],
        fingerprint=fingerprint,
        accepted_n=sum(r["accepted"] for r in entries.values()),
        total=len(entries),
    )
    if not (folder / "review.json").exists():
        return result
    review = json.loads((folder / "review.json").read_text())
    if review.get("fingerprint") != fingerprint or set(review.get("answers", {})) != set(entries):
        raise ValueError("Review answers for another manifest or incomplete ID set")
    for name, expected in manifest["files"].items():
        if sha(folder / "images" / name) != expected:
            raise ValueError("Changed review image")
    groups = {True: [], False: []}
    for uid, r in entries.items():
        a = review["answers"][uid]
        if (
            set(a) != {"same", "visible", "kind"}
            or a["same"] not in ("yes", "no", "unknown")
            or a["visible"] not in ("yes", "no", "unknown")
            or a["kind"] not in ("open", "passage", "closed", "other", "unknown")
        ):
            raise ValueError("Invalid review answer")
        hit = (
            None
            if "unknown" in a.values()
            else (a["same"] == a["visible"] == "yes" and a["kind"] in ("open", "passage"))
        )
        groups[r["accepted"]].append(hit)
    accepted = _stats(groups[True])
    passed = (
        accepted["n"] == 40
        and accepted["clear"] >= 30
        and accepted["unknown"] <= 10
        and accepted["positive_rate"] >= 0.95
    )
    status = "test_only" if manifest["split"] == "test" else ("passed" if passed else "failed")
    result.update(
        status=status,
        enabled=status == "passed",
        accepted=accepted,
        rejected=_stats(groups[False]),
        answers_sha256=sha(folder / "review.json"),
    )
    return result
