"""코 되살리기: 보정 판(FACE_OUT)에서 지워지거나 줄어든 코·입 칸을 보정 전(stage line 출발점) 값으로 되돌린다.
  FACE_OUT=<판> python face_nose.py [KEY…]   → <preview>/<판>_nose/fixed/{key}/ + nose.json, {key}_x4.png, 00_overview.png, view.html

흔한 원인: 눈 자동 정리(EYE_FRAG: 눈 상자+2 안 1~3칸 선 조각 중 원화가 밝은 자리, EYE_NOISE: 외딴 칸)와
눈 다시 찍기(8×8 블록)가 눈 상자 아래쪽에 걸린 작은 코 선을 잡티로 보고 지웠다.
보호 칸 = face_common.nose_mouth_guard(매니페스트 anchors 의 eye_box·mouth_box 기준 코·입 자리, 눈 덩어리 둘레 뺌).
보정 판의 눈·눈썹 보정은 그대로 두고 보호 칸만 되돌린다. 비율·눈·색은 바꾸지 않는다.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import face_common as fc  # noqa: E402

import aipx_config as C  # noqa: E402

DST = fc.PREV / (fc.OUT.name + "_nose")
R1 = fc.FIX                                          # 되돌릴 대상 = 지금 보정 판의 fixed
FONT = C.label_font(13)


def art_crop(key, x0, y0, x1, y1, S):
    """정렬 원화(face_ref, 160² 좌표의 8배)에서 같은 자리를 잘라 S배로."""
    try:
        import face_ref
        r = face_ref._ref(key, "base", 8)
    except Exception:  # noqa: BLE001
        r = None
    if r is None:
        return None
    a = (np.clip(r, 0, 1) * 255 + .5).astype(np.uint8)[y0 * 8:y1 * 8, x0 * 8:x1 * 8]
    bg = np.full(a.shape, 40, np.uint8)
    bg[..., 3] = 255
    al = a[..., 3:4] / 255.0
    bg[..., :3] = (a[..., :3] * al + bg[..., :3] * (1 - al)).astype(np.uint8)
    return Image.fromarray(bg).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)


def flat(a, S, box=None):
    if box:
        x0, y0, x1, y1 = box
        a = a[y0:y1, x0:x1]
    bg = np.full(a.shape, 40, np.uint8)
    bg[..., 3] = 255
    m = a[..., 3] > 0
    bg[m] = a[m]
    bg[..., 3] = 255
    return Image.fromarray(bg).resize((a.shape[1] * S, a.shape[0] * S), Image.NEAREST)


def marked(a, d, S, box):
    im = np.array(flat(a, S, box))
    x0, y0, x1, y1 = box
    mk = np.kron(d[y0:y1, x0:x1], np.ones((S, S), bool))
    im[mk] = [255, 0, 255, 255]
    return Image.fromarray(im)


def row(ims, labels, title):
    pad = 8
    W = sum(i.width for i in ims) + pad * (len(ims) - 1)
    t = Image.new("RGB", (W, max(i.height for i in ims) + 34), (18, 18, 18))
    dr = ImageDraw.Draw(t)
    dr.text((2, 2), title, fill=(255, 255, 0), font=FONT)
    x = 0
    for i, lb in zip(ims, labels):
        t.paste(i, (x, 30))
        dr.text((x + 2, 16), lb, fill=(200, 200, 200), font=FONT)
        x += i.width + pad
    return t


def stack(rows, bg=(0, 0, 0)):
    W = max(r.width for r in rows)
    H = sum(r.height + 8 for r in rows)
    out = Image.new("RGB", (W, H), bg)
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + 8
    return out


def crop_box(e):
    """코·입 자리(face_common.nose_zone) 둘레 4칸, 눈 아래쪽이 보이게 위로 6칸."""
    ys, xs = np.nonzero(fc.nose_zone(e))
    return (max(xs.min() - 4, 0), max(ys.min() - 6, 0), min(xs.max() + 5, 160), min(ys.max() + 4, 160))


def run(key):
    e = C.manifest_entry(key)
    files = fc.files_of(key, e)
    start = {f: fc.rgba(fc.src_file(key, f, "line")) for f in files}
    r1 = {f: fc.rgba(R1 / key / f) if (R1 / key / f).exists() else start[f].copy() for f in files}
    new = {f: a.copy() for f, a in r1.items()}
    sv, rv = fc.views(key, start, e), fc.views(key, r1, e)
    z = fc.nose_zone(e)
    bm = fc.nose_marks(sv["base_0"], e, z, fc.eye_whites([sv["base_0"], rv["base_0"]]), rv["base_0"])
    lost = fc.nose_lost(key, e, sv, rv, bm, z)              # face r1 이 코를 지우거나 옅게 한 그림 {그림: (지움, 옅어짐)}
    rest, g = fc.nose_guard_restore(key, e, start, new)
    out = DST / "fixed" / key
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    changed = {}
    for f, a in new.items():
        o = fc.rgba(fc.pdir(key) / f)
        if (o != a).any():
            Image.fromarray(a).save(out / f)
            changed[f] = int((o != a).any(-1).sum())
    for m in (R1 / key).glob("*_M.png"):                 # SPUR 로 바뀐 _M(face r1 0건) — 있으면 그대로
        shutil.copy2(m, out / m.name)
    # 칸 단위 기록: 파일·칸·x·y·face r1 값·되돌린 값
    px = []
    for f in rest:
        for c in range(new[f].shape[1] // 160):
            d = (r1[f][:, c * 160:(c + 1) * 160] != new[f][:, c * 160:(c + 1) * 160]).any(-1)
            for y, x in zip(*np.nonzero(d)):
                px.append({"file": f, "cell": c, "x": int(x), "y": int(y),
                           "r1": "#%02X%02X%02X%02X" % tuple(r1[f][y, c * 160 + x]),
                           "restored": "#%02X%02X%02X%02X" % tuple(new[f][y, c * 160 + x])})
    info = {"key": key, "nose_px_base0": int(bm.sum()), "r1_lost": {k_: list(v) for k_, v in lost.items()}, "restored_px": rest, "restored_total": int(sum(rest.values())),
            "guard_px": int(g.sum()), "files_vs_portraits": changed, "pixels": px}
    (out / "nose.json").write_text(json.dumps(info, ensure_ascii=False, indent=0), encoding="utf-8")
    sheet(key, e, r1, new, start, g)
    return info


def sheet(key, e, r1, new, start, g):
    S4, S8 = 4, 8
    b = e["base"]["file"]
    v_s, v_1, v_n = fc.views(key, start, e), fc.views(key, r1, e), fc.views(key, new, e)
    ex, ey, ew, eh = e["anchors"]["eye_box"]
    mx, my, mw, mh = e["anchors"]["mouth_box"]
    cx = mx + mw // 2
    nb = crop_box(e)
    rows = []
    full = (0, 0, 160, 160)
    d0 = (v_1["base_0"] != v_n["base_0"]).any(-1)
    gm = np.array(flat(v_n["base_0"], S4))
    gm[np.kron(g, np.ones((S4, S4), bool))] = (gm[np.kron(g, np.ones((S4, S4), bool))] * 0.5 + np.array([0, 160, 255, 255]) * 0.5).astype(np.uint8)
    rows.append(row([flat(v_s["base_0"], S4), flat(v_1["base_0"], S4), flat(v_n["base_0"], S4),
                     marked(v_n["base_0"], d0, S4, full), Image.fromarray(gm)],
                    ["보정 전(line r1)", "face r1(전)", "r1_nose(후)", "되돌린 칸(자홍)", "코·입 자리(파랑)"],
                    f"{key} base_0 x4"))
    art = art_crop(key, *nb, S8)
    ims = [flat(v_s["base_0"], S8, nb), flat(v_1["base_0"], S8, nb), flat(v_n["base_0"], S8, nb)]
    lbs = ["보정 전", "face r1(전)", "r1_nose(후)"]
    if art is not None:
        ims.append(art)
        lbs.append("원화(같은 좌표)")
    rows.append(row(ims, lbs, f"{key} 코·입 x8"))
    # 다른 그림(띠 칸·표정·감은 칸): 되돌린 칸이 있는 것만 코·입 자리 x4 전|후
    tiles = []
    for n in v_n:
        if n == "base_0":
            continue
        d = (v_1[n] != v_n[n]).any(-1)
        if not d.any():
            continue
        tiles.append(row([flat(v_1[n], S4, nb), marked(v_n[n], d, S4, nb)], ["전", "후(자홍=되돌림)"], n))
    for i in range(0, len(tiles), 6):
        rows.append(stack_h(tiles[i:i + 6]))
    sh = stack(rows)
    sh.save(DST / f"{key}_x4.png")


def stack_h(ts):
    W = sum(t.width + 10 for t in ts)
    H = max(t.height for t in ts)
    o = Image.new("RGB", (W, H), (0, 0, 0))
    x = 0
    for t in ts:
        o.paste(t, (x, 0))
        x += t.width + 10
    return o


def overview(keys):
    tiles = []
    for k in keys:
        e = C.manifest_entry(k)
        b = e["base"]["file"]
        r1 = fc.rgba(R1 / k / b if (R1 / k / b).exists() else fc.src_file(k, b, "line"))[:, :160]
        nf = DST / "fixed" / k / b
        n = fc.rgba(nf if nf.exists() else fc.pdir(k) / b)[:, :160]
        ex, ey, ew, eh = e["anchors"]["eye_box"]
        mx, my, mw, mh = e["anchors"]["mouth_box"]
        cx = mx + mw // 2
        nb = crop_box(e)
        d = (r1 != n).any(-1)
        tiles.append(row([flat(r1, 4, nb), marked(n, d, 4, nb)], ["face r1", "r1_nose"], f"{k} ({int(d.sum())}px)"))
    rows = [stack_h(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    stack(rows).save(DST / "00_overview.png")


VIEW = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>face r1 nose</title>
<style>body{background:#111;color:#ddd;font:14px sans-serif;margin:12px}img{image-rendering:pixelated;image-rendering:crisp-edges;display:block;margin:6px 0}
button{margin:2px}h2{margin:18px 0 4px}.z{color:#ff0}</style>
<h1>face r1 nose — 코·입 되돌림</h1>
<p>배율: <span id="zs"></span> (정수 배율, nearest) · 시트는 이미 정수 배율로 그렸고 여기서 다시 정수 배율로만 키운다.</p>
<div id="v"></div>
<script>
const K=__KEYS__;let z=1;const zs=document.getElementById('zs');
[1,2,3].forEach(n=>{const b=document.createElement('button');b.textContent='×'+n;b.onclick=()=>{z=n;draw()};zs.appendChild(b)});
function im(src){const i=new Image();i.src=src;i.onload=()=>{i.width=i.naturalWidth*z;i.height=i.naturalHeight*z};return i}
function draw(){const v=document.getElementById('v');v.innerHTML='';
const h=document.createElement('h2');h.textContent='전체 (face r1 | r1_nose, 자홍 = 되돌린 칸)';v.appendChild(h);v.appendChild(im('00_overview.png'));
K.forEach(k=>{const h=document.createElement('h2');h.textContent=k;v.appendChild(h);v.appendChild(im(k+'_x4.png'))})}
draw();
</script></html>
"""


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return
    keys = sys.argv[1:] or fc.KEYS
    for k in keys:                                       # 없는 키면 폴더를 만들기 전에 끝낸다
        C.manifest_entry(k)
    DST.mkdir(parents=True, exist_ok=True)
    summ = {}
    for k in keys:
        info = run(k)
        summ[k] = {"r1_lost_views": len(info["r1_lost"]), "r1_lost": info["r1_lost"], "restored_total": info["restored_total"], "restored_px": info["restored_px"]}
        print(k, info["restored_total"], info["restored_px"], flush=True)
    overview(fc.KEYS)
    (DST / "view.html").write_text(VIEW.replace("__KEYS__", json.dumps(fc.KEYS)), encoding="utf-8")
    (DST / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    C.cli_main(main)
