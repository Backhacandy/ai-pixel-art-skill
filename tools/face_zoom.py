"""face 손보정 작업판: 눈·눈썹 영역을 좌표 격자로 크게(×S) + 같은 자리 원화(정렬된 8배 그림).
  python face_zoom.py KEY VIEW[,VIEW…] [--stage line|face] [--box x0,y0,x1,y1] [--S 12]
       [--noref] [--tag T]
  → <preview>/<face.out>/_work/zoom_{key}_{view}.png
  VIEW: base_N(깜빡임 칸 N)·표정 이름·{표정}_blink2({표정}_blink2 는 blink_cells.py specs/blink_KEY.json --publish 뒤에만).
  없는 VIEW 를 주면 있는 VIEW 목록을 보여 주고 rc=2, VIEW 를 빼면 사용법과 rc=2.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from face_common import OUT, eye_box, load_all, views  # noqa: E402
import face_ref  # noqa: E402


def ref_name(view):
    if view.startswith("base_"):
        return "base"
    if view.endswith("_blink2"):
        return view[:-7]
    return view


def zoom(key, vnames, stage="line", box=None, S=12, with_ref=True, tag=""):
    e, imgs = load_all(key, stage)
    v = views(key, imgs, e)
    x0, y0, x1, y1 = eye_box(e)
    bx = box or (max(x0 - 4, 0), max(y0 - 12, 0), min(x1 + 4, 160), min(y1 + 2, 160))
    bad = [vn for vn in vnames if vn not in v]
    if bad:
        print(f"[오류] {key}: 없는 VIEW {bad}. 있는 VIEW: {', '.join(v)}\n"
              f"  ({{표정}}_blink2 는 blink_cells.py specs/blink_{key}.json --publish 로 깜빡임 칸을 넣은 뒤에만 생긴다)", file=sys.stderr)
        return 2
    for vn in vnames:
        img = v[vn][bx[1]:bx[3], bx[0]:bx[2]]
        h, w = img.shape[:2]
        panels = [img]
        if with_ref:
            try:
                r = face_ref.ref(key, ref_name(vn), 8)
            except Exception:  # noqa: BLE001
                r = None
            if r is None:
                r = face_ref.ref(key, "base", 8)
            rc = (np.clip(r[bx[1] * 8:bx[3] * 8, bx[0] * 8:bx[2] * 8], 0, 1) * 255).astype(np.uint8)
            panels.append(rc)
        W = w * S + 30
        out = Image.new("RGB", (W * len(panels) + 10, h * S + 30), (30, 30, 34))
        d = ImageDraw.Draw(out)
        for pi, p in enumerate(panels):
            im = Image.fromarray(p)
            bg = Image.new("RGB", im.size, (60, 60, 66))
            bg.paste(im, (0, 0), im)
            bg = bg.resize((w * S, h * S), Image.NEAREST if pi == 0 else Image.LANCZOS)
            ox, oy = 30 + pi * W, 24
            out.paste(bg, (ox, oy))
            for i in range(w + 1):
                c = (255, 255, 0) if (bx[0] + i) % 5 == 0 else (0, 0, 0)
                d.line([(ox + i * S, oy), (ox + i * S, oy + h * S)], fill=c, width=1)
                if (bx[0] + i) % 5 == 0 and i < w:
                    d.text((ox + i * S + 1, 2 + (i // 5 % 2) * 10), str(bx[0] + i), fill=(255, 255, 0))
            for j in range(h + 1):
                c = (255, 255, 0) if (bx[1] + j) % 5 == 0 else (0, 0, 0)
                d.line([(ox, oy + j * S), (ox + w * S, oy + j * S)], fill=c, width=1)
                if (bx[1] + j) % 5 == 0 and j < h:
                    d.text((ox - 26, oy + j * S + 1), str(bx[1] + j), fill=(255, 255, 0))
        d.text((W * len(panels) - 200, 2), f"{key} {vn} {stage}", fill=(255, 255, 255))
        p = OUT / "_work" / f"zoom_{key}_{vn}{tag}.png"
        out.save(p)
        print(p.name, bx)
    return 0


USAGE = ("사용법: python face_zoom.py KEY VIEW[,VIEW…] [--stage STAGE] [--box x0,y0,x1,y1] [--S N] [--noref] [--tag T]\n"
         "  VIEW 예: base_0,surprised (base_N·표정 이름·{표정}_blink2). 자세한 것은 --help")


def main():
    a = sys.argv[1:]
    if not a or "-h" in a or "--help" in a:
        print(__doc__)
        return 0
    kw = {}
    try:
        if "--stage" in a:
            i = a.index("--stage"); kw["stage"] = a[i + 1]; del a[i:i + 2]
        if "--box" in a:
            i = a.index("--box"); kw["box"] = tuple(int(t) for t in a[i + 1].split(",")); del a[i:i + 2]
            if len(kw["box"]) != 4:
                raise ValueError
        if "--S" in a:
            i = a.index("--S"); kw["S"] = int(a[i + 1]); del a[i:i + 2]
        if "--tag" in a:
            i = a.index("--tag"); kw["tag"] = a[i + 1]; del a[i:i + 2]
    except (IndexError, ValueError):
        print("[오류] 옵션 값이 없거나 형식이 틀렸습니다.\n" + USAGE, file=sys.stderr)
        return 2
    if "--noref" in a:
        a.remove("--noref"); kw["with_ref"] = False
    if len(a) < 2:
        print(USAGE, file=sys.stderr)
        return 2
    return zoom(a[0], a[1].split(","), **kw)


if __name__ == "__main__":
    from aipx_config import cli_main
    cli_main(main)
