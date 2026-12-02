"""미간 재기: 두 눈 안쪽 끝 사이 빈 열 수(gap)와 눈 폭.
  눈 = eye_box(±2) 안 흰자(L≥78·채도<14)를 품은 '흰자+홍채(유채색·피부/머리 아님)' 덩어리. 열 투영의 가장 큰 빈틈에서 왼·오른 눈을 나눈다.
  gap = 오른 눈 왼끝 − 왼 눈 오른끝 − 1, wl/wr = 두 눈 폭(열), W = 랜드마크 광대 폭.
  원화 = face_ref.ref160(정렬 160², 같은 규칙). python face_gap.py [--stage orig|line|face|prev:<판>] [KEY…] → <preview>/{FACE_OUT}/gap_{stage}.json
  (KEY 를 주면 그 파일의 해당 인물 항목만 갱신)
  미간 규칙: 픽셀 gap 은 원화 gap 과 같거나 넓어야 한다(좁히지 않는다)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import face_check as fc  # noqa: E402
import face_ref  # noqa: E402
import face_ratio  # noqa: E402
from face_common import KEYS, OUT  # noqa: E402

import aipx_config as AC  # noqa: E402

FEMALE = set(AC.CFG["face"]["female"])        # 설정 face.female / face.child(출력 표시·기준용)
CHILD = set(AC.CFG["face"]["child"])


def eyes(img, C, box=None):
    """흰자 열 투영의 가장 큰 빈틈으로 두 눈을 나누고, 그 흰자 무리에서 흰자+홍채 열이 이어지는 데까지 넓힌다."""
    lb = fc.lab_img(img)
    x0, y0, x1, y1 = box or C.box
    ch = np.hypot(lb[..., 1], lb[..., 2])
    ds = np.linalg.norm(lb - C.skinlab, axis=-1)
    white = (lb[..., 0] >= max(78.0, C.skinlab[0] + 3)) & (ch < 14) & (ds > 6)     # 하얀 피부 인물 빼기
    dh = np.linalg.norm(lb[:, :, None] - C.hairlab[None, None], axis=-1).min(-1) if len(C.hairlab) else np.full(ds.shape, 99.)
    iris = (ch >= 15) & (ds > 22) & (dh > 18) & (lb[..., 0] > 22) & (lb[..., 0] < 80)
    m = np.zeros(white.shape, bool)
    m[max(y0 - 2, 0):y1 + 2, max(x0 - 3, 0):x1 + 3] = True
    op = img[..., 3] > 0
    w = white & m & op
    lab, n = ndimage.label(w, np.ones((3, 3)))
    w = np.isin(lab, [i + 1 for i in range(n) if (lab == i + 1).sum() >= 2])
    wc = np.nonzero(w.any(0))[0]
    if len(wc) < 2:
        return None
    g = np.diff(wc)
    i = int(np.argmax(g))
    if g[i] <= 2:
        return None
    core = ((white | iris) & m & op).any(0)
    l0, l1, r0, r1 = int(wc[0]), int(wc[i]), int(wc[i + 1]), int(wc[-1])
    while l0 - 1 >= 0 and core[l0 - 1]:
        l0 -= 1
    while l1 + 1 < r0 and core[l1 + 1] and l1 + 1 < (wc[i] + wc[i + 1]) // 2:
        l1 += 1
    while r0 - 1 > l1 and core[r0 - 1] and r0 - 1 > (wc[i] + wc[i + 1]) // 2:
        r0 -= 1
    while r1 + 1 < 160 and core[r1 + 1]:
        r1 += 1
    return {"gap": r0 - l1 - 1, "wl": l1 - l0 + 1, "wr": r1 - r0 + 1, "L": [l0, l1], "R": [r0, r1]}


def run(key, stage="face", img=None):
    C = fc.Ctx(key, stage)
    L, _, _ = face_ratio.lm160(key)
    W = round(float(abs(L["face_r"][0] - L["face_l"][0])), 1)
    p = eyes(C.v["base_0"] if img is None else img, C)
    s = eyes(face_ref.ref160(key, "base"), C)
    out = {"W": W, "pix": p, "src": s}
    if p and s:
        out["gapW_pix"], out["gapW_src"] = round(p["gap"] / W, 3), round(s["gap"] / W, 3)
        out["gap_eye_pix"] = round(p["gap"] / max(p["wl"], p["wr"]), 2)
        out["gap_eye_src"] = round(s["gap"] / max(s["wl"], s["wr"]), 2)
    return out


def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        return print(__doc__)
    stage = "face"
    if "--stage" in a:
        i = a.index("--stage")
        stage = a[i + 1]
        del a[i:i + 2]
    res = {}
    for k in a or KEYS:
        res[k] = r = run(k, stage)
        p, s = r["pix"], r["src"]
        print(f"{k:24s} {'F' if k in FEMALE else 'M'} gap pix {p and p['gap']} src {s and s['gap']}  "
              f"eyeW pix {p and (p['wl'], p['wr'])} src {s and (s['wl'], s['wr'])}  L/R pix {p and (p['L'], p['R'])} src {s and (s['L'], s['R'])}", flush=True)
    jp = OUT / f"gap_{stage}.json"                     # KEY 를 주면 기존 파일에 그 인물 항목만 덮어쓴다
    old = json.loads(jp.read_text(encoding="utf-8")) if a and jp.exists() else {}
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps({**old, **res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {jp}")


if __name__ == "__main__":
    AC.cli_main(main)
