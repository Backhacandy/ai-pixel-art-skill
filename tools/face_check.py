"""face 판 검출: 대상 인물(설정 face.keys 또는 인자) 포트레이트의 눈·눈썹·튀어나옴·잘못 칠함.
  python face_check.py [--stage orig|line|face|prev:<판>] [KEY…] → <preview>/<face.out>/detect_{stage}.json + 표(detect_{stage}.md)
보는 그림(views): 띠 칸 0~3(0 위에 겹침), 표정(0 + 오버레이), redface, 표정+blink2.
항목(type):
  EYE_NOISE  눈 상자+2 안 외딴 칸: 8이웃에 같은 색도, ΔE<12 비슷한 색도 없는 칸. 눈동자 상자 안의 밝은 점(하이라이트)·어두운 점(동공)은 뺀다.
  EYE_FRAG   눈 상자+2 안 떨어진 1~3칸 조각(선색 L<45, 흰자색).
  LID_GAP    뜬 눈(흰자+홍채 덩어리 높이 ≥3) 위끝 열마다 바로 위 3칸 안에 선색이 없는 열(윗눈꺼풀 선 끊김).
  EYE_ASYM   두 눈 덩어리 높이 차 ≥3(같은 그림 안 좌우).
  BROW_GAP   눈 위 눈썹 띠(눈 위끝-13~-2) 안 눈썹 획(피부보다 L 25 이상 어두운 2칸+ 덩어리, 큰 머리 덩어리와 안 이어짐) 사이
             가로 빈틈 1~3px·세로 차 ≤2.5 → 끊김.
  BROW_THICK 눈썹 획에서 열 두께가 그 획 중앙값+2 이상인 열(뭉침).
  SPUR       실루엣 밖으로 튄 덩어리: 원화(face_ref) 실루엣을 1칸 넓힌 밖의 불투명 칸 덩어리 ≤6칸.
  MISCOLOR   작은 조각(≤8칸)의 색 무리(피부/머리)가 원화 같은 자리 무리와 다르고 둘레(고리) 70% 이상이 원화 무리와 같은 것
             (피부 위 머리색, 머리 위 피부색). 눈·입 상자+2 와 선색(L<35)은 뺀다.
검사용 hairskin(문턱 100): 감은 칸에서 표정·B2 가 모두 어두운(L≤50) 머리 칸을 칸이 밝게(L≥100) 바꾼 세로 막대(높이≥5·폭≤3) 수.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3fix  # noqa: E402
from face_common import KEYS, OUT, eye_box, load_all, views  # noqa: E402
import face_ref  # noqa: E402

N8 = np.ones((3, 3), bool)
TYPES = ["EYE_NOISE", "EYE_FRAG", "LID_GAP", "EYE_ASYM", "BROW_GAP", "BROW_THICK", "SPUR", "MISCOLOR"]


def lab_img(img):
    return r3fix._lab(img[..., :3].reshape(-1, 3) / 255.0).reshape(img.shape[0], img.shape[1], 3)


def hexrgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


class Ctx:
    """인물 공통: 피부·머리 색, 원화 비교 그림."""

    def __init__(self, key, stage="line", imgs=None):
        self.key, self.stage = key, stage
        if imgs is None:
            self.e, self.imgs = load_all(key, stage)
        else:
            self.e, self.imgs = imgs
        self.v = views(key, self.imgs, self.e)
        self.box = eye_box(self.e)
        mx, my, mw, mh = self.e["anchors"]["mouth_box"]
        self.mbox = (mx, my, mx + mw, my + mh)
        b0 = self.v["base_0"]
        self.b0 = b0
        x0, y0, x1, y1 = self.box
        cheek = b0[y1:my, mx:mx + mw]
        cheek = cheek[cheek[..., 3] > 0][:, :3]
        if len(cheek) < 10:                                # 입 상자가 눈 상자와 겹치는 인물(마스코트형 작은 캐릭터 등): 눈 상자 아래 띠
            cheek = b0[y1:y1 + 10, x0:x1]
            cheek = cheek[cheek[..., 3] > 0][:, :3]
        if len(cheek) < 10:                                # 그래도 비면 눈 상자 안(흰자·피부)
            cheek = b0[y0:y1, x0:x1]
            cheek = cheek[cheek[..., 3] > 0][:, :3]
        if not len(cheek):
            raise ValueError(f"{key}: 피부색을 잡을 칸이 없다 — anchors.eye_box·mouth_box 가 얼굴 위에 있는지 본다")
        vals, cnt = np.unique(cheek, axis=0, return_counts=True)
        self.skin = vals[cnt.argmax()]
        self.skinlab = r3fix._lab(self.skin[None] / 255.0)[0]
        sp = face_ref.spec_of(key)
        hh = list(sp.get("hair_colors") or []) + ([sp["hair_hex"]] if sp.get("hair_hex") else [])
        self.hairlab = r3fix._lab(np.array([hexrgb(h) for h in hh], np.float64) / 255.0) if hh else np.zeros((0, 3))
        self.refs = {}

    def ref(self, name):
        if name not in self.refs:
            n = name
            if n.startswith("base_"):
                n = "base"
            elif n.endswith("_blink2"):
                n = n[:-7]
            try:
                r = face_ref.ref160(self.key, n)
            except Exception:  # noqa: BLE001
                r = None
            if r is None:
                r = face_ref.ref160(self.key, "base")
            self.refs[name] = r
        return self.refs[name]

    def family(self, img):
        """-1 투명, 0 기타, 1 피부, 2 머리."""
        lb = lab_img(img)
        ds = np.linalg.norm(lb - self.skinlab, axis=-1)
        fam = np.zeros(img.shape[:2], np.int8)
        fam[(ds < 16) & (lb[..., 0] > 50)] = 1
        if len(self.hairlab):
            dh = np.linalg.norm(lb[:, :, None, :] - self.hairlab[None, None], axis=-1).min(-1)
            fam[(dh < 18) & (dh < ds)] = 2
        fam[img[..., 3] == 0] = -1
        return fam, lb


def to_idx(img):
    flat = img[..., :3].reshape(-1, 3).astype(np.int64)
    code = flat[:, 0] * 65536 + flat[:, 1] * 256 + flat[:, 2]
    u, inv = np.unique(code, return_inverse=True)
    idx = inv.reshape(img.shape[:2]).astype(int)
    idx[img[..., 3] == 0] = -1
    pal = np.stack([u // 65536, (u // 256) % 256, u % 256], 1).astype(np.float32)
    return idx, pal


def eye_cores(img, lb, box, skinlab, hairlab):
    x0, y0, x1, y1 = box
    ch = np.hypot(lb[..., 1], lb[..., 2])
    white = (lb[..., 0] >= 80) & (ch < 12)
    ds = np.linalg.norm(lb - skinlab, axis=-1)
    dh = np.linalg.norm(lb[:, :, None, :] - hairlab[None, None], axis=-1).min(-1) if len(hairlab) else np.full(ds.shape, 99.0)
    iris = (ch >= 15) & (ds > 22) & (dh > 18) & (lb[..., 0] > 22) & (lb[..., 0] < 80)
    m = np.zeros(white.shape, bool)
    m[y0:y1, x0:x1] = True
    core = (white | iris) & m & (img[..., 3] > 0)
    out = []
    mid = (x0 + x1) // 2
    for hx0, hx1 in ((x0, mid), (mid, x1)):
        c = core.copy()
        c[:, :hx0] = False
        c[:, hx1:] = False
        lab_, n = ndimage.label(c, N8)
        if n:
            sz = ndimage.sum(c, lab_, range(1, n + 1))
            c = np.isin(lab_, [i + 1 for i, s in enumerate(sz) if s >= 4])
        if not c.any():
            out.append(None)
            continue
        ys, xs = np.nonzero(c)
        out.append({"mask": c, "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "h": int(ys.max() - ys.min() + 1), "w": int(xs.max() - xs.min() + 1)})
    return out


def comps(mask, maxn=None, minn=1):
    lab_, n = ndimage.label(mask, N8)
    res = []
    for i in range(1, n + 1):
        c = lab_ == i
        s = int(c.sum())
        if s < minn or (maxn and s > maxn):
            continue
        res.append(c)
    return res


def pts(m):
    return [[int(x), int(y)] for y, x in zip(*np.nonzero(m))]


def analyze_view(C, name, img):
    items = []
    x0, y0, x1, y1 = C.box
    H = W = 160
    lb = lab_img(img)
    L = lb[..., 0]
    opq = img[..., 3] > 0
    eb = np.zeros((H, W), bool)
    eb[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2] = True
    mx0, my0, mx1, my1 = C.mbox
    mb = np.zeros((H, W), bool)
    mb[max(my0 - 2, 0):my1 + 2, max(mx0 - 2, 0):mx1 + 2] = True
    idx, pal = to_idx(img)
    cores = eye_cores(img, lb, C.box, C.skinlab, C.hairlab)
    corebb = np.zeros((H, W), bool)
    for c in cores:
        if c:
            a, b, cc, d = c["bbox"]
            corebb[b:d + 1, a:cc + 1] = True
    orp = r3fix.orphans(idx, np.zeros((H, W), bool)) & eb
    keep_in = orp & corebb & ((L >= 80) | (L <= 30))
    for y, x in zip(*np.nonzero(orp & ~keep_in)):
        d_ = [np.linalg.norm(lb[y, x] - lb[y + b, x + a]) for b in (-1, 0, 1) for a in (-1, 0, 1)
              if (a or b) and 0 <= y + b < H and 0 <= x + a < W and opq[y + b, x + a]]
        if d_ and min(d_) < 12:
            continue                                   # 비슷한 색(ΔE<12) 이웃이 있으면 잡티가 아니다(그늘 단계)
        items.append({"type": "EYE_NOISE", "px": [[int(x), int(y)]]})
    line = (L < 45) & opq
    big_line = np.zeros((H, W), bool)
    for c in comps(line, minn=4):
        big_line |= c
    ch = np.hypot(lb[..., 1], lb[..., 2])
    whitec = (L >= 80) & (ch < 12) & opq
    for c in comps(line & eb & ~big_line, maxn=3):
        items.append({"type": "EYE_FRAG", "px": pts(c), "what": "선"})
    allcore = np.zeros((H, W), bool)
    for c in cores:
        if c:
            allcore |= c["mask"]
    for c in comps(whitec & eb & ~ndimage.binary_dilation(allcore, N8), maxn=3):
        items.append({"type": "EYE_FRAG", "px": pts(c), "what": "흰자"})
    hs = []
    for i, c in enumerate(cores):
        if not c or c["h"] < 3:
            hs.append(None)
            continue
        hs.append(c["h"])
        a, b, cc, d = c["bbox"]
        miss = []
        for x in range(a + 1, cc):
            ys = np.nonzero(c["mask"][:, x])[0]
            if not len(ys):
                continue
            t = ys.min()
            if not line[max(t - 3, 0):t, x].any():
                miss.append([int(x), int(max(t - 1, 0))])
        if miss:
            items.append({"type": "LID_GAP", "eye": i, "px": miss})
    if len(hs) == 2 and hs[0] and hs[1] and abs(hs[0] - hs[1]) >= 3:
        items.append({"type": "EYE_ASYM", "h": hs, "px": []})
    skinL = float(C.skinlab[0])
    dark = opq & (L < skinL - 25)
    hairmass = np.zeros((H, W), bool)
    for c in comps(dark, minn=41):
        hairmass |= c
    for i, c in enumerate(cores):
        if not c:
            continue
        a, b, cc, d = c["bbox"]
        band = np.zeros((H, W), bool)
        band[max(b - 13, 0):max(b - 1, 0), max(a - 4, 0):min(cc + 5, W)] = True
        info = []
        for s in comps(dark & band & ~hairmass, minn=2):
            ys, xs = np.nonzero(s)
            colh = [int(s[:, x].sum()) for x in range(xs.min(), xs.max() + 1)]
            info.append({"m": s, "x0": int(xs.min()), "x1": int(xs.max()), "ym0": float(ys[xs == xs.min()].mean()),
                         "ym1": float(ys[xs == xs.max()].mean()), "colh": colh, "w": int(xs.max() - xs.min() + 1)})
        info = [s for s in info if s["w"] >= 2 and s["w"] >= max(s["colh"]) - 1]
        info.sort(key=lambda s: s["x0"])
        for p, q in zip(info, info[1:]):
            gap = q["x0"] - p["x1"] - 1
            if 1 <= gap <= 3 and abs(q["ym0"] - p["ym1"]) <= 2.5:
                ya, yb = p["ym1"], q["ym0"]
                gp = [[int(x), int(round(ya + (yb - ya) * (x - p["x1"]) / (gap + 1)))] for x in range(p["x1"] + 1, q["x0"])]
                items.append({"type": "BROW_GAP", "eye": i, "px": gp})
        for s in info:
            med = float(np.median(s["colh"]))
            th = [s["x0"] + j for j, h in enumerate(s["colh"]) if h >= med + 2]
            if th:
                items.append({"type": "BROW_THICK", "eye": i, "px": [[int(x), int(np.nonzero(s["m"][:, x])[0].mean())] for x in th]})
    r = C.ref(name)
    if r is not None:
        ra = ndimage.binary_dilation(r[..., 3] > 0, N8)
        for c in comps(opq & ~ra, maxn=6):
            items.append({"type": "SPUR", "px": pts(c)})
        fam, _ = C.family(img)
        rfam, _ = C.family(r)
        feat = eb | mb
        for f_, g_ in ((2, 1), (1, 2)):
            for c in comps((fam == f_) & ~feat & (L >= 35), maxn=8):
                if not (rfam[c] == g_).mean() >= 0.75:
                    continue
                ring = ndimage.binary_dilation(c, N8) & ~c & opq
                if ring.sum() < 3 or (fam[ring] == g_).mean() < 0.7:
                    continue
                items.append({"type": "MISCOLOR", "px": pts(c), "what": "피부 위 머리색" if f_ == 2 else "머리 위 피부색"})
    return items, cores


def hairskin(S, B2, F, thr=100):
    Lq = lambda a: (a[..., 0].astype(int) * 299 + a[..., 1].astype(int) * 587 + a[..., 2].astype(int) * 114) // 1000
    m = (Lq(S) <= 50) & (Lq(B2) <= 50) & (Lq(F) >= thr) & (F[..., 3] >= 128)
    lb, n = ndimage.label(m, N8)
    bars = [[s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1] for s in ndimage.find_objects(lb)
            if s[0].stop - s[0].start >= 5 and s[1].stop - s[1].start <= 3]
    return {"px": int(m.sum()), "bars": bars}


def analyze(key, stage="line", imgs=None):
    C = Ctx(key, stage, imgs)
    res = {}
    for name, img in C.v.items():
        if name in ("base_4", "base_5", "base_6"):
            continue
        its, cores = analyze_view(C, name, img)
        res[name] = {"items": its, "eye_h": [c["h"] if c else None for c in cores], "eye_w": [c["w"] if c else None for c in cores]}
    hs = {}
    b2 = C.v["base_2"]
    for n_ in C.v:
        if n_.endswith("_blink2"):
            hs[n_] = hairskin(C.v[n_[:-7]], b2, C.v[n_])
    return C, res, hs


def counts(res):
    return {t: sum(sum(1 for i in r["items"] if i["type"] == t) for r in res.values()) for t in TYPES}


def main():
    args = sys.argv[1:]
    if "-h" in args or "--help" in args:
        print(__doc__)
        return
    stage = "line"
    if "--stage" in args:
        i = args.index("--stage")
        stage = args[i + 1]
        del args[i:i + 2]
    keys = args or KEYS
    out = {}
    p = OUT / f"detect_{stage}.json"
    if p.exists() and args:
        out = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        C, res, hs = analyze(k, stage)
        out[k] = {"views": res, "hairskin": hs}
        tot = counts(res)
        print(f"{k:24s}", " ".join(f"{t}:{n}" for t, n in tot.items()), "hairskin_bars", sum(len(h["bars"]) for h in hs.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    lines = [f"# face 검출 표 ({stage})", "", "| 인물 | 그림 | " + " | ".join(TYPES) + " | 눈 높이(L,R) |", "|---|---|" + "---|" * (len(TYPES) + 1)]
    for k in KEYS:
        if k not in out:
            continue
        for n, r in out[k]["views"].items():
            c = [sum(1 for i in r["items"] if i["type"] == t) for t in TYPES]
            if any(c):
                lines.append(f"| {k} | {n} | " + " | ".join(str(x) if x else "" for x in c) + f" | {r['eye_h']} |")
    (OUT / f"detect_{stage}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from aipx_config import cli_main
    cli_main(main)
