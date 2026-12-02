"""r3 보정·검사 — 눈 깨짐(G11)·선 끊김(G12)·외곽선 두께(G13). pixelize.run_portrait_r1 이 version "r3" 일 때 쓴다.

G11 눈: 양자화 전에 눈 상자(원화 캔버스 ss 배) 안을 역할별로 나눠 눈 전용 고정 팔레트로 칠한다
        (흰자·홍채 3단·동공·하이라이트·속눈썹). 축소 뒤 홍채 모양(덮임 ≥0.5 칸)·동공 1px·하이라이트 1~2px 을 보장하고,
        좌우 홍채 위끝·높이 차 ≤1px 를 잰다.
G12 선: 같은 선색 끝점 사이 1~2px 틈(8방향 사슬의 끝점, 진행 방향이 맞는 것)을 메운다. 실루엣 가장자리는 모두 sel-out
        → 외곽 닫힘 100%. 남은 '이을 수 있는 틈' 0 이어야 통과.
G13 두께: 바깥선은 빛 쪽(위·왼쪽 바깥) 1px, 그늘 쪽(아래·오른쪽 바깥) 최대 2px — 넘는 선색 칸은 안쪽 면 색으로 깎는다.
        가장자리 칸은 순검정 대신 안쪽 면 색의 진한 그늘(sel-out). 얼굴 내부 선(눈 상자 밖)은 1px(2×2 선 덩어리 0).
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage
from skimage.color import rgb2lab, lab2rgb
from sklearn.cluster import KMeans as _KMeans

try:                     # k-means 를 1 스레드로 — 여러 스레드의 합산 순서 때문에 실행마다 색이 달라지는 것을 막는다
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


class KMeans(_KMeans):
    def fit(self, X, y=None, sample_weight=None):
        if threadpool_limits is None:
            return super().fit(X, y, sample_weight)
        with threadpool_limits(1):
            return super().fit(X, y, sample_weight)


N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N8 = N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
EYE_V23 = False   # r4: pixelize 가 켠다. 표정에서 눈이 조금 내려가도(≤3.5칸) 홍채를 찾고,
                  # 윗속눈썹선 위(눈썹·머리 그늘)는 홍채 후보에서 빼며, 동공에 좌우로 끊긴 홍채 조각을 합친다
ROLES = ("lash", "sclera", "iris0", "iris1", "iris2", "pupil", "hl")


def _lab(rgb01):
    return rgb2lab(np.asarray(rgb01, np.float64).reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)


def _hex(c):
    return "#%02X%02X%02X" % tuple(int(v) for v in c)


def _nb(idx, dy, dx, fill=-2):
    H, W = idx.shape
    p = np.full((H + 2, W + 2), fill, idx.dtype)
    p[1:-1, 1:-1] = idx
    return p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


def line_cols(pal, L=45.0):
    return np.nonzero(_lab(pal / 255.0)[:, 0] < L)[0]


# ================================================================== G11 눈
def _slices(box, ss, H, W, grow=1):
    x0, y0, x1, y1 = box
    X0, Y0 = max((x0 - grow) * ss, 0), max((y0 - grow) * ss, 0)
    X1, Y1 = min((x1 + grow) * ss, W), min((y1 + grow) * ss, H)
    return Y0, Y1, X0, X1


def _band_lab(canvas, y0, y1, x0, x1):
    """캔버스 [y0:y1, x0:x1](범위는 잘라 맞춘다) 의 불투명·밝은(L>35) 칸 Lab. 비면 (0,3)."""
    H, W = canvas.shape[:2]
    y0, y1 = max(int(y0), 0), min(int(y1), H)
    x0, x1 = max(int(x0), 0), min(int(x1), W)
    if y1 <= y0 or x1 <= x0:
        return np.zeros((0, 3), np.float32)
    sub = canvas[y0:y1, x0:x1]
    px = sub[sub[..., 3] > 0.5][:, :3]
    if not len(px):
        return np.zeros((0, 3), np.float32)
    lab = _lab(px)
    return lab[lab[:, 0] > 35]


def skin_hair_lab(canvas, P, fw, ss, hair_hex=()):
    """눈 역할 판별에서 뺄 색: 뺨 띠 피부 3색(k-means) + 머리 사양색. 돌려주는 모양은 항상 (N,3)(N 은 0 일 수 있다).

    뺨 띠 = 눈 중간 + 0.22×얼굴 폭 ~ 입 − 2 (160 px). 눈과 입이 가까운 구도는 이 띠가 비거나 작다 →
    눈 중간 + 3 부터 일정 높이(얼굴 폭 0.12배, 4 px 이상) 띠 → 얼굴 가운데 상자(좌우 25~75%, 눈 중간 ±0.15×폭) 순으로 대신 잡는다.
    """
    ey, my = P["eye_mid"][1], P["mouth"][1]
    fl, fr = P["face_l"][0], P["face_r"][0]
    need = 4 * ss * ss                                   # 160 px 로 4칸 이상이어야 피부색으로 믿는다
    bands = [(ey + 0.22 * fw, my - 2, fl + 4, fr - 4),   # 160 px 좌표 (y0, y1, x0, x1)
             (ey + 3, ey + 3 + max(4.0, 0.12 * fw), fl + 4, fr - 4),
             (ey - 0.15 * fw, ey + 0.15 * fw, fl + 0.25 * (fr - fl), fl + 0.75 * (fr - fl))]
    lab = np.zeros((0, 3), np.float32)
    for by0, by1, bx0, bx1 in bands:
        if by1 - by0 < 1 or bx1 - bx0 < 1:
            continue
        cand = _band_lab(canvas, by0 * ss, by1 * ss, bx0 * ss, bx1 * ss)
        if len(cand) >= need:
            lab = cand
            break
        if len(cand) > len(lab):
            lab = cand
    if len(lab) > 40000:
        lab = lab[np.random.default_rng(0).choice(len(lab), 40000, replace=False)]
    cents = KMeans(3, n_init=3, random_state=0).fit(lab).cluster_centers_ if len(lab) > 30 else lab[:3]
    hair = [_lab(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)[None] / 255.0)[0] for h in hair_hex]
    out = np.array(list(cents) + hair, np.float32).reshape(-1, 3)
    return out


def eye_roles(canvas, box, ss, avoid, iris_ref=None, ref_de=20.0):
    """눈 상자 1개 → 역할 마스크(캔버스 부분 좌표) + 부분 위치. 역할: lash·sclera·iris·pupil·hl."""
    H, W = canvas.shape[:2]
    Y0, Y1, X0, X1 = _slices(box, ss, H, W)
    sub = canvas[Y0:Y1, X0:X1]
    lab = rgb2lab(np.clip(sub[..., :3], 0, 1))
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    op = sub[..., 3] > 0.5
    avoid = np.asarray(avoid, np.float32).reshape(-1, 3)
    if len(avoid):
        dav = np.min(np.sqrt(((lab[..., None, :] - avoid[None, None]) ** 2).sum(-1)), -1)
    else:                                            # 피할 색이 없으면(뺨·머리색 모두 못 잡음) 모든 칸을 후보로
        dav = np.full(L.shape, np.inf)
    stuff = op & (dav > 13)
    if EYE_V23 and iris_ref is not None:              # 붉은 홍채 중간색이 머리·뺨 그늘 색과 ΔE<13 이어도 홍채 쪽에 더 가까우면 남긴다
        dI0 = np.sqrt(((lab[..., None, :] - iris_ref[None, None]) ** 2).sum(-1)).min(-1)
        stuff = op & ((dav > 13) | (dI0 < dav - 3))
    k = max(ss // 4, 1)
    bright = ndimage.binary_opening(stuff & (L > 80) & (C < 18), iterations=1)
    dark = stuff & (L < 32)
    r = {"slice": (Y0, Y1, X0, X1), "open": False, "bright_px160": round(float(bright.sum()) / ss / ss, 1)}
    cy0, cx0 = (box[1] + box[3]) / 2 * ss - Y0, (box[0] + box[2]) / 2 * ss - X0

    def iris_like(comp):
        # 표정 프레임: 기준 그림 홍채 3단 중 가장 가까운 색과 ΔE < ref_de 인 칸이 절반 이상(볼터치·눈물·머리 덩어리 제외)
        if iris_ref is None:
            return True
        d = np.sqrt(((lab[comp][:, None, :] - iris_ref[None]) ** 2).sum(-1)).min(1)
        return (d < ref_de).mean() >= 0.5

    dI = (np.sqrt(((lab[..., None, :] - iris_ref[None, None]) ** 2).sum(-1)).min(-1) if iris_ref is not None
          else np.zeros(L.shape))

    dI_ml = (np.sqrt(((lab[..., None, :] - iris_ref[1:][None, None]) ** 2).sum(-1)).min(-1)
             if iris_ref is not None and len(iris_ref) >= 2 else None)

    def pick_seed(mid):
        if iris_ref is not None:                       # 홍채와 이어진 볼터치·피부 그늘은 떼어 내고 고른다
            mid = mid & (dI < ref_de * 1.4)
        # 홍채 씨앗 = 눈 상자 가운데(랜드마크)에 가장 가까운 큰 덩어리 — 머리 가닥(홍채와 같은 금색일 수 있음)은 멀다
        lb, n = ndimage.label(mid)
        best, seed = None, None
        cands = []
        for i in range(1, n + 1):
            comp = lb == i
            if comp.sum() < 1.5 * ss * ss or not iris_like(comp):
                continue
            yy, xx = np.nonzero(comp)
            dmin = np.sqrt((yy - cy0) ** 2 + (xx - cx0) ** 2).min()
            if EYE_V23:
                cands.append((dmin, comp))
            if best is None or dmin < best:
                best, seed = dmin, comp
        if EYE_V23 and iris_ref is not None and len(iris_ref) >= 2:
            # 진한 홍채 단은 머리 그늘과 비슷하다 → 거리 안 후보 중 홍채 중간·밝은 단 칸이 가장 많은 덩어리
            # (가장 가까운 후보보다 1.5칸 넘게 먼 것은 머리 가닥일 수 있어 뺀다)
            ok = [(int((dI_ml[c_] < ref_de).sum()), -d_, c_) for d_, c_ in cands
                  if d_ <= 4.5 * ss and best is not None and d_ <= best + 1.5 * ss]
            ok = [o for o in ok if o[0] >= ss * ss]
            if ok:
                o = max(ok, key=lambda q: (q[0], q[1]))
                return o[2]
        return (seed if seed is not None and best <= (4.5 if EYE_V23 else 2.5) * ss else None)

    mid = ndimage.binary_opening(stuff & ~bright & ~dark & (C > 10), iterations=k)
    seed = pick_seed(mid)
    if seed is None:
        return r
    mid0 = mid
    for _pass in range(2 if EYE_V23 else 1):         # r4: 첫 씨앗이 눈썹 띠면 속눈썹 색이 틀린다 → 자른 뒤 씨앗으로 한 번 더
        # 속눈썹 색 = 홍채 x 범위 밖의 어두운 칸 중앙값. 그 색과 먼 어두운 칸 중 채도 있는 것은 홍채 윗단(진한 홍채)
        # 또는 머리카락 그늘 → 진한 홍채는 홍채로 넣고, 속눈썹·동공 역할은 속눈썹 색에 가까운 칸만(머리 가닥을 검게 칠하지 않게)
        sx_ = np.nonzero(seed.any(0))[0]
        xs_all = np.arange(dark.shape[1])[None].repeat(dark.shape[0], 0)
        outx = dark & ((xs_all < sx_.min()) | (xs_all > sx_.max()))
        if outx.sum() >= 10:                                 # 머리 그늘이 섞이면 가장 어두운 40% 만(속눈썹은 가장 어둡다)
            outx &= L <= np.percentile(L[outx], 40)
        ref = lab[outx] if outx.sum() >= 10 else lab[dark & (L <= np.percentile(L[dark], 30) if dark.any() else dark)]
        lash_lab = np.median(ref, 0) if len(ref) else np.array([10.0, 0, 0])
        if EYE_V23 and dark.any() and len(ref):      # 홍채 x 범위 밖이 머리 그늘뿐이면(씨앗이 눈썹 띠) 가장 어두운 30% 로
            dk = lab[dark & (L <= np.percentile(L[dark], 30))]
            if len(dk) and lash_lab[0] > np.median(dk[:, 0]) + 10:
                lash_lab = np.median(dk, 0)
        dl = np.sqrt(((lab - lash_lab) ** 2).sum(-1))
        lashlike = dark & (dl < 16)
        pupil_dark = dark & (L < 22) & (dl < 28)          # 동공 = 속눈썹에 가까운 아주 어두운 색(진한 붉은 홍채 윗단은 아님)
        iris_dark = dark & ~lashlike & ~pupil_dark & (C > 10)
        mid = ndimage.binary_opening(stuff & ~bright & ~(dark & ~iris_dark) & (C > 10), iterations=k)
        if EYE_V23:                                       # 홍채는 윗속눈썹선 아래에만 — 가장 큰 속눈썹 덩어리(윗속눈썹선)의 열별 윗끝 위는 뺀다
            lt = ndimage.binary_opening(lashlike, np.ones((k + 1, 1)))
            lbl, nl = ndimage.label(lt, np.ones((3, 3)))
            if nl:                                    # 윗속눈썹선 = 가로로 가장 넓은 덩어리(세로 머리 가닥은 좁다)
                wid = [np.ptp(np.nonzero((lbl == i).any(0))[0]) for i in range(1, nl + 1)]
                lt = lbl == (int(np.argmax(wid)) + 1)
            top = np.where(lt.any(0), lt.argmax(0), -1)
            rows_ = np.arange(mid.shape[0])[:, None]
            mid = mid & ~((top[None] >= 0) & (rows_ < top[None]))
        seed = pick_seed(mid) if pick_seed(mid) is not None else seed
    dark = lashlike | pupil_dark
    # 동공 띠가 홍채를 위아래로 끊은 경우(먼 눈): 씨앗 x 범위 안·바로 위아래에 있는 같은 색상(hue) 덩어리를 홍채 윗단으로 합친다
    lbm, nm = ndimage.label(mid)
    sxa, sxb = np.nonzero(seed.any(0))[0][[0, -1]]
    sya, syb = np.nonzero(seed.any(1))[0][[0, -1]]
    hue = lambda m: np.degrees(np.arctan2(np.median(lab[..., 2][m]), np.median(lab[..., 1][m])))
    h0 = hue(seed)
    for i in range(1, nm + 1):
        comp = (lbm == i) & ~seed
        if comp.sum() < 0.5 * ss * ss:
            continue
        cy_, cx_ = np.nonzero(comp)
        near_v = (cy_.mean() < sya and cy_.max() >= sya - 3 * ss) or (cy_.mean() > syb and cy_.min() <= syb + 3 * ss)
        # 위쪽 덩어리는 홍채 윗단 그라데이션처럼 씨앗보다 어두울 때만(같은 색 머리 가닥은 밝다)
        darker = np.median(L[comp]) < np.median(L[seed]) - 10 if cy_.mean() < sya else True
        inside_x = cx_.min() >= sxa - ss and cx_.max() <= sxb + ss      # 눈썹처럼 홍채 폭 밖으로 뻗은 것은 아니다
        if inside_x and near_v and darker and abs(hue(comp) - h0) < 30 and iris_like(comp):
            seed = seed | comp
        elif EYE_V23 and abs(hue(comp) - h0) < 30 and iris_like(comp):
            # 동공·머리 가닥에 좌우로 끊긴 홍채 조각: 세로 범위가 씨앗과 절반 이상 겹치고 가로 틈 ≤1.5칸
            ov = min(cy_.max(), syb) - max(cy_.min(), sya) + 1
            gap = max(cx_.min() - sxb, sxa - cx_.max())
            inside_y = cy_.min() >= sya - 2 * ss and cy_.max() <= syb + 2 * ss     # 위아래로 길게 뻗은 머리 가닥은 아니다
            if ov >= 0.5 * (cy_.max() - cy_.min() + 1) and gap <= 1.5 * ss and inside_y:
                seed = seed | comp
    ys, xs = np.nonzero(seed)
    hull = np.zeros(seed.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))], 1)
    hull = cv2.dilate(hull, np.ones((k * 2 + 1,) * 2, np.uint8)) > 0
    iris = mid & hull

    def inside(m, thr):
        lb2, n2 = ndimage.label(m, np.ones((3, 3)))
        out = np.zeros_like(m)
        for i in range(1, n2 + 1):
            c = lb2 == i
            if (c & hull).sum() >= thr * c.sum():
                out |= c
        return out

    # 하이라이트 = 밝은 덩어리 중 무게중심이 홍채 x 범위 안쪽(가장자리 15% 제외)이고 홍채보다 훨씬 작은 것
    #   (속눈썹에 걸쳐 있어도 된다). 흰자는 홍채 옆(x 범위 밖)에 있다.
    sx = np.nonzero(seed.any(0))[0]
    xa, xb = sx.min(), sx.max()
    lbb, nb_ = ndimage.label(bright, np.ones((3, 3)))
    hl = np.zeros_like(bright)
    for i in range(1, nb_ + 1):
        c = lbb == i
        yy, xx = np.nonzero(c)
        fin = (c & hull).sum() / c.sum()
        if (xa <= xx.mean() <= xb or fin >= 0.6) and c.sum() < 0.8 * seed.sum() and fin >= 0.3:
            hl |= c
    # 동공 = 홍채에 둘러싸인 어두운 덩어리 + (윗 속눈썹과 붙은 경우) 홍채 안쪽·위 30% 아래의 어두운 칸
    hy = np.nonzero(hull.any(1))[0]
    band = np.zeros_like(hull)
    band[hy.min() + int(0.3 * (hy.max() - hy.min())):hy.max() + 1] = True
    pupil = inside(dark, 0.8) | (dark & ndimage.binary_erosion(hull, iterations=k) & band)
    lash = dark & ~pupil
    sclera = bright & ~hl
    r.update(open=True, lash=lash, sclera=sclera, iris=iris, pupil=pupil, hl=hl, L=L, lab=lab, hull=hull,
             stuff=stuff)
    return r


def eye_palette(canvas, eye_boxes, ss, avoid):
    """기준 그림 두 눈에서 눈 전용 팔레트(흰자·홍채 3단·동공·하이라이트·속눈썹) — 모든 표정·프레임이 같은 색."""
    acc = {k: [] for k in ("lash", "sclera", "iris", "pupil", "hl")}
    for b in eye_boxes:
        r = eye_roles(canvas, b, ss, avoid)
        if not r["open"]:
            continue
        for k in acc:
            acc[k].append(r["lab"][r[k]])
    cat = {k: np.concatenate(v) if v and sum(len(x) for x in v) else np.zeros((0, 3)) for k, v in acc.items()}
    pal = {}
    il = cat["iris"]
    if len(il) >= 30:
        km = KMeans(3, n_init=4, random_state=0).fit(il)
        cs = sorted(km.cluster_centers_, key=lambda c: c[0])
        for i, c in enumerate(cs):
            pal[f"iris{i}"] = c
    for k in ("lash", "sclera", "pupil", "hl"):
        if len(cat[k]) >= 4:
            pal[k] = np.median(cat[k], 0)
    if "hl" in pal:                                     # 하이라이트는 가장 밝은 흰색으로(흰자와 구분)
        pal["hl"] = np.array([max(pal["hl"][0], 97.0), 0.0, 0.0])
    if "pupil" in pal and "iris0" in pal and pal["pupil"][0] > pal["iris0"][0] - 6:
        pal["pupil"] = pal["iris0"] * np.array([0.55, 0.8, 0.8])
    rgb = {k: np.clip(np.round(lab2rgb(np.asarray(v, np.float64)[None, None])[0, 0] * 255), 0, 255).astype(np.uint8)
           for k, v in pal.items()}
    return rgb


def eye_precanvas(canvas, eye_boxes, ss, avoid, epal):
    """양자화 전 눈 처리: 역할 칸을 눈 팔레트 색으로 칠한다(홍채는 3단 중 가장 가까운 단). 반환 (캔버스, 눈 정보)."""
    out = canvas.copy()
    infos = []
    iris_keys = [k for k in ("iris0", "iris1", "iris2") if k in epal]
    ilab = _lab(np.array([epal[k] for k in iris_keys], np.float32) / 255.0) if iris_keys else None
    for b in eye_boxes:
        r = eye_roles(canvas, b, ss, avoid, iris_ref=ilab)
        info = {"box": b, "open": r["open"], "bright_px160": r.get("bright_px160", 0)}
        if r["open"]:
            Y0, Y1, X0, X1 = r["slice"]
            sub = out[Y0:Y1, X0:X1]
            steps = {}
            if ilab is not None:
                d = ((r["lab"][..., None, :] - ilab[None, None]) ** 2).sum(-1)
                st = d.argmin(-1)
                for i, k in enumerate(iris_keys):
                    steps[k] = r["iris"] & (st == i)
            for k, m in [("sclera", r["sclera"]), ("lash", r["lash"])] + list(steps.items()) + \
                        [("pupil", r["pupil"]), ("hl", r["hl"])]:
                if k in epal and m.any():
                    sub[m, :3] = epal[k] / 255.0
            # 160 좌표 정보: 칸별 덮임(역할), 하이라이트 덩어리, 동공 중심
            x0b, y0b = X0 // ss, Y0 // ss
            hh, ww = (Y1 - Y0) // ss, (X1 - X0) // ss

            def cov(m):
                m = m[:hh * ss, :ww * ss]
                return m.reshape(hh, ss, ww, ss).mean((1, 3))
            info.update(origin=(x0b, y0b), cov={k: cov(m) for k, m in
                                                 [("iris_all", r["iris"] | r["pupil"] | r["hl"]), ("pupil", r["pupil"]),
                                                  ("hl", r["hl"]), ("lash", r["lash"]), ("sclera", r["sclera"])]
                                                 + list(steps.items())})
            lb, n = ndimage.label(r["hl"], np.ones((3, 3)))
            blobs = []
            for i in range(1, n + 1):
                ys, xs = np.nonzero(lb == i)
                blobs.append({"area_px160": round(len(ys) / ss / ss, 2),
                              "c160": (x0b + xs.mean() / ss, y0b + ys.mean() / ss), "mask": cov(lb == i)})
            info["hl_blobs"] = sorted(blobs, key=lambda q: -q["area_px160"])
            if r["pupil"].any():
                ys, xs = np.nonzero(r["pupil"])
                info["pupil_c160"] = (x0b + xs.mean() / ss, y0b + ys.mean() / ss)
                info["pupil_area_px160"] = round(len(ys) / ss / ss, 2)
            ys, xs = np.nonzero(r["sclera"] | r["iris"] | r["pupil"] | r["hl"])
            info["open_w160"] = round((xs.max() - xs.min() + 1) / ss, 1) if len(xs) else 0
        infos.append(info)
    return out, infos


def eye_fix160(idx, pal, infos, epal_idx, majority=False):
    """축소 뒤: 홍채 모양(덮임 ≥0.5 → 홍채 단, <0.2 인 홍채색 → 둘레색)·동공 1px·하이라이트 1~2px 보장."""
    out = idx.copy()
    iris_ids = [epal_idx[k] for k in ("iris0", "iris1", "iris2") if k in epal_idx]
    eye_ids = set(iris_ids) | {epal_idx.get(k) for k in ("pupil", "hl")}
    log = []
    for inf in infos:
        if not inf.get("open"):
            log.append({"open": False})
            continue
        x0, y0 = inf["origin"]
        cv = inf["cov"]
        hh, ww = cv["iris_all"].shape
        reg = out[y0:y0 + hh, x0:x0 + ww]
        n_set = 0
        steps = [k for k in ("iris0", "iris1", "iris2") if k in cv]
        stc = np.stack([cv[k] for k in steps], -1) if steps else None
        ia = cv["iris_all"]
        for y in range(hh):
            for x in range(ww):
                c = reg[y, x]
                if c < 0:
                    continue
                if ia[y, x] >= 0.5 and c not in eye_ids and not (cv["lash"][y, x] >= 0.5):
                    if stc is not None and stc[y, x].sum() > 0:
                        reg[y, x] = epal_idx[steps[int(stc[y, x].argmax())]]
                        n_set += 1
                    elif majority and steps:              # r4: 하이라이트로만 덮인 칸(큰 반사·눈물 광택) → 이웃 홍채 단(하이라이트는 1~2px 로 따로)
                        v = [reg[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < hh and 0 <= x + dx < ww
                             and reg[y + dy, x + dx] in [epal_idx[k] for k in steps]]
                        reg[y, x] = _major(v) if v else epal_idx[steps[len(steps) // 2]]
                        n_set += 1
                elif c in iris_ids and (ia[y, x] < 0.2 or (majority and ia[y, x] < 0.5)):
                    # r4(v2.3 IoU ≥0.85): 홍채 덮임 0.2~0.5 칸도 흰자·속눈썹 덮임이 더 크면 그 역할로(덮임 다수결)
                    # 홍채 밖으로 번진 홍채색 → 그 칸에서 가장 많이 덮은 다른 역할(흰자·속눈썹), 없으면 둘레 최다색
                    alt = max(("sclera", "lash"), key=lambda k: cv[k][y, x])
                    if cv[alt][y, x] >= 0.3 and alt in epal_idx:
                        reg[y, x] = epal_idx[alt]
                    else:
                        v = [reg[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < hh and 0 <= x + dx < ww
                             and reg[y + dy, x + dx] >= 0 and reg[y + dy, x + dx] not in eye_ids]
                        if v:
                            vals, cnt = np.unique(v, return_counts=True)
                            reg[y, x] = vals[cnt.argmax()]
                    n_set += 1
        # 동공
        pup = None
        if "pupil" in epal_idx and inf.get("pupil_c160") and inf.get("pupil_area_px160", 0) >= 0.3:
            px_, py_ = inf["pupil_c160"]
            pup = (int(py_) - y0, int(px_) - x0)
            if 0 <= pup[0] < hh and 0 <= pup[1] < ww:
                strong = cv["pupil"] >= 0.5
                strong[pup] = True
                reg[strong & (reg >= 0)] = epal_idx["pupil"]
        # 하이라이트 1~2px
        hl_id = epal_idx.get("hl")
        want = []
        blobs = inf.get("hl_blobs", [])
        if hl_id is not None and blobs:
            def best_cells(b, n):
                m = b["mask"].copy()
                if pup is not None and m.shape == cv["pupil"].shape:
                    m[pup] *= 0.5
                order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]
                return [tuple(o) for o in order[:n] if m[tuple(o)] > 0]
            b0 = blobs[0]
            want += best_cells(b0, 2 if b0["area_px160"] >= 1.6 else 1)
            if len(want) < 2 and len(blobs) > 1 and blobs[1]["area_px160"] >= 0.3:
                c2 = [c for c in best_cells(blobs[1], 2) if c not in want]
                want += c2[:1]
            if not want:                                  # 원화 하이라이트가 작아도 1px 는 반드시
                cy, cx = b0["c160"][1] - y0, b0["c160"][0] - x0
                want = [(int(np.clip(cy, 0, hh - 1)), int(np.clip(cx, 0, ww - 1)))]
            stray = reg == hl_id
            for (y, x) in zip(*np.nonzero(stray)):
                if (y, x) in want:
                    continue
                if ia[y, x] >= (0.5 if majority else 0.2) and stc is not None and stc[y, x].sum():
                    reg[y, x] = epal_idx[steps[int(stc[y, x].argmax())]]
                elif majority and steps and ia[y, x] >= 0.5:  # r4: 하이라이트로만 덮인 홍채 칸 → 이웃 홍채 단(흰자로 보내지 않음)
                    v = [reg[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < hh and 0 <= x + dx < ww
                         and reg[y + dy, x + dx] in [epal_idx[k] for k in steps]]
                    reg[y, x] = _major(v) if v else epal_idx[steps[len(steps) // 2]]
                else:                                    # 홍채 밖 흰 칸 = 흰자(덮임이 더 크면 속눈썹)
                    alt = max(("sclera", "lash"), key=lambda k: cv[k][y, x])
                    reg[y, x] = epal_idx.get(alt, reg[y, x])
            for c in want:
                reg[c] = hl_id
        # 홍채 본체와 떨어진 홍채색 부스러기(속눈썹 띠에 섞인 진한 홍채색) → 둘레의 눈 밖 색
        body_ids = list(eye_ids - {None})
        lb_, n_ = ndimage.label(np.isin(reg, body_ids), np.ones((3, 3)))
        if n_ > 1:
            sz = ndimage.sum(np.ones_like(lb_), lb_, range(1, n_ + 1))
            keep_ = int(np.argmax(sz)) + 1
            for i_ in range(1, n_ + 1):
                if i_ == keep_ or sz[i_ - 1] > 3:
                    continue
                for (y, x) in zip(*np.nonzero(lb_ == i_)):
                    v = [reg[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < hh and 0 <= x + dx < ww
                         and reg[y + dy, x + dx] >= 0 and reg[y + dy, x + dx] not in body_ids]
                    if v:
                        vals, cnt = np.unique(v, return_counts=True)
                        reg[y, x] = vals[cnt.argmax()]
        if majority:                                     # r4 v2.3 G11: 눈 안(흰자·홍채 덮임 ≥0.5) 이물 색 0 — 덮임이 큰 역할로
            lcs = set(line_cols(pal, 45.0).tolist())
            okc = set(i for i in epal_idx.values() if i is not None) | lcs
            for y in range(hh):
                for x in range(ww):
                    c = reg[y, x]
                    if c < 0 or c in okc or cv["lash"][y, x] >= 0.3:
                        continue
                    if ia[y, x] >= 0.5 and steps:
                        reg[y, x] = (epal_idx[steps[int(stc[y, x].argmax())]] if stc[y, x].sum() > 0
                                     else epal_idx[steps[len(steps) // 2]])
                        n_set += 1
                    elif cv["sclera"][y, x] >= 0.5 and "sclera" in epal_idx:
                        reg[y, x] = epal_idx["sclera"]
                        n_set += 1
            pid = epal_idx.get("pupil")                  # 속눈썹이 동공색으로 양자화된 칸(홍채 밖) → 속눈썹
            if pid is not None and "lash" in epal_idx:
                for y, x in zip(*np.nonzero((reg == pid) & (ia < 0.5) & (cv["pupil"] < 0.5))):
                    reg[y, x] = epal_idx["lash"] if cv["lash"][y, x] >= cv["sclera"][y, x] else epal_idx.get("sclera", pid)
        if majority and steps:                           # r4: 홍채 한 덩어리 — 머리 가닥·속눈썹 1칸에 끊긴 조각은 사이 칸(홍채 덮임 ≥0.2)을 홍채로 잇는다
            body_ids2 = [epal_idx[k] for k in steps] + [epal_idx[k] for k in ("pupil", "hl") if k in epal_idx]
            for _ in range(3):
                lb2, n2 = ndimage.label(np.isin(reg, body_ids2), np.ones((3, 3)))
                if n2 <= 1:
                    break
                sz2 = ndimage.sum(np.ones_like(lb2), lb2, range(1, n2 + 1))
                main = int(np.argmax(sz2)) + 1
                near_main = cv2.dilate((lb2 == main).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                near_rest = cv2.dilate(((lb2 > 0) & (lb2 != main)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                br = near_main & near_rest & (lb2 == 0) & (ia >= 0.3) & (reg >= 0)
                if not br.any():                         # 이을 칸(홍채 덮임 ≥0.3)이 없으면 작은 조각(≤본체 1/3)을 둘레 역할색으로
                    for j in range(1, n2 + 1):
                        if j == main or sz2[j - 1] > sz2[main - 1] / 3:
                            continue
                        for y, x in zip(*np.nonzero(lb2 == j)):
                            alt = max(("sclera", "lash"), key=lambda k: cv[k][y, x])
                            reg[y, x] = epal_idx.get(alt, reg[y, x])
                    break
                for y, x in zip(*np.nonzero(br)):
                    v = [reg[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < hh and 0 <= x + dx < ww
                         and reg[y + dy, x + dx] in [epal_idx[k] for k in steps]]
                    reg[y, x] = _major(v) if v else epal_idx[steps[len(steps) // 2]]
        if hl_id is not None and not want and steps:     # 원화에서 하이라이트를 못 찾음 → 홍채 위·오른쪽 칸에 1px(빛은 왼쪽 위지만 눈은 오른쪽을 본다)
            cand = np.argwhere((ia >= 0.5) & np.isin(reg, iris_ids))
            if len(cand):
                top = cand[:, 0].min()
                row = cand[cand[:, 0] <= top + 2]
                c = tuple(row[np.argmax(row[:, 1] - row[:, 0])])
                reg[c] = hl_id
                want = [c]
        log.append({"open": True, "iris_set_px": n_set, "hl_px": [list(map(int, (x0 + c[1], y0 + c[0]))) for c in want],
                    "pupil_px": [int(x0 + pup[1]), int(y0 + pup[0])] if pup else None})
    return out, log


def g11_eyes(idx, pal, infos, epal_idx, v23=False, cover=None, pattern_ids=(), glow=False):
    """G11: 눈마다 하이라이트 1~2px·홍채 IoU ≥0.6·홍채 덩어리 1개·동공 있음, 좌우 홍채 위끝·높이 차 ≤1px.
    cover(v2.5 앞머리 긴 인물 g11_hair_cover, 160 bool): 그 칸은 IoU·이물에서 뺀다(앞머리가 눈을 덮는 디자인 사양).
    v2.7 pattern_ids(앞머리 긴 인물 g11_iris_pattern — 홍채보다 어두운 동심원·십자 무늬 색): 홍채 몸으로 보고 하이라이트로 세지 않는다.
    v2.7 glow(회색 발광 인물 g11_glow_eye): 발광 홍채 한 덩어리, 동공 없어도 됨, 하이라이트 = 홍채 칸 중 가장 밝은 L 의 칸 수 1~4."""
    pattern_ids = [int(i) for i in pattern_ids]
    iris_ids = [epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx] + pattern_ids
    eyes = []
    for inf in infos:
        if not inf.get("open"):
            # 흰자(밝은 무채색)가 1.5칸 이상 보이는데 홍채를 못 찾았으면 '뜬 눈 미검출' = 실패(감은 눈으로 넘기지 않는다)
            und = inf.get("bright_px160", 0) >= 1.5
            eyes.append({"open": False, "undetected": bool(und), "bright_px160": inf.get("bright_px160", 0), "pass": not und})
            continue
        x0, y0 = inf["origin"]
        ia = inf["cov"]["iris_all"]
        hh, ww = ia.shape
        reg = idx[y0:y0 + hh, x0:x0 + ww]
        cl = cover[y0:y0 + hh, x0:x0 + ww] if cover is not None else np.zeros(reg.shape, bool)
        ideal = (ia >= 0.5) & ~cl
        im = np.isin(reg, iris_ids) & (cv2.dilate((ia >= 0.2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~cl
        inter, uni = (im & ideal).sum(), (im | ideal).sum()
        lb, n = ndimage.label(im, np.ones((3, 3)))
        sizes = [ndimage.sum(im, lb, i) for i in range(1, n + 1) if (ideal & (lb == i)).any()]
        hl = int(((reg == epal_idx.get("hl", -9)) & (cv2.dilate(im.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).sum())
        if glow and im.any():                          # v2.7 회색 발광 인물: 가장 밝은 칸(L 최대 ±1) 수 = 하이라이트
            Lr = _lab(pal / 255.0)[:, 0]
            lv = Lr[reg[im]]
            hl = int((lv >= lv.max() - 1.0).sum())
        # 머리 가닥(홍채와 같은 색일 수 있음) 제외. 세로는 3칸 여유(먼 눈 정렬·키우기로 옮긴 홍채도 잰다)
        near_ = cv2.dilate((ia >= 0.2).astype(np.uint8), np.ones((7, 3), np.uint8)) > 0
        body = np.isin(reg, [epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil") if k in epal_idx] + pattern_ids) & near_
        ys = np.nonzero(body.any(1))[0]
        e = {"open": True, "hl_px": hl, "iou": round(inter / max(uni, 1), 2),
             "iou_cells": [int(inter), int(im.sum()), int(ideal.sum())],
             "iou_miss": [[int(x0 + x), int(y0 + y), int(reg[y, x])] for y, x in zip(*np.nonzero(ideal & ~im))][:6],
             "iou_extra": [[int(x0 + x), int(y0 + y), round(float(ia[y, x]), 2)] for y, x in zip(*np.nonzero(im & ~ideal))][:6], "iris_parts": int(sum(1 for s in sizes if s >= 2)),
             "pupil_px": int((reg == epal_idx.get("pupil", -9)).sum()),
             "pupil_expected": bool(inf.get("pupil_area_px160", 0) >= 0.3),
             "iris_top": int(y0 + ys.min()) if len(ys) else None, "iris_h": int(ys.max() - ys.min() + 1) if len(ys) else 0,
             "iris_w": int(np.ptp(np.nonzero(im.any(0))[0]) + 1) if im.any() else 0, "open_w160": inf.get("open_w160")}
        e["pass"] = bool(1 <= hl <= (4 if glow else 2) and e["iou"] >= (0.85 if v23 else 0.6) and e["iris_parts"] == 1
                         and (glow or e["pupil_px"] >= 1 or not e["pupil_expected"]))
        if v23:                                          # r4: 눈 안(흰자·홍채) 이물 색 0, 먼 눈 홍채 폭 ≥5
            cv_ = inf["cov"]
            opening = ((ia >= 0.5) | (cv_["sclera"] >= 0.5)) & (cv_["lash"] < 0.3)
            eid = [v for v in epal_idx.values()] + pattern_ids
            lc_ = set(line_cols(pal, 45.0).tolist())
            lab_ = _lab(pal / 255.0)                     # b3: 흰자가 하이라이트와 합쳐져 눈 팔레트에 sclera 가 없을 때(흰자 없는 인물) — 거의 흰색(L≥88·채도<10)은 흰자로 본다
            white_ = [i for i in range(len(pal)) if lab_[i, 0] >= 88 and np.hypot(lab_[i, 1], lab_[i, 2]) < 10]
            ep_ = lab_[eid] if eid else np.zeros((0, 3))     # b3: 눈 팔레트 색과 ΔE<10 인 변형(홍채 밝은 단 등)도 눈 색
            near_ = [i for i in range(len(pal)) if len(ep_) and np.linalg.norm(ep_ - lab_[i], axis=1).min() < 10]
            core_ = ndimage.binary_erosion(opening)        # b3: 눈꺼풀 경계 1칸은 정렬 허용(안티에일리어싱 어긋남)
            fm = core_ & (reg >= 0) & ~np.isin(reg, eid + white_ + near_) & ~np.isin(reg, list(lc_)) & ~cl
            e["covered_px"] = int((cl & opening).sum())
            e["foreign_px"] = int(fm.sum())
            e["foreign_samples"] = [[int(x0 + x), int(y0 + y)] for y, x in zip(*np.nonzero(fm))][:6]
            e["pass"] = e["pass"] and e["foreign_px"] == 0 and e["iris_w"] >= 5
        eyes.append(e)
    op = [e for e in eyes if e.get("open")]
    lr = None
    if len(op) == 2 and None in (op[0]["iris_top"], op[1]["iris_top"]):   # 홍채 칸을 못 찾은 뜬 눈(앞머리에 덮임 등) → 좌우 비교 불가
        lr = {"d_top": None, "d_h": None, "d_w_info": None, "pass": False, "no_iris": True}
    elif len(op) == 2:
        lr = {"d_top": abs(op[0]["iris_top"] - op[1]["iris_top"]), "d_h": abs(op[0]["iris_h"] - op[1]["iris_h"]),
              "d_w_info": abs(op[0]["iris_w"] - op[1]["iris_w"])}
        lr["pass"] = lr["d_top"] <= 1 and lr["d_h"] <= (2 if v23 else 1)
    ok = all(e["pass"] for e in eyes if "pass" in e) and (lr is None or lr["pass"])
    return {"eyes": eyes, "lr": lr, "pass": bool(ok), "n_open": len(op)}


# ================================================================== G13 외곽선 두께 + sel-out
def shade_maps(pal):
    pl = _lab(pal / 255.0)
    s1, s2 = np.zeros(len(pal), int), np.zeros(len(pal), int)
    for k, (L, a, b) in enumerate(pl):
        for arr, f in ((s2, 0.45), (s1, 0.70)):
            tgt = np.array([L * f, a * 0.85, b * 0.85])
            d = 0.6 * (pl[:, 0] - tgt[0]) ** 2 + (pl[:, 1] - tgt[1]) ** 2 + (pl[:, 2] - tgt[2]) ** 2
            d[pl[:, 0] >= L - 8] = np.inf
            arr[k] = int(d.argmin()) if np.isfinite(d).any() else k
    return s1, s2


def _edge(idx):
    tr = {d: (_nb(idx, *d, fill=0) == -1) for d in N4}
    edge = (idx >= 0) & np.any(np.stack(list(tr.values())), 0)
    return edge, tr


def is_black(pal):
    pl = _lab(pal / 255.0)
    return (pl[:, 0] < 10) & (np.hypot(pl[:, 1], pl[:, 2]) < 8)


def thickness(idx, pal, LC=None, scan=5):
    """가장자리 칸마다 바깥선 두께 = 1(가장자리 = sel-out) + 안쪽으로 이어진 선색 칸 수. 선색이 scan 칸 넘게 이어지면
    어두운 면(검은 옷 등)이라 제외. 반환: [(y, x, 두께, 그늘쪽?, 안쪽 면색, 선 칸 좌표들)]."""
    LC = set((line_cols(pal, 35.0) if LC is None else LC).tolist())
    edge, tr = _edge(idx)
    H, W = idx.shape
    res = []
    for y, x in zip(*np.nonzero(edge)):
        dirs = [d for d in N4 if tr[d][y, x]]
        shadow = any(d in ((1, 0), (0, 1)) for d in dirs)
        best = None
        for (dy, dx) in dirs:
            iy, ix = -dy, -dx
            run = []
            fill = None
            for k in range(1, scan + 1):
                yy, xx = y + iy * k, x + ix * k
                if not (0 <= yy < H and 0 <= xx < W) or idx[yy, xx] < 0 or edge[yy, xx]:
                    break                                # 다른 가장자리 칸(모서리·가는 끝)을 지나면 두께가 아니다
                if idx[yy, xx] in LC:
                    run.append((yy, xx))
                else:
                    fill = int(idx[yy, xx])
                    break
            if fill is None:
                continue
            t = 1 + len(run)
            if best is None or t > best[2]:
                best = (int(y), int(x), t, shadow, fill, run)
        if best:
            res.append(best)
    return res


def outline_r3(idx, pal, protect=None):
    """① 두께 깎기(빛 쪽 1px·그늘 쪽 2px 초과 선색 칸 → 안쪽 면색) ② 가장자리 전부 sel-out(순검정 대신 안쪽 면의 진한 그늘).
    반환 (결과, 로그)."""
    out = idx.copy()
    cut = 0
    for _ in range(3):
        n0 = cut
        for (y, x, t, shadow, fill, run) in thickness(out, pal):
            cap = 2 if shadow else 1
            for k, (yy, xx) in enumerate(run):
                if 1 + (k + 1) > cap and not (protect is not None and protect[yy, xx]):
                    out[yy, xx] = fill
                    cut += 1
        if cut == n0:
            break
    pl = _lab(pal / 255.0)
    s1, s2 = shade_maps(pal)
    lc = set(line_cols(pal, 35.0).tolist())
    edge, tr = _edge(out)
    lit = edge & (tr[(-1, 0)] | tr[(0, -1)]) & ~(tr[(1, 0)] | tr[(0, 1)])
    H, W = out.shape
    src = out.copy()
    closed = tot = blk = 0
    black = is_black(pal)
    for y, x in zip(*np.nonzero(edge)):
        v = [src[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)
             if 0 <= y + dy < H and 0 <= x + dx < W and src[y + dy, x + dx] >= 0 and not edge[y + dy, x + dx]
             and src[y + dy, x + dx] not in lc]
        if v:
            vals, cnt = np.unique(v, return_counts=True)
            inn = int(vals[cnt.argmax()])
            out[y, x] = (s1 if lit[y, x] else s2)[inn]
            if black[out[y, x]] and not black[inn]:          # 순검정 → 한 단 밝은 그늘
                out[y, x] = s1[inn]
        tot += 1
    return out, {"cut_px": cut, "edge_px": tot}


def g13_outline(idx, pal, face_box, skip_mask, skin_cols=None, protect=None):
    th = thickness(idx, pal)
    eye_touch = []
    if protect is not None:                              # 눈꼬리 속눈썹이 실루엣에 닿은 곳: 두께는 G11(눈) 몫, 따로 기록
        eye_touch = [(x, y, t) for (y, x, t, sh, f, r) in th if t > (2 if sh else 1) and any(protect[q] for q in r)]
        th = [q for q in th if not (q[2] > (2 if q[3] else 1) and any(protect[c] for c in q[5]))]
    lit_bad = [(x, y, t) for (y, x, t, sh, f, r) in th if not sh and t > 1]
    sh_bad = [(x, y, t) for (y, x, t, sh, f, r) in th if sh and t > 2]
    hist = {}
    for (_, _, t, sh, _, _) in th:
        k = f"{'shadow' if sh else 'lit'}_{t}"
        hist[k] = hist.get(k, 0) + 1
    edge, _ = _edge(idx)
    black = is_black(pal)
    lc = set(line_cols(pal, 35.0).tolist())
    H, W = idx.shape
    nblack = 0
    for y, x in zip(*np.nonzero(edge & black[np.clip(idx, 0, None)])):
        v = [idx[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and idx[y + dy, x + dx] >= 0
             and not edge[y + dy, x + dx]]
        if v and not all(black[c] or c in lc for c in v):
            nblack += 1
    thick = inner_thick(idx, pal, face_box, skip_mask, skin_cols)
    return {"hist": hist, "lit_over1": len(lit_bad), "shadow_over2": len(sh_bad), "black_edge_px": nblack,
            "inner_2x2": int(thick.sum()), "inner_2x2_samples": [[int(x), int(y)] for y, x in zip(*np.nonzero(thick))][:8], "samples": (lit_bad + sh_bad)[:8], "eye_lash_touch_px": len(eye_touch),
            "pass": not lit_bad and not sh_bad and nblack == 0 and not thick.any()}


HAIR_IDS = ()                                            # b3: 검은·짙은 머리 인물(스펙 g13_hair_mass)만 pixelize 가 설정


def _hair_mass(idx, min_px=40):
    """머리색(HAIR_IDS) 8-연결 덩어리 중 min_px 칸 이상 = 머리 덩어리(앞머리 끝 등). 눈썹 같은 작은 선 조각은 남는다."""
    if not HAIR_IDS:
        return np.zeros(idx.shape, bool)
    lb, n = ndimage.label(np.isin(idx, list(HAIR_IDS)), np.ones((3, 3)))
    if n == 0:
        return np.zeros(idx.shape, bool)
    sz = np.bincount(lb.ravel())
    big = np.nonzero(sz >= min_px)[0]
    return np.isin(lb, big[big > 0])


def _face_region(idx, face_box, skip_mask, skin_cols):
    """얼굴 내부 = 얼굴 상자 ∩ 피부색 칸 2px 이웃(머리카락 속 어두운 면 제외) − 눈·입 상자 − 실루엣 가장자리 1px.
    b3: 검은 머리 인물은 머리 덩어리(_hair_mass)도 뺀다(앞머리 끝의 검은 면이 '얼굴 안 2×2 선'으로 잡히지 않게)."""
    x0, y0, x1, y1 = face_box
    edge, _ = _edge(idx)
    reg = np.zeros(idx.shape, bool)
    reg[y0:y1, x0:x1] = True
    if skin_cols is not None and len(skin_cols):
        reg &= cv2.dilate(np.isin(idx, skin_cols).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    reg &= ~_hair_mass(idx)
    return reg & ~skip_mask & ~(cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)


def inner_thick(idx, pal, face_box, skip_mask, skin_cols=None):
    """얼굴 내부(_face_region) 선색 2×2 덩어리 칸."""
    m = np.isin(idx, line_cols(pal, 45.0))
    reg = _face_region(idx, face_box, skip_mask, skin_cols)
    mm = m & reg
    sq = mm[:-1, :-1] & mm[1:, :-1] & mm[:-1, 1:] & mm[1:, 1:]
    out = np.zeros_like(m)
    out[:-1, :-1] |= sq
    return out


def thin_inner(idx, pal, face_box, skip_mask, skin_cols=None, iters=4):
    """thin_inner_once 를 2×2 가 없어질 때까지(깎은 칸이 피부색이 되면 얼굴 영역이 넓어져 새 2×2 가 드러난다)."""
    tot = 0
    for _ in range(iters):
        idx, n = thin_inner_once(idx, pal, face_box, skip_mask, skin_cols)
        tot += n
        if n == 0 or not inner_thick(idx, pal, face_box, skip_mask, skin_cols).any():
            break
    return idx, tot


def thin_inner_once(idx, pal, face_box, skip_mask, skin_cols=None):
    """얼굴 내부 선 1px: 2×2 선 덩어리를 품은, 속이 없는(십자 침식에 남는 칸이 없는) 선 덩어리를 골격으로."""
    lc = line_cols(pal, 45.0)
    reg = _face_region(idx, face_box, skip_mask, skin_cols)
    m = np.isin(idx, lc) & reg
    lab, n = ndimage.label(m, np.ones((3, 3)))
    core = ndimage.binary_erosion(m, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    thick = inner_thick(idx, pal, face_box, skip_mask, skin_cols)
    from skimage.morphology import thin
    near_thick = cv2.dilate(thick.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rm = m & ~thin(m) & near_thick                       # 연결을 지키는 세선화 — 두꺼운 곳(2×2) 둘레만 깎는다
    out = idx.copy()
    H, W = idx.shape
    for y, x in zip(*np.nonzero(rm)):
        v = [idx[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and not rm[y + dy, x + dx]
             and idx[y + dy, x + dx] >= 0 and idx[y + dy, x + dx] not in lc]
        if v:
            vals, cnt = np.unique(v, return_counts=True)
            out[y, x] = vals[cnt.argmax()]
    return out, int(rm.sum())


# ================================================================== G12 선 끊김
def _bres(p, q):
    (y0, x0), (y1, x1) = p, q
    n = max(abs(y1 - y0), abs(x1 - x0))
    return [(int(round(y0 + (y1 - y0) * t / n)), int(round(x0 + (x1 - x0) * t / n))) for t in range(1, n)]


def find_gaps(idx, pal, region, skip, L=45.0):
    """같은 선색 끝점 사이 1~2px 틈. 끝점 = 8이웃에 같은 색이 1개(진행 방향 = 이웃→끝점). 다른 조각의 칸까지 체비셰프 2~3,
    틈 칸은 불투명·skip 밖·선색 아님, 진행 방향과 틈 방향 cos ≥0.5. 반환 [(색, 끝점, 맞은편, 틈 칸들)]."""
    lcs = line_cols(pal, L)
    lcset = set(line_cols(pal, 45.0).tolist())
    H, W = idx.shape
    gaps = []
    for c in lcs:
        m = (idx == c) & region
        if m.sum() < 2:
            continue
        lab, n = ndimage.label(m, np.ones((3, 3)))
        cnt = sum((_nb(m.astype(np.int8), dy, dx, fill=0) > 0).astype(np.int8) for dy, dx in N8)
        ends = np.argwhere(m & (cnt == 1))
        for (y, x) in ends:
            nb = [(y + dy, x + dx) for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and m[y + dy, x + dx]]
            ty, tx = y - nb[0][0], x - nb[0][1]
            tn = np.hypot(ty, tx)
            best = None
            for yy in range(max(y - 3, 0), min(y + 4, H)):
                for xx in range(max(x - 3, 0), min(x + 4, W)):
                    d = max(abs(yy - y), abs(xx - x))
                    if d < 2 or not m[yy, xx] or lab[yy, xx] == lab[y, x]:
                        continue
                    gy, gx = yy - y, xx - x
                    if (gy * ty + gx * tx) / (np.hypot(gy, gx) * tn) < 0.5:
                        continue
                    path = _bres((y, x), (yy, xx))
                    if any(idx[p] < 0 or skip[p] or idx[p] in lcset for p in path):
                        continue
                    if best is None or d < best[0]:
                        best = (d, (int(yy), int(xx)), path)
            if best:
                gaps.append((int(c), (int(y), int(x)), best[1], best[2]))
    return gaps


def bridge_gaps(idx, pal, region, skip, iters=3, no2x2=None):
    """틈 메움. 실루엣 가장자리 칸(바깥선 = sel-out, G13 두께)은 건드리지 않는다."""
    out = idx.copy()
    filled = 0
    edge, _ = _edge(idx)
    skip = skip | (cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)   # 바깥선 2px 안은 G13 두께 몫
    for _ in range(iters):
        g = find_gaps(out, pal, region & ~skip, skip)
        if not g:
            break
        lcset = set(line_cols(pal, 45.0).tolist())
        for c, a, b, path in g:
            if all(out[p] not in lcset for p in path):
                if no2x2 is None or not any(no2x2[p] for p in path):
                    for p in path:
                        out[p] = c
                        filled += 1
                    continue
                trial = out.copy()
                for p in path:
                    trial[p] = c
                L = np.isin(trial, list(lcset))
                blk = L[:-1, :-1] & L[1:, :-1] & L[:-1, 1:] & L[1:, 1:]
                if any(blk[max(py - 1, 0):py + 1, max(px_ - 1, 0):px_ + 1].any() for py, px_ in path):
                    continue                               # 이으면 선이 2×2 로 뭉치는 틈은 남긴다(G13 얼굴 내부 1px 우선)
                for p in path:
                    out[p] = c
                    filled += 1
    return out, filled


G12_HIDDEN = None                                         # (머리 색 ids, 눈썹 부위 mask) — pixelize 가 v2.6 비친 눈썹 보정 때 설정


def g12_lines(idx, pal, region, skip):
    edge, _ = _edge(idx)
    pl = _lab(pal / 255.0)
    H, W = idx.shape
    lc = set(line_cols(pal, 35.0).tolist())
    closed = tot = 0
    open_px = []
    for y, x in zip(*np.nonzero(edge)):
        v = [idx[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)
             if 0 <= y + dy < H and 0 <= x + dx < W and idx[y + dy, x + dx] >= 0 and not edge[y + dy, x + dx]
             and idx[y + dy, x + dx] not in lc]
        tot += 1
        if not v:
            closed += 1
            continue
        vals, cnt = np.unique(v, return_counts=True)
        inn = int(vals[cnt.argmax()])
        if pl[idx[y, x], 0] <= pl[inn, 0] - 8 or idx[y, x] in lc:
            closed += 1
        elif len(open_px) < 10:
            open_px.append((int(x), int(y)))
    near_edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gaps = find_gaps(idx, pal, region & ~near_edge, skip | near_edge)
    if G12_HIDDEN is not None:                       # v2.6: 눈썹 부위에서 틈 칸이 모두 앞머리 색 = 앞머리에 가린 눈썹(의도한 끊김)
        hid_ids, hid_m = G12_HIDDEN
        gaps = [g for g in gaps if not all(hid_m[p] and idx[p] in hid_ids for p in g[3])]
    lcs = line_cols(pal, 45.0)
    m = np.isin(idx, lcs) & region
    _, nfrag = ndimage.label(m, np.ones((3, 3)))
    return {"outline_closed": round(closed / max(tot, 1), 4), "open_samples": open_px, "gaps_left": len(gaps),
            "gap_samples": [(a[1], a[0]) for _, a, _, _ in gaps[:8]], "line_fragments_face": int(nfrag),
            "pass": closed == tot and not gaps}


def eye_shift(base_g11):
    """기준 그림 좌우 홍채 위끝 차 → 먼 눈(오른쪽)을 옮길 칸 수(+ = 위로). 차가 2 이상일 때만, 차가 1 남도록."""
    e = [q for q in base_g11["eyes"] if q.get("open")]
    if len(e) != 2 or e[0]["iris_top"] is None or e[1]["iris_top"] is None:
        return 0
    d = e[1]["iris_top"] - e[0]["iris_top"]
    # 차가 3 을 넘거나 두 홍채 높이가 3 이상 다르면 분할 오류(홍채 일부만 잡힘)로 보고 옮기지 않는다 → G11 좌우는 그대로 판정
    if abs(d) > 3 or abs(e[0]["iris_h"] - e[1]["iris_h"]) >= 3:
        return 0
    return int(np.sign(d) * (abs(d) - 1)) if abs(d) >= 2 else 0


def align_eye(idx, box, shift, eye_ids, skin0, grow=1, skin_ids=()):
    """먼 눈 상자 안의 눈 칸(눈 팔레트 색)을 shift 칸 위로(음수면 아래로) 옮긴다. 비는 칸은 피부 기본색,
    옮겨 갈 자리가 머리카락 등(눈·피부 아닌 색)이면 덮지 않는다."""
    if not shift:
        return idx, 0
    x0, y0, x1, y1 = box
    H, W = idx.shape
    Y0, Y1, X0, X1 = max(y0 - grow, 0), min(y1 + grow, H), max(x0 - grow, 0), min(x1 + grow, W)
    out = idx.copy()
    reg = idx[Y0:Y1, X0:X1]
    E = np.isin(reg, list(eye_ids))
    o = out[Y0:Y1, X0:X1]
    ok = np.zeros_like(E)
    for y, x in zip(*np.nonzero(E)):
        ty = y - shift
        ok[y, x] = 0 <= ty < o.shape[0] and (reg[ty, x] == skin0 or reg[ty, x] in skin_ids or E[ty, x])
    o[E & ok] = skin0                                  # 옮길 수 있는 칸만 비우고(막힌 칸은 제자리)
    moved = 0
    for y, x in zip(*np.nonzero(E & ok)):
        o[y - shift, x] = reg[y, x]
        moved += 1
    return out, moved


def grow_eye(idx, box, n, eye_ids, iris_ids):
    """작게 그려진 눈(먼 눈)을 n 행 키운다: 홍채 가운데 행을 n 번 복제하고 그 아래 행을 n 칸 내린다(눈이 있는 열만).
    상자 맨 아래 n 행에 눈 칸이 있으면 키우지 않는다(반환 moved=0)."""
    if n <= 0:
        return idx, 0
    x0, y0, x1, y1 = box
    reg = idx[y0:y1, x0:x1]
    E = np.isin(reg, list(eye_ids))
    I = np.isin(reg, list(iris_ids))
    if not I.any() or E[-n:].any():
        return idx, 0
    iy = np.nonzero(I.any(1))[0]
    mid = int((iy.min() + iy.max()) // 2)
    cols = np.nonzero(E.any(0))[0]
    out = idx.copy()
    o = out[y0:y1, x0:x1]
    for x in cols:
        col = reg[:, x].copy()
        new = np.concatenate([col[:mid + 1], np.repeat(col[mid:mid + 1], n), col[mid + 1:len(col) - n]])
        o[:, x] = new
    return out, int(n)


# ================================================================== r4: J15 옷·피부 분리 · J16 바탕 분리 · 고아 정리
def recolor_region(rgba_src, cfg):
    """원화(RGBA uint8)에서 옷 영역만 Lab 이동(J15 옷·피부 분리용). cfg:
    tones_lab: 옷 명암 단계 + 그와 비슷한 피부색(영역 경계 계산용), tol: ΔE, seeds: [[x,y],...](옷 위),
    offset_lab: [dL,da,db] 주색 기준 이동량, L_pivot: 이 밝기 이하는 이동량을 줄인다(선과 그늘 구분 유지).
    영역 = tones 와 ΔE<tol 인 칸의 4연결 덩어리 중 씨앗을 품은 것(선·단추·머리는 tone 밖이라 경계가 된다)."""
    a = rgba_src.copy()
    f01 = a.dtype.kind == "f"                            # pixelize.load_rgba = float 0~1
    rgb = a[..., :3].astype(np.float64) / (1.0 if f01 else 255.0)
    L = rgb2lab(np.clip(rgb, 0, 1))
    tones = np.asarray(cfg["tones_lab"], np.float64)
    d = np.sqrt(((L[..., None, :] - tones) ** 2).sum(-1)).min(-1)
    m = ((d < cfg.get("tol", 12.0)) & (a[..., 3] > (0.5 if f01 else 127))).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=4)
    ids = {int(lab[y, x]) for x, y in cfg["seeds"]} - {0}
    reg = np.isin(lab, list(ids))
    for x, y in cfg.get("forbid", []):                   # 목·얼굴 쪽 칸이 같은 덩어리면 실패로 알린다
        if reg[y, x]:
            raise SystemExit(f"recolor_src: 금지 점 ({x},{y}) 가 옷 영역에 들어감 — 씨앗·tol 확인")
    off = np.asarray(cfg["offset_lab"], np.float64)
    piv, top = cfg.get("L_pivot", 30.0), tones[0, 0]
    Lr = L[reg]
    w = np.clip((Lr[:, 0] - piv) / max(top - piv, 1e-3), 0.0, 1.0)[:, None]
    Lr = Lr + off[None] * np.concatenate([w, np.ones_like(w), np.ones_like(w)], 1)
    rr = np.clip(lab2rgb(Lr[:, None, :])[:, 0], 0, 1)
    a[..., :3][reg] = rr.astype(a.dtype) if f01 else np.round(rr * 255).astype(np.uint8)
    return a, {"region_px_src": int(reg.sum()), "components": sorted(ids), "offset_lab": off.tolist(),
               "to_main_hex": _hex(np.clip(np.round(lab2rgb((tones[0] + off)[None, None])[0, 0] * 255), 0, 255))}


def _major(vals):
    v, c = np.unique(vals, return_counts=True)
    return int(v[c.argmax()]) if len(v) else None


def j15_cloth_skin(idx, pal, skin_cols, face_box, probes160):
    """J15: 피부 주색(얼굴 상자 안 피부 계열 최빈) ↔ 맞닿은 옷 주색(스펙 cloth_probe_src 점 둘레 5×5,
    선색 제외 최빈). ΔE ≥15 이고 옷 칸에 피부 주색이 섞이지 않아야(같은 팔레트 색 공유 금지) 통과."""
    pl = _lab(pal / 255.0)
    H, W = idx.shape
    x0, y0, x1, y1 = face_box
    lc = set(line_cols(pal, 35.0).tolist())
    fb = idx[y0:y1, x0:x1]
    skin_main = _major(fb[np.isin(fb, list(skin_cols))]) if len(skin_cols) else None
    if skin_main is None or not probes160:
        return {"pass": None, "note": "옷 표본점(cloth_probe_src) 없음 — 해당 없음"}
    v = []
    for (x, y) in probes160:
        x, y = int(round(x)), int(round(y))
        w = idx[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].ravel()
        v += [int(c) for c in w if c >= 0 and c not in lc]
    dark_cloth = not v
    if dark_cloth:                                       # 어두운 옷(아이 인물 숯색 상의)은 선색 범위라 선색까지 넣어 잰다
        for (x, y) in probes160:
            x, y = int(round(x)), int(round(y))
            w = idx[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].ravel()
            v += [int(c) for c in w if c >= 0]
    if not v:
        return {"pass": None, "note": "표본점이 투명"}
    vals, cnt = np.unique(v, return_counts=True)
    cloth_main = int(vals[cnt.argmax()])
    de = float(np.linalg.norm(pl[cloth_main] - pl[skin_main]))
    share = float((np.asarray(v) == skin_main).mean())
    return {"skin_main": _hex(pal[skin_main]), "cloth_main": _hex(pal[cloth_main]), "de": round(de, 1),
            "skin_share_in_cloth": round(share, 3), "dark_cloth": dark_cloth, "probes160": [[round(float(a), 1), round(float(b), 1)] for a, b in probes160],
            "pass": bool(de >= 15.0 and share == 0.0)}


def j16_bg_sep(rgba, chin_y, bgs=(("light", (200, 204, 208)), ("dark", (14, 16, 22))), thr=12.0):
    """J16(눈 검사 참고 수치): 머리 윤곽(턱끝 위 실루엣 가장자리)이 바탕에 묻히는 비율 = |L(칸) − L(바탕)| < 12.
    밝은 바탕(#C8CCD0) ≤25% 통과, 어두운 바탕(대화창 색)은 기록만."""
    op = rgba[..., 3] > 0
    er = op & ~(cv2.erode(op.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) > 0)
    er[int(chin_y):] = False
    Lp = _lab(rgba[..., :3][er] / 255.0)[:, 0]
    out = {"head_edge_px": int(er.sum())}
    for name, c in bgs:
        Lb = _lab(np.array(c, np.float64)[None] / 255.0)[0, 0]
        out[f"{name}_buried"] = round(float((np.abs(Lp - Lb) < thr).mean()), 3) if len(Lp) else 0.0
    out["pass"] = out["light_buried"] <= 0.25
    return out


def orphans(idx, keep):
    """고아 = 8이웃에 같은 색이 없는 불투명 칸(keep = 의도한 점: 눈 하이라이트·동공 제외)."""
    same = np.zeros(idx.shape, np.int8)
    for dy, dx in N8:
        same += (_nb(idx, dy, dx) == idx)
    return (same == 0) & (idx >= 0) & ~keep


def clean_orphans_r4(idx, pal, keep, iters=3):
    """r4 G12 고아 정리: 고아 칸을 8이웃 중 Lab 이 가장 가까운 색으로(선 칸은 이웃 선색으로 이어져 선이 끊기지 않고,
    머리 1px 점 하이라이트는 둘레 머리색으로 사라진다). 실루엣 가장자리 칸은 가장자리 이웃 색 중에서만 골라
    외곽선(sel-out)을 열지 않는다. 안쪽 칸은 고른 색이 선색 2×2 를 만들면 다음 후보로. 투명 이웃 ≥5 면 투명."""
    pl = _lab(pal / 255.0)
    lcset = set(line_cols(pal, 45.0).tolist())
    out = idx.copy()
    H, W = out.shape
    n = 0
    for _ in range(iters):
        m = orphans(out, keep)
        if not m.any():
            break
        edge, _ = _edge(out)
        new = out.copy()
        for y, x in zip(*np.nonzero(m)):
            nb = [(y + dy, x + dx) for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W]
            # 캔버스 밖은 투명으로 센다. 단 맨 아래 행 밖은 몸이 이어지는 곳(흉상 자름) — 어깨 끝 칸을 지우지 않는다(G7)
            outside = sum(1 for dy, dx in N8 if not (0 <= y + dy < H and 0 <= x + dx < W) and y + dy < H)
            if sum(out[q] == -1 for q in nb) + outside >= 5:
                new[y, x] = -1
                n += 1
                continue
            cand = [q for q in nb if out[q] >= 0 and (edge[q] if edge[y, x] else not edge[q])]
            cols = sorted({int(out[q]) for q in cand}, key=lambda c: float(np.linalg.norm(pl[c] - pl[out[y, x]])))
            if edge[y, x]:                               # 가장자리: 안쪽 면보다 ΔL ≥8 어두운(=닫힌 외곽) 색만 후보, 없으면 그대로
                inn = [out[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)
                       if 0 <= y + dy < H and 0 <= x + dx < W and out[y + dy, x + dx] >= 0 and not edge[y + dy, x + dx]
                       and out[y + dy, x + dx] not in lcset]
                if not inn:
                    continue
                Li = pl[_major(inn), 0]
                cols = [c for c in cols if pl[c, 0] <= Li - 8]
            for c in cols:
                if c in lcset and not edge[y, x]:
                    trial = new[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].copy()
                    trial[min(y, 1), min(x, 1)] = c
                    Lm = np.isin(trial, list(lcset))
                    if (Lm[:-1, :-1] & Lm[1:, :-1] & Lm[:-1, 1:] & Lm[1:, 1:]).any():
                        continue
                new[y, x] = c
                n += 1
                break
        out = new
    return out, n


def specks(idx, pal, region, max_px=2, dL=10.0):
    """머리 '점 하이라이트': region 안에서 같은 색 8연결 덩어리 ≤max_px 이고 둘레 최빈색보다 ΔL ≥dL 밝은 것."""
    pl = _lab(pal / 255.0)
    res = []
    for c in np.unique(idx[region & (idx >= 0)]):
        lab_, n = ndimage.label((idx == c) & region, np.ones((3, 3)))
        if not n:
            continue
        sizes = ndimage.sum(np.ones_like(lab_), lab_, range(1, n + 1))
        for k, s in enumerate(sizes, 1):
            if s > max_px:
                continue
            comp = lab_ == k
            ring = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~comp
            nb = idx[ring & (idx >= 0)]
            if not len(nb):
                continue
            mj = _major(nb)
            if pl[c, 0] - pl[mj, 0] >= dL:
                res.append((comp, mj))
    return res


def hair_family(pal, hair_hex, de=20.0):
    """머리 색 무리 = 사양 머리 HEX 와 ΔE<de 인 팔레트 색."""
    if not hair_hex:
        return set()
    pl = _lab(pal / 255.0)
    hh = _lab(np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hair_hex], np.float64) / 255.0)
    d = np.linalg.norm(pl[:, None] - hh[None], axis=-1).min(1)
    return set(np.nonzero(d < de)[0].tolist())


def clean_specks(idx, pal, region, hair_ids=None):
    """머리 1px·2px 점 하이라이트(둘레 최빈색이 머리 색 무리인 것만, 가장자리 제외) → 둘레 최빈색."""
    out = idx.copy()
    edge, _ = _edge(out)
    sp = [(c, mj) for c, mj in specks(out, pal, region & ~edge) if hair_ids is None or mj in hair_ids]
    for comp, mj in sp:
        out[comp] = mj
    return out, int(sum(c.sum() for c, _ in sp))


def small_line_frags(idx, pal, region):
    """얼굴 상자 안 1~2px 고립 선 조각(선색 8연결 덩어리 크기 ≤2, 이웃에 다른 선색도 없음). 반환 [[x,y,크기],...]."""
    lcs = line_cols(pal, 45.0)
    m = np.isin(idx, lcs) & region
    lab_, n = ndimage.label(m, np.ones((3, 3)))
    res = []
    for k in range(1, n + 1):
        comp = lab_ == k
        s = int(comp.sum())
        if s > 2:
            continue
        ys, xs = np.nonzero(comp)
        res.append([int(xs[0]), int(ys[0]), s])
    return res


def clean_small_frags(idx, pal, region, keep):
    """얼굴 상자 안(눈·입 상자 밖) 1~2px 떠 있는 선 조각 → 둘레의 선 아닌 최빈색(keep = 코끝 점 등 의도한 점)."""
    lcset = set(line_cols(pal, 45.0).tolist())
    out = idx.copy()
    H, W = out.shape
    n = 0
    edge, _ = _edge(out)
    for x, y, s in small_line_frags(out, pal, region & ~edge):
        lab_, _ = ndimage.label(np.isin(out, list(lcset)) & region, np.ones((3, 3)))
        comp = lab_ == lab_[y, x]
        if (comp & keep).any():
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~comp
        v = out[ring & (out >= 0)]
        v = v[~np.isin(v, list(lcset))]
        if len(v):
            out[comp] = _major(v)
            n += int(comp.sum())
    return out, n


def polish_g12(idx, pal, skip, keep, iters=3):
    """r4 base 마무리: g12_lines 가 '열림'으로 본 가장자리 칸 → 안쪽 면보다 ΔL ≥8 어두운 색(이웃 중 최빈, 없으면 팔레트에서
    Lab 이 가장 가까운 것). 고아(keep 밖) → 8이웃 최빈색(가장자리면 닫힘 유지 색만). 반환 (idx, 바꾼 칸 수)."""
    pl = _lab(pal / 255.0)
    lc = set(line_cols(pal, 35.0).tolist())
    out = idx.copy()
    H, W = out.shape
    n = 0
    for _ in range(iters):
        edge, _ = _edge(out)
        g = g12_lines(out, pal, (out >= 0) & ~skip, skip)
        om = orphans(out, keep)
        todo = [(y, x) for x, y in g["open_samples"]] + [tuple(p) for p in np.argwhere(om)]
        if not todo:
            break
        for (y, x) in todo:
            inn = [out[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)
                   if 0 <= y + dy < H and 0 <= x + dx < W and out[y + dy, x + dx] >= 0 and not edge[y + dy, x + dx]
                   and out[y + dy, x + dx] not in lc]
            nb = [out[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and out[y + dy, x + dx] >= 0]
            if edge[y, x]:
                Li = pl[_major(inn), 0] if inn else 100.0
                ok = [c for c in nb if pl[c, 0] <= Li - 8]
                if ok:
                    out[y, x] = _major(ok)
                else:
                    cand = [c for c in range(len(pal)) if pl[c, 0] <= Li - 8]
                    if cand:
                        out[y, x] = min(cand, key=lambda c: float(np.linalg.norm(pl[c] - pl[out[y, x]])))
            elif nb:
                out[y, x] = _major(nb)
            n += 1
    return out, n


# ================================================================== v2.5: 표정 안쪽 선·떨어진 속눈썹·입 상자 2×2
def _skin_adj(m, skin):
    """m 칸 중 4-이웃에 skin 칸이 있는 칸."""
    adj = cv2.dilate(skin.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    return m & adj


def frame_breaks(idx, pal, skin, keep=None):
    """선 끊김 후보(프레임 전체): 같은 선색(L<35 — 입술·뺨 그늘색 제외) 끝점 사이 1~2칸 틈(find_gaps — 진행 방향과 틈 방향이 맞는 것) 중 틈 칸이 모두
    피부인 것 = 한 선이 피부로 끊긴 곳. 머리 가닥 사이(틈이 머리색)는 세지 않는다. 덩어리는 그림 전체로 잡는다(부위 상자 경계에서
    선이 잘려 생기는 가짜 끝점 방지). 반환 [(끝점 (y,x), 틈 칸들)]."""
    reg = idx >= 0
    if keep is not None:
        reg &= ~keep
    seen, out = set(), []
    for c, a, b, path in find_gaps(idx, pal, reg, ~reg, L=35.0):
        if not all(skin[p] for p in path):
            continue
        k = (c, min(a, b), max(a, b))
        if k in seen:
            continue
        seen.add(k)
        out.append((a, path, int(c), b))
    return out


def part_breaks(breaks, region):
    """frame_breaks 중 틈 칸이 부위 상자 안에 있는 것. 반환 (끊김 수, 끝점 [x,y] 목록) — 같은 부위 neutral 보다 많으면
    '조각 수 증가'(v2.5 G12)."""
    pts = [[int(a[1]), int(a[0])] for a, path, *_ in breaks if any(region[p] for p in path)]
    return len(pts), pts


def lash_frags(idx, pal, box, eye_ids, lash_ids, body_ids, skin, cover=None, pad=3, near=2, max_px=8, full=False, hair_ids=()):
    """G11 v2.5 떨어진 속눈썹 조각: 눈 상자(위아래 +1, 좌우 +6) 안 속눈썹색 8-연결 덩어리 중
    · 눈 본체(눈 전용 팔레트 색 + 선색(L<35)으로 이어진, 홍채·동공·하이라이트를 품은 덩어리 — 감은 눈이면 상자 안 칸이 가장 많은 덩어리)에
      붙지 않고, 본체와 near 칸 안(1칸 틈)이며
    · 2~max_px 칸, 상자 밖(pad 칸)으로 이어지지 않고(머리 가닥 제외), 칸 절반 이상이 피부·흰자에 닿는 것.
    · 눈 상자 위끝보다 아래(위는 눈썹 몫 — G12)이고, 머리색(hair_ids)에 닿는 칸이 80% 미만인 것(얼굴·머리 경계선 제외).
    cover(앞머리 긴 인물 앞머리 상자) 칸은 뺀다. 반환 [[x, y, 칸 수], …]."""
    H, W = idx.shape
    x0, y0, x1, y1 = box
    bx0, by0, bx1, by1 = max(x0 - 6, 0), max(y0 - 1, 0), min(x1 + 6, W), min(y1 + 1, H)   # 눈꼬리 밖 속눈썹 끝(옆 5칸)까지
    ox0, oy0, ox1, oy1 = max(bx0 - pad, 0), max(by0 - pad, 0), min(bx1 + pad, W), min(by1 + pad, H)
    sub = idx[oy0:oy1, ox0:ox1]
    lc = set(int(c) for c in line_cols(pal, 35.0))
    sk = skin[oy0:oy1, ox0:ox1] | np.isin(sub, list(set(eye_ids) - set(lash_ids) - set(body_ids)))
    dark = np.isin(sub, list(set(eye_ids) | lc))
    if cover is not None:
        dark &= ~cover[oy0:oy1, ox0:ox1]
    lb, n = ndimage.label(dark, np.ones((3, 3)))
    if n == 0:
        return []
    inner = np.zeros_like(dark)
    inner[by0 - oy0:by1 - oy0, bx0 - ox0:bx1 - ox0] = True
    body = {int(v) for v in np.unique(lb[np.isin(sub, list(body_ids)) & inner]) if v}
    if not body:
        cand = [((inner & (lb == i)).sum(), i) for i in range(1, n + 1)]
        cand = [c for c in cand if c[0] > 0]
        if cand:
            body = {max(cand)[1]}
    if not body:
        return []
    bm = np.isin(lb, list(body))
    dist = ndimage.distance_transform_cdt(~bm, metric="chessboard")
    out = []
    for i in range(1, n + 1):
        comp = lb == i
        sz = int(comp.sum())
        if i in body or not 2 <= sz <= max_px or (comp & ~inner).any():
            continue
        if np.isin(sub[comp], list(lash_ids)).mean() < 0.5:
            continue
        if _skin_adj(comp, sk).sum() < 0.5 * sz or dist[comp].min() > near:
            continue
        if hair_ids and _skin_adj(comp, np.isin(sub, list(hair_ids))).sum() >= 0.8 * sz:
            continue
        ys, xs = np.nonzero(comp)
        if ys.mean() + oy0 < y0:
            continue
        if full:                                     # 고칠 때: 본체 가장 가까운 칸까지 이을 틈 칸(어두운 칸 아닌 것)과 속눈썹색
            by_, bx_ = np.nonzero(bm)
            best = min(((max(abs(y - yy), abs(x - xx)), (y, x), (yy, xx)) for y, x in zip(ys, xs) for yy, xx in zip(by_, bx_)))
            path = [(p[0] + oy0, p[1] + ox0) for p in _bres(best[1], best[2]) if not dark[p]]
            v, c = np.unique(sub[comp], return_counts=True)
            out.append(([int(xs.mean() + ox0), int(ys.mean() + oy0), sz], path, int(v[c.argmax()])))
            continue
        out.append([int(xs.mean() + ox0), int(ys.mean() + oy0), sz])
    return out


def mouth_2x2(idx, pal, box, interior_ids=(), keep=None, grow=2):
    """G13 v2.5 입 상자 2×2: 상자(+grow) 안 선색(L<35) 2×2 덩어리 왼쪽 위 칸 [[x, y], …].
    입안 색(interior_ids)과, 선색으로 채운 벌린 입의 속(3×3 침식에 남는 칸 + 1칸 둘레)은 뺀다."""
    H, W = idx.shape
    x0, y0, x1, y1 = box
    reg = np.zeros(idx.shape, bool)
    reg[max(y0 - grow, 0):min(y1 + grow, H), max(x0 - grow, 0):min(x1 + grow, W)] = True
    lc = [int(c) for c in line_cols(pal, 35.0) if int(c) not in set(interior_ids)]
    m = np.isin(idx, lc) & reg
    if keep is not None:
        m &= ~keep
    core = ndimage.binary_erosion(m, np.ones((3, 3)))
    m &= ~(cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    sq = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    return [[int(x), int(y)] for y, x in zip(*np.nonzero(sq))]


def v25_frames(frames, pal, eye_boxes, brow_boxes, mouth_box, eye_ids, lash_ids, body_ids, skin_ids, expr_names,
               keep=None, cover=None, mouth_interior=(), hair_ids=()):
    """r5 세 항목(G11 속눈썹 조각·G12 표정 안쪽 선·G13 입 2×2)을 프레임마다. frames = {이름: 160 idx}(첫째 = base). expr_names = 표정 프레임(G12 안쪽 선 대상).
    G12 안쪽 선 부위 = 눈썹 상자(가까운·먼, 아래로 눈 상자 가운데까지 — 눈 쪽으로 내려온 눈썹 포함)와 입 상자(+1).
    반환 {이름: {"lash_frags": […], "inner_frags": {부위: 끊김 수}|없음, "inner_over": {부위: [표정, neutral, 끝점]}, "mouth_2x2": […]}}."""
    S = next(iter(frames.values())).shape[0]

    def box_mask(b, g=0):
        m = np.zeros((S, S), bool)
        m[max(b[1] - g, 0):b[3] + g, max(b[0] - g, 0):b[2] + g] = True
        return m
    parts = {f"brow{j}": box_mask((bb[0], bb[1], bb[2], (eb[1] + eb[3]) // 2)) for j, (bb, eb) in enumerate(zip(brow_boxes, eye_boxes))}
    parts["mouth"] = box_mask(mouth_box, 1)
    skin_ids = set(int(c) for c in skin_ids)
    face_ids = skin_ids - set(eye_ids)                 # 끊김 틈은 얼굴 피부만(흰자 등 눈 안 칸 제외)

    def counts(r):
        br = frame_breaks(r, pal, np.isin(r, list(face_ids)), keep=keep)
        return {k: part_breaks(br, m) for k, m in parts.items()}
    names = list(frames)
    ref = counts(frames[names[0]])
    out = {}
    for n in names:
        r = frames[n]
        sk = np.isin(r, list(skin_ids))
        o = {"lash_frags": [f for b in eye_boxes for f in lash_frags(r, pal, b, eye_ids, lash_ids, body_ids, sk, cover=cover, hair_ids=hair_ids)],
             "mouth_2x2": mouth_2x2(r, pal, mouth_box, mouth_interior, keep=keep)}
        if n == names[0]:
            o["inner_frags"] = {k: v[0] for k, v in ref.items()}
            o["inner_over"] = {}
        elif n in expr_names:
            c = counts(r)
            o["inner_frags"] = {k: v[0] for k, v in c.items()}
            o["inner_over"] = {k: [v[0], ref[k][0], v[1]] for k, v in c.items() if v[0] > ref[k][0]}
        out[n] = o
    return out


def _fill_major(idx, y, x, avoid):
    """(y,x) 를 8-이웃 중 avoid 가 아닌 불투명 색의 최빈색으로."""
    H, W = idx.shape
    v = [idx[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and idx[y + dy, x + dx] >= 0
         and idx[y + dy, x + dx] not in avoid]
    if v:
        idx[y, x] = _major(v)
        return True
    return False


def _makes_2x2(r, path, col, lc):
    """path 칸을 col 로 칠하면 선색(lc) 2×2 덩어리가 생기는지."""
    t = r.copy()
    for p in path:
        t[p] = col
    L = np.isin(t, list(lc))
    blk = L[:-1, :-1] & L[1:, :-1] & L[:-1, 1:] & L[1:, 1:]
    return any(blk[max(py - 1, 0):py + 1, max(px - 1, 0):px + 1].any() for py, px in path)


def v25_fix(frames, pal, eye_boxes, brow_boxes, mouth_box, eye_ids, lash_ids, body_ids, skin_ids, expr_names,
            keep=None, cover=None, mouth_interior=(), lock=None, hair_ids=()):
    """r5 결함 자동 보정(검사 직전, touchup_final 뒤). frames 를 고친다(제자리). lock(이름 → bool 160) 칸은 건드리지 않는다.
    ① 떨어진 속눈썹 조각: 본체까지 1칸 틈을 그 조각 색으로 잇는다(2×2 선 덩어리가 생기면 잇지 않는다).
    ② 표정의 눈썹·입 끊김 중 neutral 에 없는 것: 틈 칸을 그 선색으로 잇는다(2×2 선 덩어리가 생기면 잇지 않는다).
    ③ 입 상자 2×2 선 덩어리: 덩어리의 바깥(피부 쪽) 한 줄을 이웃 면색으로 깎아 1px 로(선 조각 수가 늘면 다른 줄).
    반환 {이름: {"lash_px", "break_px", "mouth_thin_px"}}."""
    S = next(iter(frames.values())).shape[0]
    lc45 = set(int(c) for c in line_cols(pal, 45.0))
    skin_ids = set(int(c) for c in skin_ids)
    face_ids = skin_ids - set(eye_ids)

    def box_mask(b, g=0):
        m = np.zeros((S, S), bool)
        m[max(b[1] - g, 0):b[3] + g, max(b[0] - g, 0):b[2] + g] = True
        return m
    part = np.zeros((S, S), bool)
    for bb, eb in zip(brow_boxes, eye_boxes):
        part |= box_mask((bb[0], bb[1], bb[2], (eb[1] + eb[3]) // 2))
    part |= box_mask(mouth_box, 1)
    names = list(frames)
    b0 = frames[names[0]]
    base_br = {(c, a, b) for a, path, c, b in frame_breaks(b0, pal, np.isin(b0, list(face_ids)), keep=keep)}
    log = {}
    for n in names:
        r = frames[n]
        lk = lock.get(n) if lock else None
        ok = lambda p: not (lk is not None and lk[p]) and not (keep is not None and keep[p])
        lg = {"lash_px": 0, "break_px": 0, "mouth_thin_px": 0}
        sk = np.isin(r, list(skin_ids))
        for b in eye_boxes:                                                   # ①
            for _, path, col in lash_frags(r, pal, b, eye_ids, lash_ids, body_ids, sk, cover=cover, full=True, hair_ids=hair_ids):
                if path and all(ok(p) for p in path) and not _makes_2x2(r, path, col, lc45):
                    for p in path:
                        r[p] = col
                    lg["lash_px"] += len(path)
        if n in expr_names:                                                   # ②
            for a, path, c, b in frame_breaks(r, pal, np.isin(r, list(face_ids)), keep=keep):
                if (c, a, b) in base_br or (c, b, a) in base_br or not any(part[p] for p in path) or not all(ok(p) for p in path):
                    continue
                if _makes_2x2(r, path, c, lc45):
                    continue
                for p in path:
                    r[p] = c
                lg["break_px"] += len(path)
        for _ in range(6):                                                    # ③
            q = mouth_2x2(r, pal, mouth_box, mouth_interior, keep=keep)
            if not q:
                break
            x, y = q[0]
            lc35 = set(int(c) for c in line_cols(pal, 35.0)) - set(mouth_interior)
            nb_before = ndimage.label(np.isin(r, list(lc35)) & box_mask(mouth_box, 3), np.ones((3, 3)))[1]
            done = False
            # 후보 줄: 위 줄(위가 피부), 아래 줄(아래가 피부), 왼 열, 오른 열 — 바깥이 피부인 쪽 먼저
            cands = [([(y, x), (y, x + 1)], [(y - 1, x), (y - 1, x + 1)]), ([(y + 1, x), (y + 1, x + 1)], [(y + 2, x), (y + 2, x + 1)]),
                     ([(y, x), (y + 1, x)], [(y, x - 1), (y + 1, x - 1)]), ([(y, x + 1), (y + 1, x + 1)], [(y, x + 2), (y + 1, x + 2)])]
            cands.sort(key=lambda c_: -sum(1 for p in c_[1] if 0 <= p[0] < S and 0 <= p[1] < S and r[p] in skin_ids))
            for cells, _o in cands:
                if not all(ok(p) for p in cells):
                    continue
                t = r.copy()
                if not all(_fill_major(t, py, px, lc45) for py, px in cells):
                    continue
                if ndimage.label(np.isin(t, list(lc35)) & box_mask(mouth_box, 3), np.ones((3, 3)))[1] > nb_before:
                    continue
                r[...] = t
                lg["mouth_thin_px"] += 2
                done = True
                break
            if not done:
                break
        log[n] = lg
    return log


# ================================================================== v2.6: 앞머리 위로 비친 눈썹 · 홍조 코 가로지름 · glow 바깥선
def seethrough_brows(idx, pal, brow_boxes, eye_boxes, hair_ids, reach=2, dl=10.0, run=3, skin_ids=()):
    """G12 v2.6 비친 눈썹: 앞머리 위에 가로로 그려진 선. 눈썹 부위(눈썹 상자, 아래로 눈 상자 가운데까지) 안 어두운 칸(L<35 — 머리 그늘색 포함) 중
    위·아래로 reach 칸 안의 첫 밝은 칸이 둘 다 머리색이고 그 칸보다 L 이 dl 이상 밝은 칸(머리 면 사이에 놓인 선)을 고르고,
    같은 행에서 run 칸 이상 이어진 것만 센다(가닥 사이 세로·사선 선, 앞머리 끝선(아래가 피부), 피부 위 눈썹, 머리 그늘 면은 빠진다).
    반환 [[x, y], …] — 2칸 이상이면 실패."""
    if not hair_ids:
        return []
    H, W = idx.shape
    Lc = _lab(pal / 255.0)[:, 0]
    Lm = np.where(idx >= 0, Lc[np.clip(idx, 0, None)], 100.0)
    dark = (idx >= 0) & (Lm < 35)
    hair = np.isin(idx, list(set(int(h) for h in hair_ids) - set(int(s) for s in skin_ids)))   # skin_ids: 머리 무리에서 뺄 색(기본 없음)
    reg = np.zeros((H, W), bool)
    for bb, eb in zip(brow_boxes, eye_boxes):
        reg[max(bb[1], 0):max((eb[1] + eb[3]) // 2, 0), max(bb[0], 0):min(bb[2], W)] = True
    q = np.zeros((H, W), bool)
    for y, x in zip(*np.nonzero(dark & reg)):
        def first(dy):
            for k in range(1, reach + 2):
                yy = y + dy * k
                if not 0 <= yy < H:
                    return None
                if not dark[yy, x]:
                    return yy if k <= reach + 1 else None
            return None
        u, d = first(-1), first(1)
        if u is None or d is None or abs(u - d) > reach + 1:
            continue
        if hair[u, x] and hair[d, x] and Lm[u, x] - Lm[y, x] >= dl and Lm[d, x] - Lm[y, x] >= dl:
            q[y, x] = True
    out = []
    for y in range(H):
        xs = np.nonzero(q[y])[0]
        if not len(xs):
            continue
        st = 0
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1:
                if i - st >= run:
                    out += [[int(x), int(y)] for x in xs[st:i]]
                st = i
    return out


def blush_nose(base, r, pal, skin_ids, nose_x, y0, y1, half=2, da=6.0):
    """홍조(사람 판정 보조): base 의 피부 칸이 r 에서 더 붉은 색(a* +da 이상, L≥35 — 선 제외)으로 바뀐 칸 = 홍조.
    행 y0..y1(눈 상자 아래끝~입 상자 위끝)에서 코 기둥(nose_x±half) 칸을 모두 홍조가 덮는 행 = 코를 가로지르는 띠 → 반려.
    반환 {"blush_px", "nose_rows": [y…], "pass"}."""
    lab = _lab(pal / 255.0)
    H, W = r.shape
    ok = (base >= 0) & (r >= 0) & np.isin(base, list(skin_ids)) & (r != base)
    b = np.zeros((H, W), bool)
    ys, xs = np.nonzero(ok)
    for y, x in zip(ys, xs):
        o, n = lab[base[y, x]], lab[r[y, x]]
        if n[0] >= 35 and n[1] - o[1] >= da:
            b[y, x] = True
    rows = []
    x0, x1 = int(round(nose_x)) - half, int(round(nose_x)) + half + 1
    for y in range(max(int(y0), 0), min(int(y1), H)):
        if 0 <= x0 and x1 <= W and b[y, x0:x1].all():
            rows.append(int(y))
    return {"blush_px": int(b.sum()), "nose_x": int(round(nose_x)), "rows_checked": [int(y0), int(y1)],
            "nose_rows": rows, "pass": not rows}


def glow_outline(fig_alpha, glow_rgba, pad=2):
    """회색 발광 인물 예외(references/checks.md 1절): G12 닫힘·G13 두께를 glow 층 바깥선으로 잰다.
    · 닫힘: 실루엣(160) 바로 밖 4-이웃 칸(164 캔버스) 중 glow 1단(가장 진한 알파)이 있는 비율 — 100% 이고 빈칸 0.
    · 두께: glow 칸의 실루엣까지 거리(체스판) — 1단 = 1px, 전체 ≤2px, 3px 이상 0칸. glow 가 형상 위에 놓인 칸 0.
    반환 {"closed_ratio", "gaps", "gap_samples", "ring1_px", "max_dist", "over2_px", "on_figure_px", "pass"}."""
    h, w = fig_alpha.shape
    a = np.zeros((h + 2 * pad, w + 2 * pad), bool)
    a[pad:pad + h, pad:pad + w] = fig_alpha > 0
    ga = glow_rgba[..., 3].astype(int)
    on = ga > 0
    amax = int(ga[on].max()) if on.any() else 0
    ring = cv2.dilate(a.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    ring &= ~a
    ring[[0, -1], :] = False                        # 164 캔버스 맨 바깥 줄은 잴 수 없다
    ring[:, [0, -1]] = False
    first = on & (ga == amax)
    miss = ring & ~first
    dist = ndimage.distance_transform_cdt(~a, metric="chessboard")
    md = int(dist[on].max()) if on.any() else 0
    ys, xs = np.nonzero(miss)
    res = {"closed_ratio": round(1 - miss.sum() / max(ring.sum(), 1), 4), "gaps": int(miss.sum()),
           "gap_samples": [[int(x) - pad, int(y) - pad] for y, x in zip(ys, xs)][:8],
           "ring1_px": int(first.sum()), "max_dist": md, "over2_px": int((on & (dist > 2)).sum()),
           "on_figure_px": int((on & a).sum())}
    res["pass"] = bool(res["gaps"] == 0 and res["over2_px"] == 0 and res["on_figure_px"] == 0 and amax > 0)
    return res


def fix_seethrough(idx, pal, brow_boxes, eye_boxes, hair_ids, lock=None):
    """v2.6 비친 눈썹 자동 보정: seethrough_brows 칸을 바로 위 머리 칸 색으로(앞머리 면을 잇는다). lock 칸은 건드리지 않는다.
    반환 바꾼 칸 수(제자리 수정)."""
    pts = seethrough_brows(idx, pal, brow_boxes, eye_boxes, hair_ids)
    if not pts:
        return 0
    Lc = _lab(pal / 255.0)[:, 0]
    n = 0
    src = idx.copy()
    for x, y in pts:
        if lock is not None and lock[y, x]:
            continue
        for k in (1, 2, 3):
            yy = y - k
            if yy >= 0 and src[yy, x] >= 0 and Lc[src[yy, x]] >= 35:
                idx[y, x] = src[yy, x]
                n += 1
                break
    return n


def trim_highlights(idx, eye_boxes, epal_idx, keep=2, lock=None):
    """v2.6 눈 깨짐 보정: 눈 상자마다 홍채에 붙은 하이라이트 칸(G11 hl 세는 방식과 같다)이 keep 칸을 넘으면
    가장 위·왼쪽(빛 방향) 덩어리의 keep 칸만 남기고 나머지를 둘레 홍채색 최빈값으로. 반환 바꾼 칸 수(제자리)."""
    hl = epal_idx.get("hl")
    if hl is None:
        return 0
    iris = [epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil") if k in epal_idx]
    H, W = idx.shape
    n = 0
    for (x0, y0, x1, y1) in eye_boxes:
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        sub = idx[y0:y1, x0:x1]
        im = np.isin(sub, iris)
        near = cv2.dilate(im.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        h = (sub == hl) & near
        if h.sum() <= keep:
            continue
        pts = sorted(zip(*np.nonzero(h)), key=lambda p: (p[0] + p[1]))
        for (y, x) in pts[keep:]:
            if lock is not None and lock[y0 + y, x0 + x]:
                continue
            v = [sub[y + dy, x + dx] for dy, dx in N8 if 0 <= y + dy < sub.shape[0] and 0 <= x + dx < sub.shape[1]
                 and sub[y + dy, x + dx] in iris]
            if v:
                sub[y, x] = _major(v)
                n += 1
    return n


def blush_mask(base, r, pal, skin_ids, da=6.0):
    """blush_nose 와 같은 홍조 칸(base 피부 → r 에서 a* +da 이상, L≥35) bool."""
    lab = _lab(pal / 255.0)
    ok = (base >= 0) & (r >= 0) & np.isin(base, list(skin_ids)) & (r != base)
    b = np.zeros(r.shape, bool)
    for y, x in zip(*np.nonzero(ok)):
        o, n = lab[base[y, x]], lab[r[y, x]]
        b[y, x] = n[0] >= 35 and n[1] - o[1] >= da
    return b


def blush_cheeks(base, r, pal, skin_ids, nose_x, eye_l, eye_r, y_top, y_mouth, half=2, gap=1, y_stop=None):
    """b4 홍조 손보정: 코를 가로지르는 띠 → 양 볼 타원만. 볼 타원 = 가까운 눈(eye_l)·먼 눈(eye_r) x 아래,
    세로 가운데 = 눈 상자 아래끝(y_top)과 입(y_mouth) 사이 40%, 반지름 세로 = 그 거리 28%, 가로 = 눈~코 기둥 거리(코 기둥
    nose_x±(half+gap) 칸은 늘 비운다). 타원 밖 홍조 칸은 base 색으로 되돌린다(제자리). 반환 되돌린 칸 수."""
    b = blush_mask(base, r, pal, skin_ids)
    H, W = r.shape
    yy, xx = np.mgrid[0:H, 0:W]
    cy = y_top + 0.40 * (y_mouth - y_top)
    ry = max(2.5, 0.28 * (y_mouth - y_top) + 1)
    nx0, nx1 = int(round(nose_x)) - half - gap, int(round(nose_x)) + half + gap
    keep = np.zeros((H, W), bool)
    for ex, side in ((eye_l[0], -1), (eye_r[0], 1)):
        edge = nx0 - 0.5 if side < 0 else nx1 + 0.5
        rx = max(3.0, abs(edge - ex) * (1.0 if side < 0 else 0.85))
        cx = ex if side < 0 else ex + 1
        keep |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    keep[:, nx0:nx1 + 1] = False
    rm = b & ~keep
    rm[int(y_stop if y_stop is not None else y_mouth - 2):] = False    # 입(벌린 입 안 붉은 색)·그 아래는 건드리지 않는다
    r[rm] = base[rm]
    return int(rm.sum())


def face_sep(idx, pal, skin_ids, face_box, dl=8.0, L=45.0):
    """v2.7 회색 발광 인물 J15 대체(면 분리): 얼굴 상자 안 피부 칸(구멍 메운 가장 큰 덩어리)의 바깥 경계에서, 4-이웃 중 덩어리 밖
    불투명 칸(머리·옷)이 선색(L<45)이거나 피부 칸과 ΔL ≥dl 이면 분리. 끊김 = 그렇지 않은 경계 칸 쌍(투명·얼굴 상자 끝 제외).
    반환 {"pairs", "gaps", "gap_samples", "pass"} — 끊김 0 이면 통과."""
    H, W = idx.shape
    x0, y0, x1, y1 = [int(v) for v in face_box]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    Lc = _lab(pal / 255.0)[:, 0]
    sk = np.zeros((H, W), bool)
    sk[y0:y1, x0:x1] = np.isin(idx[y0:y1, x0:x1], list(skin_ids))
    lb, n = ndimage.label(sk)
    if not n:
        return {"pairs": 0, "gaps": 0, "pass": None, "note": "얼굴 상자 안 피부 없음"}
    big = lb == (1 + int(np.argmax(ndimage.sum(sk, lb, range(1, n + 1)))))
    big = ndimage.binary_fill_holes(big)
    pairs = gaps = 0
    samp = []
    for y, x in zip(*np.nonzero(big)):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            yy, xx = y + dy, x + dx
            if not (y0 <= yy < y1 and x0 <= xx < x1) or big[yy, xx] or idx[yy, xx] < 0:
                continue
            pairs += 1
            c, s = idx[yy, xx], idx[y, x]
            if Lc[c] < L or (s >= 0 and abs(Lc[c] - Lc[s]) >= dl):
                continue
            gaps += 1
            if len(samp) < 8:
                samp.append([int(xx), int(yy)])
    return {"pairs": int(pairs), "gaps": int(gaps), "gap_samples": samp, "pass": bool(gaps == 0)}


def teeth_lines(idx, pal, mouth_box, Lw=88.0, chroma=8.0, skin_ids=()):
    """v2.7 이 그리기: 입 상자 안 이(밝은 무채색 L≥88·채도<8) 사이 선 = 이 칸 사이(좌우 또는 위아래가 이 칸)에 낀 다른 색 칸의 8-연결 조각.
    조각 수 ≤1 이고 각 조각 폭 1px(가로·세로 중 짧은 쪽) 이면 통과. 이가 4칸 미만이면 해당 없음."""
    H, W = idx.shape
    x0, y0, x1, y1 = [int(v) for v in mouth_box]
    x0, y0, x1, y1 = max(x0 - 1, 0), max(y0 - 1, 0), min(x1 + 1, W), min(y1 + 1, H)
    lab = _lab(pal / 255.0)
    sub = idx[y0:y1, x0:x1]
    wid = [i for i in range(len(pal)) if lab[i, 0] >= Lw and np.hypot(lab[i, 1], lab[i, 2]) < chroma
           and i not in set(int(s) for s in skin_ids)]       # b4: 흰 피부(회색 발광 인물)는 이로 보지 않는다
    tw = np.isin(sub, wid) & (sub >= 0)
    if tw.sum() < 4:
        return {"teeth_px": int(tw.sum()), "seps": 0, "pass": True, "na": True}
    h, w = sub.shape
    sep = np.zeros_like(tw)
    wide = np.zeros_like(tw)
    T = lambda y, x: 0 <= y < h and 0 <= x < w and bool(tw[y, x])
    for y in range(h):
        for x in range(w):
            if tw[y, x] or sub[y, x] < 0:
                continue
            if (T(y, x - 1) and T(y, x + 1)) or (T(y - 1, x) and T(y + 1, x)):      # 이 사이 1px 선
                sep[y, x] = True
            elif ((T(y, x - 1) and not T(y, x + 1) and T(y, x + 2) and sub[y, x + 1] >= 0)
                  ):                                                                       # 이 사이 세로 2px 칸막이
                sep[y, x] = sep[y, x + 1] = wide[y, x] = wide[y, x + 1] = True
            elif T(y - 1, x) and not T(y + 1, x) and any(T(y + k, x) for k in (2, 3)):    # 위·아래 이 사이 벌린 입(가로 2~3px) = 한 줄로 센다
                sep[y, x] = True
    lb, n = ndimage.label(sep, np.ones((3, 3)))
    frags = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lb == i)
        frags.append({"at": [int(x0 + xs.min()), int(y0 + ys.min())], "w": int(np.ptp(xs) + 1), "h": int(np.ptp(ys) + 1),
                      "px": int(len(ys))})
    return {"teeth_px": int(tw.sum()), "seps": n, "frags": frags[:6], "wide_px": int(wide.sum()),
            "pass": bool(n <= 1 and not wide.any())}
