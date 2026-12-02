"""AI 원화(고해상도) → 픽셀 포트레이트(160×160)·CG(640×360) 변환·보정기.

흐름(포트레이트):
  ① 정렬    원화의 눈 가운데·턱 랜드마크를 기존 포트레이트 눈 위치(portraits.json eye_box 중심)와
            얼굴 크기(face_px = 눈 가운데→턱 px)에 맞춰 ss배 캔버스(기본 8× = 1280²)로 워프(알파 premultiply).
  ② 팔레트  캔버스의 '평평한' 픽셀(안티에일리어싱 띠 제외)로 Lab k-means → 인물 고정 팔레트(기본 24색 = 23 + 선색 1).
            팔레트는 JSON 으로 저장해 표정·깜빡임·입 프레임 모두 같은 색을 쓴다.
  ③ 양자화  캔버스를 팔레트로 최근접 매핑(디더링 없음).
  ④ 축소    ss×ss 블록 → 1px. 방식: area(평균→양자화) / nearest(중앙 샘플) / mode(최다색) /
            mode_line(최다색 + 선색이 블록의 25% 이상이면 선 우선 = 가는 선 보존, 기본).
  ⑤ 보정    aa  : 두 색 경계 사이의 '중간색 1px 띠'를 가까운 쪽 색으로 흡수
            orph: 8이웃에 같은 색이 없는 고아 픽셀 제거(눈 상자의 가장 밝은·어두운 색은 보호)
            key : 눈 상자 — 원화에 있던 작은 부위(하이라이트·동공)가 축소로 사라지면 덮임 최대 칸에 복원
                  입 상자 — 선색을 1px 골격으로 세선화
            out : sel-out 외곽선 — 실루엣 가장자리를 안쪽 색의 그늘색으로(빛 쪽 위·왼쪽은 한 단 밝게)
  ⑥ 내보내기 게임 포트레이트 형식(references/formats.md):
            por_{key}_base.png(1120×160, 0=베이스 1-3=깜빡임 눈 상자 4-6=입 상자) + _M,
            por_{key}_{expr}.png(160², 베이스와 다른 픽셀만) (+ _M: 발광 인물), 발광 인물는 _base_glow.png(164²),
            por_{key}.info.json(앵커·팔레트·변환 기록).
CG: 크롭(16:9) → 640×360×ss 캔버스 → 팔레트(기본 64색) → mode_line → aa·orph (외곽선 없음).

안전: 출력 폴더가 설정 game_dirs(게임 에셋 폴더: Portraits·CG …)면 --allow-assets 없이는 거부한다.

사용:
  python pixelize.py portrait ../specs/example_hero_r1.json --out <preview>/pixel_r1/example_hero --compare
  python pixelize.py cg <CG 스펙>.json --out <preview>/pixel_r1/cg --compare   (보통은 cg_pixel.py 를 쓴다)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab
from skimage.morphology import skeletonize
from sklearn.cluster import KMeans

try:                     # k-means 를 1 스레드로 — 여러 스레드의 합산 순서가 실행마다 달라 팔레트가 바뀌는 것을 막는다
    from threadpoolctl import threadpool_limits
except ImportError:      # sklearn 이 함께 설치하지만, 없으면 그냥 돈다
    threadpool_limits = None


def _one_thread():
    import contextlib
    return threadpool_limits(1) if threadpool_limits else contextlib.nullcontext()

import aipx_config as C

HERE = Path(__file__).resolve().parent
MANIFEST = C.MANIFEST                            # 설정 manifest(portraits.json)
N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N8 = N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
METHODS = ("area", "nearest", "mode", "mode_line")


# ================================================================== 입출력
def load_rgba(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255.0


def save_png(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def hex2rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _jd(o):
    """json 기본 변환: numpy 수·배열."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def rgb2hex(c):
    return "#%02X%02X%02X" % tuple(int(x) for x in c[:3])


def compose(base: np.ndarray, layer: dict | None, src_dir: Path) -> np.ndarray:
    """base 위에 layer{"file","offset"} 를 알파 합성(크롭 오버레이 지원). layer 가 None 이면 base 그대로."""
    if not layer:
        return base.copy()
    im = load_rgba(src_dir / layer["file"])
    if "offset" not in layer and im.shape == base.shape:
        return im
    ox, oy = layer.get("offset", (0, 0))
    out = base.copy()
    h, w = im.shape[:2]
    reg = out[oy:oy + h, ox:ox + w]
    a = im[..., 3:4]
    rgb = im[..., :3] * a + reg[..., :3] * reg[..., 3:4] * (1 - a)
    al = a + reg[..., 3:4] * (1 - a)
    reg[..., :3] = np.where(al > 0, rgb / np.maximum(al, 1e-6), 0)
    reg[..., 3:4] = al
    return out


def key_background(img: np.ndarray, tol: float = 0.11, pockets: bool = False, pocket_de: float = 10.0,
                   min_area: int = 150, return_bg: bool = False):
    """단색 배경 제거(r1): 테두리(아래 변 제외) 픽셀 중앙값을 배경색으로 보고, 그 색과 가까우면서 테두리와 이어진 영역을
    투명으로. 가장자리 반투명 띠는 남기지 않는다(알파 0/1) — 남은 경계 중간색은 aa·sel-out 단계가 처리한다."""
    out = img.copy()
    rgb = img[..., :3]
    border = np.concatenate([rgb[0], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, 0)
    if is_chroma(bg):
        out = key_chroma(img, bg)
        return (out, bg) if return_bg else out
    near = (np.abs(rgb - bg).max(-1) < tol).astype(np.uint8)
    n, lab = cv2.connectedComponents(near, connectivity=4)
    edge_ids = set(np.unique(np.concatenate([lab[0], lab[:, 0], lab[:, -1]]))) - {0}
    bgm = np.isin(lab, list(edge_ids)) & (near > 0)
    # 배경과 외곽선 사이 1~2px 중간색 띠: 배경 쪽으로 2px 안의 '배경과 선 사이' 색도 배경으로
    ring = cv2.dilate(bgm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if pockets:
        # r2: 머리카락·팔에 둘러싸인 배경 주머니 — 테두리와 이어지지 않아도 배경색(ΔE<pocket_de)이고
        # 면적이 min_area(원화 px) 이상이면 배경. 인물 안의 회색 금속은 배경색과 ΔE 가 멀어 남는다.
        lab = rgb2lab(rgb.astype(np.float64))
        blab = rgb2lab(bg.reshape(1, 1, 3).astype(np.float64))[0, 0]
        de = np.sqrt(((lab - blab) ** 2).sum(-1))
        cand = (de < pocket_de).astype(np.uint8)
        n2, lab2, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
        big = np.nonzero(st[:, cv2.CC_STAT_AREA] >= min_area)[0]
        pk = np.isin(lab2, big[big > 0]) & ~bgm
        ring2 = cv2.dilate(pk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pk |= ring2 & (de < pocket_de * 2.2)
        bgm |= pk
    mid = ring & ~bgm & (np.abs(rgb - bg).max(-1) < tol * 2.2)
    bgm |= mid
    out[..., 3] = np.where(bgm, 0.0, np.minimum(out[..., 3], 1.0))
    if return_bg:
        return out, bg
    return out


def is_chroma(bg) -> bool:
    bg = np.asarray(bg, np.float32)
    return float(bg.max() - bg.min()) > 0.5


def _spill(rgb: np.ndarray, bg) -> np.ndarray:
    """크로마 성분 세기: 초록 = G - max(R,B), 자홍 = min(R,B) - G."""
    if bg[1] > max(bg[0], bg[2]):
        return rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
    return np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1]


def key_chroma(img: np.ndarray, bg, strong=0.30, weak=0.10, min_area=12):
    """묶음1: 크로마 배경(#00FF00/#FF00FF) 제거. 크로마색은 인물 팔레트에 없으므로
    테두리 연결과 상관없이 크로마 성분이 강한 덩어리는 모두 배경(머리카락 사이 주머니 포함, 회색 ΔE 주머니 규칙은 쓰지 않는다).
    경계 2px 의 약한 번짐(weak)도 배경으로, 그 안쪽 2px 은 번짐 색을 빼서(despill) 인물 색으로 돌린다. 알파 0/1."""
    out = img.copy()
    rgb = img[..., :3]
    s = _spill(rgb, bg)
    cand = ((s > strong) | (np.abs(rgb - bg).max(-1) < 0.25)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    big = np.nonzero(st[:, cv2.CC_STAT_AREA] >= min_area)[0]
    bgm = np.isin(lab, big[big > 0])
    ring = cv2.dilate(bgm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    bgm |= ring & (s > weak)
    near = (cv2.dilate(bgm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~bgm
    sp = np.clip(s, 0, None)[..., None]
    if bg[1] > max(bg[0], bg[2]):
        fix = rgb.copy()
        fix[..., 1] = np.minimum(rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2]))
    else:
        fix = rgb.copy()
        fix[..., 0] = rgb[..., 0] - sp[..., 0]
        fix[..., 2] = rgb[..., 2] - sp[..., 0]
    out[..., :3] = np.where(near[..., None], fix, rgb)
    out[..., 3] = np.where(bgm, 0.0, np.minimum(out[..., 3], 1.0))
    return out


# ================================================================== ① 정렬
def portrait_affine(lm: dict, tgt: dict, ss: int) -> np.ndarray:
    """src → ss배 캔버스 2×3 행렬. 회전 없음(몸 기울어짐 방지).
    배율: target.face_w 가 있으면 face_w / |face_r.x - face_l.x|(광대 기준 얼굴 폭, r1),
          아니면 face_px / |눈가운데→턱|(r0)."""
    ex, ey = lm["eye_mid"]
    if "face_w" in tgt:
        s = tgt["face_w"] / float(abs(lm["face_r"][0] - lm["face_l"][0])) * tgt.get("scale_mul", 1.0)
    else:
        cx, cy = lm["chin"]
        s = tgt["face_px"] / float(np.hypot(cx - ex, cy - ey)) * tgt.get("scale_mul", 1.0)
    tx, ty = tgt["eye_mid"]
    k = s * ss
    return np.array([[k, 0, ss * tx - k * ex - 0.5], [0, k, ss * ty - k * ey - 0.5]], np.float32)


def warp(img: np.ndarray, M: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """premultiplied 알파로 워프(가장자리 검은 테 방지). 축소 배율이면 먼저 가우시안으로 앨리어싱 억제."""
    k = float(M[0, 0])
    pm = img.copy()
    pm[..., :3] *= pm[..., 3:4]
    if k < 1.0:
        sig = 0.45 / k
        pm = cv2.GaussianBlur(pm, (0, 0), sig)
    out = cv2.warpAffine(pm, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = out[..., 3:4]
    out[..., :3] = np.where(a > 1e-4, out[..., :3] / np.maximum(a, 1e-4), 0)
    return np.clip(out, 0, 1)


def map_pt(M, p):
    return (M[0, 0] * p[0] + M[0, 2], M[1, 1] * p[1] + M[1, 2])


def align_canvas(ref: np.ndarray, img: np.ndarray, exclude: np.ndarray, down: int = 4):
    """편집본 캔버스를 기준 캔버스에 맞춘다(r1). 생성 모델의 편집은 그림 전체를 다시 그리므로 몇 px 밀리거나 커진다.
    얼굴 영역(exclude)을 뺀 몸·머리로 ECC 아핀 정합 → (맞춘 캔버스, 2×3 행렬, 정합 후 평균 오차)."""
    def g(c):
        a = c[..., 3:4]
        x = (c[..., :3] * a + 0.6 * (1 - a)).mean(-1)
        return cv2.resize(x, (x.shape[1] // down, x.shape[0] // down), interpolation=cv2.INTER_AREA).astype(np.float32)
    r, m = g(ref), g(img)
    mask = cv2.resize((~exclude).astype(np.uint8), (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(r, m, W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), mask, 5)
    except cv2.error:
        pass
    Wf = W.copy()
    Wf[:, 2] *= down
    H, Wd = ref.shape[:2]
    pm = img.copy()
    pm[..., :3] *= pm[..., 3:4]
    out = cv2.warpAffine(pm, Wf, (Wd, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    a = out[..., 3:4]
    out[..., :3] = np.where(a > 1e-4, out[..., :3] / np.maximum(a, 1e-4), 0)
    m2 = g(out)
    err = float(np.abs(m2 - r)[mask > 0].mean())
    return np.clip(out, 0, 1), Wf, err


def blend_zone(base_c: np.ndarray, edit_c: np.ndarray, zone160: np.ndarray, ss: int, feather: float = 1.0):
    """원화 단계 합성(r1): 표정 영역(160 좌표 마스크)만 편집본, 나머지는 기준 그림. 경계는 feather px(160 기준)만큼
    부드럽게 → 픽셀화 뒤 '네모 테두리'(영역 경계의 직선 이음매)가 생기지 않는다."""
    m = cv2.resize(zone160.astype(np.float32), (base_c.shape[1], base_c.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.GaussianBlur(m, (0, 0), feather * ss)[..., None]
    return base_c * (1 - m) + edit_c * m


# ================================================================== ② 팔레트
def _lab(rgb01: np.ndarray) -> np.ndarray:
    return rgb2lab(rgb01.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)


def flat_mask(canvas: np.ndarray, win: int = 5, thr: float = 0.06) -> np.ndarray:
    """국소 색 변화가 작은 픽셀 = 칠 면. 안티에일리어싱 띠(경계 중간색)는 빠진다."""
    rgb = canvas[..., :3]
    k = np.ones((win, win), np.uint8)
    mx = cv2.dilate(rgb, k)
    mn = cv2.erode(rgb, k)
    return ((mx - mn).max(-1) < thr) & (canvas[..., 3] > 0.5)


def fit_palette(canvases: list[np.ndarray], n: int, pin: list[str] | None = None, seed: int = 0,
                line_L: float = 22.0, merge_de: float = 0.0) -> np.ndarray:
    """평평한 픽셀 Lab k-means. 어두운 선(L<line_L)이 0.3% 이상이면 선색 1칸 예약. pin 색은 그대로 추가."""
    flat, dark = [], []
    for c in canvases:
        op = c[..., 3] > 0.5
        lab = rgb2lab(c[..., :3])
        fm = flat_mask(c)
        flat.append(lab[fm & (lab[..., 0] >= line_L)])
        dark.append(lab[op & (lab[..., 0] < line_L)])
    flat = np.concatenate(flat)
    dark = np.concatenate(dark)
    total = len(flat) + len(dark)
    pin_lab = [_lab(np.array(hex2rgb(h), np.float32)[None] / 255.0)[0] for h in (pin or [])]
    reserve_line = len(dark) > 0.003 * total
    k = n - len(pin_lab) - (1 if reserve_line else 0)
    rng = np.random.default_rng(seed)
    if len(flat) > 250_000:
        flat = flat[rng.choice(len(flat), 250_000, replace=False)]
    with _one_thread():
        km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(flat * np.array([1.4, 1, 1], np.float32))
    cents = km.cluster_centers_ / np.array([1.4, 1, 1])
    # r2: ΔE<merge_de 인 거의 같은 색(피부 기본색이 4~5칸으로 갈라지는 것)을 하나로 합친다
    w = np.bincount(km.labels_, minlength=k).astype(float)
    # 같은 점이 많으면(평평한 가상 원화 등) k-means 가 빈 군집(무게 0)을 남긴다 → 버린다(합칠 때 0/0 = NaN → #000000 방지)
    keep = w > 0
    cents, w = [c for c, kp in zip(cents, keep) if kp], list(w[keep])
    while merge_de > 0:
        best = None
        for i in range(len(cents)):
            for j in range(i + 1, len(cents)):
                d = float(np.sqrt(((cents[i] - cents[j]) ** 2).sum()))
                if d < merge_de and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        tw = w[i] + w[j]
        cents[i] = (cents[i] * w[i] + cents[j] * w[j]) / tw if tw > 0 else (cents[i] + cents[j]) / 2
        w[i] += w[j]
        del cents[j], w[j]
    pal = list(cents)
    if reserve_line:
        pal.append(np.median(dark, axis=0))
    pal += pin_lab
    pal = np.array(pal, np.float32)
    rgb = np.clip(lab2rgb(pal.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)
    u = np.unique(np.round(rgb * 255).astype(np.uint8), axis=0)
    return u[np.argsort(_lab(u / 255.0)[:, 0])]                # 어두운 → 밝은


# ================================================================== ③ 양자화
def quantize(canvas: np.ndarray, pal: np.ndarray, alpha_thr=0.5) -> np.ndarray:
    """→ 인덱스 캔버스(투명 = -1). Lab 최근접, 디더링 없음."""
    H, W = canvas.shape[:2]
    pl = _lab(pal / 255.0)
    lab = rgb2lab(canvas[..., :3]).reshape(-1, 3).astype(np.float32)
    idx = np.empty(len(lab), np.int16)
    for i in range(0, len(lab), 262_144):
        d = ((lab[i:i + 262_144, None, :] - pl[None]) ** 2).sum(-1)
        idx[i:i + 262_144] = d.argmin(1)
    idx = idx.reshape(H, W)
    idx[canvas[..., 3] < alpha_thr] = -1
    return idx


# ================================================================== ④ 축소
def _blocks(a: np.ndarray, ss: int) -> np.ndarray:
    H, W = a.shape[0] // ss, a.shape[1] // ss
    return a.reshape(H, ss, W, ss, *a.shape[2:]).swapaxes(1, 2).reshape(H, W, ss * ss, *a.shape[2:])


def line_classes(pal: np.ndarray, line_L: float = 30.0) -> np.ndarray:
    return np.nonzero(_lab(pal / 255.0)[:, 0] < line_L)[0]


def downsample(canvas: np.ndarray, qidx: np.ndarray, pal: np.ndarray, ss: int, method: str,
               line_thr: float = 0.25) -> np.ndarray:
    n = len(pal)
    ab = _blocks(canvas[..., 3] >= 0.5, ss)
    opaque = ab.mean(-1) >= 0.5
    if method == "area":
        pm = canvas.copy()
        pm[..., :3] *= pm[..., 3:4]
        avg = _blocks(pm, ss).mean(2)
        rgb = avg[..., :3] / np.maximum(avg[..., 3:4], 1e-4)
        out = quantize(np.concatenate([rgb, avg[..., 3:4]], -1), pal)
    elif method == "nearest":
        out = qidx[ss // 2::ss, ss // 2::ss].copy()
    else:
        b = _blocks(qidx, ss)
        cnt = np.stack([(b == k).sum(-1) for k in range(n)], -1)
        out = cnt.argmax(-1).astype(np.int16)
        if method == "mode_line":
            lc = line_classes(pal)
            if len(lc):
                lcnt = cnt[..., lc]
                use = lcnt.sum(-1) >= line_thr * ss * ss
                out[use] = lc[lcnt.argmax(-1)][use]
    out[~opaque] = -1
    return out


# ================================================================== ⑤ 보정
def _nb(idx: np.ndarray, dy: int, dx: int, fill=-2) -> np.ndarray:
    """이웃 값 배열(화면 밖 = fill)."""
    H, W = idx.shape
    p = np.full((H + 2, W + 2), fill, idx.dtype)
    p[1:-1, 1:-1] = idx
    return p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


def same8(idx):
    return sum((_nb(idx, dy, dx) == idx).astype(np.int8) for dy, dx in N8)


def fix_aa(idx: np.ndarray, pal: np.ndarray, iters=2) -> tuple[np.ndarray, int]:
    """경계 사이 중간색 띠: 맞은편 이웃 a·b 사이(Lab 선분 위 15~85%)에 놓인 1px 띠색 → 가까운 쪽으로."""
    pl = _lab(pal / 255.0)
    out = idx.copy()
    total = 0
    for _ in range(iters):
        best = np.full(out.shape, -1, np.int16)
        bestd = np.full(out.shape, np.inf, np.float32)
        c = out
        valid_c = c >= 0
        lc = pl[np.clip(c, 0, None)]
        thin = same8(c) <= 2
        for (ay, ax), (by, bx) in [((-1, 0), (1, 0)), ((0, -1), (0, 1)), ((-1, -1), (1, 1)), ((-1, 1), (1, -1))]:
            a, b = _nb(c, ay, ax), _nb(c, by, bx)
            ok = valid_c & thin & (a >= 0) & (b >= 0) & (a != b) & (a != c) & (b != c)
            la, lb = pl[np.clip(a, 0, None)], pl[np.clip(b, 0, None)]
            ab = lb - la
            L2 = (ab ** 2).sum(-1)
            t = ((lc - la) * ab).sum(-1) / np.maximum(L2, 1e-6)
            perp = np.sqrt(np.maximum(((lc - la) ** 2).sum(-1) - t ** 2 * L2, 0))
            ok &= (L2 > 15 ** 2) & (t > 0.15) & (t < 0.85) & (perp < 0.35 * np.sqrt(L2))
            pick = np.where(t < 0.5, a, b)
            score = perp
            upd = ok & (score < bestd)
            best[upd] = pick[upd]
            bestd[upd] = score[upd]
        m = best >= 0
        total += int(m.sum())
        out = out.copy()
        out[m] = best[m]
    return out, total


def remove_orphans(idx: np.ndarray, protect: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """8이웃에 같은 색이 없는 픽셀 → 이웃 최다색(투명 이웃이 5개 이상이면 투명)."""
    n_same = same8(idx)
    m = (n_same == 0) & (idx >= 0)
    if protect is not None:
        m &= ~protect
    nbs = np.stack([_nb(idx, dy, dx) for dy, dx in N8], -1)
    out = idx.copy()
    ys, xs = np.nonzero(m)
    for y, x in zip(ys, xs):
        v = nbs[y, x]
        v = v[v != -2]
        if (v == -1).sum() >= 5:
            out[y, x] = -1
            continue
        v = v[v >= 0]
        if len(v):
            vals, cnt = np.unique(v, return_counts=True)
            out[y, x] = vals[cnt.argmax()]
    return out, int(m.sum())


def shade_maps(pal: np.ndarray):
    """팔레트 색마다 그늘색 2단(외곽선용): 진한 그늘(L×0.45) / 빛 쪽(L×0.7). 색조는 유지."""
    pl = _lab(pal / 255.0)
    s1, s2 = np.zeros(len(pal), int), np.zeros(len(pal), int)
    for k, (L, a, b) in enumerate(pl):
        for arr, f in ((s2, 0.45), (s1, 0.70)):
            tgt = np.array([L * f, a * 0.85, b * 0.85])
            d = 0.6 * (pl[:, 0] - tgt[0]) ** 2 + (pl[:, 1] - tgt[1]) ** 2 + (pl[:, 2] - tgt[2]) ** 2
            d[pl[:, 0] >= L - 8] = np.inf
            arr[k] = int(d.argmin()) if np.isfinite(d).any() else int(pl[:, 0].argmin())
    return s1, s2


def selout(idx: np.ndarray, pal: np.ndarray) -> tuple[np.ndarray, float, float]:
    """실루엣 가장자리 1px 를 안쪽 색의 그늘색으로(빛 = 좌상단). 화면 밖은 불투명 취급(아래 잘림에 선 안 생김).
    반환: (결과, 보정 전 외곽 덮임률, 보정 후 덮임률) — 덮임 = 가장자리 픽셀이 안쪽보다 L 12 이상 어두움."""
    pl = _lab(pal / 255.0)
    s1, s2 = shade_maps(pal)
    lc = set(line_classes(pal).tolist())
    op = idx >= 0
    tr = {d: (_nb(idx, *d, fill=0) == -1) for d in N4}
    edge = op & np.any(np.stack(list(tr.values())), 0)
    lit = edge & (tr[(-1, 0)] | tr[(0, -1)]) & ~(tr[(1, 0)] | tr[(0, 1)])
    out = idx.copy()
    ys, xs = np.nonzero(edge)
    H, W = idx.shape

    def interior(y, x):
        v = []
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and idx[yy, xx] >= 0 and not edge[yy, xx] and idx[yy, xx] not in lc:
                    v.append(idx[yy, xx])
        if not v:
            return None
        vals, cnt = np.unique(v, return_counts=True)
        return int(vals[cnt.argmax()])

    cov0 = cov1 = 0
    for y, x in zip(ys, xs):
        inn = interior(y, x)
        if inn is None:                        # 얇은 부분(머리 끝 등): 자기 색의 그늘로 → 외곽선 닫힘 100%
            inn = int(idx[y, x]) if idx[y, x] not in lc else None
        if inn is None:
            cov0 += 1
            cov1 += 1
            continue
        cov0 += pl[idx[y, x], 0] <= pl[inn, 0] - 12
        if pl[idx[y, x], 0] <= pl[inn, 0] - 12 or idx[y, x] in lc:   # 원화에 이미 진한 외곽선 → 그대로(r1)
            cov1 += 1
            continue
        out[y, x] = (s1 if lit[y, x] else s2)[inn]
        cov1 += pl[out[y, x], 0] <= pl[inn, 0] - 12
    n = max(len(ys), 1)
    return out, cov0 / n, cov1 / n


def thin_lines(idx: np.ndarray, pal: np.ndarray, box) -> tuple[np.ndarray, int]:
    """상자 안 '선만 있는' 선색 덩어리(속이 없는 2px 획)를 1px 골격으로. 속이 찬 덩어리(벌린 입 안쪽)는 그대로.
    지운 칸은 주변 비선 최다색."""
    from scipy import ndimage
    x0, y0, x1, y1 = box
    sub = idx[y0:y1, x0:x1]
    lc = line_classes(pal, 45.0)
    m = np.isin(sub, lc)
    lab, n = ndimage.label(m, np.ones((3, 3)))
    core = ndimage.binary_erosion(m, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    rm = np.zeros_like(m)
    for k in range(1, n + 1):
        comp = lab == k
        if (core & comp).any():
            continue
        rm |= comp & ~skeletonize(comp)
    out = idx.copy()
    s = out[y0:y1, x0:x1]
    for y, x in zip(*np.nonzero(rm)):
        v = [sub[y + dy, x + dx] for dy, dx in N8
             if 0 <= y + dy < sub.shape[0] and 0 <= x + dx < sub.shape[1] and not rm[y + dy, x + dx]
             and sub[y + dy, x + dx] >= 0 and sub[y + dy, x + dx] not in lc]
        if v:
            vals, cnt = np.unique(v, return_counts=True)
            s[y, x] = vals[cnt.argmax()]
    return out, int(rm.sum())


def rescue_small(idx: np.ndarray, qidx: np.ndarray, ss: int, box, min_cov=0.25) -> tuple[np.ndarray, int]:
    """상자 안: 원화(캔버스)에는 블록 min_cov 이상 덮던 색이 1px 결과에서 사라졌으면, 덮임 최대 칸에 1px 복원.
    (눈 하이라이트·동공처럼 몇 px 짜리 핵심 부위)"""
    x0, y0, x1, y1 = box
    b = _blocks(qidx[y0 * ss:y1 * ss, x0 * ss:x1 * ss], ss)
    out = idx.copy()
    sub = out[y0:y1, x0:x1]
    n = 0
    for k in np.unique(b[b >= 0]):
        if (sub == k).any():
            continue
        cov = (b == k).mean(-1)
        if cov.max() >= min_cov:
            y, x = np.unravel_index(cov.argmax(), cov.shape)
            if sub[y, x] >= 0:
                sub[y, x] = k
                n += 1
    return out, n


def restore_strokes(idx: np.ndarray, canvas: np.ndarray, qidx: np.ndarray, pal: np.ndarray, ss: int, box,
                    min_cov=0.10, depth=10.0, skip=()) -> tuple[np.ndarray, int]:
    """상자 안: 원화의 가는 선(주변보다 L depth 이상 어둡고 얇은 획 — 입·코·눈꺼풀 선)이 블록의 min_cov 이상을 지나면
    그 칸을 획 안의 가장 어두운 팔레트색으로. 축소 때 '덮임 25% 미만'이라 사라지는 1px 미만 선을 1px 로 살린다."""
    x0, y0, x1, y1 = box
    sl = (slice(y0 * ss, y1 * ss), slice(x0 * ss, x1 * ss))
    L = rgb2lab(canvas[sl][..., :3])[..., 0].astype(np.float32)
    bg = cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((ss + 1, ss + 1), np.uint8))   # 1px 보다 가는 획만
    stroke = ((bg - L) > depth) & (canvas[sl][..., 3] > 0.5)
    sb = _blocks(stroke, ss)
    qb = _blocks(qidx[sl], ss)
    pl = _lab(pal / 255.0)
    out = idx.copy()
    sub = out[y0:y1, x0:x1]
    n = 0
    for y, x in zip(*np.nonzero(sb.mean(-1) >= min_cov)):
        if any(bx0 <= x + x0 < bx1 and by0 <= y + y0 < by1 for bx0, by0, bx1, by1 in skip):
            continue
        ks = qb[y, x][sb[y, x] & (qb[y, x] >= 0)]
        if not len(ks):
            continue
        vals, cnt = np.unique(ks, return_counts=True)
        vals = vals[cnt >= 2] if (cnt >= 2).any() else vals
        k = vals[pl[vals, 0].argmin()]
        # 이미 그 선이 1px 로 남아 있으면(이웃에 그만큼 어두운 색) 덧칠하지 않음 — 굵어짐·입속 덮임 방지
        nb = idx[max(y + y0 - 1, 0):y + y0 + 2, max(x + x0 - 1, 0):x + x0 + 2]
        nb = nb[nb >= 0]
        if len(nb) and pl[nb, 0].min() <= pl[k, 0] + 10:
            continue
        if sub[y, x] >= 0 and pl[k, 0] < pl[sub[y, x], 0] - 6:
            sub[y, x] = k
            n += 1
    return out, n


def trace_strokes(idx: np.ndarray, canvas: np.ndarray, qidx: np.ndarray, pal: np.ndarray, ss: int, box,
                  depth=14.0, min_len=1.5) -> tuple[np.ndarray, int]:
    """상자 안(눈썹 띠) 획을 '이어진 1px 선'으로 다시 긋는다(r1 — r0 의 끊긴 눈썹 해결).
    원화에서 주변보다 L depth 이상 어둡거나 선색인 획을 골격화 → 골격이 지나는 1px 칸을 그 칸 획의 가장 어두운 색으로.
    골격은 원화에서 끊김 없이 이어져 있으므로 축소 뒤에도 8방향으로 이어진다. 길이 min_len(1px 단위) 미만 획은 무시."""
    from scipy import ndimage
    x0, y0, x1, y1 = box
    sl = (slice(y0 * ss, y1 * ss), slice(x0 * ss, x1 * ss))
    L = rgb2lab(canvas[sl][..., :3])[..., 0].astype(np.float32)
    bg = cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((3 * ss, 3 * ss), np.uint8))
    stroke = (((bg - L) > depth) | np.isin(qidx[sl], line_classes(pal))) & (canvas[sl][..., 3] > 0.5)
    stroke = ndimage.binary_opening(stroke, np.ones((max(ss // 3, 1),) * 2))
    lab, n = ndimage.label(stroke, np.ones((3, 3)))
    pl = _lab(pal / 255.0)
    out = idx.copy()
    sub = out[y0:y1, x0:x1]
    qs = qidx[sl]
    cnt = 0
    for k in range(1, n + 1):
        comp = lab == k
        sk = skeletonize(comp)
        if sk.sum() < min_len * ss:
            continue
        cells = {}
        for yy, xx in zip(*np.nonzero(sk)):
            cells.setdefault((yy // ss, xx // ss), []).append((yy, xx))
        dark = qs[comp & (qs >= 0)]
        if not len(dark):
            continue
        vals, c = np.unique(dark, return_counts=True)
        vals = vals[c >= max(c.max() * 0.15, 2)]
        kcol = vals[pl[vals, 0].argmin()]
        for (cy, cx), pts in cells.items():
            if len(pts) < ss * 0.35 or not (0 <= cy < sub.shape[0] and 0 <= cx < sub.shape[1]):
                continue
            if sub[cy, cx] >= 0 and pl[sub[cy, cx], 0] > pl[kcol, 0] + 4:
                sub[cy, cx] = kcol
                cnt += 1
    return out, cnt


def count_orphans(idx):
    return int(((same8(idx) == 0) & (idx >= 0)).sum())


def final_orphans(idx: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, int, list]:
    """마지막 정리(r1, '고아 픽셀'): keep(의도한 1px — 눈 하이라이트) 밖의 고아는 모두 이웃 색으로.
    실루엣 가장자리의 고아는 가장자리 이웃(외곽선)의 최다색으로 → 외곽선을 끊지 않는다. 반환: (결과, 바꾼 수, 남긴 좌표)."""
    out = idx.copy()
    changed = 0
    for _ in range(3):
        m = (same8(out) == 0) & (out >= 0) & ~keep
        if not m.any():
            break
        tr = np.any(np.stack([_nb(out, dy, dx, fill=0) == -1 for dy, dx in N4]), 0) & (out >= 0)
        nbs = np.stack([_nb(out, dy, dx) for dy, dx in N8], -1)
        etr = np.stack([_nb(tr.astype(np.int16), dy, dx, fill=0) for dy, dx in N8], -1) > 0
        new = out.copy()
        for y, x in zip(*np.nonzero(m)):
            v = nbs[y, x]
            sel = (v >= 0) & (etr[y, x] if tr[y, x] else True)
            vv = v[sel] if sel.any() else v[v >= 0]
            if (v == -1).sum() >= 5:
                new[y, x] = -1
            elif len(vv):
                vals, c = np.unique(vv, return_counts=True)
                new[y, x] = vals[c.argmax()]
            changed += 1
        out = new
    kept = [(int(x), int(y)) for y, x in zip(*np.nonzero((same8(out) == 0) & (out >= 0)))]
    return out, changed, kept


# ================================================================== 파이프라인(1장)
def to_rgba(idx: np.ndarray, pal: np.ndarray) -> np.ndarray:
    out = np.zeros(idx.shape + (4,), np.uint8)
    m = idx >= 0
    out[m, :3] = pal[idx[m]]
    out[m, 3] = 255
    return out


def process(canvas, pal, ss, method, eye_boxes=(), mouth_box=None, outline=True, stages=None, face_box=None,
            brow_boxes=(), final_clean=False):
    """한 장: 양자화 → 축소 → aa → orph → key → out. stages(dict) 에 단계별 결과·지표를 남긴다."""
    q = quantize(canvas, pal)
    raw = downsample(canvas, q, pal, ss, method)
    log = {}
    cur = raw
    st = {"raw": raw}
    cur, log["aa_fixed"] = fix_aa(cur, pal)
    st["aa"] = cur
    pl = _lab(pal / 255.0)
    protect = np.zeros(cur.shape, bool)
    Lmax, Lmin = pl[:, 0].max(), pl[:, 0].min()
    for (x0, y0, x1, y1) in eye_boxes:
        sub = cur[y0:y1, x0:x1]
        Ls = np.where(sub >= 0, pl[np.clip(sub, 0, None), 0], 50)
        protect[y0:y1, x0:x1] = (Ls >= Lmax - 8) | (Ls <= Lmin + 8)
    # 고아라도 원화에 근거가 있는 픽셀(선색 = 일부러 남긴 선·점, 또는 블록의 60% 이상 같은 색)은 남긴다 → 노이즈만 지움
    sup = (_blocks(q, ss) == cur[..., None]).mean(-1)
    protect |= np.isin(cur, line_classes(pal)) | (sup >= 0.6)
    log["orphans_before"] = count_orphans(cur)
    cur, log["orphans_removed"] = remove_orphans(cur, protect)
    st["orph"] = cur
    log["rescued"] = 0
    for bx in list(eye_boxes) + ([mouth_box] if mouth_box is not None else []):
        cur, n = rescue_small(cur, q, ss, bx)
        log["rescued"] += n
    log["strokes"] = 0
    if face_box is not None:
        cur, log["strokes"] = restore_strokes(cur, canvas, q, pal, ss, face_box, skip=eye_boxes)
    log["thinned"] = 0
    if mouth_box is not None:
        cur, log["thinned"] = thin_lines(cur, pal, mouth_box)
    log["brow_traced"] = 0
    for bb in brow_boxes:                      # r1: 눈썹을 이어진 1px 선으로
        cur, n = trace_strokes(cur, canvas, q, pal, ss, bb)
        log["brow_traced"] += n
    st["key"] = cur
    if outline:
        cur, log["outline_before"], log["outline_after"] = selout(cur, pal)
    st["out"] = cur
    if final_clean:                            # r1: 의도한 1px(눈 하이라이트)만 남기고 고아 정리
        keep = np.zeros(cur.shape, bool)
        for (x0, y0, x1, y1) in eye_boxes:
            sub = cur[y0:y1, x0:x1]
            Ls = np.where(sub >= 0, pl[np.clip(sub, 0, None), 0], 0)
            keep[y0:y1, x0:x1] = Ls >= Lmax - 8
        cur, log["final_orphans_fixed"], kept = final_orphans(cur, keep)
        log["orphans_kept"] = kept
        st["clean"] = cur
    log["orphans_after"] = count_orphans(cur)
    log["colors_used"] = int(len(np.unique(cur[cur >= 0])))
    if stages is not None:
        stages.update(st)
        stages["log"] = log
    return cur, raw, log


# ================================================================== 포트레이트
def manifest_anchor(key: str):
    d = json.loads(MANIFEST.read_text(encoding="utf-8"))
    a = d[f"por_{key}"]["anchors"]
    e, m = a["eye_box"], a["mouth_box"]
    return (e[0] + e[2] / 2, e[1] + e[3] / 2), (m[0] + m[2] / 2, m[1] + m[3] / 2)


def mask_down(canvasM: np.ndarray, ss: int) -> np.ndarray:
    b = _blocks(canvasM, ss).mean(2)
    out = np.round(b * 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def glow_layer(rgba: np.ndarray, glow_hex: str, pad=2, a1=150, a2=60) -> np.ndarray:
    """gen_portraits.glow_layer 와 같은 규칙: 실루엣 밖 1px(a1)·2px(a2)."""
    h, w = rgba.shape[:2]
    a = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    a[pad:pad + h, pad:pad + w] = rgba[..., 3] > 0
    d8 = cv2.dilate(a, np.ones((3, 3), np.uint8))
    d84 = cv2.dilate(d8, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8))
    out = np.zeros(a.shape + (4,), np.uint8)
    g = hex2rgb(glow_hex)
    out[(d8 > 0) & (a == 0)] = g + [a1]
    out[(d84 > 0) & (d8 == 0)] = g + [a2]
    return out


def _bbox(m: np.ndarray, pad=2):
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    H, W = m.shape
    return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + 1 + pad, W), min(int(ys.max()) + 1 + pad, H))


def check_out_dir(out: Path, allow_assets: bool):
    out = out.resolve()
    game_dirs = C.GAME_DIRS
    if not allow_assets and any(str(out).lower().startswith(str(g.resolve()).lower()) for g in game_dirs):
        sys.exit(f"[거부] 게임 에셋 폴더에 쓰려면 --allow-assets: {out}")


def run_portrait(spec_path: Path, out: Path, method: str, compare: bool, allow_assets: bool):
    spec = C.load_json(spec_path, "스펙 파일")
    check_out_dir(out, allow_assets)
    src_dir = C.path(spec["src_dir"], C.ART)               # 상대 경로면 설정 art_src 기준
    key, ss = spec["key"], spec.get("ss", 8)
    S = 160
    base_src = load_rgba(src_dir / spec["base"])
    lm = spec["landmarks"]
    lm = dict(lm, eye_mid=lm.get("eye_mid") or [(lm["eye_l"][0] + lm["eye_r"][0]) / 2,
                                                  (lm["eye_l"][1] + lm["eye_r"][1]) / 2])
    tgt = dict(spec["target"])
    if tgt.get("eye_mid") == "manifest":
        tgt["eye_mid"] = manifest_anchor(key)[0]
    M = portrait_affine(lm, tgt, ss)
    size = (S * ss, S * ss)

    def canvas_of(layer):
        return warp(compose(base_src, layer, src_dir), M, size)

    base_c = canvas_of(None)
    exprs = {e: canvas_of(l) for e, l in spec.get("expressions", {}).items()}
    blink = [canvas_of(l) for l in spec.get("blink", [])]
    talk = [canvas_of(l) for l in spec.get("talk", [])]
    while blink and len(blink) < 3:
        blink.append(blink[-1])
    while talk and len(talk) < 3:
        talk.append(talk[-1])

    # ② 팔레트(고정 — 있으면 재사용)
    pal_path = out / f"palette_{key}.json"
    if spec.get("palette") and Path(spec["palette"]).exists():
        pal = np.array([hex2rgb(h) for h in json.loads(Path(spec["palette"]).read_text())["colors"]], np.uint8)
    else:
        pal = fit_palette([base_c] + list(exprs.values()), spec.get("colors", 24), spec.get("pin"))
    out.mkdir(parents=True, exist_ok=True)
    pal_path.write_text(json.dumps({"key": key, "colors": [rgb2hex(c) for c in pal]}, indent=1), encoding="utf-8")

    # 핵심 상자(1× 좌표): 눈 2개·입
    def box_at(p, hw, hh):
        x, y = map_pt(M, p)
        x, y = x / ss, y / ss
        return (int(x - hw), int(y - hh), int(x + hw + 1), int(y + hh + 1))
    eye_boxes = [box_at(lm["eye_l"], 6, 5), box_at(lm["eye_r"], 6, 5)]
    mouth_box = box_at(lm["mouth"], 7, 4)
    cb = box_at(lm["chin"], 0, 0)
    face_box = (min(eye_boxes[0][0], mouth_box[0]) - 2, min(b[1] for b in eye_boxes) - 2,
                max(eye_boxes[1][2], mouth_box[2]) + 2, max(mouth_box[3], cb[3]))
    kw = dict(eye_boxes=eye_boxes, mouth_box=mouth_box, face_box=face_box)

    stages = {}
    base, base_raw, log = process(base_c, pal, ss, method, stages=stages, **kw)
    logs = {"base": log}
    res_e, res_b, res_t = {}, [], []
    for e, c in exprs.items():
        r, _, logs[e] = process(c, pal, ss, method, **kw)
        res_e[e] = (r, c)
    for c in blink:
        res_b.append(process(c, pal, ss, method, **kw)[0])
    for c in talk:
        res_t.append(process(c, pal, ss, method, **kw)[0])

    # ⑥ 내보내기
    base_rgba = to_rgba(base, pal)
    if spec.get("mask"):
        baseM = mask_down(warp(load_rgba(src_dir / spec["mask"]), M, size), ss)
    else:
        baseM = np.zeros((S, S, 4), np.uint8)
        baseM[..., 3] = 255
    baseM[base < 0, :3] = 0

    def region(c):                             # 원화에서 실제로 달라진 곳(블록 단위) + 1px
        d = (np.abs(c - base_c).max(-1) > 0.02)
        return cv2.dilate(_blocks(d, ss).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    eye_u = np.zeros((S, S), bool)
    for r in res_b:
        eye_u |= (r != base)
    mouth_u = np.zeros((S, S), bool)
    for r in res_t:
        mouth_u |= (r != base)
    eb, mb = _bbox(eye_u), _bbox(mouth_u)
    frames, framesM = [base_rgba], [baseM]
    for k, r in enumerate(res_b + res_t):
        bx = eb if k < len(res_b) else mb
        ov = np.zeros((S, S, 4), np.uint8)
        ovM = np.zeros((S, S, 4), np.uint8)
        ovM[..., 3] = 255
        if bx:
            x0, y0, x1, y1 = bx
            ov[y0:y1, x0:x1] = to_rgba(r, pal)[y0:y1, x0:x1]
            ovM[y0:y1, x0:x1] = baseM[y0:y1, x0:x1]
        frames.append(ov)
        framesM.append(ovM)
    while len(frames) < 7:
        frames.append(np.zeros((S, S, 4), np.uint8))
        framesM.append(np.dstack([np.zeros((S, S, 3), np.uint8), np.full((S, S), 255, np.uint8)]))
    bid = f"por_{key}_base"
    save_png(out / f"{bid}.png", np.concatenate(frames, 1))
    save_png(out / f"{bid}_M.png", np.concatenate(framesM, 1))
    files = [f"{bid}.png", f"{bid}_M.png"]
    if spec.get("glow"):
        save_png(out / f"{bid}_glow.png", glow_layer(base_rgba, spec["glow"]))
        files.append(f"{bid}_glow.png")
    expr_files = {}
    full = {}
    for e, (r, c) in res_e.items():
        diff = (r != base) & region(c)
        ov = np.zeros((S, S, 4), np.uint8)
        ov[diff] = to_rgba(r, pal)[diff]
        save_png(out / f"por_{key}_{e}.png", ov)
        if spec.get("glow"):
            ovM = np.zeros((S, S, 4), np.uint8)
            ovM[..., 3] = 255
            ovM[diff] = baseM[diff]
            save_png(out / f"por_{key}_{e}_M.png", ovM)
        expr_files[e] = f"por_{key}_{e}.png"
        files.append(expr_files[e])
        full[e] = base_rgba.copy()
        full[e][diff] = ov[diff]
    xywh = (lambda b: [b[0], b[1], b[2] - b[0], b[3] - b[1]] if b else None)
    info = {
        "key": key, "size": [S, S], "ppu": 32, "pivot": [0.5, 0.5], "filter": "Point",
        "base": {"file": f"{bid}.png", "mask": f"{bid}_M.png",
                 "frames": {"0": "베이스", "1-3": "깜빡임(눈 상자)", "4-6": "입(입 상자)"}},
        "expressions": expr_files, "anchors": {"eye_box": xywh(eb), "mouth_box": xywh(mb)},
        "palette": [rgb2hex(c) for c in pal], "method": method,
        "transform": {"landmarks": lm, "target": tgt, "affine_ss": M.tolist(), "ss": ss},
        "source": {"dir": str(src_dir), "base": spec["base"]}, "log": logs, "files": files,
    }
    (out / f"por_{key}.info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=_jd),
                                              encoding="utf-8")
    print(f"[{key}] {method} colors={log['colors_used']} log={log}")
    if compare:
        previews_portrait(out, key, spec, base_c, exprs, pal, ss, stages, base_rgba, full, res_e, method,
                          eye_boxes, mouth_box)
    return info



# ================================================================== 포트레이트 r1 (AI 원화 전체 그림 + 편집본)
def _box_mask(boxes, S=160, grow=0):
    m = np.zeros((S, S), bool)
    for b in boxes:
        x0, y0, x1, y1 = b
        m[max(y0 - grow, 0):min(y1 + grow, S), max(x0 - grow, 0):min(x1 + grow, S)] = True
    return m


def auto_mask(idx: np.ndarray, pal: np.ndarray, eye_boxes, face_box, emit=None, metal_on=True) -> np.ndarray:
    """_M 자동 생성(r1, AI 원화에는 마스크가 없다): R = 홍채(발광 인물 눈 Glow 255) + 그늘 쪽 실루엣 림(150),
    G = 금속(채도 낮은 회색 L>=40, 얼굴 밖 — 버클·스프링 끈), B = 그늘 쪽 실루엣 림. A=255."""
    S = idx.shape[0]
    M = np.zeros((S, S, 4), np.uint8)
    M[..., 3] = 255
    pl = _lab(pal / 255.0)
    ci = np.clip(idx, 0, None)
    L = np.where(idx >= 0, pl[ci, 0], 0)
    C = np.where(idx >= 0, np.hypot(pl[ci, 1], pl[ci, 2]), 0)
    iris = np.zeros_like(idx, bool)
    for (x0, y0, x1, y1) in eye_boxes:
        iris[y0:y1, x0:x1] = True
    iris &= (C > 22) & (L > 28) & (L < 78)
    face = _box_mask([face_box])
    metal = (idx >= 0) & (C < 8) & (L >= 40) & ~face & metal_on    # 회백·회색 몸 캐릭터(회색 마스코트·금속 소품 등)은 몸 전체가 회색 → 끈다
    tr_r = (_nb(idx, 0, 1, fill=0) == -1) | (_nb(idx, 1, 1, fill=0) == -1)
    rim = (idx >= 0) & tr_r
    if emit is not None and len(emit):                  # 발광 인물: 발광색(회색 발광 인물 Glow 눈 등)은 얼굴 박스 안에서 R=255
        iris |= np.isin(idx, list(emit)) & face
    M[iris, 0] = 255
    M[rim & ~iris, 0] = 150
    M[metal, 1] = 229
    M[rim, 2] = 255
    return M


def skin_shading(base, pal, lmk, face_box, feat, dab=28.0):
    from scipy import ndimage
    pl = _lab(pal / 255.0)
    cx = int(round(lmk["eye_l"][0]))
    cy = int(round((lmk["eye_l"][1] + lmk["mouth"][1]) / 2))
    for dy in range(0, 14):
        win = base[cy + dy - 2:cy + dy + 3, cx - 2:cx + 3]
        v, c = np.unique(win[win >= 0], return_counts=True)
        if len(c) and c.max() >= 15:
            cy += dy
            break
    skin0 = int(v[c.argmax()])
    L0, a0, b0 = pl[skin0]
    ok = (np.hypot(pl[:, 1] - a0, pl[:, 2] - b0) < dab) & (pl[:, 0] > L0 - 40) & (pl[:, 0] < L0 + 12)
    ok[line_classes(pal)] = False
    skin_cols = np.nonzero(ok)[0]
    m = np.isin(base, skin_cols) & _box_mask([face_box]) & ~feat
    lab, _ = ndimage.label(m)
    for dy in range(0, 14):                     # r3: 큰 눈이면 뺨 점이 눈 상자 안 → 아래로 내려 첫 피부 칸
        if cy + dy < lab.shape[0] and lab[cy + dy, cx] != 0:
            cy += dy
            break
    if lab[cy, cx] == 0:
        return {"skin_levels": 0}
    # r2: 뺨 점과 이어진 덩어리만 재면 머리 가닥·선에 끊긴 먼 뺨·턱 그늘이 빠진다 → 얼굴 상자 안 피부색 덩어리(≥20px) 전부
    sizes = np.bincount(lab.ravel())
    sk = np.isin(lab, np.nonzero(sizes >= 20)[0][1:]) | (lab == lab[cy, cx])
    v, c = np.unique(base[sk], return_counts=True)
    main = v[c >= 0.03 * c.sum()]
    light = v[c.argmax()]
    Ll = pl[light, 0]
    shade_cols = [k for k in main if pl[k, 0] <= Ll - 8]
    sh = np.isin(base, shade_cols) & sk
    # v2.1 '빛' 단: 기본색보다 밝은 피부색(L+3 이상)이 얼굴 안에 2px 이상(이마·콧등 하이라이트) → 1단으로 센다
    hi = [k for k in v if pl[k, 0] >= Ll + 3 and k not in main and c[list(v).index(k)] >= 2]
    hi_px = int(np.isin(base, hi).__and__(sk).sum()) if hi else 0
    sy, sx = np.nonzero(sh)
    ky, kx = np.nonzero(sk)
    # G10: 뺨 띠(눈 높이~입 높이)의 그늘만 — 턱 아래·목 그늘(3/4 얼굴에서는 목이 얼굴 중심 왼쪽)은 빛 방향과 무관
    y0b, y1b = int(min(lmk["eye_l"][1], lmk["eye_r"][1])) - 1, int(lmk["mouth"][1]) + 2
    band = (sy >= y0b) & (sy <= y1b)
    cheek_cx, cheek_px, cheek_fb = (round(float(sx[band].mean()), 1), int(band.sum()), False) if band.any() else (None, 0, False)
    if cheek_cx is None:
        # r3 큰 눈: 눈 상자가 뺨 띠 대부분을 덮어 띠 안 그늘이 3% 미만 색으로만 남는다 → 띠 안 피부 그늘색(L ≤ 기본-8) 전부로 잰다
        any_sh = [k for k in v if pl[k, 0] <= Ll - 8]
        by, bx_ = np.nonzero(np.isin(base, any_sh) & sk)
        bb = (by >= y0b) & (by <= y1b)
        if bb.sum() >= 5:
            cheek_cx, cheek_px, cheek_fb = round(float(bx_[bb].mean()), 1), int(bb.sum()), True
    return {"shade_cx": round(float(sx.mean()), 1) if len(sx) else None, "skin_cx": round(float(kx.mean()), 1) if len(kx) else None,
            "shade_cx_cheek": cheek_cx, "shade_px_cheek": cheek_px, "shade_cheek_minor_colors": cheek_fb,
            "skin_px": int(sk.sum()), "skin_levels": int(len(main)) + (1 if hi else 0), "highlight_px": hi_px,
            "L_light": round(float(Ll), 1),
            "L_diff_light_shade": round(float(Ll - max(pl[k, 0] for k in shade_cols)), 1) if shade_cols else 0,
            "shade_ratio": round(float(sh.sum() / max(sk.sum(), 1)), 3),
            "levels_L": [round(float(pl[k, 0]), 1) for k in sorted(main, key=lambda k: -pl[k, 0])]}


def measure_v2(base, pal, overlays, lmk, face_box, eye_boxes, brow_boxes, mouth_box, drift, kept, blink_res):
    """판정 기준 v2(references/checks.md 1절) 중 계산 가능한 항목."""
    S = base.shape[0]
    pl = _lab(pal / 255.0)
    r = {}
    op = base >= 0
    r["canvas"] = {"size": list(base.shape), "alpha_values": [0, 255]}
    r["face"] = {"face_w": round(lmk["face_r"][0] - lmk["face_l"][0], 1), "eye_y": round(lmk["eye_mid"][1], 1),
                 "head_h": None}
    cols = range(int(lmk["face_l"][0]), int(lmk["face_r"][0]) + 1)
    tops = [int(np.nonzero(op[:, x])[0].min()) for x in cols if op[:, x].any()]
    if tops:
        r["face"]["head_h"] = round(lmk["chin"][1] - min(tops), 1)
    r["colors"] = {"base": int(len(np.unique(base[op]))), "palette": int(len(pal)), "overlay_outside_palette": 0}
    # 외곽선
    tr = {d: (_nb(base, *d, fill=0) == -1) for d in N4}
    edge = op & np.any(np.stack(list(tr.values())), 0)
    lit = edge & (tr[(-1, 0)] | tr[(0, -1)]) & ~(tr[(1, 0)] | tr[(0, 1)])
    lc = set(line_classes(pal).tolist())
    darker = shade_ok = n_shade = 0
    ys, xs = np.nonzero(edge)
    for y, x in zip(ys, xs):
        v = [base[yy, xx] for yy in range(max(y - 2, 0), min(y + 3, S)) for xx in range(max(x - 2, 0), min(x + 3, S))
             if base[yy, xx] >= 0 and not edge[yy, xx]]
        if not v:
            darker += 1
            continue
        vals, c = np.unique(v, return_counts=True)
        inn = vals[c.argmax()]
        d = pl[inn, 0] - pl[base[y, x], 0]
        darker += bool(d >= 3 or base[y, x] in lc)
        if not lit[y, x]:
            n_shade += 1
            shade_ok += bool(d >= 12 or base[y, x] in lc or pl[base[y, x], 0] <= pl[:, 0].min() + 6)
    r["outline"] = {"edge_px": int(len(ys)), "closed_ratio": round(darker / max(len(ys), 1), 3),
                    "shade_side_dark_ratio": round(shade_ok / max(n_shade, 1), 3)}
    fm = _box_mask([face_box])
    orph = (same8(base) == 0) & op
    r["orphans"] = {"total": int(orph.sum()), "in_face_box": int((orph & fm).sum()), "kept_intended": kept}
    # mixel: 입·코 영역의 선색 2×2 덩어리
    nose = (mouth_box[0], max((eye_boxes[0][3] + mouth_box[1]) // 2 - 3, 0), mouth_box[2], mouth_box[1])
    mix = 0
    for (x0, y0, x1, y1) in (mouth_box, nose):
        sub = base[y0:y1, x0:x1]
        isl = np.isin(sub, list(lc))
        mix += int((isl[:-1, :-1] & isl[1:, :-1] & isl[:-1, 1:] & isl[1:, 1:]).sum())
    r["mixel_2x2_line_blocks"] = mix
    # 얼굴 명암(뺨 점에서 피부색 영역을 4방향으로 채워 잰다 — 머리카락·선·눈·입 제외)
    feat = _box_mask(list(eye_boxes) + list(brow_boxes) + [mouth_box])
    r["face_shading"] = skin_shading(base, pal, lmk, face_box, feat)
    # 표정
    parts = {"eyes": _box_mask(eye_boxes), "brows": _box_mask(brow_boxes), "mouth": _box_mask([mouth_box])}
    ex = {}
    for e, (ov_m, zone) in overlays.items():
        ex[e] = {"px": int(ov_m.sum()), "parts": [p for p, m in parts.items() if (ov_m & m).sum() >= 3],
                 "outside_face_box": int((ov_m & ~zone).sum()), "edit_alignment": drift.get(e)}
    r["expressions"] = ex
    if blink_res is not None:
        w = []
        for (x0, y0, x1, y1) in eye_boxes:
            d = blink_res[y0:y1, x0:x1] != base[y0:y1, x0:x1]
            xs_ = np.nonzero(d.any(0))[0]
            w.append(int(xs_.max() - xs_.min() + 1) if len(xs_) else 0)
        r["eye_width_near_far"] = w
    return r


# ================================================================== r2 보정(→ v2.1)
def snap_hex(pal: np.ndarray, h: str) -> int:
    pl = _lab(pal / 255.0)
    c = _lab(np.array(hex2rgb(h), np.float32)[None] / 255.0)[0]
    return int(np.sqrt(((pl - c) ** 2).sum(-1)).argmin())


def skin_family(base, pal, lmk, dab=28.0):
    """뺨 점의 피부색과 색조가 가까운 팔레트 색(선색 제외) — skin_shading 과 같은 규칙."""
    pl = _lab(pal / 255.0)
    cx = int(round(lmk["eye_l"][0]))
    cy = int(round((lmk["eye_l"][1] + lmk["mouth"][1]) / 2))
    for dy in range(0, 14):                     # r3: 큰 눈이면 뺨 점이 눈에 걸린다 → 고른 피부(5×5 최다색 ≥15칸)까지 내려간다
        win = base[cy + dy - 2:cy + dy + 3, cx - 2:cx + 3]
        v, c = np.unique(win[win >= 0], return_counts=True)
        if len(c) and c.max() >= 15:
            break
    skin0 = int(v[c.argmax()])
    L0, a0, b0 = pl[skin0]
    ok = (np.hypot(pl[:, 1] - a0, pl[:, 2] - b0) < dab) & (pl[:, 0] > L0 - 40) & (pl[:, 0] < L0 + 12)
    ok[line_classes(pal)] = False
    return skin0, np.nonzero(ok)[0]


def merge_strands(idx, pal, hair_cols, skip, dL=12.0, short=6):
    """(아이 인물 예): 머리 덩어리 안의 1px 가닥선을 이웃 덩어리 색으로 합친다.
    ① 폭 1px: 마주 보는 이웃 한 쌍(가로·세로·대각)이 같은 머리색이고 자기보다 L dL 이상 밝음 → 그 색.
    ② 짧은 줄: 이웃이 모두 머리색인 어두운 덩어리(8연결) 길이 < short → 이웃 최다 머리색.
    실루엣 가장자리(투명과 4이웃)·skip(눈·눈썹·입 영역)은 건드리지 않는다 → 외곽선·덩어리 경계선(양쪽 색이 다름)은 남는다."""
    from scipy import ndimage
    pl = _lab(pal / 255.0)
    H, W = idx.shape
    hair = np.isin(idx, list(hair_cols))
    op = idx >= 0
    touch_t = np.zeros_like(op)
    for d in N4:
        touch_t |= _nb(idx, *d, fill=-1) == -1
    L = np.where(op, pl[np.clip(idx, 0, None), 0], 100)
    out = idx.copy()
    n1 = 0
    cand = op & ~touch_t & ~skip
    pairs = [((0, -1), (0, 1)), ((-1, 0), (1, 0)), ((-1, -1), (1, 1)), ((-1, 1), (1, -1))]
    for (a, b) in pairs:
        na, nb_ = _nb(idx, *a), _nb(idx, *b)
        ok = cand & (na == nb_) & (na >= 0) & np.isin(na, list(hair_cols)) & (out == idx)
        La = np.where(na >= 0, pl[np.clip(na, 0, None), 0], 0)
        ok &= (La - L) >= dL
        out[ok] = na[ok]
        n1 += int(ok.sum())
    # ② 짧은 어두운 줄
    dark = op & ~touch_t & ~skip & ~hair & (out == idx)
    nbh = np.zeros_like(op)
    for d in N8:
        nbh |= np.isin(_nb(out, *d), list(hair_cols))
    lab, n = ndimage.label(dark & nbh, np.ones((3, 3)))
    n2 = 0
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() >= short:
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~comp
        rv = out[ring]
        if not len(rv) or not np.isin(rv, list(hair_cols)).all():
            continue
        Lr = pl[rv, 0].mean()
        if Lr - L[comp].mean() < dL:
            continue
        v, c = np.unique(rv, return_counts=True)
        out[comp] = v[c.argmax()]
        n2 += int(comp.sum())
    return out, {"strand_px": n1, "short_px": n2}


def soften_body_lines(idx, pal, skin_cols, face_box, skip):
    """(아이 인물 예): 얼굴 박스 밖의 피부 위 내부선(목 근육·쇄골)을 최암선 대신 한 단 밝은 그늘색으로.
    대상 = 선색 픽셀, 투명과 닿지 않음, 8이웃 중 피부색 ≥3, 얼굴 박스·skip 밖."""
    pl = _lab(pal / 255.0)
    lc = line_classes(pal)
    op = idx >= 0
    touch_t = np.zeros_like(op)
    for d in N4:
        touch_t |= _nb(idx, *d, fill=-1) == -1
    nsk = sum((np.isin(_nb(idx, *d), list(skin_cols))).astype(int) for d in N8)
    m = np.isin(idx, lc) & ~touch_t & (nsk >= 3) & ~_box_mask([face_box]) & ~skip
    if not m.any():
        return idx, 0
    sk = np.array(sorted(skin_cols, key=lambda k: pl[k, 0]))
    Lline = float(np.median(pl[idx[m], 0]))
    Lsh = float(pl[sk[0], 0])                           # 가장 어두운 피부 그늘
    # 선과 피부 그늘 사이(한 단 밝음): 피부 색조와 가까운 색 중 L 이 그 사이인 가장 어두운 색, 없으면 피부 그늘
    a0, b0 = pl[sk, 1].mean(), pl[sk, 2].mean()
    mid = [k for k in range(len(pal)) if Lline + 8 <= pl[k, 0] <= Lsh - 4 and np.hypot(pl[k, 1] - a0, pl[k, 2] - b0) < 40]
    to = min(mid, key=lambda k: pl[k, 0]) if mid else int(sk[0])
    out = idx.copy()
    out[m] = to
    return out, int(m.sum())


def apply_touchup(frames: list, base_pre: np.ndarray, pal, ops, names=None):
    """손 보정(160 좌표). op = {"px": [[x,y],…] | "box": [x0,y0,x1,y1], "from": [hex…](box 안 이 색만), "to": hex,
    "frames": "unchanged"(기본: 베이스와 같은 칸만 — 표정이 바꾼 칸은 그대로) | "all" | ["smirk", …](그 프레임만, 모든 칸)}.
    b6: op = {"copy_base": [x0,y0,x1,y1], "frames": [...]} 는 그 프레임의 상자 칸을 베이스 칸으로 바꾼다.
    반환 고친 칸 수(베이스 기준, 프레임 지정 op 는 그 프레임 기준)."""
    n = 0
    for op in ops:
        if "copy_base" in op:                          # b6: {"copy_base": [x0,y0,x1,y1], "frames": [...]} — 그 프레임의 상자 칸 = 지금 베이스(표정 눈 한쪽을 neutral 눈으로 등)
            x0, y0, x1, y1 = op["copy_base"]
            only = op.get("frames")
            if not isinstance(only, list) or names is None or not set(only) <= set(names):
                raise SystemExit(f"touchup copy_base frames {only}: 프레임 이름 목록이 필요(있는 것 {names})")
            for i, r in enumerate(frames):
                if names[i] in only:
                    w = r[y0:y1, x0:x1] != frames[0][y0:y1, x0:x1]
                    n += int(w.sum())
                    r[y0:y1, x0:x1] = frames[0][y0:y1, x0:x1]
            continue
        to = -1 if op["to"] in ("transparent", None) else snap_hex(pal, op["to"])   # b6: "transparent" = 칸 지움(바깥으로 삐져나온 머리 조각)
        m = np.zeros(base_pre.shape, bool)
        if "px" in op:
            for x, y in op["px"]:
                m[y, x] = True
        if "box" in op:
            x0, y0, x1, y1 = op["box"]
            m[y0:y1, x0:x1] = True
        snap = frames[0].copy()                        # 이 op 직전의 베이스 — 칸마다 '베이스와 같은 곳'만 고친다
        only = op.get("frames") if isinstance(op.get("frames"), list) else None
        if only is not None and (names is None or not set(only) <= set(names)):
            raise SystemExit(f"touchup frames {only}: 모르는 프레임 이름(있는 것 {names})")
        for i, r in enumerate(frames):
            if only is not None and names[i] not in only:
                continue
            mm = m.copy()
            if "from" in op:                         # 팔레트에 실제로 있는 색(ΔE<6)만 — 없는 색이 엉뚱한 색에 붙지 않게
                pl_ = _lab(pal / 255.0)
                fr = []
                for h in op["from"]:
                    c_ = _lab(np.array(hex2rgb(h), np.float32)[None] / 255.0)[0]
                    d_ = np.sqrt(((pl_ - c_) ** 2).sum(-1))
                    if d_.min() < 6:
                        fr.append(int(d_.argmin()))
                mm &= np.isin(r, fr)
            if op.get("frames", "unchanged") == "unchanged":
                mm &= r == snap
            if to >= 0 and "px" not in op:           # b6: px 로 찍은 칸은 투명 칸도 칠한다(외곽선 구멍 메우기)
                mm &= r >= 0
            mm &= r != to
            r[mm] = to
            n += int(mm.sum()) if (i == 0 or only is not None) else 0
    return n


def edge_margin(alpha_or_idx: np.ndarray, hair_mask: np.ndarray | None = None):
    op = alpha_or_idx >= 0 if alpha_or_idx.dtype.kind == "i" else alpha_or_idx > 0.5
    ys, xs = np.nonzero(op)
    S = op.shape[0]
    if not len(ys):
        return None
    m = {"top": int(ys.min()), "left": int(xs.min()), "right": int(S - 1 - xs.max()), "bottom": int(S - 1 - ys.max())}
    # 좌우 여백은 아래 20행(1080p 3배 표시에서 대화창 뒤로 가는 흉상 절단부 = 어깨)을 빼고 잰다
    ys2, xs2 = np.nonzero(op[:S - 20])
    m["left_above_bust"] = int(xs2.min()) if len(xs2) else S
    m["right_above_bust"] = int(S - 1 - xs2.max()) if len(xs2) else S
    m["pass"] = m["top"] >= 3 and m["left_above_bust"] >= 2 and m["right_above_bust"] >= 2
    # v2.2: 140행 위(머리·얼굴·목) 위 ≥3 · 좌 ≥2 · 우 ≥3(대화창이 오른쪽 2.7 원본 px 를 덮는다).
    # 140행 아래는 몸통만 닿아도 된다 — 머리카락이 닿으면 불통과(hair_mask 가 있을 때)
    ys3, xs3 = np.nonzero(op[:140])
    m["left_above140"] = int(xs3.min()) if len(xs3) else S
    m["right_above140"] = int(S - 1 - xs3.max()) if len(xs3) else S
    hair_touch = 0
    if hair_mask is not None:
        hm = hair_mask & op
        hair_touch = int(hm[140:, 0].sum() + hm[140:, S - 1].sum())
    m["hair_touch_below140"] = hair_touch
    # 아래 가장자리는 재지 않는다. 머리는 맨 아래 8행만 좌우 끝에 닿아도 된다.
    ht8 = int((hair_mask & op)[140:S - 8, 0].sum() + (hair_mask & op)[140:S - 8, S - 1].sum()) if hair_mask is not None else 0
    m["hair_touch_above_bottom8"] = ht8
    m["pass_v28"] = m["top"] >= 3 and m["left_above140"] >= 2 and m["right_above140"] >= 2 and ht8 == 0
    m["pass_v22"] = m["top"] >= 3 and m["left_above140"] >= 2 and m["right_above140"] >= 3 and hair_touch == 0         and m["bottom"] == 0                            # 흉상은 캔버스 아래(159행)에 닿는다( '캔버스 바닥에 닿는다')
    return m


# ------------------------------------------------------------------ v2.9 검사 — idx·pal 만 쓰므로 반영본 PNG 감사에도 같은 함수
def _L(pal: np.ndarray) -> np.ndarray:
    return _lab(np.asarray(pal, np.float32) / 255.0)[:, 0]


def v29_hair_on_costume(idx: np.ndarray, pal, hair_ids, y0: int, max_px: int = 80, keep=None, min_core: int = 1,
                        head_frac: float = 0.7) -> dict:
    """HAIR_ON_COSTUME: 옷 영역(y0 행 아래) 안에서 머리 덩어리와 닿지 않은(8-연결) 머리 램프 색 덩어리 = 0.
    머리 덩어리 = y0 행 위에 칸이 있는 머리색 연결 덩어리(어깨로 내려온 머리 포함). max_px 보다 큰 덩어리는 옷 면(머리와 비슷한 짙은 옷)으로 보고 뺀다.
    keep(160 bool): 의도한 옷 무늬 칸. 선(1~2px 폭 — 머리·옷이 같이 쓰는 외곽선 색)은 빼고, 3×3 칸이 min_core 개 이상 들어가는 '면' 덩어리만 센다.
    머리 램프 색 = 사양 머리색 ΔE<20 이면서 그 색 칸의 head_frac 이상이 y0 위(머리)에 있는 색 — 옷이 같은 계열 색을 주로 쓰는 인물
    (남자 인물 코트 그늘·여자 인물 블라우스 파랑)은 덩어리의 최빈색이 옷 쪽 색이라 빠진다."""
    from scipy import ndimage
    hm = np.isin(idx, sorted(int(h) for h in hair_ids)) & (idx >= 0)
    lb, n = ndimage.label(hm, np.ones((3, 3)))
    bad = []
    for i in range(1, n + 1):
        c = lb == i
        ys, xs = np.nonzero(c)
        if ys.min() < y0 or len(ys) > max_px:
            continue
        if keep is not None and (c & keep).sum() == len(ys):
            continue
        if int(ndimage.binary_erosion(c, np.ones((3, 3))).sum()) < min_core:
            continue
        mc = int(np.bincount(idx[c]).argmax())
        if float((idx[:y0] == mc).sum()) / max(int((idx == mc).sum()), 1) < head_frac:
            continue
        bad.append({"px": int(len(ys)), "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "color": rgb2hex(pal[mc])})
    return {"rule": "v2.9 옷 영역 안 머리와 닿지 않은 머리색 덩어리 0", "y0": int(y0), "blobs": bad, "pass": not bad}


def v29_bars(idx: np.ndarray, pal, box, skin_ids=(), dark_L: float = 45.0, min_cols: int = 6, straight: float = 0.6,
             exact2: bool = False) -> dict:
    """감은 눈·다문 입 2px 막대 금지. 막대 = 상자 안 어두운(L ≤ dark_L, 피부 아님) 칸이 세로로 정확히 2칸(위·아래는 어둡지 않음)이고
    같은 행(곧은 막대)으로 가로 min_cols 열 이상 이어지며, 그 길이가 그 선의 가로 폭의 straight 이상인 것.
    (휘어진 호는 2칸 두께라도 행이 바뀌므로 막대가 아니다 — 회색 발광 인물 silent 가 곧은 2px 막대.) exact2 는 호환용(항상 2칸)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = idx.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    L = _L(pal)
    dk = np.zeros(idx.shape, bool)
    v = idx >= 0
    dk[v] = L[idx[v]] <= dark_L
    if len(skin_ids):
        dk &= ~np.isin(idx, sorted(int(s) for s in skin_ids))
    skin_set = {int(s) for s in skin_ids}
    tops = []                                          # 열마다 '정확히 2칸 두께' 구간의 위 행들(위·아래 칸 모두 피부 — 벌린 입 속 띠·속눈썹 아래 흰자 제외)
    for x in range(x0, x1):
        t_ = set()
        y = y0
        while y < y1:
            if dk[y, x]:
                s = y
                while y < H and dk[y, x]:
                    y += 1
                if y - s == 2 and not (s - 1 >= 0 and dk[s - 1, x]):
                    up_, dn_ = (idx[s - 1, x] if s >= 1 else -1), (idx[y, x] if y < H else -1)
                    if not len(skin_ids) or (up_ in skin_set and dn_ in skin_set):
                        t_.add(s)
            else:
                y += 1
        tops.append(t_)
    best, at, row = 0, None, None
    for i in range(len(tops)):
        for r in tops[i]:
            j = i
            while j < len(tops) and r in tops[j]:
                j += 1
            if j - i > best:
                best, at, row = j - i, x0 + i, r
    span = 0
    if at is not None:                                 # 그 막대가 속한 어두운 선의 가로 폭(8-연결 덩어리)
        from scipy import ndimage
        sub = dk[y0:y1, x0:x1]
        lb, _ = ndimage.label(sub, np.ones((3, 3)))
        c = lb == lb[row - y0, at - x0]
        xs = np.nonzero(c.any(0))[0]
        span = int(xs.max() - xs.min() + 1)
    bar = best >= min_cols and best >= straight * max(span, 1)
    return {"bar_cols": int(best), "line_w": span, "at": [at, row] if at is not None else None, "pass": not bar}


def v29_mouth_black(idx: np.ndarray, pal, box, skin_ids, L_max: float = 15.0, grow: int = 2) -> dict:
    """벌린 입 안 순검정 금지: 입 상자(grow) 안 L ≤ L_max 칸 중 (1) 피부와 4-이웃하지 않고(선 1px 는 피부에 닿는다)
    (2) 같은 행 좌우·같은 열 위아래에 모두 피부가 있는(= 입 안에 둘러싸인) 칸 0. 턱선·머리 가장자리는 (2)에서 빠진다."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = idx.shape
    X0, Y0, X1, Y1 = max(x0 - grow, 0), max(y0 - grow, 0), min(x1 + grow, W), min(y1 + grow, H)
    L = _L(pal)
    dk = np.zeros(idx.shape, bool)
    v = idx >= 0
    dk[v] = L[idx[v]] <= L_max
    sk = np.isin(idx, sorted(int(s) for s in skin_ids)) if len(skin_ids) else np.zeros(idx.shape, bool)
    adj = np.zeros(idx.shape, bool)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        adj |= np.roll(sk, (dy, dx), (0, 1))
    w = np.zeros(idx.shape, bool)
    for y, x in zip(*np.nonzero(dk[Y0:Y1, X0:X1] & ~adj[Y0:Y1, X0:X1])):
        y, x = y + Y0, x + X0
        if sk[y, X0:x].any() and sk[y, x + 1:X1].any() and sk[Y0:y, x].any() and sk[y + 1:Y1, x].any():
            w[y, x] = True
    return {"black_px": int(w.sum()), "samples": [[int(x), int(y)] for y, x in zip(*np.nonzero(w))][:6], "pass": not w.any()}


def v29_frames(names, frames, pal, eye_boxes, mouth_box, skin_ids, open_flags=None, closed_mouth=None) -> dict:
    """v2.9 감은 눈·입 선(LINE1PX)·입 안 색(MOUTH_BLACK) 칸별.
    open_flags[n] = [눈마다 뜸?] — 감은 눈만 막대 검사(None 이면 모든 눈 상자). 입 막대는 모든 칸(정확히 2칸 두께만 — 벌린 입 속은 3칸 이상)."""
    line, black = {}, {}
    Lab_ = _lab(np.asarray(pal, np.float32) / 255.0)
    sk_ = [int(s) for s in skin_ids]
    if sk_ and float(np.median(np.hypot(Lab_[sk_, 1], Lab_[sk_, 2]))) >= 10:   # 피부에 섞인 흰색(이·흰자, L≥88·C<10)은 막대 위아래 '피부'로 보지 않는다(회색 발광 인물처럼 무채 피부는 그대로)
        sk_ = [s for s in sk_ if not (Lab_[s, 0] >= 88 and np.hypot(Lab_[s, 1], Lab_[s, 2]) < 10)]
    for n, r in zip(names, frames):
        eb = []
        for k, b in enumerate(eye_boxes):
            if open_flags is not None and n in open_flags and k < len(open_flags[n]) and open_flags[n][k]:
                continue
            q = v29_bars(r, pal, b, sk_)
            if not q["pass"]:
                eb.append({"eye": k, **q})
        mq = v29_bars(r, pal, mouth_box, sk_)
        line[n] = {"eye_bars": eb, "mouth_bar": [mq["bar_cols"], mq["line_w"]], "mouth_at": mq["at"], "pass": not eb and mq["pass"]}
        black[n] = v29_mouth_black(r, pal, mouth_box, skin_ids)
    return {"LINE1PX": {"rule": "v2.9 감은 눈 호·다문 입 선 1px(곧은 2px 막대: 같은 행 ≥6열·선 폭의 60% 이상 = 0)", "frames": {n: v for n, v in line.items() if not v["pass"]},
                        "failed_frames": [n for n, v in line.items() if not v["pass"]], "pass": all(v["pass"] for v in line.values())},
            "MOUTH_BLACK": {"rule": "v2.9 벌린 입 안 L ≤15 금지", "frames": {n: v for n, v in black.items() if not v["pass"]},
                            "failed_frames": [n for n, v in black.items() if not v["pass"]], "pass": all(v["pass"] for v in black.values())}}


def pair_distinct48(fulls: dict, thr=24, bg=(118, 118, 124), skip=("redface",), mode="BILINEAR") -> dict:
    """J4: 같은 인물의 표정 쌍마다 48² 축소 뒤 |Δ|(채널 최대) ≥ thr 인 픽셀 수.
    축소는 BILINEAR(r1 에서 BOX·LANCZOS 보다 값이 작게 나와 더 엄격). redface 는 홍조층(neutral 위 덧칠)이라 뺀다."""
    sm = {}
    for e, f in fulls.items():
        if e in skip:
            continue
        rgb = _on_bg(f, bg)
        sm[e] = np.asarray(Image.fromarray(rgb).resize((48, 48), getattr(Image, mode))).astype(int)
    ks = list(sm)
    res = {}
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            res[f"{ks[i]}-{ks[j]}"] = int((np.abs(sm[ks[i]] - sm[ks[j]]).max(-1) >= thr).sum())
    return res


def shoulder_cut(op: np.ndarray, sr: dict) -> tuple[np.ndarray, dict]:
    """b5(v2.8) 일자 판 어깨 → 둥근 어깨. 머리 기둥(맨 위 행이 shoulder_y 보다 위인 열) 바깥 열만 깎는다.
    목–어깨 사선: 기둥 옆에서 바깥 12px 앞까지 diag(≥4)px 내림, 바깥 12px: 원호로 edge_y(맨 아래 8행만 캔버스 끝에 닿음)까지.
    반환 (지울 칸 마스크, 기록)."""
    S = op.shape[0]
    top = np.array([int(np.argmax(op[:, x])) if op[:, x].any() else S for x in range(S)])
    y0 = int(sr.get("shoulder_y", np.median(top[:8])))
    head = np.nonzero(top < y0 - 1)[0]
    xl, xr = int(head.min()), int(head.max())
    diag, edge_y, outer = int(sr.get("diag", 5)), int(sr.get("edge_y", S - 8)), int(sr.get("outer", 12))
    cut = np.zeros_like(op)
    prof = {}
    for side, cols in (("L", range(xl - 1, -1, -1)), ("R", range(xr + 1, S))):
        cols = list(cols)
        T = len(cols)
        mid = max(T - outer, 1)
        for t, x in enumerate(cols):
            if t < mid:
                y = y0 + diag * t / mid
            else:
                u = min((t - mid + 1) / outer, 1.0)
                y = y0 + diag + (edge_y - y0 - diag) * (1 - np.sqrt(max(1 - u * u, 0)))
            y = int(round(y))
            cut[:y, x] = True
            prof[f"{side}{x}"] = y
    cut &= op
    rows_touch = sorted({int(y) for y in np.nonzero((op & ~cut)[:, 0] | (op & ~cut)[:, S - 1])[0]})
    return cut, {"head_cols": [xl, xr], "shoulder_y": y0, "diag": diag, "edge_y": edge_y, "outer": outer,
                 "cut_px": int(cut.sum()), "edge_touch_rows": [rows_touch[0], rows_touch[-1]] if rows_touch else None,
                 "outer12_drop": [prof.get("L0", 0) - prof.get(f"L{outer}", 0), prof.get(f"R{S - 1}", 0) - prof.get(f"R{S - 1 - outer}", 0)]}


def fit_frame(src_alpha_img, lm, tgt, ss_probe=2):
    """J9: 인물별 얼굴 중심 x(target.face_cx)와 얼굴 폭(face_w → face_w_min)으로 실루엣이 위 ≥3·좌우 ≥2
    여백을 갖는 첫 배치를 고른다. 반환 (target, 시도 기록)."""
    tried = []
    fw0 = tgt["face_w"]
    fmin = tgt.get("face_w_min", fw0)
    best = None
    combos = [(fw, dy) for fw in np.arange(fw0, fmin - 0.01, -1.0) for dy in range(0, tgt.get("eye_dy_max", 0) + 1)]
    for fw, dy in combos:
        t = dict(tgt)
        t["face_w"] = float(fw)
        t["eye_mid"] = [tgt["eye_mid"][0], tgt["eye_mid"][1] + dy]          # 눈 높이는 인물 간 ±5 안에서만 내린다
        if "face_cx" in tgt:
            s = fw / float(abs(lm["face_r"][0] - lm["face_l"][0]))
            fcx = (lm["face_l"][0] + lm["face_r"][0]) / 2
            t["eye_mid"] = [round(tgt["face_cx"] + s * (lm["eye_mid"][0] - fcx), 2), t["eye_mid"][1]]
        M = portrait_affine(lm, t, ss_probe)
        a = cv2.warpAffine(src_alpha_img, M, (160 * ss_probe, 160 * ss_probe), flags=cv2.INTER_AREA)
        a = cv2.resize(a, (160, 160), interpolation=cv2.INTER_AREA)
        m = edge_margin(a)
        tried.append({"face_w": float(fw), "eye_mid": t["eye_mid"], "margin": m})
        best = t
        ok = m and (m["pass"] if tgt.get("margin_rule") == "v21" else
                    (m["pass_v22"] and m["top"] >= 4 and m["left_above140"] >= 3 and m["right_above140"] >= 4))
        if ok:                      # v2.2 + 1px 여유(2배 탐침 알파와 8배 최종 알파가 1px 다를 수 있다 — 한 인물 top 3→2)
            return t, tried, True
    return best, tried, False


def measure_v21(base, pal, full, m2, bg_rgb, frame_tried, frame_ok, age):
    """판정 기준 v2.1 항목(references/checks.md 1절)."""
    pl = _lab(pal / 255.0)
    blab = _lab(np.asarray(bg_rgb, np.float32)[None])[0]
    de = np.sqrt(((pl - blab) ** 2).sum(-1))
    bgk = np.nonzero(de < 10)[0]
    resid = {}
    for e, f in full.items():                          # 불투명 픽셀 중 배경색 ΔE<10
        px = f[f[..., 3] > 0][:, :3]
        resid[e] = int((np.sqrt(((_lab(px / 255.0) - blab) ** 2).sum(-1)) < 10).sum()) if len(px) else 0
    r = {"bg_rgb": rgb2hex(np.round(np.asarray(bg_rgb) * 255).astype(int)), "palette_bg_colors": int(len(bgk)),
         "bg_residual_px": resid}
    r["edge_margin"] = edge_margin(base)
    r["frame_fit"] = {"ok": frame_ok, "tried": frame_tried}
    w = m2.get("eye_width_near_far") or [0, 0]
    rng = (12, 16) if age == "adult" else (14, 18)
    ratio = round(w[1] / w[0], 3) if w and w[0] else None
    r["eye"] = {"near_far": w, "far_ratio": ratio, "near_range": list(rng),
                "pass": bool(rng[0] <= w[0] <= rng[1] and ratio is not None and abs(round(ratio, 2) - 0.82) <= 0.06 + 1e-9)}
    fs = m2["face_shading"]
    r["skin"] = {"levels": fs.get("skin_levels"), "shade_ratio": fs.get("shade_ratio"),
                 "pass": bool(fs.get("skin_levels", 0) >= 3 and 0.12 <= (fs.get("shade_ratio") or 0) <= 0.40)}
    pdx = pair_distinct48(full)
    low = {k: v for k, v in sorted(pdx.items(), key=lambda kv: kv[1]) if v < 40}
    r["pairs48"] = {"min": min(pdx.values()) if pdx else None, "below_40": low, "all": pdx, "pass": not low}
    r["summary"] = {"bg": r["palette_bg_colors"] == 0 and not any(resid.values()), "margin": bool(r["edge_margin"]["pass"]),
                    "eye": r["eye"]["pass"], "skin": r["skin"]["pass"], "pairs48": r["pairs48"]["pass"]}
    return r


# ================================================================== 묶음1: 자동 검사 G1~G10 — 하나라도 실패하면 Assets 반영 금지
GRAY_BG = "#9AA0A6"
ADULT_EYE_REF = 0.28          # 기준점: 아이 인물 r2 가까운 눈 14 / 얼굴 폭 50
EXPR_JSON = C.PROMPTS / "expressions.json"


def glow_dim(base, pal, emit, eye_boxes, k):
    """회색 발광 인물 깜빡임: 눈 상자 안 발광색 픽셀을 주변 얼굴색 쪽으로 섞은 팔레트 최근접색으로(k=1 반, k=2 거의 꺼짐)."""
    r = base.copy()
    pl = _lab(pal / 255.0)
    em = np.isin(base, emit)
    box = _box_mask(eye_boxes)
    sub = base[_box_mask(eye_boxes, grow=2) & ~em & (base >= 0)]
    v, c = np.unique(sub, return_counts=True)
    bgc = int(v[c.argmax()])
    t = {1: 0.45, 2: 0.85}[k]
    for e in emit:
        tg = (1 - t) * pl[e] + t * pl[bgc]
        d = np.sqrt(((pl - tg) ** 2).sum(-1))
        d[list(emit)] = 1e9
        r[box & (base == e)] = int(d.argmin())
    return r


def _de_hex(pal, h):
    pl = _lab(pal / 255.0)
    c = _lab(np.array(hex2rgb(h), np.float32)[None] / 255.0)[0]
    return np.sqrt(((pl - c) ** 2).sum(-1))


# J14 표(얼굴 묶음 = 열, heroine·young 필수, 나머지 참고) — 가까운 눈 폭/얼굴 폭, (턱끝 y − 눈 중심 y)/얼굴 폭,
# 입~턱 중간 행 피부 폭/얼굴 폭, 가까운 눈 홍채 높이
J14_COLS = {"heroine": ("성인 여성", (0.30, 0.36), (0.78, 0.92), (None, 0.60), (9, 12)),
            "young": ("아이 형상", (0.34, 0.40), (0.55, 0.68), (0.48, 0.66), (12, 15)),
            "male": ("성인 남성", (0.24, 0.31), (0.75, 0.98), (None, 0.70), (4, 10)),      # v2.7 확정(필수, 홍채 목표 ≥5)
            "mature": ("중년 이상", (0.20, 0.27), (0.85, 1.00), (None, None), (6, 9))}
J14_REQUIRED = ("heroine", "young", "male")            # v2.7: male 열 필수


def _in_rng(v, rng):
    lo, hi = rng
    return v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)


def j14_ratio(spec, base_rgba, P, tgt, items):
    """J14 수치(160 칸). 얼굴 폭 = target.face_w(G6), 가까운 눈 폭 = 기준 그림 open_w160, 홍채 높이 = G11 base 가까운 눈.
    v2.5 앞머리 긴 인물: 앞머리가 눈을 덮으면 스펙 j14_iris_h_src = [원화 홍채 위 y, 아래 y] × (160 / 원화) 축소 비율로 대신."""
    grp = json.loads((C.PROMPTS / "face_groups.json").read_text(encoding="utf-8")).get(spec["key"])
    fw = tgt["face_w"]
    near = items["G11"]["base"]["eyes"][0] if items.get("G11") else {}
    w = spec.get("eye_near_w") or near.get("open_w160")
    eye_y = (P["eye_l"][1] + P["eye_r"][1]) / 2
    y = int(round((P["mouth"][1] + P["chin"][1]) / 2))
    skin = items.get("J15", {}).get("skin_main")
    sw = None
    if skin:
        s_ = np.array(hex2rgb(skin), np.float32) / 255
        row = base_rgba[y, :, :3].astype(np.float32) / 255
        d = np.linalg.norm(rgb2lab(row[None])[0] - rgb2lab(s_[None, None])[0, 0], axis=-1)
        best = cur = 0
        for v in (d < 12) & (base_rgba[y, :, 3] > 0):
            cur = cur + 1 if v else 0
            best = max(best, cur)
        sw = best
    ih, ih_src = near.get("iris_h"), None
    if spec.get("j14_iris_h_src"):
        y0, y1 = spec["j14_iris_h_src"]
        lm = spec["landmarks"]
        k = (P["chin"][1] - P["eye_mid"][1]) / max(lm["chin"][1] - (lm["eye_l"][1] + lm["eye_r"][1]) / 2, 1e-6)
        ih_src, ih = round((y1 - y0) * k, 1), int(round((y1 - y0) * k))
    v = {"group": grp, "face_w": fw, "near_eye_w": w, "eye_ratio": round(w / fw, 3) if w else None,
         "lower_ratio": round((P["chin"][1] - eye_y) / fw, 3), "jaw_row_y": y, "jaw_skin_w": sw,
         "jaw_ratio": round(sw / fw, 3) if sw else None, "near_iris_h": ih, "near_iris_h_160": near.get("iris_h"),
         "iris_h_from_src": ih_src}
    if grp in J14_COLS:
        col, *rng = J14_COLS[grp]
        vals = (v["eye_ratio"], v["lower_ratio"], v["jaw_ratio"], v["near_iris_h"])
        v["column"] = col
        v["in_range"] = {nm: _in_rng(x, r) for nm, x, r in
                         zip(("eye_ratio", "lower_ratio", "jaw_ratio", "near_iris_h"), vals, rng) if r != (None, None)}
        v["required"] = grp in J14_REQUIRED
        v["pass"] = all(v["in_range"].values()) if v["required"] else True
        v["review"] = not v["required"]
        if grp == "male":                               # v2.7: 홍채 4 는 하한, 목표 ≥5(기록)
            v["iris_target5"] = bool(v["near_iris_h"] and v["near_iris_h"] >= 5)
    else:
        v.update(column=None, required=False, review=True)
        v["pass"] = True
    return v


def g8_relative(j, ref_dir):
    """G8 나이 신호(v2.3 상대, v2.5 young → 아이 인물): 기준 인물 출력(gates_{key}.json 의 J14)과 셋 중 둘 —
    눈 폭 비 차 ≥0.03, 아래 얼굴 비 차 ≥0.15, 홍채 높이 차 ≥3px. ref_dir 는 설정 파일 폴더 기준 상대 경로(또는 절대)."""
    rd = Path(ref_dir) if Path(ref_dir).is_absolute() else C.path(ref_dir)
    gf = next(rd.glob("gates_*.json"), None)
    r = json.loads(gf.read_text(encoding="utf-8"))["items"].get("J14") if gf else None
    if not r or j.get("eye_ratio") is None:            # 기준 인물을 아직 이 도구로 돌리지 않음 → 실패로 두고 표시(기준을 돌린 뒤 다시)
        return {"ref": ref_dir, "pending": True, "pass": False}
    t = {"eye_ratio": abs(j["eye_ratio"] - r["eye_ratio"]) >= 0.03,
         "lower_ratio": abs(j["lower_ratio"] - r["lower_ratio"]) >= 0.15,
         "iris_h": abs((j["near_iris_h"] or 0) - (r["near_iris_h"] or 0)) >= 3}
    return {"ref": ref_dir, "ref_key": r.get("group"), "d_eye_ratio": round(abs(j["eye_ratio"] - r["eye_ratio"]), 3),
            "d_lower_ratio": round(abs(j["lower_ratio"] - r["lower_ratio"]), 3),
            "d_iris_h": abs((j["near_iris_h"] or 0) - (r["near_iris_h"] or 0)), "met": t, "pass": sum(t.values()) >= 2}


def gates_v22(key, spec, base, pal, full, ovs, res_e, P, tgt, face_box, eye_boxes, m2, bg_rgb, ref160, glow_rgba,
              amask, alpha):
    """G1~G10 + R6. 반환 {pass, failed, review, items}. review = 사람 판정 표시(실패 아님)."""
    S = base.shape[0]
    op = base >= 0
    age = spec.get("age", "adult")
    fw = float(tgt["face_w"])
    it = {}
    bg_rgb = np.asarray(bg_rgb, np.float32)
    bg_hex = rgb2hex(np.round(bg_rgb * 255).astype(int))
    chroma = is_chroma(bg_rgb)
    # G1 배경색 불투명 0 · 팔레트에 배경색 0 (크로마면 크로마 번짐 잔여도 0) · Glow 층도
    v21 = m2["v2_1"]
    spill = {}
    if chroma:
        for e, f in full.items():
            q = f[..., :3].astype(np.float32) / 255
            spill[e] = int(((_spill(q, bg_rgb) > 0.25) & (f[..., 3] > 0)).sum())
    g1 = {"bg": bg_hex, "chroma": chroma, "palette_bg_de10": v21["palette_bg_colors"],
          "opaque_bg_px": sum(v21["bg_residual_px"].values()), "chroma_spill_px": sum(spill.values())}
    if glow_rgba is not None:
        gl = glow_rgba[glow_rgba[..., 3] > 0][:, :3]
        blab = _lab(bg_rgb[None])[0]
        g1["glow_bg_de10_px"] = int((np.sqrt(((_lab(gl / 255.0) - blab) ** 2).sum(-1)) < 10).sum()) if len(gl) else 0
        g1["glow_opaque_px"] = int((glow_rgba[..., 3] == 255).sum())
    g1["pass"] = (g1["palette_bg_de10"] == 0 and g1["opaque_bg_px"] == 0 and g1["chroma_spill_px"] == 0
                  and g1.get("glow_bg_de10_px", 0) == 0 and g1.get("glow_opaque_px", 0) == 0)
    it["G1"] = g1
    # G2 실루엣 보존: 원화 알파(주머니 규칙 없이 테두리 연결 배경만 / 크로마 키) 대비 차이 ≤1%, 지워진 내부 구멍 0
    xor = int((ref160 ^ op).sum())
    erased = ref160 & ~op & (cv2.erode(ref160.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    _, _, st, _ = cv2.connectedComponentsWithStats(erased.astype(np.uint8), connectivity=4)
    holes = [int(a) for a in st[1:, cv2.CC_STAT_AREA] if a >= 3]
    g2 = {"ref_px": int(ref160.sum()), "xor_px": xor, "xor_ratio": round(xor / max(int(ref160.sum()), 1), 4),
          "erased_holes": len(holes), "hole_sizes": holes[:10]}
    if glow_rgba is not None:
        a = np.zeros((S + 4, S + 4), np.uint8)
        a[2:S + 2, 2:S + 2] = op
        ring = (cv2.dilate(a, np.ones((5, 5), np.uint8)) > 0) & (a == 0)
        g2["glow_outside_ring_px"] = int(((glow_rgba[..., 3] > 0) & ~ring).sum())
        g2["glow_on_figure_px"] = int(((glow_rgba[..., 3] > 0) & (a > 0)).sum())
    g2["pass"] = (g2["xor_ratio"] <= 0.01 and not holes and g2.get("glow_outside_ring_px", 0) == 0
                  and g2.get("glow_on_figure_px", 0) == 0)
    it["G2"] = g2
    # G3 크로마 분기: 회색 배경 생성인데 팔레트에 #9AA0A6 ΔE<20 색 → 크로마로 다시 생성. 크로마면 pockets 꺼짐
    dg = _de_hex(pal, GRAY_BG)
    near = {rgb2hex(pal[i]): round(float(dg[i]), 1) for i in np.nonzero(dg < 20)[0]}
    g3 = {"bg_mode": "chroma" if chroma else "gray", "palette_near_gray_de20": near,
          "pockets": bool(spec.get("bg_pockets"))}
    g3["pass"] = (not g3["pockets"]) if chroma else not near
    if not g3["pass"]:
        g3["action"] = "spec bg_pockets=false" if chroma else "크로마 배경으로 다시 생성(gen_codex --bg auto)"
    it["G3"] = g3
    # G4 표정 쌍 BOX ≥40 (예외: neutral_exception 인물은 neutral 쌍 ≥30, 나머지 ≥40)
    skip = tuple(spec.get("g4_skip", [])) + ("redface",)
    box = pair_distinct48(full, skip=skip, mode="BOX")
    bil = pair_distinct48(full, skip=skip, mode="BILINEAR")
    exc = bool(spec.get("neutral_exception"))
    thr = lambda k: 30 if exc and k.split("-")[0] == "neutral" else 40
    low = {k: v for k, v in sorted(box.items(), key=lambda kv: kv[1]) if v < thr(k)}
    rv_ = spec.get("g4_review_band")                     # b7(회색 발광 인물 한정): [30, 40] 이면 30~39 쌍은 사람 판정(실패로 세지 않음), 30 아래만 실패
    review = {}
    if rv_:
        review = {k: v for k, v in low.items() if v >= rv_[0]}
        low = {k: v for k, v in low.items() if v < rv_[0]}
    it["G4"] = {"min_box": min(box.values()) if box else None, "below": low, "review_pairs": review, "neutral_exception": exc,
                "exception_pairs": {k: v for k, v in box.items() if exc and k.startswith("neutral-") and v < 40},
                "skip": list(skip), "box": box, "bilinear_min": min(bil.values()) if bil else None, "pass": not low}
    # G5 표정 신호 배정: expressions.json signal[key] 에 표정마다 신호가 있고 서로 겹치지 않는다
    sig = json.loads(EXPR_JSON.read_text(encoding="utf-8")).get("signal", {}).get(key, {})
    ex = [e for e in full if e != "neutral" and e not in skip]
    miss = [e for e in ex if not sig.get(e)]
    vals = [sig[e] for e in ex if sig.get(e)]
    dup = sorted({v for v in vals if vals.count(v) > 1})
    it["G5"] = {"signals": {e: sig.get(e) for e in ex}, "missing": miss, "duplicate": dup, "pass": not miss and not dup}
    # G6 얼굴 폭
    rng = (52, 58) if age == "child" else (48, 54)
    it["G6"] = {"face_w": fw, "range": list(rng), "pass": rng[0] <= fw <= rng[1]}
    # G7 어깨 폭/얼굴 폭 (159행, 양쪽 끝에 닿으면 ≥ 로 기록)
    xs = np.nonzero(op[S - 1])[0]
    touch = bool(len(xs) and xs.min() == 0 and xs.max() == S - 1)
    sw = int(xs.max() - xs.min() + 1) if len(xs) else 0
    ratio = round(sw / fw, 2)
    rule = spec.get("shoulder", {"max": 2.6} if age == "child" else {"min": 2.8})
    ok7 = sw > 0 and ((ratio >= rule["min"]) if "min" in rule else (ratio <= rule["max"] and not touch))
    it["G7"] = {"row159_w": sw, "touch_both": touch, "ratio": ratio, "ratio_is_min": touch, "rule": rule,
                "pass": bool(ok7)}
    # G8 가까운 눈 폭/얼굴 폭 — 아이는 성인 기준점보다 커야(차 <0.02 면 사람 판정)
    w = spec.get("eye_near_w") or (m2.get("eye_width_near_far") or [0])[0]
    er = round(w / fw, 3) if w else None
    g8 = {"near_eye_w": w, "manual": bool(spec.get("eye_near_w")), "ratio": er, "adult_ref": ADULT_EYE_REF}
    if age == "child":
        g8["pass"] = bool(er and er > ADULT_EYE_REF)
        g8["review"] = bool(er and ADULT_EYE_REF < er < ADULT_EYE_REF + 0.02)
    else:
        g8["pass"] = bool(er)
    it["G8"] = g8
    # G9 머리 주색(정수리부터 40행 최빈색) vs 사양 HEX ΔE ≤12
    ys = np.nonzero(op.any(1))[0]
    top = int(ys.min()) if len(ys) else 0
    sub = base[top:top + 40]
    reg = sub[sub >= 0]
    v, c = np.unique(reg, return_counts=True)
    hm = int(v[c.argmax()]) if len(v) else 0
    hh = spec.get("hair_hex")
    d9 = round(float(_de_hex(pal[[hm]], hh)[0]), 1) if hh else None
    it["G9"] = {"hair_mode": rgb2hex(pal[hm]), "spec_hex": hh, "de": d9, "pass": bool(hh and d9 <= 12)}
    # G10 방향(J12): 눈 가운데·입이 얼굴 중심보다 오른쪽 + 그늘 무게중심이 피부 무게중심보다 오른쪽(빛은 왼쪽 위)
    fcx = (P["face_l"][0] + P["face_r"][0]) / 2
    fs = m2["face_shading"]
    g10 = {"face_cx": round(fcx, 1), "eye_mid_x": round(P["eye_mid"][0], 1), "mouth_x": round(P["mouth"][0], 1),
           "shade_cx_cheek": fs.get("shade_cx_cheek"), "shade_cx_all": fs.get("shade_cx"), "skin_cx": fs.get("skin_cx")}
    g10["pass"] = bool(P["eye_mid"][0] > fcx and P["mouth"][0] > fcx and P["eye_l"][0] < P["eye_r"][0]
                       and fs.get("shade_cx_cheek") is not None and fs["shade_cx_cheek"] > fcx)
    if spec.get("j12_front"):                          # v2.7 앞머리 긴 인물 예외: 명명 전 정면 0~10° — J12 방향은 빼고 광원(그늘이 오른쪽 = 빛 좌상)만
        g10["j12_front"] = True
        g10["pass"] = bool(P["eye_l"][0] < P["eye_r"][0] and fs.get("shade_cx_cheek") is not None and fs["shade_cx_cheek"] > fcx)
    it["G10"] = g10
    # R6 발광 인물 전용 층: Glow(G1·G2 에 포함), _M R 발광(눈), ReplaceOverlay 빈칸 0
    if spec.get("spirit"):
        Mb = amask(base)
        r6 = {"M_R_eye_px": int((Mb[..., 0] == 255)[_box_mask(eye_boxes)].sum()), "glow": glow_rgba is not None,
              "alpha": alpha}
        if spec.get("replace_overlay"):
            # Replace 는 오버레이 픽셀이 base 를 통째로 덮는다 → 오버레이 영역 안에서 표정이 바뀐 픽셀은 모두 오버레이에 있어야(빈칸 0),
            # 오버레이 알파는 형상 알파 하나뿐, 오버레이는 base 불투명 위에만
            r6["replace_empty_px"] = {e: int(((res_e[e] != base) & z & (ov[..., 3] == 0) & op).sum())
                                      for e, (ov, z) in ovs.items() if e != "neutral"}
            r6["overlay_on_transparent_px"] = int(sum(((ov[..., 3] > 0) & ~op).sum() for ov, _ in ovs.values()))
            r6["overlay_alpha"] = sorted({int(a) for ov, _ in ovs.values() for a in np.unique(ov[..., 3])})
        r6["pass"] = bool(r6["M_R_eye_px"] > 0 and r6["glow"] and not any(r6.get("replace_empty_px", {}).values())
                          and not r6.get("overlay_on_transparent_px") and set(r6.get("overlay_alpha", [0])) <= {0, alpha, 255})   # v2.7 얼굴·목 255
        it["R6"] = r6
    # J9 v2.2 여백(140행 위 위3·좌2·우3, 140행 아래 머리카락 닿음 0) — 판정 기준이라 함께 막는다
    hc = sorted({snap_hex(pal, h) for h in spec.get("j9_hair_colors", spec.get("hair_colors", []))})   # b4: 옷·의수와 같은 팔레트 색이 되는 머리 그늘은 j9_hair_colors 로 뺀다
    em = edge_margin(base, np.isin(base, hc) if hc else None)
    it["J9"] = {k: em[k] for k in ("top", "left_above140", "right_above140", "hair_touch_below140", "bottom", "hair_touch_above_bottom8")}
    it["J9"]["rule"] = "v2.8: 위 ≥3·좌우 ≥2(140행 위), 머리는 맨 아래 8행만 좌우 끝에 닿아도 됨, 아래 가장자리는 재지 않음"
    it["J9"]["pass"] = bool(em["pass_v28"])
    failed = [g for g, v in it.items() if not v["pass"]]
    return {"pass": not failed, "failed": failed, "review": [g for g, v in it.items() if v.get("review")], "items": it}


def _iris_cells(idx, pal, iris_cols, eye_boxes):
    """눈 상자마다 홍채색 픽셀 덩어리(가장 큰 것) → (마스크, 중심, 반지름)."""
    out = []
    for (x0, y0, x1, y1) in eye_boxes:
        m = np.zeros(idx.shape, bool)
        m[y0:y1, x0:x1] = np.isin(idx[y0:y1, x0:x1], iris_cols)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n <= 1:
            out.append(None)
            continue
        k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        mk = lab == k
        ys, xs = np.nonzero(mk)
        out.append((mk, (float(xs.mean()), float(ys.mean())), max(xs.max() - xs.min(), ys.max() - ys.min()) / 2))
    return out


def _draw_cross(r, cell, col, theta, dot=None):
    """홍채 마스크 안에만 각도 theta 의 십자(두 선) — 디자인 설정의 '동심원+십자' 홍채 무늬의 160px 근사(가운데 점 = 동심원 중심)."""
    mk, (cx, cy), rad = cell
    for t in (theta, theta + np.pi / 2):
        for s in np.arange(-rad, rad + 0.01, 0.5):
            x, y = int(round(cx + s * np.cos(t))), int(round(cy + s * np.sin(t)))
            if 0 <= y < r.shape[0] and 0 <= x < r.shape[1] and mk[y, x]:
                r[y, x] = col
    if dot is not None:
        x, y = int(round(cx)), int(round(cy))
        if mk[y, x]:
            r[y, x] = dot


def iris_grid_extras(key, cfg, base, res_e, res_b, res_t, pal, eye_boxes, glow_hex):
    """홍채 격자 인물(스펙 iris_grid_extras): 홍채 격자(동심원+십자)를 base·표정·프레임에 정지 격자로 그린다(surprised = 정지·소등 → 없음).
    scan = 4칸(640×160) 빠른 회전 오버레이, unnamed = 단독 완성 포트레이트(머리색 바램·목 옆 번호 표식·격자 약하게) + glow."""
    iris = sorted({i for h in cfg["iris_hex"] for i in np.nonzero(_de_hex(pal, h) < cfg.get("iris_de", 14))[0]})
    gcol = snap_hex(pal, cfg["grid_hex"])
    dot = snap_hex(pal, cfg["dot_hex"]) if cfg.get("dot_hex") else None
    ref_cells = _iris_cells(base, pal, iris, eye_boxes)
    log = {"iris_cols": [rgb2hex(pal[i]) for i in iris], "grid": rgb2hex(pal[gcol]),
           "iris_px": [int(c[0].sum()) if c else 0 for c in ref_cells]}

    def grid(r, theta=0.0, col=gcol):
        for c in _iris_cells(r, pal, iris, eye_boxes):
            if c is not None and c[0].sum() >= 4:
                _draw_cross(r, c, col, theta, dot)

    pre = base.copy()
    for r in [base] + [v for e, v in res_e.items() if e not in cfg.get("no_grid", [])] + list(res_b) + list(res_t):
        grid(r)
    files = {}
    S = base.shape[0]
    box = _box_mask(eye_boxes, grow=1)
    cells = []
    for k in range(4):                                    # 0°·22.5°·45°·67.5° — 십자는 90° 대칭이라 4칸이 한 바퀴
        f = pre.copy()
        grid(f, np.pi / 8 * k)
        ov = np.zeros((S, S, 4), np.uint8)
        m = box & (f >= 0) & (np.isin(pre, iris) | (f != base))
        ov[m] = to_rgba(f, pal)[m]
        cells.append(ov)
    files[f"por_{key}_scan.png"] = np.concatenate(cells, 1)
    # unnamed: 머리색을 회백 쪽으로 바래게(팔레트 밖 색 허용 — 단독 컷), 격자는 홍채색 한 단 밝은 색으로 약하게, 목 옆 번호 표식
    u = pre.copy()
    grid(u, 0.0, snap_hex(pal, cfg.get("grid_dim_hex", cfg["grid_hex"])))
    rgba = to_rgba(u, pal).astype(np.float32)
    hair = np.isin(u, sorted({snap_hex(pal, h) for h in cfg["hair_hex"]}))
    fade = np.array(hex2rgb(cfg.get("fade_to", "#D9DCD8")), np.float32)
    rgba[hair, :3] = rgba[hair, :3] * (1 - cfg.get("fade", 0.35)) + fade * cfg.get("fade", 0.35)
    for (x, y) in cfg.get("neck_mark", []):
        if u[y, x] >= 0:
            rgba[y, x, :3] = hex2rgb(cfg.get("mark_hex", "#6B7470"))
    un = np.clip(np.round(rgba), 0, 255).astype(np.uint8)
    files[f"por_{key}_unnamed.png"] = un
    ga = cfg.get("unnamed_glow_alpha", [110, 40])
    files[f"por_{key}_unnamed_glow.png"] = glow_layer(un, glow_hex, a1=ga[0], a2=ga[1])
    log["unnamed_fade_px"] = int(hair.sum())
    return {"files": files, "log": log}


def run_portrait_r1(spec_path: Path, out: Path, method: str, compare: bool, allow_assets: bool):
    """r1: 기준 그림 1장 + 편집본(전체 그림). 배경 제거 → 정렬(face_w) → 편집본 ECC 정합 → 표정 영역만 원화 단계에서 합성
    → 고정 팔레트 → 축소·보정(눈썹 추적·최종 고아 정리) → 기존 형식 출력 + 앵커 제안 + 측정."""
    spec = C.load_json(spec_path, "스펙 파일")
    check_out_dir(out, allow_assets)
    src_dir = C.path(spec["src_dir"], C.ART)               # 상대 경로면 설정 art_src 기준
    key, ss, S = spec["key"], spec.get("ss", 8), 160
    tol = spec.get("bg_tol", 0.11)
    pockets = spec.get("bg_pockets", False)
    load = lambda f: key_background(load_rgba(src_dir / f), tol, pockets=spec.get("edit_bg_pockets", pockets))   # 편집본 배경(회색이면 주머니 규칙)
    lm = dict(spec["landmarks"])
    lm["eye_mid"] = [(lm["eye_l"][0] + lm["eye_r"][0]) / 2, (lm["eye_l"][1] + lm["eye_r"][1]) / 2]
    base_src, bg_rgb = key_background(load_rgba(src_dir / spec["base"]), tol, pockets=pockets, return_bg=True)
    if spec.get("alpha_from"):      # 묶음1 아이 인물: 색은 승인 기준 그림, 실루엣(알파)은 배경만 크로마로 바꾼 편집본
        a_src, bg_rgb = key_background(load_rgba(src_dir / spec["alpha_from"]), tol, pockets=False, return_bg=True)
        base_src = load_rgba(src_dir / spec["base"])
        base_src[..., 3] = a_src[..., 3]
    tgt, frame_tried, frame_ok = fit_frame(np.ascontiguousarray(base_src[..., 3]), lm, dict(spec["target"]))
    M = portrait_affine(lm, tgt, ss)
    size = (S * ss, S * ss)
    base_c = warp(base_src, M, size)
    align_ref = base_c
    recolor_log = None
    if spec.get("recolor_src"):        # r4 J15: 원화에서 옷 영역만 Lab 이동(표정 편집본은 얼굴 영역만 쓰므로 기준 그림만)
        import r3fix
        rs, recolor_log = r3fix.recolor_region(base_src, spec["recolor_src"])
        base_c = warp(rs, M, size)     # 정렬 기준(align_ref)은 원래 색 — 편집본 ECC 가 옷 색 차이에 끌리지 않게
    if spec.get("alpha_from"):      # 편집본 정렬 기준은 승인본과 같게(원래 키잉) — 알파만 바뀌어도 ECC 가 0.04px 흔들려 표정 픽셀이 달라진다
        align_ref = warp(key_background(load_rgba(src_dir / spec["base"]), tol, pockets=spec.get("edit_bg_pockets", pockets)), M, size)
    if spec.get("edit_align_ref"):  # b4 금속 소품: 기준 그림만 머리를 편집 — 표정·깜빡임·입 편집본은 옛 기준 그림(같은 얼굴 위치)에 맞춘다
        align_ref = warp(key_background(load_rgba(src_dir / spec["edit_align_ref"]), tol, pockets=spec.get("edit_bg_pockets", pockets)), M, size)
    P = {k: tuple(v / ss for v in map_pt(M, p)) for k, p in lm.items()}
    fw = tgt["face_w"]
    r4 = spec.get("version") in ("r4", "r5")         # r4(r5 = r4 + g12_keep 상자) = r3 + G11 IoU≥0.85·이물 0, G12 고아, J15, J16
    v25 = r4                                          # r5 검사: G11 속눈썹 조각·G12 표정 안쪽 선·G13 입 2×2 — r4·r5 스펙 모두(재검사)
    r3 = spec.get("version") in ("r3", "r4", "r5")
    ek = spec.get("eye_box_k", [0.14, 0.10])          # r3: 큰 눈 → 눈 상자도 키운다
    ehw, ehh = round(fw * ek[0]), round(fw * ek[1])
    bx = lambda p, hw, hh: (int(round(p[0] - hw)), int(round(p[1] - hh)), int(round(p[0] + hw + 1)),
                            int(round(p[1] + hh + 1)))
    eye_boxes = [bx(P["eye_l"], ehw, ehh), bx(P["eye_r"], round(ehw * 0.85), ehh)]
    bh = round(fw * 0.16)
    brow_boxes = [(b[0] - 2, b[1] - bh, b[2] + 2, b[1] + 2) for b in eye_boxes]
    mouth_box = bx(P["mouth"], round(fw * 0.15), round(fw * 0.08))
    face_box = (int(P["face_l"][0]) - 1, min(b[1] for b in brow_boxes) - 2, int(P["face_r"][0]) + 2,
                int(P["chin"][1]) + 3)
    zone_eye = _box_mask(eye_boxes + brow_boxes, grow=1)
    zone_mouth = _box_mask([mouth_box], grow=2)
    zone_face = _box_mask([face_box])
    extra = {e: _box_mask([tuple(b) for b in bs]) for e, bs in spec.get("extra_zones", {}).items()}
    for e, bs in spec.get("extra_zones_src", {}).items():      # r2: 원화 좌표 상자 → 160 (정렬이 자동이라)
        b160 = []
        for (x0, y0, x1, y1) in bs:
            (a0, b0_), (a1, b1) = map_pt(M, (x0, y0)), map_pt(M, (x1, y1))
            b160.append((int(a0 / ss), int(b0_ / ss), int(np.ceil(a1 / ss)), int(np.ceil(b1 / ss))))
        extra[e] = extra.get(e, np.zeros((S, S), bool)) | _box_mask(b160)
    ex_all = zone_face.copy()
    for m in extra.values():
        ex_all |= m
    excl = cv2.resize(ex_all.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    excl = cv2.dilate(excl, np.ones((6 * ss, 6 * ss), np.uint8)) > 0
    nz = np.zeros((S, S), bool)
    drift = {}

    def edit_canvas(f, zone, name):
        c = warp(load(f), M, size)
        c, W, err = align_canvas(align_ref, c, excl)
        far = (~excl) & (base_c[..., 3] > 0.5)
        drift[name] = {"shift_px160": [round(float(W[0, 2]) / ss, 2), round(float(W[1, 2]) / ss, 2)],
                       "scale": round(float(W[0, 0]), 4), "mean_abs_err": round(err, 4),
                       "changed_ratio_outside_face": round(float((np.abs(c - align_ref).max(-1)[far] > 0.12).mean()), 4)}
        return blend_zone(base_c, c, zone, ss), c

    exprs, zones, raw_edits = {}, {}, {}
    for e, f in spec.get("expressions", {}).items():
        z = zone_face if e in spec.get("full_face", []) else (zone_eye | zone_mouth)
        if e in spec.get("face_minus_features", []):        # 홍조층(redface): 얼굴에서 눈·눈썹·입 주변 1px 을 비운다
            z = zone_face & ~(cv2.dilate((zone_eye | zone_mouth).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        zones[e] = z | extra.get(e, nz)
        exprs[e], raw_edits[e] = edit_canvas(f, zones[e], e)
    zone_blink = _box_mask(eye_boxes, grow=1)              # 깜빡임은 눈(눈꺼풀)만 — 눈썹은 베이스 유지
    blink = [edit_canvas(f, zone_blink, f"blink{i}")[0] for i, f in enumerate(spec.get("blink", []))]
    talk = [edit_canvas(f, zone_mouth, f"talk{i}")[0] if f else base_c for i, f in enumerate(spec.get("talk", []))]
    _grow = lambda m, k=1: cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1,) * 2, np.uint8)) > 0

    def ship_mask(e):
        """표정 PNG 에 저장되는 영역(이 밖은 base). r4 는 2칸 여유 — 경계 정리(고아·틈) 결과까지 저장."""
        allowed = zone_face | extra.get(e, np.zeros((S, S), bool))
        if e in spec.get("face_minus_features", []):
            return zones[e] & allowed
        return _grow(zones.get(e, zone_eye), 2 if r4 else 1) & allowed

    r3info = {}
    if r3:                                            # r3 G11: 양자화 전에 눈 상자를 눈 전용 고정 팔레트로
        import r3fix
        r3fix.EYE_V23 = r4                            # r4: 표정 눈 검출 보강(내려간 눈·눈썹 띠·끊긴 홍채·붉은 홍채)
        avoid = r3fix.skin_hair_lab(base_c, P, fw, ss, spec.get("eye_avoid_hex", []))
        epal = r3fix.eye_palette(base_c, eye_boxes, ss, avoid)
        r3info["eye_palette"] = {k: rgb2hex(v) for k, v in epal.items()}
        r3info["base_c_orig"] = base_c
        pre = lambda c: r3fix.eye_precanvas(c, eye_boxes, ss, avoid, epal)
        base_c, binf = pre(base_c)
        r3info["base_pre"] = base_c
        einf = {}
        for e in list(exprs):
            exprs[e], einf[e] = pre(exprs[e])
        bl_inf, tk_inf = [], []
        for i in range(len(blink)):
            blink[i], q = pre(blink[i])
            bl_inf.append(q)
        for i in range(len(talk)):
            talk[i], q = pre(talk[i])
            tk_inf.append(q)
        r3info["infos"] = [binf] + [einf[e] for e in exprs] + bl_inf + tk_inf
        spec["pin"] = list(spec.get("pin", [])) + [rgb2hex(v) for v in epal.values()]

    pal_path = out / f"palette_{key}.json"
    if spec.get("palette") and Path(spec["palette"]).exists():
        pal = np.array([hex2rgb(h) for h in json.loads(Path(spec["palette"]).read_text())["colors"]], np.uint8)
    else:
        pal = fit_palette([base_c] + list(exprs.values()), spec.get("colors", 24), spec.get("pin"),
                          merge_de=spec.get("palette_merge_de", 0.0))
    for t in spec.get("palette_tint", []):     # 머리 대표색을 사양 HEX 쪽으로(생성 모델이 채도를 올린 경우, R4·G9)
        pl = _lab(pal / 255.0)
        off = _lab(np.array(hex2rgb(t["to"]), np.float32)[None] / 255.0)[0] - pl[snap_hex(pal, t["from"])]
        for h in t["cols"]:
            i = snap_hex(pal, h)
            pal[i] = np.clip(np.round(lab2rgb((pl[i] + off)[None, None].astype(np.float64))[0, 0] * 255), 0, 255).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    pal_path.write_text(json.dumps({"key": key, "colors": [rgb2hex(c) for c in pal]}, indent=1), encoding="utf-8")

    kw = dict(eye_boxes=eye_boxes, mouth_box=mouth_box, face_box=face_box, brow_boxes=brow_boxes, final_clean=True,
              outline=not r3)
    stages = {}
    base, base_raw, log = process(base_c, pal, ss, method, stages=stages, **kw)
    logs = {"base": {k: v for k, v in log.items() if k != "orphans_kept"}}
    if recolor_log:
        logs["recolor_src"] = recolor_log
    res_e = {}
    for e, c in exprs.items():
        r, _, lg = process(c, pal, ss, method, **kw)
        logs[e] = {k: v for k, v in lg.items() if k != "orphans_kept"}
        res_e[e] = r
    res_b = [process(c, pal, ss, method, **kw)[0] for c in blink]
    res_t = [process(c, pal, ss, method, **kw)[0] for c in talk]
    if spec.get("edit_align_ref"):                    # b4 금속 소품: 편집본(옛 머리)이 새 실루엣 밖에 칠한 칸은 버린다(형상 밖 오버레이 0, R6)
        for r_ in list(res_e.values()) + res_b + res_t:
            r_[base < 0] = -1

    # r2 보정(손 보정): 모든 칸에 같은 규칙 → 표정·프레임 차이는 영역 안에서만 남는다
    skip = _box_mask(eye_boxes + brow_boxes, grow=1) | _box_mask([mouth_box], grow=2)
    skin0, skin_cols = skin_family(base, pal, P)
    r2log = {"skin_cols": [rgb2hex(pal[k]) for k in skin_cols]}
    allf = [base] + list(res_e.values()) + res_b + res_t
    if r3:                                            # 비교용 '보정 전' = r2 방식(눈 처리·G12·G13 없음, 외곽선 sel-out r2)
        before = process(r3info["base_c_orig"], pal, ss, method, **{**kw, "outline": True})[0]
        allf.append(before)
    if spec.get("hair_colors"):
        hc = sorted({snap_hex(pal, h) for h in spec["hair_colors"]})
        r2log["hair_cols"] = [rgb2hex(pal[k]) for k in hc]
        for i, r in enumerate(allf):
            r2, st = merge_strands(r, pal, hc, skip)
            r[...] = r2
            if i == 0:
                r2log["merge_strands"] = st
    if spec.get("soften_body_lines"):
        for i, r in enumerate(allf):
            r2, n = soften_body_lines(r, pal, skin_cols, face_box, skip)
            r[...] = r2
            if i == 0:
                r2log["soften_body_lines_px"] = n
    if spec.get("hair_colors") or spec.get("soften_body_lines"):    # 합치기·완화 뒤 새로 생긴 고아 정리(눈 하이라이트만 남김)
        pl_ = _lab(pal / 255.0)
        keep = np.zeros((S, S), bool)
        for (x0, y0, x1, y1) in eye_boxes:
            sub = base[y0:y1, x0:x1]
            keep[y0:y1, x0:x1] = np.where(sub >= 0, pl_[np.clip(sub, 0, None), 0], 0) >= pl_[:, 0].max() - 8
        for i, r in enumerate(allf):
            r2, n, kept = final_orphans(r, keep)
            r[...] = r2
            if i == 0:
                r2log["post_orphans_fixed"] = n
                log["orphans_kept"] = kept
    if spec.get("touchup"):
        r2log["touchup_px_base"] = apply_touchup(allf, base.copy(), pal, spec["touchup"])
    logs["r2"] = r2log

    if r3:                                            # r3 보정: G11 눈 → G13 두께·sel-out → 얼굴 내부선 1px → G12 틈 메움
        before = allf.pop()
        epal_idx = {k: snap_hex(pal, h) for k, h in r3info["eye_palette"].items()}
        skip_eye = _box_mask(eye_boxes, grow=1)
        skip_g = skip_eye | _box_mask([mouth_box], grow=1)
        eprot = cv2.dilate(skip_eye.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        r3log = {"eye_palette": r3info["eye_palette"], "frames": []}
        speck_reg = np.zeros((S, S), bool)
        speck_reg[:int(P["chin"][1])] = True
        speck_reg &= ~(cv2.dilate(skip_g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        hair_ids = r3fix.hair_family(pal, spec.get("hair_colors", []))
        r3fix.HAIR_IDS = tuple(sorted(hair_ids)) if spec.get("g13_hair_mass") else ()   # b3: 검은 머리 덩어리는 얼굴 안 2×2 검사 밖
        frag_reg = _box_mask([face_box]) & ~_box_mask(eye_boxes, grow=1) & ~_box_mask([mouth_box], grow=1)
        nose_keep = np.zeros((S, S), bool)                 # 코끝 점(의도한 점): 눈 중간과 입 사이 반경 3
        nx, ny = P["eye_mid"][0] * 0.4 + P["mouth"][0] * 0.6 + 2, P["eye_mid"][1] * 0.45 + P["mouth"][1] * 0.55
        yy_, xx_ = np.mgrid[0:S, 0:S]
        nose_keep[(yy_ - ny) ** 2 + (xx_ - nx) ** 2 <= 9] = True
        # v2.4 G12 의도한 선: 스펙 g12_keep_src(원화 좌표)·g12_keep(160 좌표) 상자 — 중년 법령선·눈 밑 그늘 2px,
        # 회색 몸 캐릭터·금속 소품 사양 선, 흉터·의체 선. 고아·점·얼굴 조각 정리와 세선화에서 빼고, G12 고아·조각·G13 2×2 검사에서도 뺀다.
        intent = _box_mask([tuple(b) for b in spec.get("g12_keep", [])]) if spec.get("g12_keep") else np.zeros((S, S), bool)
        for (x0, y0, x1, y1) in spec.get("g12_keep_src", []):
            (a0, b0_), (a1, b1) = map_pt(M, (x0, y0)), map_pt(M, (x1, y1))
            intent |= _box_mask([(int(a0 / ss), int(b0_ / ss), int(np.ceil(a1 / ss)), int(np.ceil(b1 / ss)))])
        grp = json.loads((C.PROMPTS / "face_groups.json").read_text(encoding="utf-8")).get(spec.get("key"))
        for nm in spec.get("g12_keep_lm", ["under_eye", "nasolabial"] if grp == "mature" else []):   # mature 기본 = 나이 선 / 얼굴 기준점 상대 상자(원화를 다시 받아도 좌표를 다시 잴 필요 없음)
            mb = mouth_box
            if nm == "under_eye":                      # 눈 밑 그늘 2px(중년): 각 눈 상자 아래 3행
                intent |= _box_mask([(b_[0], b_[3], b_[2], b_[3] + 3) for b_ in eye_boxes])
            elif nm == "nasolabial":                   # 법령선: 코 높이 ~ 입 상자 아래, 입 상자 양옆 4칸
                intent |= _box_mask([(mb[0] - 4, int(ny), mb[0] + 1, mb[3]), (mb[2] - 1, int(ny), mb[2] + 4, mb[3])])
            elif nm == "cheekbone":                    # 광대 선(먼 뺨): 먼 눈 아래 ~ 입 높이, 먼 눈 상자 폭 ~ 얼굴 오른끝
                intent |= _box_mask([(eye_boxes[1][0], eye_boxes[1][3] + 1, int(P["face_r"][0]) + 1, int(P["mouth"][1]))])
            else:
                raise SystemExit(f"g12_keep_lm 모르는 이름 {nm} (under_eye / nasolabial / cheekbone)")
        speck_reg &= ~intent
        frag_reg &= ~intent
        nose_keep |= intent
        keep_o = skip_eye | intent                         # 고아 정리·검사에서 남길 칸
        skip_gi = skip_g | intent                          # 세선화·G13 안쪽 2×2 에서 뺄 칸
        r3log["g12_intent_px"] = int(intent.sum())
        # G11 좌우: 기준 그림에서 먼 눈 홍채 위끝이 2칸 이상 다르면 모든 프레임의 먼 눈을 같은 칸 수만큼 옮긴다
        a0 = r3fix.eye_fix160(allf[0], pal, r3info["infos"][0], epal_idx, majority=r4)[0]
        eshift = 0 if spec.get("eye_align") is False else r3fix.eye_shift(r3fix.g11_eyes(a0, pal, r3info["infos"][0], epal_idx))
        eye_ids = set(epal_idx.values())
        r3log["far_eye_shift_up"] = eshift
        pre_align = []
        names = ["base"] + list(res_e) + [f"blink{i}" for i in range(len(res_b))] + [f"talk{i}" for i in range(len(res_t))]
        ship = {}
        if r4:                                         # 저장 = 표정 영역(2칸 여유)만 base 위 → 정리·검사도 그 합성 위에서(이음새 고아·틈까지 잡는다)
            bc = r3info["base_pre"]

            def edited(c):                             # 편집이 원화를 실제로 바꾼 칸(+2칸) — 안 바뀐 머리선은 base 그대로(경계 어긋남 방지)
                d = np.abs(c[..., :3] - bc[..., :3]).max(-1) + np.abs(c[..., 3] - bc[..., 3])
                return _grow(d.reshape(S, ss, S, ss).mean((1, 3)) > 0.04, 2)
            for e in res_e:
                ship[e] = ship_mask(e) & edited(exprs[e])
            for i in range(len(res_b)):
                ship[f"blink{i}"] = _grow(zone_blink, 2) & edited(blink[i])
            for i in range(len(res_t)):
                ship[f"talk{i}"] = _grow(zone_mouth, 2) & edited(talk[i])
            r3log["gate_on_shipped_composite"] = True
        for i, (r, inf) in enumerate(zip(allf, r3info["infos"])):
            if i and names[i] in ship:                 # 처리된 base(0번) 위에 이 프레임의 저장 영역만
                r[~ship[names[i]]] = allf[0][~ship[names[i]]]
            a, elog = r3fix.eye_fix160(r, pal, inf, epal_idx, majority=r4)
            pre_align.append(a.copy())
            sh = eshift
            asym = names[i] in spec.get("eye_asym", [])
            grow = 0
            if not asym and spec.get("eye_align") is not False:   # 홍채 높이가 2~3 칸 다르면 작은 눈을 (차-1) 행 키운다
                lr_ = r3fix.g11_eyes(a, pal, inf, epal_idx)
                op_ = [e for e in lr_["eyes"] if e.get("open")]
                if lr_["lr"] and lr_["lr"]["d_h"] is not None and 2 <= lr_["lr"]["d_h"] <= 3:
                    j = 0 if op_[0]["iris_h"] < op_[1]["iris_h"] else 1
                    iris_ids = [epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx]
                    a, grow = r3fix.grow_eye(a, eye_boxes[j], lr_["lr"]["d_h"] - 1, eye_ids, iris_ids)
                    grow = grow if j else -grow
            if spec.get("eye_align") is not False:   # 모든 프레임은 그 프레임 눈끼리 맞춘다(키운 뒤)
                sh = 0 if asym else r3fix.eye_shift(r3fix.g11_eyes(a, pal, inf, epal_idx))
            if sh:
                a, _ = r3fix.align_eye(a, eye_boxes[1], sh, eye_ids, skin0, skin_ids=set(int(c) for c in skin_cols))
            elog.append({"far_eye_shift_up": sh, "eye_grow_rows": grow})
            a, olog = r3fix.outline_r3(a, pal, protect=eprot)
            n_orph = n_speck = n_frag = 0
            if r4:                                     # v2.3 G12: 머리 1px 점 하이라이트·고아·얼굴 안 1~2px 떠 있는 선 조각 → 이웃 색
                a, n_speck = r3fix.clean_specks(a, pal, speck_reg, hair_ids)
                a, n_orph = r3fix.clean_orphans_r4(a, pal, keep_o)
                a, n_frag = r3fix.clean_small_frags(a, pal, frag_reg, nose_keep)
            nfill = nthin = 0
            for _ in range(2):                         # 틈 메움 ↔ 1px 세선화를 번갈아(메운 칸이 2×2 를 만들 수 있다)
                a, n1 = r3fix.bridge_gaps(a, pal, (a >= 0) & ~skip_g, skip_g)
                a, n2 = r3fix.thin_inner(a, pal, face_box, skip_gi, skin_cols)
                nfill, nthin = nfill + n1, nthin + n2
            a, n1 = r3fix.bridge_gaps(a, pal, (a >= 0) & ~skip_g, skip_g,
                                      no2x2=r3fix._face_region(a, face_box, skip_g, skin_cols))   # 세선화가 다시 연 틈은 마지막에 한 번 더 잇는다
            nfill += n1
            if r4:                                     # 세선화·틈 메움이 새로 만든 고아만 한 번 더(가장자리·2×2 안전)
                a, n2 = r3fix.clean_orphans_r4(a, pal, keep_o)
                n_orph += n2
                a, olog2 = r3fix.outline_r3(a, pal, protect=eprot)   # 정리로 안쪽 면색이 바뀐 가장자리 sel-out 을 다시 칠함
                olog["cut_px_final"] = olog2["cut_px"]
                a, n3 = r3fix.clean_small_frags(a, pal, frag_reg, nose_keep)
                a, n2 = r3fix.clean_orphans_r4(a, pal, keep_o)        # sel-out 다시 칠하며 생긴 가장자리 고아(닫힘 유지 색만)
                n_orph, n_frag = n_orph + n2, n_frag + n3
                if i == 0:                             # base 마무리: 남은 외곽 열림·고아를 G12 결과로 직접(팔레트 경계값 L≈35 선색 대비)
                    a, n_pol = r3fix.polish_g12(a, pal, skip_gi, keep_o)
                    elog.append({"g12_polish_px": n_pol})
                if i and names[i] in ship:             # 저장 영역 밖 변경은 버리고(base), 경계 이음새만 얼굴 상자 안에서 한 번 더 정리
                    sm = ship[names[i]]
                    a[~sm] = allf[0][~sm]
                    lim = zone_face | extra.get(names[i], nz)   # 표정이 바꿔도 되는 한계(얼굴 상자·손)
                    a, n2 = r3fix.clean_orphans_r4(a, pal, keep_o | ~lim)
                    a, n3 = r3fix.clean_small_frags(a, pal, frag_reg & lim, nose_keep)
                    a, n1 = r3fix.bridge_gaps(a, pal, (a >= 0) & ~skip_g & lim, skip_g | ~lim,
                                              no2x2=r3fix._face_region(a, face_box, skip_g, skin_cols))
                    ship[names[i]] = sm | ((a != allf[0]) & lim)    # 경계 정리로 바뀐 칸도 저장 영역에 넣는다
                    n_orph, n_frag, nfill = n_orph + n2, n_frag + n3, nfill + n1
                    n_rev = 0
                    for _ in range(3):                 # 그래도 남은 이음새 틈·고아(base 에는 없는 것) → 그 둘레 저장 칸을 base 로
                        ed_ = cv2.dilate(r3fix._edge(a)[0].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        reg_ = (a >= 0) & ~skip_g
                        pts = [p_ for g_ in r3fix.find_gaps(a, pal, reg_ & ~ed_, skip_g | ed_) for p_ in (g_[1], g_[2])]
                        pts += [(y_, x_) for x_, y_ in
                                r3fix.g13_outline(a, pal, face_box, skip_gi, skin_cols, protect=eprot)["inner_2x2_samples"]]
                        om_ = r3fix.orphans(a, keep_o) & _box_mask([face_box])
                        pts += [tuple(p_) for p_ in np.argwhere(om_)]
                        pts += [(y_, x_) for x_, y_ in r3fix.g12_lines(a, pal, reg_, skip_g)["open_samples"]]
                        if not pts:
                            break
                        for (py, px_) in pts:
                            w_ = np.zeros((S, S), bool)
                            w_[max(py - 2, 0):py + 3, max(px_ - 2, 0):px_ + 3] = True
                            w_ &= ship[names[i]] & ~skip_eye
                            a[w_] = allf[0][w_]
                            ship[names[i]] &= ~w_
                            n_rev += int(w_.sum())
                    elog.append({"seam_reverted_px": n_rev})
            r[...] = a
            r3log["frames"].append({"eye": elog, "outline": olog, "thin_inner_px": nthin, "gap_filled_px": nfill,
                                    "orphans_fixed": n_orph, "specks_fixed_px": n_speck, "small_frags_fixed": n_frag})
        names = ["base"] + list(res_e) + [f"blink{i}" for i in range(len(res_b))] + [f"talk{i}" for i in range(len(res_t))]
        if spec.get("touchup_colors"):                 # b6: 손보정 전용 색 — 양자화가 끝난 뒤 팔레트 끝에 붙인다(원화 칸이 이 색으로 끌려가지 않게, 기존 번호 그대로)
            add_ = [hex2rgb(h) for h in spec["touchup_colors"] if rgb2hex(hex2rgb(h)) not in {rgb2hex(c) for c in pal}]
            if add_:
                pal = np.concatenate([pal, np.array(add_, pal.dtype)], 0)
                pal_path.write_text(json.dumps({"key": key, "colors": [rgb2hex(c) for c in pal]}, indent=1), encoding="utf-8")
        if spec.get("touchup_final"):                  # r5: r3 보정·이음새 정리가 끝난 최종 칸에 손보정(검사 직전 — 뒤 단계가 되돌리지 않는다)
            prev = [r.copy() for r in allf]
            r3log["touchup_final_px"] = apply_touchup(allf, allf[0].copy(), pal, spec["touchup_final"], names)
            fo_ = [o_ for o_ in spec["touchup_final"] if isinstance(o_.get("frames"), list)]
            if fo_ and len(pre_align) == len(names):      # b4: 프레임 지정 손보정은 G11 모양 검사(눈 맞춤 전 칸)에도
                apply_touchup(pre_align, pre_align[0].copy(), pal, fo_, names)
            for n_, r_, p_ in zip(names[1:], allf[1:], prev[1:]):   # 프레임 지정 손보정 칸은 저장 영역에 넣는다(얼굴 상자·손 안)
                if n_ in ship:
                    ship[n_] |= (r_ != p_) & (zone_face | extra.get(n_, nz))
        sh_cut = None
        if spec.get("shoulder_round"):                 # b5 금속 소품: 일자 판 어깨 → 둥근 어깨(모든 칸 같은 실루엣)
            sh_cut, r3log["b5_shoulder_round"] = shoulder_cut(allf[0] >= 0, spec["shoulder_round"])
            for r_ in allf + pre_align:
                r_[sh_cut] = -1
        # G11: 모양(하이라이트·IoU·동공)은 눈 맞춤 전 칸, 좌우(위끝·높이)는 맞춘 뒤 최종 칸에서
        g11 = {}
        cover = _box_mask([tuple(b) for b in spec.get("g11_hair_cover", [])]) if spec.get("g11_hair_cover") else None
        lash_id = {epal_idx[k] for k in ("lash",) if k in epal_idx}
        pat_ids = sorted({snap_hex(pal, h) for h in spec.get("g11_iris_pattern", [])})   # v2.7 앞머리 긴 인물 홍채 무늬(하이라이트 아님)
        glow_eye = bool(spec.get("g11_glow_eye"))       # v2.7 회색 발광 인물 발광 눈
        body_id = {epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx}
        v5 = {}
        if v25:                                        # r5 보정·검사 — r3fix.v25_fix·v25_frames
            plab_ = r3fix._lab(pal / 255.0)           # b3: 흰자가 눈 팔레트에 없을 때(하이라이트와 합쳐짐) 거의 흰색을 눈 색으로 — 흰자를 '피부 틈'으로 세지 않게
            eye_ids_v5 = set(int(c) for c in eye_ids) | {i for i in range(len(pal)) if plab_[i, 0] >= 88 and np.hypot(plab_[i, 1], plab_[i, 2]) < 10}
            v5a = (eye_boxes, brow_boxes, mouth_box, eye_ids_v5, lash_id, body_id, skin_cols,
                   [e for e in res_e if e not in spec.get("face_minus_features", [])])
            v5k = dict(keep=intent, cover=cover, hair_ids=hair_ids,
                       mouth_interior=sorted({snap_hex(pal, h) for h in spec.get("mouth_interior_hex", [])}))
            fr_ = dict(zip(names, allf))               # 같은 배열(제자리 수정)
            if spec.get("v25_fix", True):              # 떨어진 속눈썹 잇기·표정 눈썹/입 새 끊김 잇기·입 2×2 깎기(검사 직전, touchup_final 뒤)
                prev = {n_: r_.copy() for n_, r_ in fr_.items()}
                r3log["v25_fix"] = {n_: v_ for n_, v_ in r3fix.v25_fix(fr_, pal, *v5a, **v5k).items() if any(v_.values())}
                for n_ in names[1:]:                   # 고친 칸은 저장 영역에 넣는다(얼굴 상자·손 안)
                    if n_ in ship:
                        ship[n_] |= (fr_[n_] != prev[n_]) & (zone_face | extra.get(n_, nz))
                if (fr_["base"] != prev["base"]).any():   # base 를 고쳤으면 표정 저장 영역 밖도 새 base 를 따른다
                    for n_ in names[1:]:
                        if n_ in ship:
                            o_ = ~ship[n_]
                            fr_[n_][o_] = fr_["base"][o_]
            if spec.get("v26_fix", True):              # v2.6 비친 눈썹 자동 보정: 앞머리 위 가로 선 칸 → 바로 위 머리색(모든 프레임, 검사 직전)
                brow_hair_ = (r3fix.hair_family(pal, spec["brow_hair_colors"]) if spec.get("brow_hair_colors") else hair_ids)
                prev = {n_: r_.copy() for n_, r_ in fr_.items()}
                r3log["v26_fix"] = {n_: c_ for n_, r_ in fr_.items()
                                    if (c_ := r3fix.fix_seethrough(r_, pal, brow_boxes, eye_boxes, brow_hair_))}
                r3log["v26_hl_trim"] = {n_: c_ for n_, r_ in fr_.items()     # 하이라이트 3칸 이상 → 빛 쪽 2칸만(G11 hl 1~2)
                                        if (c_ := r3fix.trim_highlights(r_, eye_boxes, epal_idx))}
                if spec.get("blush_fix"):              # b4: 코를 가로지르는 홍조 → 양 볼 타원만(r3fix.blush_cheeks), 지정 표정만
                    r3log["b4_blush_fix"] = {n_: r3fix.blush_cheeks(fr_["base"], fr_[n_], pal, skin_cols, P["mouth"][0], P["eye_l"], P["eye_r"],
                                                                    max(b_[3] for b_ in eye_boxes), P["mouth"][1], y_stop=mouth_box[1])
                                             for n_ in spec["blush_fix"] if n_ in fr_}
                for pa_ in pre_align:                  # G11 모양 검사(눈 맞춤 전 칸)도 같은 정리를 거친 칸으로
                    r3fix.trim_highlights(pa_, eye_boxes, epal_idx)
                for n_ in names[1:]:
                    if n_ in ship:
                        ship[n_] |= (fr_[n_] != prev[n_]) & (zone_face | extra.get(n_, nz))
                if (fr_["base"] != prev["base"]).any():
                    for n_ in names[1:]:
                        if n_ in ship:
                            o_ = ~ship[n_]
                            fr_[n_][o_] = fr_["base"][o_]
            if spec.get("closed_eye_clear"):           # b4 앞머리 긴 인물 soft: 감은 눈 아래 남은 base 흰자색(L≥88·채도<10) → 눈 상자 안 피부 최빈색(검사 직전, 저장 영역에)
                plc_ = r3fix._lab(pal / 255.0)
                wid_ = [i for i in range(len(pal)) if plc_[i, 0] >= 88 and np.hypot(plc_[i, 1], plc_[i, 2]) < 10]
                ebm_ = _box_mask([tuple(b_) for b_ in eye_boxes], grow=1)
                r3log["b4_closed_eye_clear"] = {}
                for n_ in spec["closed_eye_clear"]:
                    if n_ not in fr_:
                        continue
                    r_ = fr_[n_]
                    sk_ = r_[ebm_ & np.isin(r_, list(skin_cols))]
                    if not len(sk_):
                        continue
                    to_ = int(np.bincount(sk_).argmax())
                    w_ = ebm_ & np.isin(r_, wid_)
                    r_[w_] = to_
                    if n_ in ship:
                        ship[n_] |= w_
                    r3log["b4_closed_eye_clear"][n_] = int(w_.sum())
            if spec.get("face_line_dark"):             # b5 회색 발광 인물(v2.8): 얼굴 안 선(눈썹·입·감은 눈)은 외곽선 색 L ≤45
                fl_ = spec["face_line_dark"]           #   눈썹·눈·입 상자(1칸 여유) 안 무채(C<14) 중간 회색(45<L<피부L−15) → 선색, 모든 칸
                plf_ = r3fix._lab(pal / 255.0)
                to_ = snap_hex(pal, fl_.get("hex", "#2A3034"))
                skL_ = float(np.median(plf_[list(skin_cols), 0])) if len(skin_cols) else 90.0
                emit_ = {snap_hex(pal, h_) for h_ in spec.get("emit_colors", [])}
                mid_ = [i for i in range(len(pal)) if 45 < plf_[i, 0] < skL_ - 15 and np.hypot(plf_[i, 1], plf_[i, 2]) < 14 and i not in emit_]
                fbox_ = _box_mask([tuple(b_) for b_ in list(brow_boxes) + list(eye_boxes) + [mouth_box]], grow=1)
                r3log["b5_face_line_dark"] = {"to": rgb2hex(pal[to_]), "mid_colors": [rgb2hex(pal[i]) for i in mid_]}
                for n_, r_ in fr_.items():                # 표정이 base 와 다르게 그린 칸만(base 머리 그늘·천 무늬는 그대로)
                    if n_ == "base":
                        continue
                    w_ = fbox_ & np.isin(r_, mid_) & (r_ != fr_["base"])
                    r_[w_] = to_
                    if n_ in ship:
                        ship[n_] |= w_
                    r3log["b5_face_line_dark"][n_] = int(w_.sum())
                face_line_chk = (fbox_, mid_)
            if spec.get("blink_rows"):                 # b5(v2.8 깜빡임 칸): 깜빡이는 동안 앞머리 끝·그늘 띠가 움직이지 않게
                br_ = spec["blink_rows"]                #   base_rows: 이 행들은 모든 깜빡임 칸 = base(앞머리 끝 선),
                bl_names = [n_ for n_ in names if n_.startswith("blink")]   # band: src 칸의 그늘 띠(색·행)를 dst 칸의 피부 칸에 그대로
                r3log["b5_blink_rows"] = {}
                y0_, y1_ = br_.get("base_rows", [0, -1])
                for n_ in bl_names:
                    r_ = fr_[n_]
                    w_ = np.zeros((S, S), bool)
                    w_[y0_:y1_ + 1] = True
                    w_ &= (r_ != fr_["base"])
                    r_[w_] = fr_["base"][w_]
                    r3log["b5_blink_rows"][n_] = {"base_rows_px": int(w_.sum())}
                bd_ = br_.get("band")
                if bd_:
                    src_ = fr_[bd_["src"]]
                    cid_ = sorted({snap_hex(pal, h) for h in bd_["colors"]})
                    rows_ = np.zeros((S, S), bool)
                    rows_[bd_["rows"][0]:bd_["rows"][1] + 1] = True
                    for n_ in bd_["dst"]:
                        r_ = fr_[n_]
                        w_ = rows_ & np.isin(src_, cid_) & np.isin(r_, list(skin_cols))
                        r_[w_] = src_[w_]
                        r3log["b5_blink_rows"][n_]["band_px"] = int(w_.sum())
                for n_ in bl_names:
                    if n_ in ship:
                        ship[n_] |= (fr_[n_] != fr_["base"]) & zone_face
            if spec.get("touchup_last"):               # b6: 자동 보정(v25 잇기·v26·blink_rows) 뒤, 검사 직전 마지막 손보정 — 자동 잇기가 되돌리는 1칸 조각용. 형식은 touchup_final 과 같다
                prev = {n_: r_.copy() for n_, r_ in fr_.items()}
                r3log["b6_touchup_last_px"] = apply_touchup(allf, allf[0].copy(), pal, spec["touchup_last"], names)
                for n_ in names[1:]:
                    if n_ in ship:
                        ship[n_] |= (fr_[n_] != prev[n_]) & (zone_face | extra.get(n_, nz))
            v5 = r3fix.v25_frames(fr_, pal, *v5a, **v5k)
        for n, r, pa, inf in zip(names, allf, pre_align, r3info["infos"]):
            g = r3fix.g11_eyes(pa, pal, inf, epal_idx, v23=r4, cover=cover, pattern_ids=pat_ids, glow=glow_eye)
            fin = r3fix.g11_eyes(r, pal, inf, epal_idx, v23=r4, cover=cover, pattern_ids=pat_ids, glow=glow_eye)
            for e, ef in zip(g["eyes"], fin["eyes"]):
                if e.get("open"):
                    e["hl_px_final"] = ef["hl_px"]
                    e["pass"] = e["pass"] and 1 <= ef["hl_px"] <= (4 if glow_eye else 2)
            g["lr_before_align"] = g["lr"]
            g["lr"] = fin["lr"]
            if v25:                                    # v2.5 떨어진 속눈썹 조각(눈 본체에 안 붙은 2칸 이상 속눈썹색 덩어리) = 이물
                g["lash_frags"] = v5[n]["lash_frags"]
                if cover is not None and g["lr"] is not None and (cover & skip_eye).any():
                    g["lr"]["review"] = True           # 앞머리가 한쪽 눈 위를 덮어 위끝·높이를 비교할 수 없다 → 사람 판정
                    g["lr"]["pass"] = True
            g["pass"] = (all(e["pass"] for e in g["eyes"] if "pass" in e) and (g["lr"] is None or g["lr"]["pass"])
                         and not g.get("lash_frags"))
            g11[n] = g
        for n in spec.get("eye_asym", []):            # 일부러 짝짝이인 표정(윙크·한쪽 찡그림): 좌우 비교는 사람 판정
            if n in g11 and g11[n]["lr"] is not None:
                g11[n]["lr"]["review"] = True
                g11[n]["lr"]["pass"] = True
                g11[n]["pass"] = all(e["pass"] for e in g11[n]["eyes"] if "pass" in e) and not g11[n].get("lash_frags")
        r3fix.G12_HIDDEN = None
        if v25 and spec.get("v26_fix", True):          # v2.6: 비친 눈썹을 지운 자리(앞머리 색 틈)는 '가린 눈썹' — 틈으로 세지 않는다
            bh_ = (r3fix.hair_family(pal, spec["brow_hair_colors"]) if spec.get("brow_hair_colors") else hair_ids)
            hm_ = np.zeros((S, S), bool)
            for bb_, eb_ in zip(brow_boxes, eye_boxes):
                hm_[max(bb_[1], 0):max((eb_[1] + eb_[3]) // 2, 0), max(bb_[0], 0):min(bb_[2], S)] = True
            r3fix.G12_HIDDEN = (set(int(h) for h in bh_), hm_)
        g12 = {n: r3fix.g12_lines(r, pal, (r >= 0) & ~skip_g, skip_g) for n, r in zip(names, allf)}
        for n in v5:                                   # v2.5 표정 안쪽 선: 눈썹(가까운·먼)·입 선 조각 수 ≤ neutral(base) 같은 부위
            if v5[n].get("inner_frags") is not None:
                g12[n]["inner_frags"] = v5[n]["inner_frags"]
                g12[n]["inner_over"] = v5[n]["inner_over"]
                g12[n]["pass"] = bool(g12[n]["pass"] and not v5[n]["inner_over"])
        if r4:                                         # v2.3 G12: 고아 얼굴 상자 0·전체 ≤20, 얼굴 상자 안 1~2px 고립 선 조각 ≤2
            fbm = _box_mask([face_box])
            for n, r in zip(names, allf):
                om = r3fix.orphans(r, keep_o)
                sf = r3fix.small_line_frags(r, pal, frag_reg & ~nose_keep)
                g12[n].update({"orphans_total": int(om.sum()), "orphans_face": int((om & fbm).sum()),
                               "orphan_samples": [[int(x), int(y)] for y, x in zip(*np.nonzero(om))][:8],
                               "small_line_frags_face": len(sf), "small_frag_samples": sf[:6]})
                g12[n]["pass"] = bool(g12[n]["pass"] and om.sum() <= 20 and not (om & fbm).any() and len(sf) <= 2)
        g13 = {n: r3fix.g13_outline(r, pal, face_box, skip_gi, skin_cols, protect=eprot) for n, r in zip(names, allf)}
        if spec.get("g13_brow_2px"):                   # b7: 눈썹 2px 허용 — 눈썹 상자(+위로 up 행, 눈 상자 제외) 안 2×2 는 세로 3행 이상 선만 센다
            up_ = int(spec["g13_brow_2px"].get("up", 8))
            bz_ = np.zeros((S, S), bool)
            for b_ in brow_boxes:
                bz_[max(b_[1] - up_, 0):max(b_[3], 0), max(b_[0], 0):min(b_[2], S)] = True
            bz_ &= ~_box_mask(eye_boxes)
            for n, r in zip(names, allf):
                T_ = r3fix.inner_thick(r, pal, face_box, skip_gi, skin_cols)
                lm_ = np.isin(r, r3fix.line_cols(pal, 45.0))
                run_ = np.zeros((S, S), int)
                for x_ in range(S):
                    y_ = 0
                    while y_ < S:
                        if lm_[y_, x_]:
                            y2_ = y_
                            while y2_ < S and lm_[y2_, x_]:
                                y2_ += 1
                            run_[y_:y2_, x_] = y2_ - y_
                            y_ = y2_
                        else:
                            y_ += 1
                reg_ = r3fix._face_region(r, face_box, skip_gi & ~bz_, skin_cols) & bz_
                mm_ = lm_ & reg_
                sq_ = mm_[:-1, :-1] & mm_[1:, :-1] & mm_[:-1, 1:] & mm_[1:, 1:]
                t3_ = np.zeros((S, S), bool)
                t3_[:-1, :-1] = sq_ & ((run_[:-1, :-1] >= 3) | (run_[:-1, 1:] >= 3))
                if n != names[0]:                      # 표정이 그린 칸이 낀 2×2 만(base 의 머리 가닥은 base 판정 그대로 — 원래 눈썹 상자는 빼고 쟀다)
                    dif_ = (r != allf[0])
                    t3_[:-1, :-1] &= dif_[:-1, :-1] | dif_[1:, :-1] | dif_[:-1, 1:] | dif_[1:, 1:]
                else:
                    t3_ = T_ & bz_                     # base 는 원래 판정 그대로
                T2_ = (T_ & ~bz_) | t3_
                g_ = g13[n]
                g_["inner_2x2_brow2_excluded"] = int((T_ & bz_).sum()) + int((sq_ & ~t3_[:-1, :-1]).sum())
                g_["inner_2x2"] = int(T2_.sum())
                g_["inner_2x2_samples"] = [[int(x), int(y)] for y, x in zip(*np.nonzero(T2_))][:8]
                g_["pass"] = bool(g_["lit_over1"] == 0 and g_["shadow_over2"] == 0 and g_["black_edge_px"] == 0 and not T2_.any())
        for n in v5:                                   # v2.5 입 상자 2×2(입안 색·채운 입 속 제외 선색) — 모든 프레임
            q = v5[n]["mouth_2x2"]
            g13[n]["mouth_2x2"] = len(q)
            g13[n]["mouth_2x2_samples"] = q[:8]
            g13[n]["pass"] = bool(g13[n]["pass"] and not q)
        if v25:                                        # v2.6 G12 비친 눈썹: 눈썹 상자 안 앞머리 위 가로 선 ≥2칸 → 실패(모든 프레임)
            brow_hair = (r3fix.hair_family(pal, spec["brow_hair_colors"]) if spec.get("brow_hair_colors") else hair_ids)   # 옅은 머리 하이라이트가 흰 피부와 ΔE<20 인 인물(앞머리 긴 인물)은 머리 주색·그늘만
            for n, r in zip(names, allf):
                sb = r3fix.seethrough_brows(r, pal, brow_boxes, eye_boxes, brow_hair)
                g12[n]["seethrough_brow"] = len(sb)
                g12[n]["seethrough_samples"] = sb[:8]
                g12[n]["pass"] = bool(g12[n]["pass"] and len(sb) < 2)
            ny0, ny1 = max(b_[3] for b_ in eye_boxes), mouth_box[1]   # v2.6 홍조: 눈 상자 아래끝~입 상자 위끝, 코 기둥 = 입 중심 x ±2
            r3info["blush"] = {n: r3fix.blush_nose(allf[0], r, pal, skin_cols, P["mouth"][0], ny0, ny1)
                               for n, r in zip(names, allf) if n in res_e}
        r3info["gates"] = {"G11": g11, "G12": g12, "G13": g13}
        r3info["before"] = before
        bi = r3info["infos"][0]
        if bi and bi[0].get("open"):
            spec.setdefault("eye_near_w", bi[0].get("open_w160"))
        logs["r3"] = r3log

    if spec.get("hair_tint") and spec.get("hair_hex"):
        # 생성 모델이 머리 채도를 올린 경우 머리 색 무리(정수리 40행에 픽셀의 절반 이상이 있고
        # 그 영역의 4% 이상인 색, 가장 어두운 외곽선색 제외)를 같은 Lab 만큼 옮겨 최빈색을 사양 HEX 로. 다른 부위 색은 그대로
        op_ = base >= 0
        top_ = int(np.nonzero(op_.any(1))[0].min())
        reg = np.zeros_like(op_)
        reg[top_:top_ + 40] = True
        v, c = np.unique(base[reg & op_], return_counts=True)
        pl = _lab(pal / 255.0)
        mode_ = int(v[c.argmax()])
        darkest = int(pl[:, 0].argmin())
        fam = [int(k) for k, n in zip(v, c) if n >= 0.04 * c.sum() and k != darkest
               and (base[reg] == k).sum() >= 0.5 * (base == k).sum()]
        off = _lab(np.array(hex2rgb(spec["hair_hex"]), np.float32)[None] / 255.0)[0] - pl[mode_]
        for k in fam:
            pal[k] = np.clip(np.round(lab2rgb((pl[k] + off)[None, None].astype(np.float64))[0, 0] * 255), 0, 255).astype(np.uint8)
        r2log["hair_tint"] = {"mode_before": rgb2hex(np.round(lab2rgb(pl[mode_][None, None].astype(np.float64))[0, 0] * 255).astype(int)),
                              "family": [rgb2hex(pal[k]) for k in fam], "offset_lab": [round(float(x), 1) for x in off]}
        pal_path.write_text(json.dumps({"key": key, "colors": [rgb2hex(c) for c in pal]}, indent=1), encoding="utf-8")

    # 발광 인물: 발광색 → _M R, 회색 발광 인물 깜빡임 = Glow 눈 밝기 변화(편집 없음)
    emit = sorted({snap_hex(pal, h) for h in spec.get("emit_colors", [])})
    if spec.get("blink_mode") == "glow_dim" and emit:
        res_b = [glow_dim(base, pal, emit, eye_boxes, k) for k in (1, 2, 1)]
    amask = lambda r: auto_mask(r, pal, eye_boxes, face_box, emit=emit, metal_on=not spec.get("no_metal"))
    if not spec.get("spirit", True):                   # b3: 사람 인물(spec spirit: false)은 발광·금속·림 없음 — 기존 게임 _M 형식(거의 빈 마스크) 유지
        def amask(r, _f=amask):
            m = _f(r)
            m[..., :3] = 0
            return m
    alpha = int(spec.get("alpha", 255))                 # 금속 소품 형상 알파 85%(매니페스트 note: PNG 알파에 반영)
    # v2.7 얼굴·목 피부 상자 = 얼굴 상자 + 턱끝 아래 목(피부 계열 칸, 얼굴 상자 폭 안 턱끝+neck_rows 행까지) — 이 칸은 알파 255
    skin_box = np.zeros((S, S), bool)
    from scipy import ndimage
    if alpha < 255:
        # v2.8: 255 범위 = 얼굴 피부 덩어리 전체(이마 머리선·귀 포함) ∪ 두 눈 상자 ∪ 목.
        # 피부 칸은 얼굴 상자에 갇히지 않는다 — 턱+neck_rows 행 위, 얼굴 상자를 좌우 ear_grow(14)px 넓힌 띠 안의 피부 덩어리(≥8칸) 전부.
        # 구멍(눈·입·코·귀 안 선) 메움 + 피부에 닿은 선 1px(머리색 제외). 머리 칸은 217 그대로.
        y_end_ = min(int(P["chin"][1]) + int(spec.get("neck_rows", 14)), S)
        gx_ = int(spec.get("ear_grow", 14))
        band_ = np.zeros((S, S), bool)
        band_[:y_end_, max(face_box[0] - gx_, 0):min(face_box[2] + gx_, S)] = True
        sk_ = band_ & np.isin(base, list(skin_cols))
        lb_, n_ = ndimage.label(sk_)
        if n_:
            sz_ = ndimage.sum(sk_, lb_, range(1, n_ + 1))
            keep_ = [i + 1 for i, v in enumerate(sz_) if v >= 1]         # 윤곽 옆 1칸 피부도 255(짙은 선 칸 아래로 비침 0)
            m_ = ndimage.binary_fill_holes(np.isin(lb_, keep_))
            hair_ = np.isin(base, sorted({snap_hex(pal, h) for h in spec.get("hair_colors", [])}))
            m_ |= cv2.dilate(m_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~hair_ & band_
            m_ |= _box_mask([tuple(b) for b in eye_boxes])
            skin_box = ndimage.binary_fill_holes(m_) & (base >= 0)

    def A(rgba):
        if alpha >= 255:
            return rgba
        o = rgba.copy()
        o[..., 3] = np.where(o[..., 3] > 0, np.where(skin_box, 255, alpha), 0).astype(np.uint8)
        return o

    extras_out = {}
    if spec.get("iris_grid_extras"):
        extras_out = iris_grid_extras(key, spec["iris_grid_extras"], base, res_e, res_b, res_t, pal, eye_boxes, spec.get("glow", "#FFFFFF"))
        logs["iris_grid_extras"] = extras_out["log"]

    base_rgba = to_rgba(base, pal)
    baseM = amask(base)
    d1 = lambda m, k=1: cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1,) * 2, np.uint8)) > 0
    eye_u = np.zeros((S, S), bool)
    for k, r in enumerate(res_b):                      # r4: 저장 영역 = 정리·검사한 합성 영역(ship)
        eye_u |= (r != base) & (ship[f"blink{k}"] if r4 and f"blink{k}" in ship else d1(zone_blink))   # 회색 발광 인물 glow_dim 깜빡임은 편집 원화 없음 → 눈 상자
    mouth_u = np.zeros((S, S), bool)
    for k, r in enumerate(res_t):
        mouth_u |= (r != base) & (ship[f"talk{k}"] if r4 else d1(zone_mouth))
    eb, mb = _bbox(eye_u, 1), _bbox(mouth_u, 1)
    frames, framesM = [A(base_rgba)], [baseM]
    for k, r in enumerate(res_b + res_t):
        b = eb if k < len(res_b) else mb
        ov = np.zeros((S, S, 4), np.uint8)
        ovM = np.zeros((S, S, 4), np.uint8)
        ovM[..., 3] = 255
        if b:
            x0, y0, x1, y1 = b
            ov[y0:y1, x0:x1] = A(to_rgba(r, pal))[y0:y1, x0:x1]
            ovM[y0:y1, x0:x1] = amask(r)[y0:y1, x0:x1]
        frames.append(ov)
        framesM.append(ovM)
    while len(frames) < 7:
        frames.append(np.zeros((S, S, 4), np.uint8))
        framesM.append(np.dstack([np.zeros((S, S, 3), np.uint8), np.full((S, S), 255, np.uint8)]))
    bid = f"por_{key}_base"
    save_png(out / f"{bid}.png", np.concatenate(frames, 1))
    save_png(out / f"{bid}_M.png", np.concatenate(framesM, 1))
    files = [f"{bid}.png", f"{bid}_M.png"]
    glow_rgba = None
    if spec.get("glow"):
        ga = spec.get("glow_alpha", [150, 60])
        glow_rgba = glow_layer(base_rgba, spec["glow"], a1=ga[0], a2=ga[1])
        save_png(out / f"{bid}_glow.png", glow_rgba)
        files.append(f"{bid}_glow.png")
    expr_files, full, ovmasks, ovs = {}, {}, {}, {}
    neutral_m = d1(zone_eye | zone_mouth, 0) & (base >= 0)    # 기존 형식: neutral 도 눈·눈썹·입 픽셀을 담는다
    for e, r in [("neutral", base)] + list(res_e.items()):
        allowed = zone_face | extra.get(e, nz)
        zn = ship.get(e, ship_mask(e)) if r4 else (zones[e] if e in spec.get("face_minus_features", []) else d1(zones.get(e, zone_eye)))
        diff = neutral_m if e == "neutral" else ((r != base) & zn & allowed)
        ov = np.zeros((S, S, 4), np.uint8)
        ov[diff] = A(to_rgba(r, pal))[diff]
        save_png(out / f"por_{key}_{e}.png", ov)
        ovM = np.zeros((S, S, 4), np.uint8)
        ovM[..., 3] = 255
        ovM[diff] = amask(r)[diff]
        save_png(out / f"por_{key}_{e}_M.png", ovM)
        expr_files[e] = f"por_{key}_{e}.png"
        files += [expr_files[e], f"por_{key}_{e}_M.png"]
        full[e] = base_rgba.copy()
        full[e][diff] = to_rgba(r, pal)[diff]
        ovs[e] = (ov, (zn & allowed) if e != "neutral" else neutral_m)
        if e != "neutral":
            ovmasks[e] = (diff, allowed)
    for name, arr in extras_out.get("files", {}).items():       # 홍채 격자 scan(4칸)·unnamed(단독)·unnamed_glow
        save_png(out / name, arr)
        files.append(name)
    xywh = (lambda b: [int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] if b else None)
    blink_closed = res_b[1] if len(res_b) > 1 else None
    metrics = measure_v2(base, pal, ovmasks, P, face_box, eye_boxes, brow_boxes, mouth_box, drift,
                         log.get("orphans_kept", []), blink_closed)
    metrics["v2_1"] = measure_v21(base, pal, full, metrics, bg_rgb, frame_tried, frame_ok, spec.get("age", "adult"))
    ref_a = warp(key_background(load_rgba(src_dir / spec.get("alpha_from", spec["base"])), tol, pockets=False), M, size)[..., 3]
    ref160 = _blocks(ref_a[..., None], ss).mean(2)[..., 0] > 0.5
    sh_cut = locals().get("sh_cut")
    if sh_cut is not None:                            # 의도한 어깨 깎기는 G2 실루엣 기준에서도 뺀다
        ref160 &= ~sh_cut
    gates = gates_v22(key, spec, base, pal, full, ovs, res_e, P, tgt, face_box, eye_boxes, metrics, bg_rgb, ref160,
                      glow_rgba, amask, alpha)
    if r3:
        for g, per in r3info["gates"].items():
            bad = [n for n, v in per.items() if not v["pass"]]
            gates["items"][g] = {"pass": not bad, "failed_frames": bad, "base": per["base"],
                                 "frames": {n: {k: v for k, v in d.items() if k in ("pass", "eyes", "lr", "hl_px", "outline_closed",
                                            "gaps_left", "lit_over1", "shadow_over2", "black_edge_px", "inner_2x2", "n_open",
                                            "orphans_total", "orphans_face", "small_line_frags_face", "orphan_samples",
                                            "small_frag_samples", "inner_2x2_samples", "open_samples", "samples", "gap_samples",
                                            "lash_frags", "inner_frags", "inner_over", "mouth_2x2", "mouth_2x2_samples",
                                            "seethrough_brow", "seethrough_samples")}
                                            for n, d in per.items()}}
        if r4:                                         # J15 옷·피부 분리, J16 바탕 분리
            probes = [tuple(v / ss for v in map_pt(M, q)) for q in spec.get("cloth_probe_src", [])]
            gates["items"]["J15"] = r3fix.j15_cloth_skin(base, pal, skin_cols, face_box, probes)
            if gates["items"]["J15"]["pass"] is None:
                gates["items"]["J15"]["pass"] = True
            if spec.get("j15_face_sep"):               # v2.7 회색 발광 인물 예외: 한 색 몸(디자인 설정) — J15 대신 면 분리(얼굴 피부 경계에 선 또는 ΔL ≥8)
                fs_ = r3fix.face_sep(base, pal, skin_cols, face_box)
                gates["items"]["J15"] = {**fs_, "replaced_by": "face_sep(v2.7)", "j15_cloth_skin": gates["items"]["J15"],
                                         "pass": bool(fs_["pass"] is not False)}
            tl = {n: r3fix.teeth_lines(r, pal, mouth_box, skin_ids=skin_cols) for n, r in zip(names, allf)}   # v2.7 이 사이 선 ≤1줄·칸막이 0
            tl = {n: v for n, v in tl.items() if not v.get("na")}
            gates["items"]["TEETH"] = {"pass": all(v["pass"] for v in tl.values()), "frames": tl,
                                       "failed_frames": [n for n, v in tl.items() if not v["pass"]]}
            if spec.get("face_line_dark") and locals().get("face_line_chk"):   # b5 회색 발광 인물 v2.8: 얼굴 안 선 L ≤45(중간 회색 선 칸 0)
                fb_, mid_ = face_line_chk
                fl_cnt = {n: int((fb_ & np.isin(r, mid_) & (r != allf[0])).sum()) for n, r in zip(names, allf) if n != "base"}
                gates["items"]["FACELINE"] = {"rule": "v2.8 회색 발광 인물 얼굴 안 선 L ≤45(표정이 바꾼 칸)", "mid_colors": [rgb2hex(pal[i]) for i in mid_],
                                              "frames": fl_cnt, "failed_frames": [n for n, v in fl_cnt.items() if v],
                                              "pass": not any(fl_cnt.values())}
            if spec.get("v29", True):                  # v2.9: HAIR_ON_COSTUME · 감은 눈·다문 입 1px(LINE1PX) · 입 안 L ≤15 금지(MOUTH_BLACK)
                hoc_ = spec.get("hair_on_costume", {})
                hid_ = hair_ids if hair_ids else r3fix.hair_family(pal, spec.get("hair_colors", []))
                if hid_:
                    gates["items"]["HAIR_ON_COSTUME"] = v29_hair_on_costume(
                        allf[0], pal, hid_, int(hoc_.get("y0", round(P["chin"][1]) + 4)),
                        keep=_box_mask([tuple(b_) for b_ in hoc_["keep"]]) if hoc_.get("keep") else None)
                of_ = {n_: [bool(e_.get("open")) for e_ in g11[n_]["eyes"]] for n_ in names if n_ in g11}
                ebg_ = [(b_[0] - 1, b_[1] - 2, b_[2] + 1, b_[3] + 2) for b_ in eye_boxes]
                gates["items"].update(v29_frames(names, allf, pal, ebg_, mouth_box, skin_cols, open_flags=of_))
            if alpha < 255:                            # v2.7 금속 소품: 얼굴·목 피부 상자 알파 255(배경이 눈·입 위로 비치지 않게)
                fl_ = [frames[0]] + [o_ for o_ in frames[1:]] + [ov_ for ov_, _ in ovs.values()]
                bad_ = sum(int(((f_[..., 3] > 0) & (f_[..., 3] < 255) & skin_box).sum()) for f_ in fl_)
                bad_by_ = {n_: int(((f_[..., 3] > 0) & (f_[..., 3] < 255) & skin_box).sum())
                           for n_, f_ in zip(["base"] + [f"frame{i}" for i in range(1, len(frames))] + list(ovs), fl_)}
                gates["items"]["ALPHA"] = {"rule": "v2.8 얼굴 피부 덩어리(이마·귀)∪두 눈 상자∪목", "body_alpha": alpha,
                                           "skin_box_px": int(skin_box.sum()), "skin_box_not255": bad_,
                                           "failed_frames": [n_ for n_, v_ in bad_by_.items() if v_], "pass": bad_ == 0}
            gates["items"]["J16"] = r3fix.j16_bg_sep(base_rgba, P["chin"][1])
            gates["items"]["J14"] = j14_ratio(spec, base_rgba, P, tgt, gates["items"])
            if spec.get("g8_ref"):                     # v2.3·v2.5 G8 상대: 기준 인물(얼굴 묶음마다 정한 기준 인물 판) 출력의 J14 와 비교
                gates["items"]["G8"] = g8_relative(gates["items"]["J14"], spec["g8_ref"])
            if r3info.get("blush") is not None:        # v2.6 홍조: 코 기둥(입 중심 x ±2)을 가로지르는 홍조 띠 행 0(모든 표정)
                bl = {n: v for n, v in r3info["blush"].items() if v["blush_px"]}
                gates["items"]["BLUSH"] = {"pass": all(v["pass"] for v in bl.values()), "frames": bl,
                                           "failed_frames": [n for n, v in bl.items() if not v["pass"]]}
            if glow_rgba is not None and spec.get("glow_outline_gate"):   # 회색 발광 인물 예외: G12 닫힘·G13 두께를 glow 층 바깥선으로
                gates["items"]["GLW"] = r3fix.glow_outline(base_rgba[..., 3], glow_rgba)
        gates["failed"] = [g for g, v in gates["items"].items() if not v["pass"]]
        gates["pass"] = not gates["failed"]
        st = out / "_r3stages"
        st.mkdir(parents=True, exist_ok=True)
        save_png(st / f"por_{key}_base_before.png", to_rgba(r3info["before"], pal))
        save_png(st / f"por_{key}_base_after.png", to_rgba(base, pal))
    metrics["gates_v22"] = gates
    mba = mb                                            # 제안 입 상자: talk 칸 차이 영역. 위끝이 눈 상자 안이면 눈 상자 아래로 자른다
    if eb and mb and mb[1] < eb[3] < mb[3]:             # (talk 원화가 눈 둘레까지 바뀌면 두 상자가 겹쳐 뺨 색을 못 잡는다)
        mba = (mb[0], eb[3], mb[2], mb[3])
        print(f"[주의] {key}: talk 차이 영역이 눈 상자와 겹친다 — 제안 mouth_box 위끝을 {mb[1]}→{eb[3]} 로 자름(원래 값 _mouth_box_talkdiff)")
    anchors = {"eye_box": xywh(eb), "mouth_box": xywh(mba), "coord": "px, 좌상단 원점 [x,y,w,h]",
               "_face_box_r1": xywh(face_box)}
    if mba is not mb:
        anchors["_mouth_box_talkdiff"] = xywh(mb)
    info = {
        "key": key, "size": [S, S], "ppu": 32, "pivot": [0.5, 0.5], "filter": "Point", "version": f"aipx {spec.get('label', 'r1')}",
        "base": {"file": f"{bid}.png", "mask": f"{bid}_M.png",
                 "frames": {"0": "베이스", "1-3": "깜빡임(반감김·감김·거의 뜸, 눈 상자)", "4-6": "입(다묾·반·벌림, 입 상자)"}},
        "expressions": expr_files, "anchors_proposal": anchors,
        "palette": [rgb2hex(c) for c in pal], "method": method,
        "transform": {"landmarks_src": spec["landmarks"],
                      "landmarks_160": {k: [round(v[0], 1), round(v[1], 1)] for k, v in P.items()},
                      "target": tgt, "affine_ss": M.tolist(), "ss": ss},
        "source": {"dir": str(src_dir), "base": spec["base"], "expressions": spec.get("expressions"),
                   "blink": spec.get("blink"), "talk": spec.get("talk")},
        "log": logs, "metrics_v2": metrics, "files": files,
    }
    (out / f"por_{key}.info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=_jd),
                                              encoding="utf-8")
    (out / f"anchors_proposal_{key}.json").write_text(
        json.dumps({f"por_{key}": {"anchors": anchors}}, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")
    (out / f"gates_{key}.json").write_text(json.dumps(gates, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")
    print(f"[{key}] {spec.get('label', 'r1')} colors={log['colors_used']} anchors={anchors} v2_1={metrics['v2_1']['summary']}")
    print(f"[{key}] G1~G13: {'통과' if gates['pass'] else '실패 ' + ','.join(gates['failed'])} "
          + " ".join(f"{g}={'O' if v['pass'] else 'X'}{'?' if v.get('review') else ''}" for g, v in gates['items'].items()))
    if compare:
        previews_portrait(out, key, spec, base_c, exprs, pal, ss, stages, base_rgba,
                          {e: full[e] for e in exprs}, res_e, method, eye_boxes, mouth_box)
    return info


# ================================================================== 비교 시트
def _x(a: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(a, k, 0), k, 1)


def _on_bg(rgba: np.ndarray, bg=(118, 118, 124)) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + np.array(bg) * (1 - a)).astype(np.uint8)


def _hd_view(canvas: np.ndarray, ss: int, k: int) -> np.ndarray:
    """원화를 같은 화각으로 k배 표시 크기에 맞춰(부드럽게) — 비교용 '원화' 칸."""
    f = ss // k
    pm = canvas.copy()
    pm[..., :3] *= pm[..., 3:4]
    b = _blocks(pm, f).mean(2)
    rgb = b[..., :3] / np.maximum(b[..., 3:4], 1e-4)
    return np.round(np.concatenate([rgb, b[..., 3:4]], -1) * 255).astype(np.uint8)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


def _row(imgs, gap=6):
    h = max(i.shape[0] for i in imgs)
    parts = []
    for i in imgs:
        p = np.full((h, i.shape[1], 3), 40, np.uint8)
        p[:i.shape[0]] = i
        parts += [p, np.full((h, gap, 3), 40, np.uint8)]
    return np.concatenate(parts[:-1], 1)


def previews_portrait(out, key, spec, base_c, exprs, pal, ss, stages, base_rgba, full, res_e, method,
                      eye_boxes, mouth_box):
    k = 4
    # 1) 원화 | 픽셀화 직후 | 보정 후 (베이스 + 표정)
    for name, c, fin in [("base", base_c, base_rgba)] + [(e, exprs[e], full[e]) for e in exprs]:
        raw = to_rgba(downsample(c, quantize(c, pal), pal, ss, method), pal)
        row = _row([_label(_on_bg(_hd_view(c, ss, k)), "HD"), _label(_on_bg(_x(raw, k)), "raw " + method),
                    _label(_on_bg(_x(fin, k)), "fixed")])
        save_png(out / f"cmp_{key}_{name}_x4.png", row)
    # 2) 축소 방식 비교(보정 전)
    q = quantize(base_c, pal)
    cells = [_label(_on_bg(_hd_view(base_c, ss, k)), "HD")]
    for m in METHODS:
        cells.append(_label(_on_bg(_x(to_rgba(downsample(base_c, q, pal, ss, m), pal), k)), m))
    save_png(out / f"methods_{key}_x4.png", _row(cells))
    # 3) 보정 단계(얼굴 확대 ×8)
    xs = [b[0] for b in eye_boxes] + [mouth_box[0]]
    ys = [b[1] for b in eye_boxes] + [mouth_box[1]]
    x0, y0 = max(min(xs) - 14, 0), max(min(ys) - 16, 0)
    x1, y1 = min(x0 + 64, 160), min(y0 + 56, 160)
    hd = _hd_view(base_c, ss, 8)[y0 * 8:y1 * 8, x0 * 8:x1 * 8]
    cells = [_label(_on_bg(hd), "HD")]
    lg = stages["log"]
    names = [("raw", "1 raw"), ("aa", f"2 aa -{lg['aa_fixed']}"), ("orph", f"3 orph -{lg['orphans_removed']}"),
             ("key", f"4 key +{lg['rescued']} line{lg['strokes']} brow{lg.get('brow_traced', 0)}"), ("out", "5 outline")]
    if "clean" in stages:
        names.append(("clean", f"6 clean -{lg.get('final_orphans_fixed', 0)}"))
    for s, t in names:
        cells.append(_label(_on_bg(_x(to_rgba(stages[s], pal)[y0:y1, x0:x1], 8)), t))
    rows = [_row(cells[:4]), _row(cells[4:])]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 6), (0, w - r.shape[1]), (0, 0)), constant_values=40) for r in rows]
    save_png(out / f"stages_{key}_face_x8.png", np.concatenate(rows, 0))
    # 4) 팔레트 띠
    sw = np.repeat(np.repeat(pal[None], 24, 0), 24, 1)
    save_png(out / f"palette_{key}.png", sw)


# ================================================================== CG
def run_cg(spec_path: Path, out: Path, method: str, compare: bool, allow_assets: bool):
    spec = C.load_json(spec_path, "스펙 파일")
    check_out_dir(out, allow_assets)
    key, ss = spec["key"], spec.get("ss", 4)
    W, H = 640, 360
    src = load_rgba(Path(spec["src"]))
    bg = np.array(hex2rgb(spec.get("bg", "#808080")), np.float32) / 255
    src[..., :3] = src[..., :3] * src[..., 3:4] + bg * (1 - src[..., 3:4])
    src[..., 3] = 1
    x, y, w, h = spec.get("crop") or _center169(src.shape[1], src.shape[0])
    crop = src[y:y + h, x:x + w]
    canvas = cv2.resize(crop, (W * ss, H * ss), interpolation=cv2.INTER_AREA if w > W * ss else cv2.INTER_LINEAR)
    pal = fit_palette([canvas], spec.get("colors", 64), spec.get("pin"))
    stages = {}
    img, raw, log = process(canvas, pal, ss, method, outline=False, stages=stages)
    out.mkdir(parents=True, exist_ok=True)
    rgba = to_rgba(img, pal)
    save_png(out / f"{key}.png", rgba)
    Mk = np.zeros((H, W, 4), np.uint8)
    Mk[..., 3] = 255
    save_png(out / f"{key}_M.png", Mk)
    (out / f"palette_{key}.json").write_text(json.dumps({"key": key, "colors": [rgb2hex(c) for c in pal]}, indent=1),
                                             encoding="utf-8")
    print(f"[{key}] {method} log={log}")
    if compare:
        k = 2
        hd = _hd_view(canvas, ss, k)[..., :3]
        row = [_label(hd, "HD"), _label(_x(to_rgba(raw, pal), k)[..., :3], "raw " + method),
               _label(_x(rgba, k)[..., :3], "fixed")]
        save_png(out / f"cmp_{key}_x2.png", np.concatenate([np.pad(r, ((0, 6), (0, 0), (0, 0)), constant_values=40)
                                                             for r in row], 0))
        # 일부 ×4 확대(가운데 160×90)
        cx, cy = W // 2 - 80, H // 2 - 45
        hd4 = _hd_view(canvas, ss, 4)[cy * 4:(cy + 90) * 4, cx * 4:(cx + 160) * 4, :3]
        save_png(out / f"cmp_{key}_crop_x4.png",
                 _row([_label(hd4, "HD"), _label(_x(to_rgba(raw, pal)[cy:cy + 90, cx:cx + 160], 4)[..., :3], "raw"),
                       _label(_x(rgba[cy:cy + 90, cx:cx + 160], 4)[..., :3], "fixed")]))
    return log


def _center169(w, h):
    if w / h > 16 / 9:
        nw = int(h * 16 / 9)
        return ((w - nw) // 2, 0, nw, h)
    nh = int(w * 9 / 16)
    return (0, (h - nh) // 2, w, nh)


# ================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["portrait", "cg"])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=METHODS, default="mode_line")
    ap.add_argument("--compare", action="store_true", help="원화|직후|보정 비교 PNG 도 만든다")
    ap.add_argument("--allow-assets", action="store_true", help="게임 에셋 폴더에 쓰기 허용(검수 후 반영 때만)")
    ap.add_argument("--publish", type=Path, help="--out(미리보기)에 만든 뒤 자동 검사(gates_KEY.json pass: G1~G10·J9, R6 은 스펙에 있을 때)가 통과할 때만 이 게임 폴더(<portraits>/KEY)로 복사하고"
                                                 " 매니페스트 por_KEY 항목을 갱신(--allow-assets 필요). 실패하면 복사하지 않고 종료 코드 2."
                                                 " 실패를 예외로 승인했으면 manifest_add.py --accept-fail")
    a = ap.parse_args()
    if a.kind == "portrait":
        spec = C.load_json(a.spec, "스펙 파일")
        fn = run_portrait_r1 if spec.get("version") in ("r1", "r2", "b1", "r3", "r4", "r5") else run_portrait
        if a.publish:
            check_out_dir(a.publish, a.allow_assets)
            check_out_dir(a.out, False)                  # 미리보기는 게임 폴더 밖
        info = fn(a.spec, a.out, a.method, a.compare, a.allow_assets and not a.publish)
        if a.publish:
            g = info["metrics_v2"]["gates_v22"]
            if not g["pass"]:
                print(f"[중단] {spec['key']}: 자동 검사 실패 {g['failed']} — {a.publish} 에 쓰지 않았다", file=sys.stderr)
                sys.exit(2)
            import shutil
            a.publish.mkdir(parents=True, exist_ok=True)
            for f in info["files"]:
                shutil.copy2(a.out / f, a.publish / f)
            print(f"[반영] {spec['key']}: {len(info['files'])} 파일 → {a.publish}")
            import manifest_add                          # 매니페스트 por_{key} 항목도 만들거나 갱신(blink·anchors 는 지킨다)
            check_out_dir(C.MANIFEST, a.allow_assets)
            manifest_add.update_manifest(spec["key"], info, a.publish)
            print(f"[반영] 매니페스트 {C.MANIFEST} 의 por_{spec['key']}")
    else:
        run_cg(a.spec, a.out, a.method, a.compare, a.allow_assets)


if __name__ == "__main__":
    C.cli_main(main)
