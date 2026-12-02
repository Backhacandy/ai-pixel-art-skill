"""배경 원화 → 픽셀 레이어 변환(패럴럭스 레이어·타일셋).

  python bg_pixel.py ../specs/bg_example_street.json [--batch bg_r2]   # <preview>/{batch|설정 bg_preview}/{place}/ 에 레이어·타일셋·_N·check.json
  - 원화(src)는 설정 art_src/bg 기준, base·signs_from(지금 게임 그림)은 설정 asset_root 기준 상대 경로.

스펙(JSON) 필드
  place, size [1280,360], groundLinePx 64, colors(공용 팔레트 색 수), haze(원경 안개 색 HEX)
  layers.{레이어 이름(예: far, mid)}: src(원화 1장 또는 mid 는 [왼쪽, 오른쪽]), mode
    - "tile"   : 원화 → 640×360(16:9 가운데/아래 자르기) → 좌우 이음매 교차 혼합 → 2번 이어 1280
    - "halves" : 왼쪽·오른쪽 원화를 각각 바닥선(자동 검출)이 y=360-groundLinePx 에 오도록 잘라 640×360 → 이어 1280
  haze(0~1): 안개 색으로 섞는 비율(멀수록 크게 — 대비 낮춤), gain: 밝기 배율, chroma: 마젠타 크로마 → 투명
    suffix(필수): 출력 이름 env_{place}_parallax_{suffix}.png, anchor: bottom|center(자르기 기준), blend: 이음매 혼합 열 수
    normal: true 면 그 레이어의 노멀맵 env_{place}_parallax_{suffix}_N.png 도 쓴다(없거나 false 면 _N 없음)
    signs·signs_from, pilaster: 선택(간판 칸 옮기기·기둥 그리기)
  tiles(선택, 있을 때만 타일셋을 만든다): src(텍스처 원화, art_src/bg 기준), base(지금 타일셋 PNG, asset_root 기준 —
    바꾸지 않는 칸은 그대로), top·fill(덮을 칸 번호 목록, 16열 기준), lip([밝은 턱 RGB, 그늘 RGB]), gain, contrast
    → env_{place}_tileset.png 와, base 옆에 {base}_N.png 가 있으면 바꾼 칸만 새로 계산한 env_{place}_tileset_N.png

처리(레이어 공통): 크로마 알파 → BOX 축소 → 안개·밝기 → 공용 팔레트(모든 레이어 Lab k-means, 디더링 없음)
  → 외톨이 픽셀 정리(8이웃에 같은 색 없음 → 이웃 최빈색) → 알파 0/255.
검사(check.json): seam(이어 붙인 자리·되풀이 자리 좌우 열 차이 vs 안쪽 이웃 열 차이 평균), orphan 수, 색 수,
  band_L(캐릭터 띠 y=230~295 의 평균 밝기 L*) — 캐릭터 대비 판단 기준은 프로젝트가 정한다(예: 띠 L 이 캐릭터보다 낮을 것).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import aipx_config as C

HERE = Path(__file__).resolve().parent
SPR = C.ASSET_ROOT                                   # spec 의 base·signs_from 상대 경로 기준
ART = C.ART / "bg"


def lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = (c @ np.array([0.4124, 0.3576, 0.1805])) / 0.95047
    y = c @ np.array([0.2126, 0.7152, 0.0722])
    z = (c @ np.array([0.0193, 0.1192, 0.9505])) / 1.08883
    f = lambda t: np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    fx, fy, fz = f(x), f(y), f(z)
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], -1)


def hexrgb(h):
    return np.array([int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.float64)


def chroma_alpha(a: np.ndarray) -> np.ndarray:
    """마젠타(#FF00FF) 거리로 알파. 가장자리 분홍 번짐은 G 를 R·B 쪽으로 눌러 지운다."""
    r, g, b = [a[..., i].astype(np.float64) for i in range(3)]
    mag = np.minimum(r, b) - g                       # 마젠타 정도
    alpha = np.clip(1 - (mag - 60) / 90, 0, 1)       # mag>=150 → 0, <=60 → 1
    sp = np.clip(np.minimum(r, b) - g, 0, None)      # 번짐 제거: R·B 를 G 쪽으로
    out = a[..., :3].astype(np.float64).copy()
    out[..., 0] -= sp * (1 - alpha) * 0.9
    out[..., 2] -= sp * (1 - alpha) * 0.9
    return np.dstack([np.clip(out, 0, 255), alpha * 255])


def floor_row(img: np.ndarray, lo=0.6, hi=0.9) -> int:
    """바닥선 = 아래쪽 60~90% 에서 위아래 행 평균 밝기 차가 가장 큰 행(벽→통로 앞면 경계)."""
    L = img[..., :3].astype(np.float64).mean(-1).mean(1)
    h = len(L)
    rows = range(int(h * lo), int(h * hi))
    return max(rows, key=lambda y: abs(L[y + 3:y + 9].mean() - L[y - 8:y - 2].mean()))


def shrink(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    """프리멀티플라이 BOX 축소(투명 가장자리가 검게 번지지 않게)."""
    a = arr[..., 3:4] / 255
    pm = np.dstack([arr[..., :3] * a, arr[..., 3:4]]).astype(np.float32)
    ch = [np.asarray(Image.fromarray(pm[..., i]).resize((w, h), Image.BOX)) for i in range(4)]
    o = np.dstack(ch).astype(np.float64)
    al = o[..., 3:4] / 255
    o[..., :3] = np.where(al > 0.01, o[..., :3] / np.maximum(al, 1e-6), 0)
    return o


def crop_tile(src: Path, chroma: bool, anchor: str, n: int) -> np.ndarray:
    im = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64)
    a = chroma_alpha(im) if chroma else im
    H, W = a.shape[:2]
    hh = int(round(W * 360 / (640 + n)))
    y0 = H - hh if anchor == "bottom" else (H - hh) // 2
    return periodic(shrink(a[y0:y0 + hh], 640 + n, 360), n)


def crop_half(src: Path, ground: int) -> tuple[np.ndarray, int]:
    im = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64)
    f = floor_row(im)
    s = im.shape[1] / 640
    y0 = int(round(f - (360 - ground) * s))
    y1 = y0 + int(round(360 * s))
    if y1 > im.shape[0]:                              # 아래가 모자라면 마지막 행을 늘려 채운다(통로 앞면)
        im = np.concatenate([im, np.repeat(im[-1:], y1 - im.shape[0], 0)], 0)
    return shrink(chroma_alpha(im[max(y0, 0):y1]), 640, 360), f


def periodic(t: np.ndarray, n: int, axis: int = 1) -> np.ndarray:
    """되풀이 이음매 제거: 길이 L+n 으로 줄인 그림의 넘친 n 줄(L 다음에 자연스럽게 이어지는 줄)을
    처음 n 줄과 교차 혼합해 길이 L 로 만든다 → 마지막 줄 다음에 첫 줄이 이어진다."""
    t = np.moveaxis(t, axis, 0)
    L = t.shape[0] - n
    o = t[:L].copy()
    for i in range(n):
        k = (i + 1) / (n + 1)
        o[i] = t[L + i] * (1 - k) + t[i] * k
    return np.moveaxis(o, 0, axis)


def match_stats(src: np.ndarray, ref: np.ndarray, rows: slice) -> np.ndarray:
    """오른쪽 반을 왼쪽 반 벽 색에 맞춘다(채널별 평균·표준편차, 벽 띠 행만으로 계산)."""
    o = src.copy()
    for c in range(3):
        s, r = src[rows, :, c], ref[rows, :, c]
        ms, ss = s[src[rows, :, 3] > 128].mean(), s[src[rows, :, 3] > 128].std() + 1e-6
        mr, sr = r[ref[rows, :, 3] > 128].mean(), r[ref[rows, :, 3] > 128].std()
        o[..., c] = (src[..., c] - ms) * (sr / ss) + mr
    o[..., :3] = np.clip(o[..., :3], 0, 255)
    return o


def kmeans(X: np.ndarray, k: int, it=25, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), 1)]
    for _ in range(k - 1):                            # k-means++ 시작점
        d = ((X[:, None] - C[None]) ** 2).sum(-1).min(1)
        C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
    for _ in range(it):
        lbl = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[lbl == i].mean(0) if (lbl == i).any() else C[i] for i in range(k)])
    return C


def quantize(rgba: np.ndarray, pal_rgb: np.ndarray, pal_lab: np.ndarray) -> np.ndarray:
    o = np.zeros(rgba.shape[:2] + (4,), np.uint8)
    m = rgba[..., 3] >= 128
    L = lab(rgba[..., :3][m])
    idx = np.concatenate([((L[i:i + 20000, None] - pal_lab[None]) ** 2).sum(-1).argmin(1) for i in range(0, len(L), 20000)])
    o[..., :3][m] = pal_rgb[idx]
    o[..., 3][m] = 255
    return o


def clean_orphans(o: np.ndarray, wrap: bool) -> int:
    """8이웃에 같은 색이 없는 불투명 픽셀 → 이웃 최빈색(2번 반복). 고친 수를 돌려준다."""
    tot = 0
    for _ in range(2):
        key = (o[..., 0].astype(np.int64) << 24) | (o[..., 1].astype(np.int64) << 16) | (o[..., 2].astype(np.int64) << 8) | o[..., 3]
        P = np.pad(key, 1, mode="wrap" if wrap else "edge")
        H, W = key.shape
        nb = np.stack([P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], -1)
        lone = (o[..., 3] == 255) & ~(nb == key[..., None]).any(-1)
        ys, xs = np.nonzero(lone)
        for y, x in zip(ys, xs):
            v, c = np.unique(nb[y, x], return_counts=True)
            best = v[c.argmax()]
            o[y, x] = [(best >> 24) & 255, (best >> 16) & 255, (best >> 8) & 255, best & 255]
        tot += len(ys)
    return tot


def seam_score(o: np.ndarray, x: int) -> dict:
    """x-1 과 x 열(되풀이면 x=0 → 마지막 열과 첫 열) 차이 / 안쪽 이웃 열 차이 평균. 1 근처면 이음매가 안 보인다."""
    w = o.shape[1]

    def f(a, b):                                         # 두 열이 다 투명하면(가장자리가 빈 far 레이어 등) 잴 것이 없다 → None
        m = (o[:, a % w, 3] > 0) | (o[:, b % w, 3] > 0)
        return float(np.abs(lab(o[:, a % w, :3]) - lab(o[:, b % w, :3]))[..., 0][m].mean()) if m.any() else None
    inner = [v for v in (f(x - 3 + i, x - 2 + i) for i in (0, 4)) if v is not None]
    seam = f(x - 1, x)
    return {"x": x, "dL_seam": None if seam is None else round(seam, 2),
            "dL_inner": round(float(np.mean(inner)), 2) if inner else None}


def sprite_L(f: str) -> float:
    a = np.asarray(Image.open(SPR / f).convert("RGBA"))
    return float(lab(a[..., :3][a[..., 3] > 128].astype(np.float64))[:, 0].mean())


def pilaster(q: np.ndarray, w: int, floor: int, pal: np.ndarray):
    """이어 붙인 자리(x=640)·되풀이 자리(x=0)에 콘크리트 기둥(폭 w)을 세워 이음매를 덮는다.
    색은 팔레트에서 벽 띠 평균색 기준 밝게/중간/어둡게/윤곽 4단을 고른다."""
    band = q[200:floor - 4, :, :3][q[200:floor - 4, :, 3] > 0].astype(np.float64)
    base = lab(band).mean(0)
    pl = lab(pal.astype(np.float64))
    pick = lambda dl: pal[((pl - (base + [dl, 0, 0])) ** 2 * [1, 3, 3]).sum(-1).argmin()]
    hi, mid, dk, ol = pick(10), pick(4), pick(-8), pick(-20)
    W = q.shape[1]
    for cx in (0, W // 2):
        for i in range(w):
            x = (cx - w // 2 + i) % W
            col = ol if i in (0, w - 1) else hi if i in (1, 2) else dk if i in (w - 3, w - 2) else mid
            q[:floor, x, :3] = col
            q[:floor, x, 3] = 255
        for i in range(w + 2):                         # 기둥 밑동 띠(바닥 위 3px)
            x = (cx - w // 2 - 1 + i) % W
            q[floor - 3:floor, x, :3] = dk
            q[floor - 3, x, :3] = hi


def signs(q: np.ndarray, items: list, old_path: Path, pal: np.ndarray):
    """지금 배경의 한글 표지판 글자를 새 판에 옮겨 찍는다(원화 AI 는 글자를 못 쓰므로 글자만 옮긴다).
    mode "dark": 옛 판 안에서 판 중간 밝기보다 25 이상 어두운 픽셀 = 글자 → 새 판 가운데에 팔레트 가장 어두운 갈색으로.
    mode "light": 옛 벽 위 밝은 글자 → 새 벽에는 어둡게. mode "patch": 옛 영역을 통째로 붙임(작은 문 번호판)."""
    old = np.asarray(Image.open(old_path).convert("RGBA"))
    pl = lab(pal.astype(np.float64))
    ink = pal[((pl - [22, 4, 8]) ** 2).sum(-1).argmin()]
    for it in items:
        ox, oy, ow, oh = it["old"]
        crop = old[oy:oy + oh, ox:ox + ow]
        if it.get("mode") == "patch":
            nx, ny = it["new"][:2]
            m = crop[..., 3] > 0
            q[ny:ny + oh, nx:nx + ow][m] = crop[m]
            continue
        L = lab(crop[..., :3].astype(np.float64))[..., 0]
        med = np.median(L)
        m = (L < med - 25) if it.get("mode", "dark") == "dark" else (L > med + 25)
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        nx, ny, nw, nh = it["new"]
        dx = nx + (nw - (xs.max() - xs.min() + 1)) // 2 - xs.min()
        dy = ny + (nh - (ys.max() - ys.min() + 1)) // 2 - ys.min()
        q[ys + dy, xs + dx, :3] = ink
        q[ys + dy, xs + dx, 3] = 255


def normal_map(o: np.ndarray, strength=1.2) -> np.ndarray:
    """밝기를 높이로 본 약한 노멀맵(지금 중경 _N 과 같은 RGBA, 평평 = 128,128,255)."""
    h = lab(o[..., :3])[..., 0] / 100 * (o[..., 3] > 0)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.dstack([-gx, gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    N = np.clip((n * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    return np.dstack([N, np.where(o[..., 3] > 0, 255, 0).astype(np.uint8)])


def make_tiles(spec: dict, pal_rgb, pal_lab, out: Path, name: str) -> dict:
    t = spec["tiles"]
    im = np.asarray(Image.open(ART / t["src"]).convert("RGBA")).astype(np.float64)
    s = min(im.shape[:2])
    sw = periodic(periodic(shrink(im[:s, :s], 144, 144), 16, 1), 16, 0)   # 상하좌우 되풀이 이음매 혼합 → 128×128
    sw[..., :3] *= t.get("gain", 1.0)
    mean = sw[..., :3].reshape(-1, 3).mean(0)
    sw[..., :3] = mean + (sw[..., :3] - mean) * t.get("contrast", 1.0)   # 되풀이 무늬가 덜 보이게 대비를 줄인다
    # 어느 순서로 붙여도 이어지게: 칸 경계(x=0,32,64,96) 좌우 3열을 네 경계의 평균 열 모양으로 끌어당긴다
    cols = np.stack([np.concatenate([sw[:, (b - 3) % 128:(b - 3) % 128 + 3] if b else sw[:, 125:128], sw[:, b:b + 3]], 1) for b in (0, 32, 64, 96)])
    common = cols.mean(0)
    for b in (0, 32, 64, 96):
        for j, x in enumerate(range(b - 3, b + 3)):
            k = 1 - abs(j - 2.5) / 3.5
            sw[:, x % 128] = sw[:, x % 128] * (1 - k) + common[:, j] * k
    q = quantize(sw, pal_rgb, pal_lab)
    clean_orphans(q, True)
    base = np.asarray(Image.open(SPR / t["base"]).convert("RGBA")).copy()
    lip_hi, lip_lo = np.array(t["lip"][0]), np.array(t["lip"][1])
    for i, idx in enumerate(t["top"] + t["fill"]):
        k = i % 4
        cell = q[(0 if idx in t["top"] else 32) + 0:(0 if idx in t["top"] else 32) + 32, k * 32:k * 32 + 32].copy()
        if idx in t["top"]:                           # 지면 윗면: 위 2px 밝은 턱 + 1px 그늘
            cell[0:2, :, :3] = lip_hi
            cell[2, :, :3] = lip_lo
            if idx == t["top"][0]:
                cell[:, 0, :3] = lip_lo
            if idx == t["top"][-1]:
                cell[:, 31, :3] = lip_lo
        r, c = divmod(idx, 16)
        base[r * 32:r * 32 + 32, c * 32:c * 32 + 32] = cell
    Image.fromarray(base).save(out / name)
    # _N: 지금 타일셋 _N 에서 바꾼 칸만 새 노멀로 덮는다(칸마다 따로 계산해 칸 경계가 섞이지 않게)
    np_ = SPR / t["base"].replace(".png", "_N.png")
    if np_.exists():
        bn = np.asarray(Image.open(np_).convert("RGBA")).copy()
        for idx in t["top"] + t["fill"]:
            r, c = divmod(idx, 16)
            bn[r * 32:r * 32 + 32, c * 32:c * 32 + 32] = normal_map(base[r * 32:r * 32 + 32, c * 32:c * 32 + 32].astype(np.float64))
        Image.fromarray(bn).save(out / name.replace(".png", "_N.png"))
    # 이음매 검사: 바꾼 윗면 칸끼리 어느 순서로 붙여도(a→b) 경계 열 차이
    pairs = []
    for a in t["top"][1:-1]:
        for b in t["top"][1:-1]:
            ra, ca = divmod(a, 16)
            rb, cb = divmod(b, 16)
            A = base[ra * 32:ra * 32 + 32, ca * 32 + 31, :3]
            B = base[rb * 32:rb * 32 + 32, cb * 32, :3]
            pairs.append(float(np.abs(lab(A) - lab(B))[..., 0].mean()))
    inner = float(np.abs(lab(q[:, 1:, :3]) - lab(q[:, :-1, :3]))[..., 0].mean())
    return {"top_pair_dL_max": round(max(pairs), 2), "top_pair_dL_mean": round(float(np.mean(pairs)), 2), "texture_inner_dL": round(inner, 2)}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    sp = Path(sys.argv[1])
    batch = sys.argv[sys.argv.index("--batch") + 1] if "--batch" in sys.argv else C.CFG["bg_preview"]
    spec = C.load_json(sp, "배경 스펙 파일")
    place, G = spec["place"], spec.get("groundLinePx", 64)
    out = C.PREVIEW / batch / place
    out.mkdir(parents=True, exist_ok=True)
    haze = hexrgb(spec["haze"])
    raw, info = {}, {}
    for name, L in spec["layers"].items():
        if L["mode"] == "halves":
            a, fa = crop_half(ART / L["src"][0], G)
            b, fb = crop_half(ART / L["src"][1], G)
            b = match_stats(b, a, slice(60, 360 - G))
            b = np.concatenate([b[:360 - G], match_stats(b, a, slice(360 - G, 360))[360 - G:]], 0)   # 바닥 띠는 따로 맞춤
            t = np.concatenate([a, b], 1)
            info[name] = {"floor_row_src": [fa, fb]}
        else:
            t = crop_tile(ART / L["src"], L.get("chroma", False), L.get("anchor", "center"), L.get("blend", 24))
            t = np.concatenate([t, t], 1)
        t[..., :3] = t[..., :3] * L.get("gain", 1.0)
        t[..., :3] = t[..., :3] * (1 - L.get("haze", 0)) + haze * L.get("haze", 0)
        if L.get("cut_top"):                            # 마젠타 위 영역 바로 아래 몇 줄 정리용(선택)
            t[:L["cut_top"], :, 3] = 0
        t[..., 3] = np.where(t[..., 3] >= 128, 255, 0)
        raw[name] = np.clip(t, 0, 255)
    X = np.vstack([lab(r[..., :3][r[..., 3] > 0][::7]) for r in raw.values()])
    pal_lab = kmeans(X, spec.get("colors", 40))
    # Lab → sRGB(가장 가까운 실제 픽셀 색으로: 역변환 없이 팔레트 = 그 군집의 대표 원색)
    allrgb = np.vstack([r[..., :3][r[..., 3] > 0][::7] for r in raw.values()])
    lbl = ((X[:, None] - pal_lab[None]) ** 2).sum(-1).argmin(1)
    pal_rgb = np.array([allrgb[lbl == i].mean(0) if (lbl == i).any() else [0, 0, 0] for i in range(len(pal_lab))]).round().astype(np.uint8)
    pal_lab = lab(pal_rgb.astype(np.float64))
    chk = {"palette": ["#%02X%02X%02X" % tuple(c) for c in pal_rgb], "layers": {}}
    for name, t in raw.items():
        q = quantize(t, pal_rgb, pal_lab)
        n_or = clean_orphans(q, True)
        if spec["layers"][name].get("signs"):
            signs(q, spec["layers"][name]["signs"], SPR / spec["layers"][name]["signs_from"], pal_rgb)
        if spec["layers"][name].get("pilaster"):
            pilaster(q, spec["layers"][name]["pilaster"], 360 - G, pal_rgb)
        fn = f"env_{place}_parallax_{spec['layers'][name]['suffix']}.png"
        Image.fromarray(q).save(out / fn)
        c = {"file": fn, "orphans_fixed": n_or, "colors": int(len(np.unique(q[q[..., 3] > 0][:, :3], axis=0))),
             "coverage": round(float((q[..., 3] > 0).mean()), 3),
             "seams": [seam_score(q, 0), seam_score(q, 640)],
             "band_L": round(float(lab(q[230:296, :, :3])[..., 0][q[230:296, :, 3] > 0].mean()), 1) if (q[230:296, :, 3] > 0).any() else None}
        c.update(info.get(name, {}))
        if c["band_L"] is not None and spec.get("contrast_sprites"):
            c["contrast_dL"] = {Path(f).stem: round(c["band_L"] - sprite_L(f), 1) for f in spec["contrast_sprites"]}
        if spec["layers"][name].get("normal"):
            Image.fromarray(normal_map(q)).save(out / fn.replace(".png", "_N.png"))
        chk["layers"][name] = c
    if spec.get("tiles"):
        chk["tiles"] = make_tiles(spec, pal_rgb, pal_lab, out, f"env_{place}_tileset.png")
    (out / "check.json").write_text(json.dumps(C.no_nan(chk), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")   # 표준 JSON(NaN 대신 null)
    print(json.dumps(chk["layers"], ensure_ascii=False, indent=1))
    print(chk.get("tiles"))


if __name__ == "__main__":
    C.cli_main(main)
