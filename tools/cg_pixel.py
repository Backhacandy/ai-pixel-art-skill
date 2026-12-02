"""CG(640×360) 원화 → 픽셀 변환·검사.

pixelize.py·r3fix.py 를 import 해서 쓴다. pixelize.run_cg(외곽 없음·_M 빈 그림)를
대신하는 CG 전용 흐름:

  ① 크롭      원화 1536×1024 → 스펙 crop(16:9) 고정.
  ② 인물 영역 GrabCut(스펙의 사각형·확정 다각형) → 인물별 마스크. 발광 인물 마스크가 _M G 채널.
  ③ 배경      원화 → 640×360 면적 평균 한 번(INTER_AREA). 배경 명도 범위를 인물의 60% 아래로 눌러(J16 CG판) 장면 팔레트(≤24)
              로 양자화, 디더·체커 0, 고아 ≤50. 짙은 외곽선 없음. 전구·작업등의 밝은 칸은 발광 램프(core·glow·accent·shade)로.
  ④ 인물      인물마다 얼굴·몸 영역을 ss 배 캔버스로 → 눈 상자는 포트레이트 반영본의 눈 팔레트로 역할 칠(r3fix.eye_precanvas)
              → 인물 고정 팔레트(포트레이트 반영본 palette_*.json)로만 양자화(mode_line) → r3 보정(eye_fix160·outline_r3·
              틈 메움·얼굴 안 1px·고아·조각) = 포트레이트 base 와 같은 순서. 인물 영역 밖은 투명(-1)으로 두고 돌리므로
              실루엣 sel-out·닫힘·두께 규칙이 포트레이트와 똑같이 걸린다. 화면 가장자리에서 잘린 변은 외곽이 아니다.
  ⑤ 합성      배경 위에 인물. 새긴 글자(1px 획 Accent + Glow 1단 + 소품 면 반사 2단)·아지랑이(아이 인물)를 손 규칙으로 찍는다.
  ⑥ _M        R = Glow(새긴 글자·반사·아지랑이·전구), G = 발광 인물 실루엣, B = 발광 인물 외곽선 1px(cg.json mask_channels 형식).
  ⑦ 검사      G6·G11·G12(a~e)·G13·BLUSH·동일 인물(J14 ±0.04, 홍채 −2~+3/s — v2.8)·장면 수치·V 구역. gates_{key}.json.
              v2.8: COSTUME_SKIN(옷 영역 피부 램프 0), FACE_FRAGMENTS(얼굴∩손 상자 ≤2칸 선 조각 ≤3),
              FX_M_R(발광 칸 = _M R 칸), 좌우 위끝은 기울기 ≥2px 이면 ≤1.5.

  v2.8 스펙 항목(인물): skin_polys_640·skin_ramp(피부 다각형·램프), costume{levels_L,ab,min_de|ramp,keep}(옷 램프 — 피부와
  ΔE2000 ≥15), costume_polys_640(옷 영역), px_fix·px_fill·px_lines·px_outline(손보정 — 뒤에 바깥선 닫기·고아 정리 한 번 더).
  장면: bg_planes(벽·바닥 면을 이음 사이 한 색 + 곧은 변 빛 원뿔·동심 램프 dL 단으로), haze.vertical(세로 물결), haze.avoid_boxes.
  v2.9 검사: HAND_FRAGMENTS(모든 손 상자 안 선색별 ≤2칸 조각 ≤3, 가늘고 긴 손가락 면 폭 ≥6),
  SKIN_SPECKLE(피부 다각형 안 둘레와 다른 피부 단 1~3칸 덩어리 ≤15), OUTLINE_DARK(바깥선 칸 중 선색·각 램프 가장 어두운 단 ≥95%),
  FX_SPECK(인물 밖 효과 조각 높이 ≥6·L ≥35·3개 이상 무리, 홀로 ≤5칸 0). 자동 보정: 피부 반점 흡수(despeckle_max_px),
  바깥선 어둡게, 열린 가장자리 닫기(g12 기준), 3px 이상 바깥선 깎기, 마지막 고아 정리.
  v2.9 손보정 항목(인물): redraw_lines(다각형 안 선 조각 지우고 면 펴기 + 원화 뼈대/손으로 정한 꺾은선), outline_one(바깥선 한 색
  + inner_color), px_poly(다각형 칠하기·color "clear" = 인물 밖), px_remap(to 램프 단으로), px_tie(머리끈 고리), px_dots(주름 점선
  잇기), px_lines.poly(꺾은선), outline_ok(손보정 바깥선 색 허용), hand_boxes_640(얼굴 없는 손 상자).
  장면: haze.groups(세로 물결 3~4줄 무리), cones[].circle([cx,cy,r] 동심 단), bg_planes[].seam_gaps(인물 틈의 이음 조각 끊기).
  손 인서트: figures[].role "prop"(총·파츠 = 소품 인물 — 팔레트는 마스크 안에서 colors 개로 뽑고 외곽·닫힘·고아 검사는 같음),
  figures[].finger_lines[]({poly, band, shadow, line, fill, edge top|bottom|left|right} — 손가락 사이 띠 = 그늘 한 색 + 윗변 1px 선),
  figures[].frag_sweep[]({box 640, max_px} — 손 상자 안 선색 ≤2칸 조각(바깥선 제외)을 둘레 면 색으로, 마지막 단계),
  figures[].give_to({id, box(원화 크롭 px), chroma_lt, L_lt} — 손 마스크 안 무채 회색 칸을 소품 마스크로),
  glows[]({spirit, line|pts|poly, on_dark(poly 안 소품 어두운 선 칸만), L_max, stroke, ring, ring_color, fill} — 여러 발광 인물 이음매 빛, 사람 위에는 안 찍음, _M R).
  r4: px_cells(칸 목록 → 색/clear, 인물 밖 포함), haze.groups[].wave "step"(진폭 1px·반주기 ≥3px, heights 줄마다 다르게),
  검사 BG_STRAY_LINE(배경에 뜬 1px 선색 칸·선색 틀 안 배경 구멍 = 0).
  r5(손 인서트): figures[].px_last[](frag_sweep 뒤 마지막 손보정 — {cells|poly|box, color, from, edges} 칠하기,
  {glyph, xy, color, from, wear[[x0,y0,x1,y1] 글자 기준]} 1px 음각 글자(닳은 획), {between, box, face, line, fill, max_run} 손가락 사이
  열마다 첫 칸 1px 선 + 그늘 한 색), figures[].take_from({id|null, cells_640} — 소품(또는 배경 포함) 칸을 이 인물로), GLYPHS(설정 glyphs 로 추가).
  ⑧ 미리보기  face_{key}_x6.png · sil_{key}_x2.png · cmp_{key}_x2.png · layout_1080p_{key}_{a,b,c}(+_guide).png

  python cg_pixel.py ../specs/cg_example_meeting.json --out _preview/cg_r1/example_meeting
  python cg_pixel.py ../specs/cg_example_meeting.json --out _preview/cg_r1/example_meeting --publish Assets/Sprites/CG --allow-assets
    (--publish: gates_{key}.json 의 pass 가 참일 때만 {key}.png·{key}_M.png 를 게임 폴더에 덮어쓴다. .meta 는 건드리지 않는다)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.color import lab2rgb, rgb2lab

import pixelize as PX
import r3fix as R3

import aipx_config as C

HERE = Path(__file__).resolve().parent
W, H = 640, 360
SAFE = (32, 24, 608, 336)                            # x0, y0, x1, y1 — 안전 영역(references/checks.md 5절)
OCCL = {"portrait": (16, 184, 176, 344), "dialogue": (173, 256, 607, 344), "narration": (0, 252, 640, 360)}

# ------------------------------------------------------------------ 새긴 글자(높이 8px, 획 1px — 기존 CG 손글씨 꼴을 1px 로)
# 글자는 설정 파일 "glyphs" {글자: [8줄 "#"/"." 문자열]} 로 넣는다. 아래는 형식 예시(라틴 A).
GLYPHS = {
    "A": ["..##..",
          ".#..#.",
          "#....#",
          "#....#",
          "######",
          "#....#",
          "#....#",
          "#....#"],
}
GLYPHS.update(C.CFG.get("glyphs") or {})


def glyph_mask(text: str, direction: str = "h", gap: int = 1) -> np.ndarray:
    gs = [np.array([[c == "#" for c in row] for row in GLYPHS[ch]], bool) for ch in text]
    if direction == "v":
        w = max(g.shape[1] for g in gs)
        parts = []
        for i, g in enumerate(gs):
            pad = np.zeros((g.shape[0], w), bool)
            o = (w - g.shape[1]) // 2
            pad[:, o:o + g.shape[1]] = g
            parts.append(pad)
            if i < len(gs) - 1:
                parts.append(np.zeros((gap + 1, w), bool))
        return np.concatenate(parts, 0)
    h = max(g.shape[0] for g in gs)
    parts = []
    for i, g in enumerate(gs):
        parts.append(g)
        if i < len(gs) - 1:
            parts.append(np.zeros((h, gap), bool))
    return np.concatenate(parts, 1)


# ------------------------------------------------------------------ 공용
def hexrgb(h):
    return np.array(PX.hex2rgb(h), np.uint8)


def lab_of(rgb_u8: np.ndarray) -> np.ndarray:
    return PX._lab(np.asarray(rgb_u8, np.float32).reshape(-1, 3) / 255.0)


def xywh2box(b):
    x, y, w, h = b
    return (int(x), int(y), int(x + w), int(y + h))


def box_mask(boxes, shape=(H, W), grow=0):
    m = np.zeros(shape, bool)
    for (x0, y0, x1, y1) in boxes:
        m[max(y0 - grow, 0):max(y1 + grow, 0), max(x0 - grow, 0):max(x1 + grow, 0)] = True
    return m


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def load_pal(path) -> np.ndarray:
    return np.array([PX.hex2rgb(h) for h in json.loads(Path(path).read_text(encoding="utf-8"))["colors"]], np.uint8)


DEFAULT_SPIRIT = {"core": "#FFE9A8", "glow": "#FFD060", "shade": "#B08040", "accent": "#FFF6D8", "form": "#C0A070"}   # 따뜻한 등불 빛


def spirit_colors(name: str | None) -> dict:
    """발광(빛·발광 인물) 색 {core, glow, shade, accent, form}: 스펙 spirit 이름 → 설정 "spirits" → 설정 palette_json 의 spirits[name].
    spirit 이 없거나 어디에도 없으면 DEFAULT_SPIRIT(빛 칸·배치 시트 테두리에만 쓰인다)."""
    if not name:
        return dict(DEFAULT_SPIRIT)
    if name in (C.CFG.get("spirits") or {}):
        return C.CFG["spirits"][name]
    pj = C.find(C.CFG.get("palette_json"))
    if pj and pj.exists():
        sp = json.loads(pj.read_text(encoding="utf-8")).get("spirits", {})
        if name in sp:
            return sp[name]
    print(f"[주의] spirit '{name}' 색이 설정 spirits·palette_json 에 없다 — 기본 빛 색을 쓴다")
    return dict(DEFAULT_SPIRIT)


def spirit_ramp(sp: dict) -> dict:
    """발광 램프: accent → glow → core → core·shade 중간 → shade. 모두 palette.json spirits.{id} 에서."""
    acc, glw, cor, shd = (hexrgb(sp[k]) for k in ("accent", "glow", "core", "shade"))
    mid = np.round((cor.astype(float) + shd) / 2).astype(np.uint8)
    return {"accent": acc, "glow": glw, "core": cor, "mid": mid, "shade": shd}


# ------------------------------------------------------------------ ② 인물 마스크
def grabcut_masks(crop_rgb: np.ndarray, figs: list, scale=0.5) -> dict:
    """crop 좌표(원화 크롭) 스펙: rect[x,y,w,h]·fg[[[x,y]…]]·bg[[[x,y]…]] → 인물별 bool 마스크(crop 해상도)."""
    h0, w0 = crop_rgb.shape[:2]
    small = cv2.resize(crop_rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    out, taken = {}, np.zeros((h0, w0), bool)
    for f in figs:
        m = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
        x, y, w, h = [int(v * scale) for v in f["rect"]]
        m[y:y + h, x:x + w] = cv2.GC_PR_FGD
        for poly in f.get("bg", []):
            cv2.fillPoly(m, [np.int32(np.array(poly) * scale)], cv2.GC_BGD)
        for poly in f.get("fg", []):
            cv2.fillPoly(m, [np.int32(np.array(poly) * scale)], cv2.GC_FGD)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), m, None, bgd, fgd, f.get("iters", 6), cv2.GC_INIT_WITH_MASK)
        fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.float32)
        fg = cv2.resize(fg, (w0, h0), interpolation=cv2.INTER_LINEAR) > 0.5
        holes = ndimage.binary_fill_holes(fg) & ~fg       # 작은 구멍만 메운다(갈래머리·목·어깨로 둘러싸인 벽은 배경)
        hl, hn = ndimage.label(holes)
        if hn:
            hs = np.bincount(hl.ravel())
            tiny = np.nonzero(hs < f.get("max_hole_px", 600))[0]
            fg |= np.isin(hl, tiny[tiny > 0])
        lb, n = ndimage.label(fg)
        if n > 1:                                        # 확정 다각형에 닿은 덩어리 + 가장 큰 덩어리만
            keep = np.zeros(n + 1, bool)
            keep[np.argmax(np.bincount(lb.ravel())[1:]) + 1] = True
            seed = np.zeros((h0, w0), np.uint8)
            for poly in f.get("fg", []):
                cv2.fillPoly(seed, [np.int32(poly)], 1)
            keep[np.unique(lb[seed > 0])] = True
            keep[0] = False
            fg = keep[lb]
        fg &= ~taken
        taken |= fg
        out[f["id"]] = fg
    return out


# ------------------------------------------------------------------ ③ 배경
def compress_L(rgb01: np.ndarray, mask: np.ndarray, k: float, med: float) -> np.ndarray:
    lab = rgb2lab(np.clip(rgb01, 0, 1))
    lab[..., 0] = np.where(mask, med + (lab[..., 0] - med) * k, lab[..., 0])
    return np.clip(lab2rgb(lab), 0, 1).astype(np.float32)


def L_range(Lvals: np.ndarray) -> float:
    if len(Lvals) < 10:
        return 0.0
    p = np.percentile(Lvals, [2, 98])
    return float(p[1] - p[0])


def fill_figure(rgb01: np.ndarray, fig: np.ndarray, grow: int) -> np.ndarray:
    m = cv2.dilate(fig.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    u8 = np.round(np.clip(rgb01, 0, 1) * 255).astype(np.uint8)
    return cv2.inpaint(u8, m, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0


def flatten_bg(rgb01: np.ndarray, iters: int = 2) -> np.ndarray:
    """배경 평활(반복 무늬 0, 큰 면): 콘크리트 결·얼룩을 경계 보존 필터로 지워 큰 면 몇 개로 — 양자화 뒤 반점이 안 생기게."""
    out = rgb01.astype(np.float32)
    for _ in range(iters):
        out = cv2.bilateralFilter(out, 9, 0.06, 7)
    return out


def dechecker(idx: np.ndarray, region: np.ndarray, iters=4) -> tuple[np.ndarray, int]:
    """2×2 체커(디더) 무늬 → 왼쪽 위 색으로 메움."""
    out = idx.copy()
    n = 0
    for _ in range(iters):
        a, b, c, d = out[:-1, :-1], out[:-1, 1:], out[1:, :-1], out[1:, 1:]
        chk = (a == d) & (b == c) & (a != b) & region[:-1, :-1] & region[1:, 1:]
        if not chk.any():
            break
        for y, x in zip(*np.nonzero(chk)):
            if out[y, x] == out[y + 1, x + 1] and out[y, x + 1] == out[y + 1, x] and out[y, x] != out[y, x + 1]:
                out[y, x + 1] = out[y, x]
                out[y + 1, x] = out[y, x]
                n += 1
    return out, n


def checkers(idx: np.ndarray, region: np.ndarray) -> int:
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    return int(((a == d) & (b == c) & (a != b) & region[:-1, :-1] & region[1:, 1:]).sum())


def bg_stray_lines(final: np.ndarray, gpal: np.ndarray, figm: np.ndarray, L_max: float = 45.0) -> dict:
    """v2.9 BG_STRAY_LINE: 배경에 닿은 인물 선색 칸 중
    ① 좌우 양쪽(또는 위아래 양쪽)이 모두 배경인 선 칸이 세로(가로)로 3칸 이상 이어진 것 + 둘레가 모두 배경인 ≤5칸 선색 조각(떠 있는 1px 선)
    ② 선색 고리(1px 벽)로 닫힌 배경 구멍(넓이 ≥4) — 채움을 지우고 외곽선만 남은 틀. 0 이어야 한다."""
    Hh, Ww = final.shape
    L = lab_of(gpal)[:, 0]
    line = figm & (L[final] <= L_max)
    bg = ~figm
    pad = np.pad(bg, 1, constant_values=True)
    lft, rgt, up_, dn_ = pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]
    hz_ = line & up_ & dn_                                # 위아래가 배경인 선 칸 → 가로로 3칸 이상 이어지면 떠 있는 선
    vt_ = line & lft & rgt                                # 좌우가 배경인 선 칸 → 세로로 3칸 이상
    stray = np.zeros_like(line)
    for m_, st_ in ((hz_, np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])), (vt_, np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]))):
        lr_, nr_ = ndimage.label(m_, structure=st_)
        if nr_:
            sz_ = np.bincount(lr_.ravel())
            stray |= (lr_ > 0) & (sz_[lr_] >= 3)
    lf_, nf_ = ndimage.label(figm, structure=np.ones((3, 3)))   # 둘레가 모두 배경인 ≤5칸 선색 조각(끊겨 떨어진 가닥 끝)
    if nf_:
        szf = np.bincount(lf_.ravel())
        nl_ = np.bincount(lf_.ravel(), weights=line.ravel().astype(float))
        small = (szf <= 5) & (nl_ == szf)
        small[0] = False
        stray |= small[lf_]
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    lb, n = ndimage.label(bg, structure=cross)
    edge_l = set(np.unique(np.concatenate([lb[0], lb[-1], lb[:, 0], lb[:, -1]])).tolist())
    frames = []
    for i in range(1, n + 1):
        if i in edge_l:
            continue
        comp = lb == i
        area = int(comp.sum())
        if area < 4:
            continue
        ring = ndimage.binary_dilation(comp, cross) & ~comp
        lf = float(line[ring].mean())
        other = ndimage.binary_dilation(bg & ~comp, np.ones((3, 3), bool))   # 벽 너머(1칸) 다른 배경 = 얇은 틀(채움 없이 선만 남음)
        wf = float(other[ring].mean())
        if lf >= 0.75 and wf >= 0.25:
            ys_, xs_ = np.nonzero(comp)
            frames.append({"box": [int(xs_.min()), int(ys_.min()), int(xs_.max()), int(ys_.max())], "area": area, "ring_line": round(lf, 2), "thin_wall": round(wf, 2)})
    ys_, xs_ = np.nonzero(stray)
    return {"stray_px": int(stray.sum()), "stray_samples": [[int(x), int(y)] for x, y in zip(xs_[:10], ys_[:10])],
            "frames": frames, "pass": bool(stray.sum() == 0 and not frames)}


def poly_mask(polys, shape=(H, W), k=1.0, ox=0, oy=0) -> np.ndarray:
    """640 좌표 다각형들 → bool 마스크(k 배 해상도, (ox, oy) 만큼 옮긴 좌표계)."""
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.int32(np.round((np.array(p, np.float64) - [ox, oy]) * k))], 1)
    return m > 0


def cone_poly(cn: dict) -> list:
    """빛 단 다각형: poly 그대로, 또는 circle [cx, cy, r](v2.9 광원 동심 단 — 48각형)."""
    if "circle" in cn:
        cx, cy, r = cn["circle"]
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).tolist()
    return cn["poly"]


def paint_planes(rgb01: np.ndarray, planes: list, k: int = 1) -> tuple[np.ndarray, dict]:
    """v2.8 배경 면: 벽·바닥 같은 큰 면을 '평평한 면 + 직선 경계'로 다시 칠한다.
    면(rect/poly − exclude) 안을 이음(seams_x/seams_y) 사이 칸마다 중앙값 한 색으로 채우고, 빛 원뿔(cones: 곧은 변 다각형)은
    명도 단(dL)으로 겹쳐 올린다. 이음은 1px(k) 어두운 선(seam_dL). 명도 압축 뒤 둥근 얼룩 경계가 남지 않는다."""
    if not planes:
        return rgb01, {}
    h, w = rgb01.shape[:2]
    lab = rgb2lab(np.clip(rgb01, 0, 1))
    out = lab.copy()
    info = {}
    for i, pl in enumerate(planes):
        m = poly_mask([pl["poly"]], (h, w), k) if "poly" in pl else box_mask([tuple(int(v * k) for v in pl["rect"])], (h, w))
        if pl.get("exclude"):
            m &= ~poly_mask(pl["exclude"], (h, w), k)
        cones = pl.get("cones", [])
        lit = poly_mask([cone_poly(c) for c in cones], (h, w), k) if cones else np.zeros((h, w), bool)
        xs = [0] + [int(round(x * k)) for x in pl.get("seams_x", [])] + [w]
        ys = [0] + [int(round(y * k)) for y in pl.get("seams_y", [])] + [h]
        base_all = np.median(lab[m & ~lit], 0) if (m & ~lit).sum() > 20 else np.median(lab[m], 0)
        cells = []
        for yi in range(len(ys) - 1):
            for xi in range(len(xs) - 1):
                c = m.copy()
                c[:ys[yi], :] = False
                c[ys[yi + 1]:, :] = False
                c[:, :xs[xi]] = False
                c[:, xs[xi + 1]:] = False
                if not c.any():
                    continue
                samp = lab[c & ~lit]
                base = np.median(samp, 0) if len(samp) > 40 else base_all
                if pl.get("same_color"):
                    base = base_all
                out[c] = base
                cells.append([int(v) for v in np.round(base)])
        for cn in cones:                                  # 바깥 단 → 안쪽 단 순서로 겹쳐 올린다
            cm = poly_mask([cone_poly(cn)], (h, w), k) & m
            out[..., 0] = np.where(cm, out[..., 0] + cn["dL"], out[..., 0])
        sd = pl.get("seam_dL", 0)
        if sd:
            for x in pl.get("seams_x", []):
                xx = int(round(x * k))
                sm = np.zeros((h, w), bool)
                sm[:, xx:xx + k] = True
                for g0, g1 in pl.get("seam_gaps", {}).get(str(x), []):     # 인물 틈으로 짧게 보이는 이음 구간은 긋지 않는다(귀 아래 세로 선)
                    sm[int(g0 * k):int(g1 * k), :] = False
                sm &= m
                out[..., 0] = np.where(sm, out[..., 0] + sd, out[..., 0])
            for y in pl.get("seams_y", []):
                yy = int(round(y * k))
                sm = np.zeros((h, w), bool)
                sm[yy:yy + k, :] = True
                sm &= m
                out[..., 0] = np.where(sm, out[..., 0] + sd, out[..., 0])
        info[pl.get("name", f"plane{i}")] = {"cells": cells, "cones": len(cones)}
    return np.clip(lab2rgb(out), 0, 1).astype(np.float32), info


def costume_ramp(levels_L, ab, avoid_hex, min_de=15.5) -> list[str]:
    """v2.8 옷 램프: 명도 단마다 목표 색상(a*, b*)에서 가장 덜 움직여 피부 램프 모든 색과 ΔE2000 ≥ min_de 인 색."""
    from skimage.color import deltaE_ciede2000
    av = [rgb2lab(np.array([[PX.hex2rgb(h)]], np.float32) / 255.0)[0, 0] for h in avoid_hex]
    out = []
    for Lt in levels_L:
        best = None
        for da in np.arange(-10, 10.5, 0.5):
            for db in np.arange(-12, 16, 1.0):
                c = np.array([Lt, ab[0] + da, ab[1] + db])
                rgb = lab2rgb(c[None, None])[0, 0]
                if (rgb < -1e-4).any() or (rgb > 1 + 1e-4).any():
                    continue
                u8 = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
                cl = rgb2lab(u8[None, None].astype(np.float32) / 255.0)[0, 0]
                d = min(float(deltaE_ciede2000(cl, s)) for s in av) if av else 99.0
                if d >= min_de:
                    cost = abs(da) + abs(db)
                    if best is None or cost < best[0]:
                        best = (cost, PX.rgb2hex(u8))
        if best is None:
            raise SystemExit(f"옷 램프 L{Lt}: 피부와 ΔE≥{min_de} 인 색 없음")
        out.append(best[1])
    return out


def recolor_costume(a, pal, reg, srcL, skin_ids, cost_ids, keep_ids, line_ids):
    """옷 영역(reg)에서 피부 램프·기타 유채색 → 옷 램프. 색마다 한 번에 바꾼다(그 색 칸들의 원화 명도 중앙값 → 가장 가까운 단,
    선색은 가장 어두운 단) — 칸마다 바꾸면 경계에 반점이 생긴다. cost_ids 는 밝은 → 어두운 순, 마지막이 선."""
    lev = np.array([lab_of(pal[i])[0, 0] for i in cost_ids])
    out = a.copy()
    n = 0
    mapping = {}
    for c in np.unique(a[reg]):
        c = int(c)
        if c < 0 or c in keep_ids or c in cost_ids:
            continue
        sel = reg & (a == c)
        if c in line_ids or lab_of(pal[c])[0, 0] < 45:
            t = cost_ids[-1]
        else:
            mL = float(np.median(srcL[sel]))
            t = cost_ids[int(np.argmin(np.abs(lev[:-1] - mL)))]
        out[sel] = t
        mapping[PX.rgb2hex(pal[c])] = PX.rgb2hex(pal[t])
        n += int(sel.sum())
    return out, n, mapping


def line_frags_small(a, pal, region, max_len=2):
    """FACE_FRAGMENTS(v2.8): region 안 선색(L ≤45) 8-연결 조각 중 칸 수 ≤ max_len 인 것."""
    lc = R3.line_cols(pal, 45.0)
    m = np.isin(a, lc) & region
    lb, n = ndimage.label(m, structure=np.ones((3, 3)))
    if not n:
        return []
    sz = np.bincount(lb.ravel())
    res = []
    for i in range(1, n + 1):
        if sz[i] <= max_len:
            ys, xs = np.nonzero(lb == i)
            res.append([int(xs[0]), int(ys[0]), int(sz[i])])
    return res


def src_minL640(crop: np.ndarray, X0, Y0, X1, Y1) -> np.ndarray:
    """원화 크롭 → 640 칸마다 '가장 어두운 쪽' 명도(3×3 최소 뒤 면적 평균). 가는 원화 선(2~3px)이 칸 평균에 묻히지 않는다."""
    L = rgb2lab(np.clip(crop, 0, 1))[..., 0].astype(np.float32)
    L = cv2.erode(L, np.ones((3, 3), np.uint8))
    return cv2.resize(L, (W, H), interpolation=cv2.INTER_AREA)[Y0:Y1, X0:X1]


def red_line_ids(pal, L_max=45.0, chroma_min=25.0):
    lab = lab_of(pal)
    return [i for i in range(len(pal)) if lab[i, 0] <= L_max and np.hypot(lab[i, 1], lab[i, 2]) >= chroma_min]


def redraw_lines(a, pal, op, X0, Y0, srcLmin, skin_ids):
    """v2.9 손보정 redraw_lines: 다각형 안 피부·붉은 선 칸에서 조각난 선을 모두 지우고(flatten 이면 피부를 한 면으로),
    원화의 진한 선을 640 칸에서 골라 1px 뼈대로 다시 긋는다. 뼈대 조각 중 min_len 칸 미만(마디 주름·점)은 버린다.
    무채 검정(띠·하네스 테두리)은 건드리지 않는다."""
    S = a.shape
    reg = poly_mask([op["poly"]], S, 1, X0, Y0) & (a >= 0)
    rl = red_line_ids(pal, op.get("line_L", 45.0), op.get("line_chroma", 25.0))
    sk_ids = set(skin_ids) | {PX.snap_hex(pal, h) for h in op.get("skin_extra", [])}
    keep = {PX.snap_hex(pal, h) for h in op.get("keep", [])}
    ext = {PX.snap_hex(pal, h) for h in op.get("edit_extra", [])}       # 손 안에 남은 무채 검정 조각 등(띠는 다각형 밖으로)
    edit = reg & np.isin(a, list((sk_ids | set(rl) | ext) - keep))
    if ext:                                               # 무채 검정은 손 안쪽 칸만(옷과 닿은 바깥 1px 은 손 윤곽으로 남긴다)
        inner_ok = np.isin(a, list(sk_ids | set(rl) | ext))
        for dy, dx in R3.N8:
            sh_ = np.pad(inner_ok, 1, constant_values=True)[1 + dy:1 + dy + S[0], 1 + dx:1 + dx + S[1]]
            edit &= sh_ | ~np.isin(a, list(ext))
    base = PX.snap_hex(pal, op["base"])
    if op.get("flatten", True):
        a[edit] = base
    else:                                                  # 선 칸만 둘레 피부 최다색으로
        for _ in range(4):
            ln = edit & np.isin(a, rl)
            if not ln.any():
                break
            for y, x in zip(*np.nonzero(ln)):
                v = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1]
                     and a[y + dy, x + dx] in sk_ids]
                if v:
                    vals, cnt = np.unique(v, return_counts=True)
                    a[y, x] = vals[cnt.argmax()]
    lcol = PX.snap_hex(pal, op["line"])
    man = np.zeros(S, np.uint8)                          # 손으로 정한 선(lines: 640 좌표 꺾은선) — 원화 뼈대가 조각날 때
    for pl_ in op.get("lines", []):
        cv2.polylines(man, [np.int32(np.array(pl_) - [X0, Y0])], False, 1, thickness=1, lineType=cv2.LINE_8)
    man_m = (man > 0) & (a >= 0)
    if not op.get("from_src", True):
        a[man_m] = lcol
        return a, {"edited_px": int(edit.sum()), "manual_line_px": int(man_m.sum())}
    ref = srcLmin[edit]
    thr = float(np.median(ref)) - op.get("L_drop", 18)
    cand = edit & (srcLmin < thr)
    from skimage.morphology import skeletonize
    sk = skeletonize(cand)
    lb, n = ndimage.label(sk, structure=np.ones((3, 3)))
    szs = np.bincount(lb.ravel()) if n else np.zeros(1, int)
    keep_l = np.isin(lb, [i for i in range(1, n + 1) if szs[i] >= op.get("min_len", 7)])
    a[keep_l] = lcol
    a[man_m] = lcol
    return a, {"edited_px": int(edit.sum()), "thr_L": round(thr, 1), "manual_line_px": int(man_m.sum()), "lines_kept": int(sum(szs[i] >= op.get("min_len", 7) for i in range(1, n + 1))),
               "lines_dropped": int(sum(szs[i] < op.get("min_len", 7) for i in range(1, n + 1))), "line_px": int(keep_l.sum())}


def skin_speckles(a, region, skin_ids, max_px=3):
    """SKIN_SPECKLE(v2.9): region(피부 다각형 ∩ 인물 − 눈·입) 안 피부 단 색의 같은 색 4-연결 덩어리 중 1~max_px 칸이고
    둘레(8-이웃 고리) 최다색이 다른 피부 단인 것 → [(ys, xs, 둘레 최다색)]."""
    out = []
    sk = list(skin_ids)
    S = a.shape
    for c in sk:
        m = region & (a == c)
        if not m.any():
            continue
        lb, n = ndimage.label(m)
        if not n:
            continue
        sz = np.bincount(lb.ravel())
        for i in np.nonzero((sz <= max_px) & (np.arange(len(sz)) > 0))[0]:
            ys, xs = np.nonzero(lb == i)
            ring = []
            for y, x in zip(ys, xs):
                for dy, dx in R3.N8:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < S[0] and 0 <= xx < S[1] and lb[yy, xx] != i:
                        ring.append(int(a[yy, xx]))
            if not ring:
                continue
            vals, cnt = np.unique(ring, return_counts=True)
            maj = int(vals[cnt.argmax()])
            if maj != c and maj in sk:
                out.append((ys, xs, maj))
    return out


def skin_despeckle(a, region, skin_ids, iters=3, max_px=3):
    n = 0
    for _ in range(iters):
        sp = skin_speckles(a, region, skin_ids, max_px)
        if not sp:
            break
        for ys, xs, maj in sp:
            a[ys, xs] = maj
            n += len(ys)
    return a, n


def boundary_cells(a):
    """인물 바깥선 칸: 인물 칸 중 4-이웃에 인물 밖(-1) 칸이 있는 것(그림 테두리 밖은 밖으로 치지 않는다)."""
    inside = a >= 0
    outn = np.zeros(a.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.pad(~inside, 1, constant_values=False)[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]
        outn |= sh
    return inside & outn


def outline_ok_ids(pal, ctx_like):
    """OUTLINE_DARK 허용 색: 선색(L ≤45) ∪ 피부 램프·옷 램프·머리 묶음 각각의 가장 어두운 단."""
    lab = lab_of(pal)
    ok = set(R3.line_cols(pal, 45.0).tolist()) | set(ctx_like.get("outline_ok_ids") or [])
    for ids in (ctx_like.get("skin_ramp_ids") or [], ctx_like.get("cost_ids") or [], sorted(ctx_like.get("hair_ids") or [])):
        ids = [i for i in ids if i >= 0]
        if ids:
            ok.add(int(min(ids, key=lambda i: lab[i, 0])))
    return ok


def outline_darken(a, pal, ctx_like, skin_m, protect):
    """OUTLINE_DARK 고치기: 바깥선 칸 중 허용 색이 아닌 것 → 그 칸이 속한 램프의 가장 어두운 단(피부·옷·머리), 그 밖은 가장 가까운 선색."""
    lab = lab_of(pal)
    ok = outline_ok_ids(pal, ctx_like)
    bc = boundary_cells(a) & ~protect
    bad = bc & ~np.isin(a, list(ok))
    lines = R3.line_cols(pal, 45.0).tolist()
    if not lines:                                         # 밝은 소품 팔레트(L ≤45 선색 없음) — 가장 어두운 색 2개를 선색으로
        lines = [int(i) for i in np.argsort(lab_of(pal)[:, 0])[:2]]
    sk = list(ctx_like.get("skin_ramp_ids") or [])
    cs = list(ctx_like.get("cost_ids") or [])
    hr = sorted(ctx_like.get("hair_ids") or [])
    dark = lambda ids: int(min(ids, key=lambda i: lab[i, 0]))
    n = 0
    for y, x in zip(*np.nonzero(bad)):
        c = int(a[y, x])
        if c in sk:                                       # 색이 속한 램프가 먼저(피부 다각형 안 머리·옷 칸은 그 램프로)
            t = dark(sk)
        elif cs and c in cs:
            t = dark(cs)
        elif hr and c in hr:
            t = dark(hr)
        elif skin_m is not None and skin_m[y, x] and sk:
            t = dark(sk)
        else:
            d = ((lab[lines] - lab[c]) * [0.5, 1, 1]) ** 2
            t = int(lines[int(d.sum(1).argmin())])
        a[y, x] = t
        n += 1
    return a, n


def close_open_edges(a, pal):
    """g12(r3fix.g12_lines)와 같은 기준으로 열린 가장자리 칸(안쪽 5×5 최다 면색보다 L 8 이상 어둡지 않고 선색도 아님)을
    색상이 가장 가까운 선색(L ≤35)으로 바꾼다."""
    edge, _ = R3._edge(a)
    lab = lab_of(pal)
    lc = R3.line_cols(pal, 35.0).tolist()
    if not lc:                                            # 밝은 소품 팔레트 — outline_darken 과 같이 가장 어두운 색 2개
        lc = [int(i) for i in np.argsort(lab[:, 0])[:2]]
    lcs = set(lc)
    Hh, Ww = a.shape
    n = 0
    for y, x in zip(*np.nonzero(edge)):
        if a[y, x] in lcs:
            continue
        v = [a[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)
             if 0 <= y + dy < Hh and 0 <= x + dx < Ww and a[y + dy, x + dx] >= 0 and not edge[y + dy, x + dx]
             and a[y + dy, x + dx] not in lcs]
        if not v:
            continue
        vals, cnt = np.unique(v, return_counts=True)
        inn = int(vals[cnt.argmax()])
        if lab[a[y, x], 0] <= lab[inn, 0] - 8:
            continue
        d = ((lab[lc] - lab[a[y, x]]) * [0.3, 1, 1]) ** 2
        a[y, x] = lc[int(d.sum(1).argmin())]
        n += 1
    return a, n


def outline_dark_stat(a, pal, ctx_like, protect=None):
    bc = boundary_cells(a)
    if protect is not None:
        bc &= ~protect
    ok = outline_ok_ids(pal, ctx_like)
    good = bc & np.isin(a, list(ok))
    ys, xs = np.nonzero(bc & ~good)
    return {"boundary_px": int(bc.sum()), "dark_px": int(good.sum()), "ratio": round(float(good.sum() / max(bc.sum(), 1)), 4),
            "bad_samples": [[int(x), int(y)] for y, x in zip(ys[:8], xs[:8])]}


def hand_fragments(a, pal, boxes, skin_m):
    """HAND_FRAGMENTS(v2.9): 모든 손 상자(얼굴 상자 밖 포함) 안 선색 ≤2칸 조각 수(≤3 통과)와
    손가락 폭(선으로 갈린 피부 면 중 가늘고 긴 것 = 손가락의 2×최대 내접 반지름, ≥6 통과)."""
    hm = box_mask(boxes, a.shape) & (a >= 0) if boxes else np.zeros(a.shape, bool)
    fr = []                                               # 선색마다 따로 센다 — 붉은 손가락 선 조각이 검은 띠 테두리에 닿아도 조각으로 보인다
    for c in R3.line_cols(pal, 45.0).tolist():
        m_ = hm & (a == c)
        if not m_.any():
            continue
        lb_, n_ = ndimage.label(m_, structure=np.ones((3, 3)))
        sz_ = np.bincount(lb_.ravel())
        for i in range(1, n_ + 1):
            if sz_[i] <= 2:
                ys_, xs_ = np.nonzero(lb_ == i)
                fr.append([int(xs_[0]), int(ys_[0]), int(sz_[i])])
    lc = R3.line_cols(pal, 45.0)
    skin = hm & ~np.isin(a, lc)
    if skin_m is not None:
        skin &= skin_m
    lb, n = ndimage.label(skin)
    widths = []
    for i in range(1, n + 1):
        m = lb == i
        if m.sum() < 12:
            continue
        ys, xs = np.nonzero(m)
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))))
        elong = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
        w = float(2 * ndimage.distance_transform_edt(np.pad(m, 1)).max())
        if elong >= 2.5:                                  # 가늘고 긴 면 = 손가락(손등·손바닥 큰 면은 뺀다)
            widths.append({"xy": [int(xs.mean()), int(ys.mean())], "px": int(m.sum()), "w": round(w, 1), "elong": round(elong, 1)})
    fw_min = min((d["w"] for d in widths), default=None)
    return {"boxes": [list(map(int, b)) for b in boxes], "frags_le2": len(fr), "samples": [[x, y, k] for x, y, k in fr[:8]],
            "fingers": widths[:10], "finger_w_min": fw_min,
            "pass": bool(len(fr) <= 3 and (fw_min is None or fw_min >= 6))}


# ------------------------------------------------------------------ ④ 인물(포트레이트 r3 보정 순서)
def face_boxes(face: dict, scale: float):
    """원화 크롭 좌표 랜드마크 → 640 좌표 상자. pixelize.run_portrait_r1 과 같은 식(eye_box_k)."""
    P = {k: [v[0] * scale, v[1] * scale] for k, v in face["lm"].items()}
    P["eye_mid"] = [(P["eye_l"][0] + P["eye_r"][0]) / 2, (P["eye_l"][1] + P["eye_r"][1]) / 2]
    fw = P["face_r"][0] - P["face_l"][0]
    ek = face.get("eye_box_k", [0.24, 0.16])
    ehw, ehh = round(fw * ek[0]), round(fw * ek[1])
    bx = lambda p, hw, hh: (int(round(p[0] - hw)), int(round(p[1] - hh)), int(round(p[0] + hw + 1)), int(round(p[1] + hh + 1)))
    near_l = face.get("near", "l") == "l"
    far_k = face.get("far_k", 0.85)
    eye_boxes = [bx(P["eye_l"], ehw if near_l else round(ehw * far_k), ehh), bx(P["eye_r"], round(ehw * far_k) if near_l else ehw, ehh)]
    bh = round(fw * 0.16)
    brow_boxes = [(b[0] - 2, b[1] - bh, b[2] + 2, b[1] + 2) for b in eye_boxes]
    mouth_box = bx(P["mouth"], round(fw * 0.15), round(fw * 0.08))
    face_box = (int(P["face_l"][0]) - 1, min(b[1] for b in brow_boxes) - 2, int(P["face_r"][0]) + 2, int(P["chin"][1]) + 3)
    hands = [tuple(int(round(v * scale)) for v in (b[0], b[1], b[0] + b[2], b[1] + b[3])) for b in face.get("hand_boxes_src", [])]
    return P, fw, eye_boxes, brow_boxes, mouth_box, face_box, hands


def shift_box(b, ox, oy):
    return (b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy)


def process_figure(crop: np.ndarray, mask_crop: np.ndarray, fig: dict, face: dict | None, scale: float, ss: int, method: str):
    """인물 1명 → (640 전체 좌표 idx(-1 = 밖), 팔레트, 로그, 얼굴 정보). 처리는 인물 bbox(+6px) 안에서만."""
    m640 = cv2.resize(mask_crop.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5
    ys, xs = np.nonzero(m640)
    X0, Y0 = max(xs.min() - 6, 0), max(ys.min() - 6, 0)
    X1, Y1 = min(xs.max() + 7, W), min(ys.max() + 7, H)
    sw, sh = X1 - X0, Y1 - Y0
    sx0, sy0, sx1, sy1 = X0 / scale, Y0 / scale, X1 / scale, Y1 / scale      # 원화 크롭 좌표
    M = np.float32([[sw * ss / (sx1 - sx0), 0, -sx0 * sw * ss / (sx1 - sx0)], [0, sh * ss / (sy1 - sy0), -sy0 * sh * ss / (sy1 - sy0)]])
    rgb = cv2.warpAffine(crop, M, (sw * ss, sh * ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    al = cv2.warpAffine(mask_crop.astype(np.float32), M, (sw * ss, sh * ss), flags=cv2.INTER_LINEAR) >= 0.5
    al &= np.repeat(np.repeat(m640[Y0:Y1, X0:X1], ss, 0), ss, 1)      # 640 칸 단위로 안/밖을 맞춘다(반쪽 칸 없음)
    canvas = np.concatenate([rgb, al[..., None].astype(np.float32)], -1)
    pal = fig["_pal"] if fig.get("_pal") is not None else load_pal(C.path(fig["palette"]))   # role "prop": run 에서 마스크 안 색으로 뽑은 팔레트
    info = json.loads(C.path(fig["portrait_info"]).read_text(encoding="utf-8")) if fig.get("portrait_info") \
        else {"log": {"r2": {"skin_cols": []}}}
    log = {"bbox640": [int(X0), int(Y0), int(X1), int(Y1)], "palette": fig.get("palette", "prop:fit")}
    fi = None
    eye_boxes, brow_boxes, mouth_box, face_box = [], [], None, None
    if face is not None:
        P, fw, eb, bb, mb, fb, hands = face_boxes(face, scale)
        eye_boxes = [shift_box(b, X0, Y0) for b in eb]
        brow_boxes = [shift_box(b, X0, Y0) for b in bb]
        mouth_box, face_box = shift_box(mb, X0, Y0), shift_box(fb, X0, Y0)
        Pl = {k: [v[0] - X0, v[1] - Y0] for k, v in P.items()}
        epal_hex = info["log"]["r3"]["eye_palette"]                     # 반영본 눈 팔레트 그대로(동일 인물: 홍채 ΔE 0)
        epal = {k: hexrgb(h) for k, h in epal_hex.items()}
        R3.EYE_V23 = True
        avoid = R3.skin_hair_lab(canvas, Pl, fw, ss, fig.get("hair_colors", []))
        canvas, infos = R3.eye_precanvas(canvas, eye_boxes, ss, avoid, epal)
        fi = {"P": P, "fw": fw, "eye_boxes": eb, "brow_boxes": bb, "mouth_box": mb, "face_box": fb, "hands": hands,
              "infos_local": infos, "epal_hex": epal_hex}
    # CG: 눈썹 선 잇기(trace_strokes)는 끈다 — 앞머리에 가린 눈썹을 앞머리 위에 긋는다(v2.6 비친 눈썹, 별 모양 무늬)
    idx, raw, plog = PX.process(canvas, pal, ss, method, eye_boxes=eye_boxes, mouth_box=mouth_box, face_box=face_box,
                                brow_boxes=brow_boxes if fig.get("trace_brows") else (), outline=False, final_clean=True)
    log["process"] = {k: v for k, v in plog.items() if k != "orphans_kept"}
    S = idx.shape
    a = idx
    stages = {"raw": raw.copy(), "process": idx.copy()}
    skin_cols = [PX.snap_hex(pal, h) for h in info["log"]["r2"]["skin_cols"]]
    hair_ids = R3.hair_family(pal, fig.get("hair_colors", []))
    # v2.8 옷 램프: 인물 팔레트 고정은 피부·머리·눈 램프에만. 피부 다각형 밖(옷)은 옷 램프로 다시 칠한다.
    skin_m = poly_mask(fig["skin_polys_640"], S, 1, X0, Y0) if fig.get("skin_polys_640") else None
    # 옷 영역: costume_polys_640 이 있으면 그 안만(머리 하이라이트·소품 제외), 없으면 인물 − 피부
    cost_m = poly_mask(fig["costume_polys_640"], S, 1, X0, Y0) if fig.get("costume_polys_640") else np.ones(S, bool)
    skin_ramp_ids = sorted({PX.snap_hex(pal, h) for h in fig.get("skin_ramp", [])})
    cost_ids, cost_keep = [], set()
    if fig.get("costume") and skin_m is not None:
        cs = fig["costume"]
        ramp_hex = cs.get("ramp") or costume_ramp(cs["levels_L"], cs["ab"], fig.get("skin_ramp", []), cs.get("min_de", 15.5))
        n0 = len(pal)
        pal = np.concatenate([pal, np.array([PX.hex2rgb(h) for h in ramp_hex], np.uint8)], 0)
        cost_ids = list(range(n0, len(pal)))
        chroma = np.hypot(*lab_of(pal)[:, 1:].T)
        cost_keep = set(hair_ids) | set(np.nonzero(chroma < cs.get("keep_chroma_lt", 8))[0].tolist()) \
            | {PX.snap_hex(pal, h) for h in cs.get("keep", [])}
        if face is not None:
            cost_keep |= {PX.snap_hex(pal, h) for h in fi["epal_hex"].values()}
        src640 = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)[Y0:Y1, X0:X1]
        srcL = rgb2lab(np.clip(src640, 0, 1))[..., 0]
        creg = (a >= 0) & ~skin_m & cost_m
        a, ncos, cmap = recolor_costume(a, pal, creg, srcL, set(skin_ramp_ids), cost_ids, cost_keep,
                                        set(R3.line_cols(pal, 45.0).tolist()) - set(hair_ids))
        log["costume"] = {"ramp": ramp_hex, "recolored_px": ncos, "map": cmap}
        stages["costume"] = a.copy()
    R3.HAIR_IDS = tuple(sorted(hair_ids)) if fig.get("g13_hair_mass", True) else ()   # CG: 머리 덩어리는 얼굴 안 1px·2×2 밖(기본 켬)
    if face is not None:
        epal_idx = {k: PX.snap_hex(pal, h) for k, h in fi["epal_hex"].items()}
        skip_eye = box_mask(eye_boxes, S, grow=1)
        skip_g = skip_eye | box_mask([mouth_box], S, grow=1)
        eprot = cv2.dilate(skip_eye.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        frag_reg = box_mask([face_box], S) & ~box_mask(eye_boxes, S, grow=1) & ~box_mask([mouth_box], S, grow=1)
        nose_keep = np.zeros(S, bool)
        nx = Pl["eye_mid"][0] * 0.4 + Pl["mouth"][0] * 0.6
        ny = Pl["eye_mid"][1] * 0.45 + Pl["mouth"][1] * 0.55
        yy, xx = np.mgrid[0:S[0], 0:S[1]]
        nose_keep[(yy - ny) ** 2 + (xx - nx) ** 2 <= 9] = True
        intent = box_mask([shift_box(tuple(b), X0, Y0) for b in face.get("g12_keep", [])], S)
        # CG: 손(얼굴 상자에 걸친 손가락)은 얼굴 정리(조각·점·얼굴 안 1px)에서 뺀다 — 손가락 선이 조각나고 틈 메움이 격자를 만든다
        hand_m = box_mask([shift_box(b, X0, Y0) for b in hands], S)
        # 틈 메움은 얼굴 선 부위(눈썹·눈꺼풀 둘레·입·턱선 띠)에서만 — 인물 전체에 걸면 뺨·머리에 없는 선이 생긴다
        gap_reg = box_mask(brow_boxes, S, grow=2) | box_mask(eye_boxes, S, grow=2) | box_mask([mouth_box], S, grow=2)
        if face.get("jaw_pts_src"):
            jm = np.zeros(S, np.uint8)
            jp = np.int32([[p[0] * scale - X0, p[1] * scale - Y0] for p in face["jaw_pts_src"]])
            cv2.polylines(jm, [jp], False, 1, thickness=5)
            gap_reg |= jm > 0
        gap_reg &= ~hand_m
        speck_reg = box_mask([face_box], S, grow=6) & ~(cv2.dilate(skip_g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~intent & ~hand_m
        keep_o = skip_eye | intent
        skip_gi = skip_g | intent | hand_m
        frag_reg &= ~intent & ~hand_m
        nose_keep |= intent
        a, elog = R3.eye_fix160(a, pal, infos, epal_idx, majority=True)
        a, rest = restore_iris(a, stages["process"], infos, eye_boxes, epal_idx)
        log["eye_fix"] = elog
        log["iris_restored_px"] = rest
    else:
        epal_idx = {}
        skip_eye = skip_g = skip_gi = eprot = np.zeros(S, bool)
        keep_o = np.zeros(S, bool)
        frag_reg = speck_reg = nose_keep = gap_reg = hand_m = np.zeros(S, bool)
        face_box = (0, 0, 0, 0)
    a, olog = R3.outline_r3(a, pal, protect=eprot if face is not None else None)
    a, n_speck = R3.clean_specks(a, pal, speck_reg, hair_ids)
    a, n_orph = R3.clean_orphans_r4(a, pal, keep_o)
    a, n_frag = R3.clean_small_frags(a, pal, frag_reg, nose_keep)
    nfill = nthin = 0
    for _ in range(2):
        a, n1 = R3.bridge_gaps(a, pal, (a >= 0) & ~skip_g & gap_reg, skip_g | ~gap_reg)
        a, n2 = R3.thin_inner(a, pal, face_box, skip_gi, skin_cols)
        nfill, nthin = nfill + n1, nthin + n2
    a, n1 = R3.bridge_gaps(a, pal, (a >= 0) & ~skip_g & gap_reg, skip_g | ~gap_reg, no2x2=R3._face_region(a, face_box, skip_g, skin_cols))
    nfill += n1
    a, n2 = R3.clean_orphans_r4(a, pal, keep_o)
    a, olog2 = R3.outline_r3(a, pal, protect=eprot if face is not None else None)
    a, n3 = R3.clean_small_frags(a, pal, frag_reg, nose_keep)
    a, n4 = R3.clean_orphans_r4(a, pal, keep_o)
    a, n_pol = R3.polish_g12(a, pal, skip_gi, keep_o)
    if face is not None:                                   # v2.6 비친 눈썹·하이라이트 정리(포트레이트 base 마무리와 같음)
        bh_ = R3.hair_family(pal, fig.get("brow_hair_colors") or fig.get("hair_colors", []))
        c_ = R3.fix_seethrough(a, pal, brow_boxes, eye_boxes, bh_)
        R3.trim_highlights(a, eye_boxes, epal_idx, keep=fig.get("hl_keep", 2))
        log["seethrough_fixed"] = c_
        a, flog = finish_face(a, pal, eye_boxes, brow_boxes, mouth_box, face_box, epal_idx, skin_cols, hair_ids,
                              skip_g, skip_gi, keep_o, frag_reg, nose_keep, gap_reg)
        log["finish"] = flog
    a, tlog = thin_outline_cg(a, pal, eprot if face is not None else None, fig.get("outline_ge2_target", 0.12))
    log["thin_outline"] = tlog
    a, n5 = R3.clean_orphans_r4(a, pal, keep_o)
    log["orphans_last"] = n5
    a, n6 = R3.polish_g12(a, pal, skip_gi, keep_o)      # 깎기·정리로 열린 바깥선 칸을 다시 닫는다
    log["g12_polish_last"] = n6
    log["r3"] = {"outline": olog, "outline2_cut": olog2["cut_px"], "specks": n_speck, "orphans": n_orph + n2 + n4,
                 "frags": n_frag + n3, "gap_filled": nfill, "thin_inner": nthin, "g12_polish": n_pol}
    if cost_ids:                                          # 보정 단계가 옷 위에 다시 넣은 피부 램프 칸(선 잇기·외곽 색) → 옷 램프
        a, n_c2, cmap2 = recolor_costume(a, pal, (a >= 0) & ~skin_m & cost_m, srcL, set(skin_ramp_ids), cost_ids, cost_keep,
                                         set(R3.line_cols(pal, 45.0).tolist()) - set(hair_ids))
        log["costume"]["recolored_px_last"] = n_c2
        log["costume"]["map_last"] = cmap2
    if fig.get("redraw_lines"):                          # v2.9 손보정: 손가락·쇄골 선을 원화 진한 선 뼈대로 다시 긋기
        sLm = src_minL640(crop, X0, Y0, X1, Y1)
        log["redraw_lines"] = []
        for op in fig["redraw_lines"]:
            a, rlog = redraw_lines(a, pal, op, X0, Y0, sLm, skin_ramp_ids)
            log["redraw_lines"].append(rlog)
    for pf in fig.get("px_fix", []):                     # 손보정(고아 칸 등): 640 좌표 → 8 이웃 최다색(밖 포함)
        x, y = pf["xy"][0] - X0, pf["xy"][1] - Y0
        if pf.get("mode") == "color":
            a[y, x] = PX.snap_hex(pal, pf["color"])
            continue
        if pf.get("mode") == "clear":
            a[y, x] = -1
            continue
        nb = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1]
              and (pf.get("mode") != "majority_in" or a[y + dy, x + dx] >= 0)]      # majority_in: 인물 칸 중에서만
        vals, cnt = np.unique(nb, return_counts=True)
        a[y, x] = vals[cnt.argmax()]
    for pfl in fig.get("px_fill", []):                   # 손보정: 상자 안 from 색들 → color(머리 틈 벽색·체커 등)
        x0_, y0_, x1_, y1_ = pfl["box"]
        sub = a[max(y0_ - Y0, 0):y1_ - Y0, max(x0_ - X0, 0):x1_ - X0]
        fr = [PX.snap_hex(pal, h) for h in pfl["from"]]
        sub[np.isin(sub, fr)] = PX.snap_hex(pal, pfl["color"])
    for po in fig.get("px_outline", []):                 # 손보정: 상자 안 인물 바깥 테두리 칸(밖과 4-이웃)을 선색으로(손 윗변 등)
        x0_, y0_, x1_, y1_ = po["box"]
        col = PX.snap_hex(pal, po["color"])
        inside = a >= 0
        outn = np.zeros(S, bool)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh_ = np.pad(~inside, 1, constant_values=True)[1 + dy:1 + dy + S[0], 1 + dx:1 + dx + S[1]]
            outn |= sh_
        bm = np.zeros(S, bool)
        bm[max(y0_ - Y0, 0):max(y1_ - Y0, 0), max(x0_ - X0, 0):max(x1_ - X0, 0)] = True
        a[inside & outn & bm] = col
    for pp in fig.get("px_poly", []):                    # v2.9 손보정: 다각형 안 인물 칸 → color(from 이 있으면 그 색들만)
        pm = poly_mask([pp["poly"]], S, 1, X0, Y0) & (a >= 0)
        if pp.get("from"):
            pm &= np.isin(a, [PX.snap_hex(pal, h) for h in pp["from"]])
        if pp.get("not_from"):
            pm &= ~np.isin(a, [PX.snap_hex(pal, h) for h in pp["not_from"]])
        if pp.get("grow_out"):                           # 인물 밖 칸도 칠한다(머리끈처럼 마스크 밖으로 삐져나온 소품)
            pm = poly_mask([pp["poly"]], S, 1, X0, Y0)
        a[pm] = -1 if pp["color"] == "clear" else PX.snap_hex(pal, pp["color"])     # clear = 인물 밖(배경이 보임)
    for tie in fig.get("px_tie", []):                    # v2.9 손보정: 머리끈 금속 고리 — 기운 직사각형, 바깥 1px 선 + 묶음 방향 가로 고리 띠(밝은/어두운 번갈아)
        cx_, cy_ = tie["center"]
        w_, h_ = tie["w"], tie["h"]
        th = np.deg2rad(tie.get("angle", 0))
        yy, xx = np.mgrid[0:S[0], 0:S[1]]
        dx_, dy_ = xx + X0 - cx_, yy + Y0 - cy_
        u = dx_ * np.cos(th) + dy_ * np.sin(th)            # 고리 길이 방향(머리 묶음을 가로지름)
        v = -dx_ * np.sin(th) + dy_ * np.cos(th)           # 묶음 방향(고리가 쌓이는 방향)
        ins = (np.abs(u) <= w_ / 2) & (np.abs(v) <= h_ / 2)
        edge = ins & ~ndimage.binary_erosion(ins, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        band = tie.get("band", [2, 1])
        k_ = np.floor(v + h_ / 2).astype(int) % (band[0] + band[1])
        light = ins & ~edge & (k_ < band[0])
        dark = ins & ~edge & (k_ >= band[0])
        a[light] = PX.snap_hex(pal, tie["light"])
        a[dark] = PX.snap_hex(pal, tie["dark"])
        a[edge] = PX.snap_hex(pal, tie["line"])
    for pc_ in fig.get("px_cells", []):                  # v2.9 손보정: 칸 목록을 그대로 color 로(인물 밖 칸 포함, "clear" = 배경). from 이 있으면 그 색 칸만
        fr_ = {PX.snap_hex(pal, h) for h in pc_.get("from", [])}
        col_ = -1 if pc_["color"] == "clear" else PX.snap_hex(pal, pc_["color"])
        for x, y in pc_["cells"]:
            yy_, xx_ = y - Y0, x - X0
            if 0 <= yy_ < S[0] and 0 <= xx_ < S[1] and (not fr_ or int(a[yy_, xx_]) in fr_):
                a[yy_, xx_] = col_
    for rm in fig.get("px_remap", []):                   # v2.9 손보정: 다각형 안 인물 칸 중 to 에 없는 색 → to 중 Lab 최근접(멍 같은 보라 그늘 → 피부 그늘 2단)
        pm = poly_mask([rm["poly"]], S, 1, X0, Y0) & (a >= 0)
        if rm.get("interior_only", True):               # 인물 바깥선 칸은 두고(외곽 닫힘 유지) 안쪽만
            pm &= ~boundary_cells(a)
        to = [PX.snap_hex(pal, h) for h in rm["to"]]
        skip = set(R3.line_cols(pal, rm.get("keep_L_le", 35.0)).tolist()) | {PX.snap_hex(pal, h) for h in rm.get("keep", [])}
        lab_ = lab_of(pal)
        frm = {PX.snap_hex(pal, h) for h in rm.get("from", [])}
        for c in np.unique(a[pm]):
            c = int(c)
            if c in to or c in skip or (frm and c not in frm):
                continue
            t = to[int(np.argmin(((lab_[to] - lab_[c]) ** 2).sum(1)))]
            a[pm & (a == c)] = t
    for dd in fig.get("px_dots", []):                    # v2.9 손보정: 주름 선 점선(≤max_px 칸 조각) → 2칸 안 같은 색 조각과 잇고, 남은 조각은 둘레 면 색으로
        pm = poly_mask([dd["poly"]], S, 1, X0, Y0) & (a >= 0)
        cols = [PX.snap_hex(pal, h) for h in dd["colors"]]
        mx = dd.get("max_px", 2)
        nb_ = 0
        for _ in range(3):
            m = pm & np.isin(a, cols)
            lb_, n_ = ndimage.label(m, structure=np.ones((3, 3)))
            if not n_:
                break
            sz_ = np.bincount(lb_.ravel())
            changed = False
            for i in range(1, n_ + 1):
                if sz_[i] > mx:
                    continue
                ys_, xs_ = np.nonzero(lb_ == i)
                best = None
                for y, x in zip(ys_, xs_):
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            yy_, xx_ = y + dy, x + dx
                            if 0 <= yy_ < S[0] and 0 <= xx_ < S[1] and lb_[yy_, xx_] > 0 and lb_[yy_, xx_] != i:
                                dd_ = max(abs(dy), abs(dx))
                                if dd_ == 2 and (best is None or dd_ < best[0]):
                                    best = (dd_, y, x, yy_, xx_)
                if best is not None:
                    _, y, x, yy_, xx_ = best
                    my, mx_ = (y + yy_) // 2 if (y + yy_) % 2 == 0 else y + np.sign(yy_ - y), (x + xx_) // 2 if (x + xx_) % 2 == 0 else x + np.sign(xx_ - x)
                    if pm[my, mx_]:
                        a[my, mx_] = a[y, x]
                        nb_ += 1
                        changed = True
            if not changed:
                break
        m = pm & np.isin(a, cols)                          # 그래도 남은 홀로 조각 → 둘레 면 색
        lb_, n_ = ndimage.label(m, structure=np.ones((3, 3)))
        sz_ = np.bincount(lb_.ravel()) if n_ else np.zeros(1, int)
        nr_ = 0
        for i in range(1, n_ + 1):
            if sz_[i] > mx:
                continue
            for y, x in zip(*np.nonzero(lb_ == i)):
                v_ = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1]
                      and a[y + dy, x + dx] >= 0 and a[y + dy, x + dx] not in cols]
                if v_:
                    vals, cnt = np.unique(v_, return_counts=True)
                    a[y, x] = vals[cnt.argmax()]
                    nr_ += 1
        log.setdefault("px_dots", []).append({"bridged": nb_, "removed": nr_})
    for fl in fig.get("finger_lines", []):               # 손 인서트(HAND_FRAGMENTS): 손가락 사이 그늘 띠 + 끊긴 선 조각 → 띠는 그늘 한 색, 띠 윗변(edge)을 끊김 없는 1px 선으로
        reg_ = poly_mask([fl["poly"]], S, 1, X0, Y0) & (a >= 0) & ~boundary_cells(a)
        lc_ = set(R3.line_cols(pal, fl.get("line_L", 45.0)).tolist())
        bandc = {PX.snap_hex(pal, h) for h in fl.get("band", [])} | lc_
        band = reg_ & np.isin(a, list(bandc))
        lbb, nbb = ndimage.label(band, structure=np.ones((3, 3)))
        edt_ = ndimage.distance_transform_edt(band)
        for i in range(1, nbb + 1):                       # 두꺼운 덩어리(손바닥·엄지 그늘 면)는 그대로 — 가는 띠만
            cm_ = lbb == i
            if edt_[cm_].max() > fl.get("max_half", 2.5) or cm_.sum() < fl.get("min_px", 4):
                band &= ~cm_
                if cm_.sum() < fl.get("min_px", 4):       # 띠가 아닌 작은 선 조각 → 손가락 면 색
                    a[cm_ & reg_ & np.isin(a, list(lc_))] = PX.snap_hex(pal, fl["fill"])
        a[band] = PX.snap_hex(pal, fl["shadow"])
        side = {"top": (1, 0), "bottom": (-1, 0), "left": (0, 1), "right": (0, -1)}[fl.get("edge", "top")]
        nb_ = np.zeros(S, bool)                           # 띠의 edge 쪽 이웃이 띠 밖 인물 칸이면 그 칸이 선
        dy_, dx_ = side
        sh_ = np.zeros(S, bool)
        sh_[max(dy_, 0):S[0] + min(dy_, 0), max(dx_, 0):S[1] + min(dx_, 0)] = \
            ((~band) & (a >= 0))[max(-dy_, 0):S[0] + min(-dy_, 0), max(-dx_, 0):S[1] + min(-dx_, 0)]
        edge_ = band & sh_ if fl.get("line") else np.zeros(S, bool)     # line 없음 = 띠 안 선 조각만 그늘로(엄지 옆 등)
        le_, ne_ = ndimage.label(edge_, structure=np.ones((3, 3)))
        if ne_:
            sz_e = np.bincount(le_.ravel())
            edge_ &= sz_e[le_] >= fl.get("min_len", 5)
        if fl.get("line"):
            a[edge_] = PX.snap_hex(pal, fl["line"])
        log.setdefault("finger_lines", []).append({"band_px": int(band.sum()), "line_px": int(edge_.sum())})
    for ln in fig.get("px_lines", []):                   # 손보정 1px 선(손가락 사이 등): 640 좌표 점 목록 또는 꺾은선(poly), 인물 안 칸만
        col = PX.snap_hex(pal, ln["color"])
        pts = list(ln.get("pts", []))
        if ln.get("poly"):
            lm_ = np.zeros(S, np.uint8)
            cv2.polylines(lm_, [np.int32(np.array(ln["poly"]) - [X0, Y0])], False, 1, thickness=1, lineType=cv2.LINE_8)
            pts += [(int(x) + X0, int(y) + Y0) for y, x in zip(*np.nonzero(lm_))]
        for (x, y) in pts:
            if 0 <= y - Y0 < S[0] and 0 <= x - X0 < S[1] and (a[y - Y0, x - X0] >= 0 or ln.get("outside")):
                a[y - Y0, x - X0] = col
    stages["hand_fix"] = a.copy()
    a, n_d3 = dechecker3(a, a >= 0)                       # 인물 안 3×3 체커(디더 모양) → 가운데를 둘레 십자 색으로
    log["dechecker3"] = n_d3
    hand_fix = any(fig.get(k_) for k_ in ("px_fix", "px_lines", "px_outline", "px_fill", "px_poly", "px_remap", "redraw_lines",
                                          "px_tie", "px_dots", "px_cells", "finger_lines", "px_last"))
    if hand_fix:                                          # 손보정 뒤 바깥선 닫기·고아 정리를 한 번 더(포트레이트 마무리와 같은 함수)
        a, n7 = R3.polish_g12(a, pal, skip_gi, keep_o)
        a, n8 = R3.clean_orphans_r4(a, pal, keep_o)
        log["after_px_fix"] = {"g12_polish": n7, "orphans": n8}
    # v2.9: 피부 반점 흡수(SKIN_SPECKLE) · 바깥선을 가장 어두운 단/선색으로(OUTLINE_DARK)
    ctx_like = {"skin_ramp_ids": skin_ramp_ids, "cost_ids": cost_ids, "hair_ids": hair_ids,
                "outline_ok_ids": [PX.snap_hex(pal, h) for h in fig.get("outline_ok", [])]}   # 손보정으로 정한 바깥선 색(손 선색 등)
    sp_reg = (skin_m if skin_m is not None else np.zeros(S, bool)) & (a >= 0) & ~skip_g & ~nose_keep
    v29 = {"despeckle": 0, "outline_dark": 0}
    rl_ids = red_line_ids(pal)
    for _ in range(2):
        for oo in fig.get("outline_one", []):            # 팔·어깨 바깥선을 피부 램프 가장 어두운 단 한 색으로(짙은 선·중간 톤 번갈음 없앰)
            bnd = boundary_cells(a)
            om = poly_mask([oo["poly"]], S, 1, X0, Y0) & bnd & np.isin(a, list(skin_ramp_ids) + rl_ids)
            oc, fb = PX.snap_hex(pal, oo["color"]), PX.snap_hex(pal, oo.get("fallback", "#000000"))
            Lpal = lab_of(pal)[:, 0]
            for y, x in zip(*np.nonzero(om)):              # 안쪽 최다색보다 L 8 이상 어둡지 않으면(안쪽도 그늘 단) 바깥선 닫힘(g12)을 위해 fallback 선색
                nb = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1]
                      and a[y + dy, x + dx] >= 0 and not bnd[y + dy, x + dx]]
                if nb:
                    v_, c_ = np.unique(nb, return_counts=True)
                    inner = int(v_[c_.argmax()])
                    a[y, x] = oc if Lpal[inner] - Lpal[oc] >= 8 else fb
                else:
                    a[y, x] = oc
            v29["outline_one"] = v29.get("outline_one", 0) + int(om.sum())
            if oo.get("inner_color"):                    # 바깥선 바로 안쪽의 같은 선색 띠 → 그늘 단(바깥선 1px, 안쪽보다 어둡게 = g12 닫힘)
                bnd = boundary_cells(a)
                near = cv2.dilate(bnd.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                ib = poly_mask([oo["poly"]], S, 1, X0, Y0) & ~bnd & near & (a == oc)
                a[ib] = PX.snap_hex(pal, oo["inner_color"])
                v29["outline_one_inner"] = v29.get("outline_one_inner", 0) + int(ib.sum())
        if skin_ramp_ids and fig.get("skin_despeckle", True):
            a, n9 = skin_despeckle(a, sp_reg, skin_ramp_ids, max_px=fig.get("despeckle_max_px", 3))
            v29["despeckle"] += n9
        if fig.get("outline_dark", True):
            a, n10 = outline_darken(a, pal, ctx_like, skin_m, eprot)
            v29["outline_dark"] += n10
        a, n11 = R3.clean_orphans_r4(a, pal, keep_o)
        v29["orphans"] = v29.get("orphans", 0) + n11
    a, n12 = close_open_edges(a, pal)                    # 손보정·흡수 뒤 열린 바깥선 칸 → 가장 가까운 선색(g12 와 같은 기준)
    v29["closed_edges"] = n12
    n13 = 0
    for (y, x, t, _sh, fill, run) in R3.thickness(a, pal):   # 손보정이 기존 선 옆에 선을 그어 생긴 3px 이상 바깥선 → 2px 로(G13)
        if t >= 3:
            for (yy, xx) in run[1:]:
                if not eprot[yy, xx]:
                    a[yy, xx] = fill
                    n13 += 1
    v29["thick_cut"] = n13
    nsw = 0
    for fs_ in fig.get("frag_sweep", []):                # 손 인서트(HAND_FRAGMENTS): 손 상자 안 선색 ≤max_px 칸 조각(바깥선 칸 제외) → 둘레 면 색
        bm_ = box_mask([shift_box(tuple(fs_["box"]), X0, Y0)], S) & (a >= 0) & ~boundary_cells(a)
        lcs_ = R3.line_cols(pal, fs_.get("line_L", 45.0)).tolist()
        for c_ in lcs_:
            lc_m, nc_ = ndimage.label(bm_ & (a == c_), structure=np.ones((3, 3)))
            if not nc_:
                continue
            szc = np.bincount(lc_m.ravel())
            for i in np.nonzero((szc <= fs_.get("max_px", 2)) & (np.arange(len(szc)) > 0))[0]:
                for y, x in zip(*np.nonzero(lc_m == i)):
                    v_ = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1]
                          and a[y + dy, x + dx] >= 0 and a[y + dy, x + dx] not in lcs_]
                    if v_:
                        vals, cnt = np.unique(v_, return_counts=True)
                        a[y, x] = vals[cnt.argmax()]
                        nsw += 1
    v29["frag_sweep"] = nsw
    nlast = 0
    for pl_ in fig.get("px_last", []):                   # r5: 마지막 손보정 — 앞 정리 단계(고아·닫기·흡수)가 되돌리지 않게 frag_sweep 뒤에 칠한다
        if pl_.get("between"):                            # 손가락 사이: 열마다 위 손가락 면(face) 아래 ~ 아래 손가락 면 위 칸을 첫 칸 = line, 나머지 = fill(띠 1px 선 + 그늘 한 색)
            x0b, y0b, x1b, y1b = shift_box(tuple(pl_["box"]), X0, Y0)
            face_ = [PX.snap_hex(pal, h) for h in pl_["face"]]
            lc0, fc0 = PX.snap_hex(pal, pl_["line"]), PX.snap_hex(pal, pl_["fill"])
            for xx in range(max(x0b, 0), min(x1b, S[1])):
                colv = a[max(y0b, 0):min(y1b, S[0]), xx]
                isf = np.isin(colv, face_)
                yy = 0
                while yy < len(colv):
                    if isf[yy] and yy + 1 < len(colv) and not isf[yy + 1] and colv[yy + 1] >= 0:
                        e_ = yy + 1
                        while e_ < len(colv) and not isf[e_] and colv[e_] >= 0:
                            e_ += 1
                        y_abs = max(y0b, 0)
                        if e_ < len(colv) and isf[e_] and e_ - (yy + 1) < pl_.get("min_run", 2):   # 손가락 면 안 1칸 점 → 위 면 색
                            a[y_abs + yy + 1:y_abs + e_, xx] = colv[yy]
                            nlast += e_ - yy - 1
                        elif e_ < len(colv) and isf[e_] and e_ - (yy + 1) <= pl_.get("max_run", 14):
                            a[y_abs + yy + 1, xx] = lc0
                            a[y_abs + yy + 2:y_abs + e_, xx] = fc0
                            nlast += e_ - yy - 1
                        yy = e_
                    else:
                        yy += 1
            bb_ = box_mask([(x0b, y0b, x1b, y1b)], S) & boundary_cells(a) & (a == fc0)   # 띠가 실루엣 가장자리에 닿은 칸 = 바깥선(닫힘)
            a[bb_] = lc0
            continue
        tgt = np.zeros(S, bool)
        if pl_.get("poly"):
            tgt |= poly_mask([pl_["poly"]], S, 1, X0, Y0)
        if pl_.get("box"):
            tgt |= box_mask([shift_box(tuple(pl_["box"]), X0, Y0)], S)
        for cx_, cy_ in pl_.get("cells", []):
            if 0 <= cy_ - Y0 < S[0] and 0 <= cx_ - X0 < S[1]:
                tgt[cy_ - Y0, cx_ - X0] = True
        if pl_.get("glyph"):                              # 음각 글자: 1px 획(소품 면 색 한 단 어둡게), wear 상자(글자 기준 [x0,y0,x1,y1]) 안 획은 닳아 지움, 남은 1칸 조각도 지움
            gm_ = glyph_mask(pl_["glyph"], pl_.get("dir", "h"))
            gx_, gy_ = pl_["xy"][0] - X0, pl_["xy"][1] - Y0
            gh_, gw_ = gm_.shape
            g_ = np.zeros(S, bool)
            g_[gy_:gy_ + gh_, gx_:gx_ + gw_] = gm_
            for wb_ in pl_.get("wear", []):
                g_[gy_ + wb_[1]:gy_ + wb_[3], gx_ + wb_[0]:gx_ + wb_[2]] = False
            lbg_, ng_ = ndimage.label(g_, structure=np.ones((3, 3)))
            if ng_:
                g_ &= np.bincount(lbg_.ravel())[lbg_] >= 2
            tgt |= g_
            log["glyph_px"] = int(g_.sum())
        tgt &= a >= 0
        if not pl_.get("edges"):
            tgt &= ~boundary_cells(a)
        if pl_.get("from"):
            tgt &= np.isin(a, [PX.snap_hex(pal, h) for h in pl_["from"]])
        a[tgt] = PX.snap_hex(pal, pl_["color"])
        nlast += int(tgt.sum())
    v29["px_last"] = nlast
    for _ in range(3):                                    # 마지막 고아(정리 순서상 남은 칸) → 인물 안 8-이웃 최다색
        orr = R3.orphans(a, keep_o) & (a >= 0)
        if not orr.any():
            break
        for y, x in zip(*np.nonzero(orr)):
            v_ = [int(a[y + dy, x + dx]) for dy, dx in R3.N8 if 0 <= y + dy < S[0] and 0 <= x + dx < S[1] and a[y + dy, x + dx] >= 0]
            if v_:
                vals, cnt = np.unique(v_, return_counts=True)
                a[y, x] = vals[cnt.argmax()]
                v29["orphans_last"] = v29.get("orphans_last", 0) + 1
    log["v29_fix"] = v29
    full = np.full((H, W), -1, np.int16)
    full[Y0:Y1, X0:X1] = a
    ctx = {"origin": (X0, Y0), "local": a, "pal": pal, "skin_cols": skin_cols, "hair_ids": hair_ids, "epal_idx": epal_idx,
           "skip_g": skip_g, "skip_gi": skip_gi, "eprot": eprot, "keep_o": keep_o, "frag_reg": frag_reg,
           "nose_keep": nose_keep, "info": info, "stages": stages, "gap_reg": gap_reg, "hand_m": hand_m,
           "skin_m": skin_m, "cost_m": cost_m, "skin_ramp_ids": skin_ramp_ids, "cost_ids": cost_ids,
           "hand_boxes_640": [shift_box(tuple(b), 0, 0) for b in fig.get("hand_boxes_640", [])],
           "outline_ok_ids": ctx_like["outline_ok_ids"]}
    if fi is not None:
        fi["local"] = {"eye_boxes": eye_boxes, "brow_boxes": brow_boxes, "mouth_box": mouth_box, "face_box": face_box, "P": Pl}
    return full, pal, log, fi, ctx


def restore_iris(a, proc, infos, eye_boxes, epal_idx):
    """CG: 홍채 윗단이 아주 어두운 원화(L<32 — 위 속눈썹 띠와 붙음)는 r3fix 눈 역할 분할이 그 칸을 '속눈썹'으로 보고
    eye_fix160 이 속눈썹색으로 덮는다(홍채 높이가 반으로 줄어 눈이 깨짐). 축소 직후(process) 홍채 덩어리 —
    동공·하이라이트를 품은 홍채색 8-연결 덩어리 — 중 속눈썹색으로 바뀐 칸만 되돌리고, 그 칸을 홍채 덮임(cov iris_all)에 넣는다."""
    lash = epal_idx.get("lash", -9)
    ids = [epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx]
    core = [epal_idx[k] for k in ("pupil", "hl") if k in epal_idx]
    out = a.copy()
    n_all = []
    for inf, (x0, y0, x1, y1) in zip(infos, eye_boxes):
        if not inf.get("open"):
            n_all.append(0)
            continue
        m = np.zeros(a.shape, bool)
        m[y0:y1, x0:x1] = np.isin(proc[y0:y1, x0:x1], ids)
        lb, n = ndimage.label(m, np.ones((3, 3)))
        if not n:
            n_all.append(0)
            continue
        score = [int(np.isin(proc[lb == i], core).sum()) for i in range(1, n + 1)]
        comp = lb == (int(np.argmax(score)) + 1)
        r = comp & (out == lash)
        out[r] = proc[r]
        if "pupil" in epal_idx:                          # 홍채 덩어리 안에 갇힌 속눈썹색(어두운 동공 자리) → 동공색
            irm = comp & np.isin(out, ids)
            pts = np.argwhere(irm)[:, ::-1].astype(np.int32)
            hull = np.zeros(a.shape, np.uint8)
            if len(pts) >= 3:
                cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
            inside = (hull > 0) & (out == lash)
            out[inside] = epal_idx["pupil"]
            r = r | inside
        ox, oy = inf["origin"]
        cv_ = inf["cov"]["iris_all"]
        for y, x in zip(*np.nonzero(r)):
            if 0 <= y - oy < cv_.shape[0] and 0 <= x - ox < cv_.shape[1]:
                cv_[y - oy, x - ox] = 1.0
        n_all.append(int(r.sum()))
    return out, n_all


def square_call(fn, a, *args, **kw):
    """r3fix 의 정사각(160) 전제 함수를 직사각 배열에 — -1 로 덧대 정사각으로 부르고 잘라 돌려준다(제자리 수정 함수용)."""
    h, w = a.shape
    n = max(h, w)
    sq = np.full((n, n), -1, a.dtype)
    sq[:h, :w] = a
    frames = {"base": sq}
    res = fn(frames, *args, **kw)
    return frames["base"][:h, :w].copy(), res


def finish_face(a, pal, eye_boxes, brow_boxes, mouth_box, face_box, epal_idx, skin_cols, hair_ids, skip_g, skip_gi, keep_o,
                frag_reg, nose_keep, gap_reg):
    """포트레이트 base 마무리(v2.5 v25_fix: 떨어진 속눈썹 잇기·입 2×2 깎기) + 마지막 틈 메움(gap_reg 안)·얼굴 안 1px·고아."""
    eye_ids = set(epal_idx.values())
    lash_ids = {epal_idx[k] for k in ("lash",) if k in epal_idx}
    body_ids = {epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx}
    lg = {}
    a, v = square_call(R3.v25_fix, a, pal, list(eye_boxes), list(brow_boxes), mouth_box, eye_ids, lash_ids, body_ids,
                       set(skin_cols), [], keep=None, hair_ids=tuple(hair_ids))
    lg["v25_fix"] = v
    a, n1 = R3.bridge_gaps(a, pal, (a >= 0) & ~skip_g & gap_reg, skip_g | ~gap_reg, no2x2=R3._face_region(a, face_box, skip_g, skin_cols))
    a, n2 = R3.thin_inner(a, pal, face_box, skip_gi, skin_cols)
    a, n3 = R3.clean_small_frags(a, pal, frag_reg, nose_keep)
    a, n4 = R3.clean_orphans_r4(a, pal, keep_o)
    lg.update(gap_px=n1, thin_px=n2, frags=n3, orphans=n4)
    return a, lg


def thin_outline_cg(a, pal, protect, target=0.12):
    """G13 CG: 실루엣 바깥선 2px 칸 비율을 target 아래로 — 2px 의 안쪽 선 칸을 안쪽 면색으로 깎는다
    (사용자 요청 ④ 외곽선 두께). 바깥 가장자리 칸(sel-out)은 건드리지 않으므로 닫힘은 그대로."""
    out = a.copy()
    cut = 0
    for _ in range(4):
        th = R3.thickness(out, pal)
        if not th:
            break
        n = len(th)
        thick = [q for q in th if q[2] >= 2]
        if len(thick) / n <= target:
            break
        need = int(np.ceil(len(thick) - target * n))
        thick.sort(key=lambda q: (q[3], -q[2]))         # 빛 쪽(그늘 아님) 먼저, 두꺼운 것 먼저
        done = 0
        for (y, x, t, sh, fill, run) in thick:
            if done >= need:
                break
            if protect is not None and any(protect[p] for p in run):
                continue
            for p in run:
                out[p] = fill
                cut += 1
            done += 1
        if done == 0:
            break
    return out, {"cut_px": cut}


def dechecker3(idx: np.ndarray, region: np.ndarray, iters=4) -> tuple[np.ndarray, int]:
    """3×3 체커판(가운데·네 귀 = c, 십자 = o) → 가운데를 o 로(체커가 깨지고 o 십자가 한 덩어리가 된다)."""
    out = idx.copy()
    n = 0
    for _ in range(iters):
        a = out
        c = a[1:-1, 1:-1]
        corners = (a[:-2, :-2] == c) & (a[:-2, 2:] == c) & (a[2:, :-2] == c) & (a[2:, 2:] == c)
        o = a[:-2, 1:-1]
        cross = (a[2:, 1:-1] == o) & (a[1:-1, :-2] == o) & (a[1:-1, 2:] == o) & (o != c) & (o >= 0) & (c >= 0)
        hit = corners & cross & region[1:-1, 1:-1]
        if not hit.any():
            break
        for y, x in zip(*np.nonzero(hit)):
            out[y + 1, x + 1] = out[y, x + 1]
            n += 1
    return out, n


def checker3(idx: np.ndarray, region: np.ndarray) -> int:
    """디더 = 3×3 체커판(가운데 십자와 네 귀가 서로 다른 두 색). 대각선 1px 선이 만드는 2×2 체커는 디더가 아니다."""
    a = idx
    c = a[1:-1, 1:-1]
    corners = (a[:-2, :-2] == c) & (a[:-2, 2:] == c) & (a[2:, :-2] == c) & (a[2:, 2:] == c)
    o = a[:-2, 1:-1]
    cross = (a[2:, 1:-1] == o) & (a[1:-1, :-2] == o) & (a[1:-1, 2:] == o) & (o != c)
    return int((corners & cross & region[1:-1, 1:-1]).sum())


# ------------------------------------------------------------------ ⑦ 검사
def thickness_stats(a, pal):
    th = R3.thickness(a, pal)
    ts = np.array([t for (_, _, t, _, _, _) in th]) if th else np.array([1])
    return {"n_edge": int(len(ts)), "mean": round(float(ts.mean()), 3), "ge2_ratio": round(float((ts >= 2).mean()), 3),
            "ge3": int((ts >= 3).sum()), "pass": bool(ts.mean() <= 1.2 and (ts >= 2).mean() <= 0.15 and (ts >= 3).sum() == 0)}


def hl_blobs(a, epal_idx, box):
    x0, y0, x1, y1 = box
    hl = a[y0:y1, x0:x1] == epal_idx.get("hl", -9)
    lb, n = ndimage.label(hl, np.ones((3, 3)))
    return [int((lb == i).sum()) for i in range(1, n + 1)]


def jaw_continuity(a, pal, pts, skin_cols, dl=10.0, tol=2):
    """턱선(귀 아래~턱끝 점들)을 따라 tol px 안에 선·실루엣 가장자리·ΔL≥10 경계가 있는 비율.
    tol=2: 턱 점은 원화에서 손으로 찍어 ÷2.4 한 값이라 ±1px 오차가 있다."""
    pl = PX._lab(pal / 255.0)
    edge, _ = R3._edge(a)
    Hh, Ww = a.shape
    ok = tot = 0
    miss = []
    for p, q in zip(pts[:-1], pts[1:]):
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        for t in range(n):
            x = int(round(p[0] + (q[0] - p[0]) * t / max(n - 1, 1)))
            y = int(round(p[1] + (q[1] - p[1]) * t / max(n - 1, 1)))
            tot += 1
            good = False
            for dy in range(-tol, tol + 1):
                for dx in range(-tol, tol + 1):
                    yy, xx = y + dy, x + dx
                    if not (0 <= yy < Hh and 0 <= xx < Ww) or a[yy, xx] < 0:
                        continue
                    if edge[yy, xx]:
                        good = True
                    for ddy, ddx in R3.N4:
                        y2, x2 = yy + ddy, xx + ddx
                        if 0 <= y2 < Hh and 0 <= x2 < Ww and a[y2, x2] >= 0 and abs(pl[a[yy, xx], 0] - pl[a[y2, x2], 0]) >= dl \
                                and (a[yy, xx] in skin_cols or a[y2, x2] in skin_cols):
                            good = True
            ok += good
            if not good and len(miss) < 6:
                miss.append([x, y])
    return {"ratio": round(ok / max(tot, 1), 3), "miss": miss, "pass": ok == tot}


def blush_cols(pal, skin_cols, da=6.0):
    pl = PX._lab(pal / 255.0)
    base_a = np.median(pl[skin_cols, 1]) if len(skin_cols) else 0
    return [i for i in range(len(pal)) if pl[i, 0] >= 35 and pl[i, 1] >= base_a + da and np.hypot(pl[i, 1], pl[i, 2]) > 20]


def face_gates(full, pal, fi, ctx, fig, ref_j14, ref_g11):
    """얼굴 검사(references/checks.md 5절)(원본 해상도 그대로). full = 인물 idx(640, 밖 -1)."""
    X0, Y0 = ctx["origin"]
    a = ctx["local"]
    L = fi["local"]
    fw = fi["fw"]
    s = fw / 52.0
    res = {"face_w": round(fw, 1), "s": round(s, 3)}
    epal_idx, skin_cols = ctx["epal_idx"], ctx["skin_cols"]
    P = L["P"]
    # G6 광대 행 피부 폭
    row = min(int(round(max(b[3] for b in L["eye_boxes"]) + 1)), a.shape[0] - 1)
    xs = [x for x in range(max(int(P["face_l"][0]) - 4, 0), min(int(P["face_r"][0]) + 5, a.shape[1])) if a[row, x] in skin_cols]
    g6 = (max(xs) - min(xs) + 1) if xs else 0
    res["G6"] = {"row": row + Y0, "skin_w": g6, "pass": g6 >= 40}
    # G11 눈(r3fix.g11_eyes v23 + CG 크기 보정)
    g11 = R3.g11_eyes(a, pal, fi["infos_local"], epal_idx, v23=True)
    hl_cap = max(1, round(4 * s * s))
    eyes = []
    for k, (e, b) in enumerate(zip(g11["eyes"], L["eye_boxes"])):
        e = {kk: vv for kk, vv in e.items() if kk not in ("iou_miss", "iou_extra")}
        bl = hl_blobs(a, epal_idx, b)
        e["hl_blobs"] = bl
        e["role"] = "near" if k == (0 if fig.get("near", "l") == "l" else 1) else "far"
        ok = e.get("open") and e["iris_parts"] == 1 and (e["pupil_px"] >= 1) and 1 <= len(bl) <= 2 and all(1 <= v <= hl_cap for v in bl) \
            and e["iou"] >= 0.85 and e.get("foreign_px", 0) == 0 and (e["role"] == "near" or e["iris_w"] >= 5)
        e["pass_cg"] = bool(ok)
        eyes.append(e)
    lr = dict(g11["lr"] or {})
    # CG: 고개 기울기(랜드마크 두 눈 높이 차)만큼은 홍채 위끝이 달라야 맞다 — 기울기를 뺀 차로 잰다(원값 d_top 도 남김)
    tilt = round(P["eye_r"][1] - P["eye_l"][1], 2)
    e0, e1 = g11["eyes"][0], g11["eyes"][1]
    if lr and e0.get("iris_top") is not None and e1.get("iris_top") is not None:
        lr["tilt_px"] = tilt
        lr["d_top_tilt_corrected"] = round(abs((e1["iris_top"] - e0["iris_top"]) - tilt), 2)
    # v2.8(c): 고개 기울기 ≥2px 이면 보정값 ≤1.5 까지(랜드마크 정밀도 ±0.4px)
    top_cap = 1.5 if abs(tilt) >= 2 else 1.0
    if lr:
        lr["d_top_cap"] = top_cap
    lr_ok = bool(lr and lr.get("d_top") is not None and lr["d_top_tilt_corrected"] <= top_cap and lr["d_h"] / s <= 2)
    lashes = []
    lash_ids = {epal_idx[k] for k in ("lash",) if k in epal_idx}
    body_ids = {epal_idx[k] for k in ("iris0", "iris1", "iris2", "pupil", "hl") if k in epal_idx}
    eye_ids = set(epal_idx.values())
    for b in L["eye_boxes"]:
        try:
            lf = R3.lash_frags(a, pal, b, eye_ids, lash_ids, body_ids, np.isin(a, skin_cols), hair_ids=tuple(ctx["hair_ids"]))
        except Exception as ex:                          # noqa: BLE001 — 시그니처 차이 대비(검사 누락은 로그로 남김)
            lf = {"error": str(ex)}
        lashes.append(lf)
    nlash = sum(len(q) for q in lashes if isinstance(q, list))
    res["G11"] = {"eyes": eyes, "lr": lr, "lr_pass_s": lr_ok, "hl_cap": hl_cap, "lash_frags": lashes, "lash_frags_n": nlash,
                  "pass": bool(all(e["pass_cg"] for e in eyes) and lr_ok and nlash == 0)}
    # G12
    reg = (a >= 0) & ~ctx["skip_g"]
    g12 = R3.g12_lines(a, pal, reg & ctx["gap_reg"], ctx["skip_g"] | ~ctx["gap_reg"])
    g12_all = R3.g12_lines(a, pal, reg, ctx["skip_g"])                # (a) 실루엣 전체 닫힘
    frags = R3.small_line_frags(a, pal, ctx["frag_reg"] & ~ctx["nose_keep"])
    bh = R3.hair_family(pal, fig.get("brow_hair_colors") or fig.get("hair_colors", []))
    sb = R3.seethrough_brows(a, pal, L["brow_boxes"], L["eye_boxes"], bh)
    if fi.get("jaw_src"):
        jp = [[p[0] * fi["scale"] - X0, p[1] * fi["scale"] - Y0] for p in fi["jaw_src"]]
        hb = [shift_box(b, X0, Y0) for b in fi["hands"]]
        cov = [any(b[0] <= p[0] < b[2] and b[1] <= p[1] < b[3] for b in hb) for p in jp]
        segs, cur = [], []
        for p, c in zip(jp, cov):                      # 손에 가린 점(손 상자 안)에서 턱선을 끊어 구간별로 잰다
            if c:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
            else:
                cur.append(p)
        if len(cur) >= 2:
            segs.append(cur)
        parts = [jaw_continuity(a, pal, sg, skin_cols) for sg in segs]
        jaw = {"ratio": min(q["ratio"] for q in parts) if parts else None, "segments": parts,
               "hand_covered_pts": int(sum(cov)), "pass": all(q["pass"] for q in parts) if parts else None}
    else:
        jaw = {"ratio": None, "pass": None, "note": "jaw_pts 없음"}
    res["G12"] = {"a_outline_closed": g12_all["outline_closed"], "a_open_samples": [[x + X0, y + Y0] for x, y in g12_all["open_samples"]],
                  "b_gaps_face": g12["gaps_left"], "b_gap_samples": [[x + X0, y + Y0] for x, y in g12["gap_samples"]],
                  "c_frags_face": len(frags), "d_seethrough_brows": len(sb), "e_jaw": jaw,
                  "f_fingers": "사람 판정(face 시트 손 상자)",
                  "pass": bool(g12_all["outline_closed"] == 1.0 and g12["gaps_left"] == 0 and len(frags) <= 2 and len(sb) < 2
                               and jaw.get("pass") is not False)}
    # G13
    th = thickness_stats(a, pal)
    g13 = R3.g13_outline(a, pal, L["face_box"], ctx["skip_gi"], skin_cols, protect=ctx["eprot"])
    mouth2 = R3.mouth_2x2(a, pal, L["mouth_box"]) if hasattr(R3, "mouth_2x2") else None
    m2n = int(np.asarray(mouth2[0] if isinstance(mouth2, tuple) else mouth2).sum()) if mouth2 is not None and not isinstance(mouth2, (int, list, dict)) \
        else (len(mouth2) if isinstance(mouth2, list) else (mouth2 if isinstance(mouth2, int) else 0))
    res["G13"] = {"thickness": th, "hist": g13["hist"], "black_edge_px": g13["black_edge_px"], "inner_2x2": g13["inner_2x2"],
                  "mouth_2x2": m2n, "pass": bool(th["pass"] and g13["black_edge_px"] == 0 and g13["inner_2x2"] == 0 and m2n == 0)}
    # BLUSH 코 기둥
    bc = blush_cols(pal, skin_cols)
    nx = int(round(P["mouth"][0]))
    half = max(2, int(round(2 * s)))
    y0 = int(max(b[3] for b in L["eye_boxes"]))
    y1 = int(L["mouth_box"][1])
    rows = [y + Y0 for y in range(y0, y1) if 0 <= nx - half and nx + half < a.shape[1] and np.isin(a[y, nx - half:nx + half + 1], bc).all()]
    res["BLUSH"] = {"blush_cols": [PX.rgb2hex(pal[i]) for i in bc], "nose_x": nx + X0, "half": half, "nose_rows": rows,
                    "blush_px_face": int(np.isin(a, bc)[box_mask([L["face_box"]], a.shape)].sum()), "pass": not rows}
    # 동일 인물(J14 ±0.04, 홍채 높이 ±2/s)
    near = [e for e in eyes if e["role"] == "near"][0]
    jy = min(max(int(round((P["mouth"][1] + P["chin"][1]) / 2)), 0), a.shape[0] - 1)
    jx = [x for x in range(a.shape[1]) if a[jy, x] in skin_cols and abs(x - P["chin"][0]) < fw]
    jaw_w = (max(jx) - min(jx) + 1) if jx else 0
    j = {"eye_ratio": round((near.get("open_w160") or 0) / fw, 3), "lower_ratio": round((P["chin"][1] - P["eye_mid"][1]) / fw, 3),
         "jaw_ratio": round(jaw_w / fw, 3), "near_iris_h": near.get("iris_h"), "near_iris_h_per_s": round((near.get("iris_h") or 0) / s, 2)}
    rs = ref_j14["face_w"] / 52.0
    ref = {"eye_ratio": ref_j14["eye_ratio"], "lower_ratio": ref_j14["lower_ratio"], "jaw_ratio": ref_j14["jaw_ratio"],
           "near_iris_h_per_s": round(ref_j14["near_iris_h"] / rs, 2)}
    d = {k: round(j[k] - ref[k], 3) for k in ref}
    ok = {"eye_ratio": abs(d["eye_ratio"]) <= 0.04, "lower_ratio": abs(d["lower_ratio"]) <= 0.04,
          "near_iris_h_per_s": -2 <= d["near_iris_h_per_s"] <= 3}          # v2.8(b): 키우는 쪽 +3
    res["SAME"] = {"cg": j, "ref": ref, "diff": d, "ok": ok, "jaw_info_only": True,
                   "palette_locked": True, "pass": bool(all(ok.values()))}
    # FACE_FRAGMENTS(v2.8): 얼굴 상자 ∩ 손 상자 안 선색 조각 중 ≤2칸 ≤3 (손 상자 전체는 참고값)
    hb_l = [shift_box(b, X0, Y0) for b in fi["hands"]]
    fbm = box_mask([L["face_box"]], a.shape)
    hm = box_mask(hb_l, a.shape) if hb_l else np.zeros(a.shape, bool)
    ff = line_frags_small(a, pal, fbm & hm & (a >= 0))
    ff_hand = line_frags_small(a, pal, hm & (a >= 0))
    res["FACE_FRAGMENTS"] = {"face_x_hand_px": int((fbm & hm).sum()), "frags_le2": len(ff),
                             "samples": [[x + X0, y + Y0, n] for x, y, n in ff[:8]],
                             "hand_boxes_frags_le2_info": len(ff_hand), "pass": len(ff) <= 3}
    res["pass"] = bool(res["G6"]["pass"] and res["G11"]["pass"] and res["G12"]["pass"] and res["G13"]["pass"] and res["BLUSH"]["pass"]
                       and res["SAME"]["pass"] and res["FACE_FRAGMENTS"]["pass"])
    return res


def hair_clumps(a, pal, hair_ids, min_px=30):
    """머리 덩어리: 머리 무리 색 중 가장 어두운 단·선색을 경계로 본 4-연결 덩어리(≥min_px) 수 — 참고(사람 판정)."""
    if not hair_ids:
        return None
    pl = PX._lab(pal / 255.0)
    hs = sorted(hair_ids, key=lambda i: pl[i, 0])
    m = np.isin(a, hs[1:])
    lb, n = ndimage.label(m)
    sz = np.bincount(lb.ravel())[1:]
    return int((sz >= min_px).sum())


# ------------------------------------------------------------------ 미리보기
def up(rgb, k):
    return np.repeat(np.repeat(rgb, k, 0), k, 1)


def draw_box(img, b, col, k=1, w=1):
    x0, y0, x1, y1 = [int(v * k) for v in b]
    d = ImageDraw.Draw(img)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=tuple(int(c) for c in col), width=w)


def font(name, size):
    p = C.FONTS / name
    try:
        return ImageFont.truetype(str(p), size)
    except OSError:
        return ImageFont.load_default()


def portrait_480(key, expr=None):
    d = C.PORTRAITS / key
    base = Image.open(d / f"por_{key}_base.png").convert("RGBA").crop((0, 0, 160, 160))
    if expr and (d / f"por_{key}_{expr}.png").exists():
        ov = Image.open(d / f"por_{key}_{expr}.png").convert("RGBA")
        base.alpha_composite(ov)
    return base.resize((480, 480), Image.NEAREST)


def layout_sheets(out: Path, key: str, rgb: np.ndarray, spec: dict, guides: dict):
    """오프라인 배치 시트(1920×1080, ×3). (a) CG만 (b) +내레이션 (c) +대화. 각 판에 _guide(V·가림·상자) 판."""
    ink = (0x15, 0x17, 0x1A)
    tp = (0xED, 0xEB, 0xE4)
    sp = spec["spirit_colors"]
    glow = tuple(int(v) for v in hexrgb(sp["glow"]))
    acc = tuple(int(v) for v in hexrgb(sp["accent"]))
    cg3 = Image.fromarray(up(rgb, 3)).convert("RGBA")

    def frame():
        im = Image.new("RGBA", (1920, 1080), (0, 0, 0, 255))
        im.alpha_composite(cg3)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 1919, 1079], outline=glow + (255,), width=3)      # 둘레 Glow 선(끝난 상태)
        return im

    def guide(im):
        g = im.copy()
        d = ImageDraw.Draw(g)
        for nm, b in OCCL.items():
            d.rectangle([b[0] * 3, b[1] * 3, b[2] * 3 - 1, b[3] * 3 - 1], outline=(255, 64, 64, 255), width=3)
        d.rectangle([SAFE[0] * 3, SAFE[1] * 3, SAFE[2] * 3 - 1, SAFE[3] * 3 - 1], outline=(80, 200, 255, 255), width=3)
        for b in guides["face_boxes"]:
            d.rectangle([b[0] * 3, b[1] * 3, b[2] * 3 - 1, b[3] * 3 - 1], outline=(80, 255, 120, 255), width=3)
        for b in guides["text_boxes"]:
            d.rectangle([b[0] * 3, b[1] * 3, b[2] * 3 - 1, b[3] * 3 - 1], outline=(255, 230, 60, 255), width=3)
        d.text((12, 1050), "red=가림 구역  blue=안전 영역  green=face_box  yellow=글자 상자", font=font("Pretendard-Regular.ttf", 22), fill=(255, 255, 255, 255))
        return g

    outs = []
    a = frame()
    outs.append(("a", a))
    b = frame()
    vg = np.zeros((1080, 1920, 4), np.uint8)
    y0 = int(1080 * 0.7)
    for y in range(y0, 1080):
        vg[y, :, 3] = int(round(0.6 * 255 * (y - y0) / (1080 - y0)))
    b.alpha_composite(Image.fromarray(vg))
    if spec["layout"].get("narration"):
        ImageDraw.Draw(b).text((96, 880), spec["layout"]["narration"], font=font("Pretendard-Regular.ttf", 26), fill=tp + (255,))
    outs.append(("b", b))
    for i, ln in enumerate(spec["layout"].get("lines", [])):
        c = frame()
        if ln.get("portrait"):
            c.alpha_composite(portrait_480(ln["portrait"], ln.get("expr")), (48, 552))
        pan = Image.new("RGBA", (1300, 212), ink + (int(round(255 * 0.92 * 0.70)),))
        c.alpha_composite(pan, (520, 820))
        d = ImageDraw.Draw(c)
        d.line([520, 820, 1819, 820], fill=tp + (90,), width=1)
        if ln.get("name_style") == "spirit":
            d.text((532, 762), ln["name"], font=font("NanumPenScript-Regular.ttf", 36), fill=acc + (255,))
        elif ln.get("name_style") == "tag":
            d.text((532, 778), ln["name"], font=font("Pretendard-Medium.ttf", 20), fill=acc + (255,))   # Serial 20 대역 — 고정폭 폰트에 한글이 없다
        else:
            d.text((532, 776), ln["name"], font=font("Pretendard-SemiBold.ttf", 22), fill=tp + (255,))
        d.text((560, 860), ln["text"], font=font("Pretendard-Regular.ttf", 26), fill=tp + (255,))
        outs.append(("c" if i == 0 else f"c{i + 1}", c))
    files = []
    for nm, im in outs:
        f1 = out / f"layout_1080p_{key}_{nm}.png"
        im.convert("RGB").save(f1)
        f2 = out / f"layout_1080p_{key}_{nm}_guide.png"
        guide(im).convert("RGB").save(f2)
        files += [f1.name, f2.name]
    return files


# ------------------------------------------------------------------ 메인
def run(spec_path: Path, out: Path, allow_assets: bool, publish: Path | None):
    spec = C.load_json(spec_path, "CG 스펙 파일")
    for f in spec["figures"]:                            # palette·portrait_info 상대 경로 = 설정 파일 폴더 기준(없으면 스킬·현재 폴더)
        for k_ in ("palette", "portrait_info"):
            if f.get(k_):
                p_ = C.find(f[k_])
                if not p_.exists():
                    sys.exit(f"[오류] {f.get('id')} 의 {k_} 파일이 없다: {p_} — 그 인물의 pixelize.py portrait 를 먼저 돌린다")
                f[k_] = str(p_)
    spec.setdefault("spirit", None)                      # 선택: 발광 색 이름(없으면 기본 빛 색)
    spec.setdefault("layout", {})                        # 선택: 배치 시트 글(narration, lines[])
    key = spec["key"]
    PX.check_out_dir(out, False)                         # 미리보기는 게임 폴더 밖(반영은 --publish)
    out.mkdir(parents=True, exist_ok=True)
    ss = spec.get("ss", 6)
    spec["src"] = str(C.path(spec["src"], C.ART))          # 상대 경로면 설정 art_src 기준
    src = np.array(Image.open(spec["src"]).convert("RGB"), np.float32) / 255.0
    cx, cy, cw, chh = spec["crop"]
    crop = np.ascontiguousarray(src[cy:cy + chh, cx:cx + cw])
    scale = W / cw
    crop_u8 = np.round(crop * 255).astype(np.uint8)
    sp = spec.get("spirit_colors") or spirit_colors(spec["spirit"])
    spec["spirit_colors"] = sp
    ramp = spirit_ramp(sp)
    log = {"key": key, "src": spec["src"], "crop": spec["crop"], "ss": ss, "spirit": spec["spirit"]}

    # ② 마스크
    masks = grabcut_masks(crop_u8, spec["figures"])
    lab_c = None
    for f in spec["figures"]:                            # 손 인서트: 손 마스크가 끌어온 손잡이의 무채 회색 가장자리 → 소품(총) 마스크로
        gt = f.get("give_to")
        if not gt:
            continue
        if lab_c is None:
            lab_c = rgb2lab(crop)
        bx_ = np.zeros(crop.shape[:2], bool)
        x0_, y0_, x1_, y1_ = gt["box"]
        bx_[y0_:y1_, x0_:x1_] = True
        sel = masks[f["id"]] & bx_ & (np.hypot(lab_c[..., 1], lab_c[..., 2]) < gt.get("chroma_lt", 12)) & (lab_c[..., 0] < gt.get("L_lt", 70))
        sel = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        masks[f["id"]] &= ~sel
        masks[gt["id"]] |= sel
        lbm, nm_ = ndimage.label(masks[f["id"]])
        if nm_ > 1:                                       # 떨어져 나간 작은 손 조각은 소품으로
            szm = np.bincount(lbm.ravel())
            small = (szm < 400) & (np.arange(len(szm)) > 0)
            masks[gt["id"]] |= small[lbm]
            masks[f["id"]] &= ~small[lbm]
        log_give = {"fig": f["id"], "to": gt["id"], "px": int(sel.sum())}
        spec.setdefault("_give_log", []).append(log_give)
    for f in spec["figures"]:                            # r5(금속 소품): 손가락 사이 소품 칸(640 칸 목록) → 손 마스크로(띠를 손 그늘 한 색으로 칠하려고)
        tf = f.get("take_from")
        if not tf:
            continue
        sel = np.zeros(crop.shape[:2], bool)
        for cx_, cy_ in tf["cells_640"]:
            sel[int(round(cy_ / scale)):int(round((cy_ + 1) / scale)), int(round(cx_ / scale)):int(round((cx_ + 1) / scale))] = True
        if tf.get("id"):                                   # id 가 있으면 그 소품 칸만, 없으면 배경 칸 포함 전부
            sel &= masks[tf["id"]]
        for f2 in spec["figures"]:
            if f2["id"] != f["id"]:
                masks[f2["id"]] &= ~sel
        masks[f["id"]] |= sel
        spec.setdefault("_give_log", []).append({"fig": tf["id"], "to": f["id"], "px": int(sel.sum()), "take_from": True})
    if spec.get("mask_debug", True):
        dbg = crop_u8.copy()
        for i, f in enumerate(spec["figures"]):
            col = np.array([[255, 0, 255], [0, 255, 255], [255, 255, 0]][i % 3], np.uint8)
            e = masks[f["id"]] ^ ndimage.binary_erosion(masks[f["id"]], iterations=2)
            dbg[e] = col
        Image.fromarray(cv2.resize(dbg, (cw // 2, chh // 2), interpolation=cv2.INTER_AREA)).save(out / f"mask_{key}_debug.png")
    fig_any = np.zeros(crop.shape[:2], bool)
    for m in masks.values():
        fig_any |= m

    # ③ 배경
    bg640 = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
    fig640 = cv2.resize(fig_any.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5
    lab640 = rgb2lab(bg640)
    light = np.zeros((H, W), bool)
    for lb in spec.get("lights", []):
        b = xywh2box(lb["box"])
        sub = box_mask([b]) & (lab640[..., 0] >= lb.get("L_min", 78)) & ~fig640
        light |= sub
    light = ndimage.binary_closing(light, iterations=1) & ~fig640
    figL = lab640[..., 0][fig640] if fig640.any() else lab640[..., 0].ravel()
    bgm = ~fig640 & ~light
    bgL = lab640[..., 0][bgm]
    fr, br = L_range(figL), L_range(bgL)
    k = min(1.0, spec.get("bg_L_ratio", 0.50) * fr / max(br, 1e-3))
    med = float(np.median(bgL))
    bg640 = fill_figure(bg640, fig640, 1)                # 인물 자리를 주변 배경으로 — 경계 칸에 인물색이 섞인 회색 띠가 안 생기게
    bg640c = compress_L(bg640, bgm, k, med) if k < 1 else bg640
    bg640c = flatten_bg(bg640c, spec.get("bg_flatten", 2))
    bg640c, plinfo = paint_planes(bg640c, spec.get("bg_planes", []), 1)
    log["bg_planes"] = plinfo
    log["bg_L"] = {"figure_range": round(fr, 1), "bg_range_before": round(br, 1), "k": round(k, 3), "median": round(med, 1)}
    bg2 = cv2.resize(crop, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
    bg2 = fill_figure(bg2, cv2.resize(fig640.astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0, 2)
    bgm2 = cv2.resize(bgm.astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0
    bg2c = compress_L(bg2, bgm2, k, med) if k < 1 else bg2
    bg2c = flatten_bg(bg2c, spec.get("bg_flatten", 2))
    bg2c, _ = paint_planes(bg2c, spec.get("bg_planes", []), 2)
    n_scene = spec.get("scene_colors", 24)
    bg_pal = PX.fit_palette([np.concatenate([bg2c, bgm2[..., None].astype(np.float32)], -1)], n_scene, merge_de=spec.get("bg_merge_de", 4.0))
    bgi, _, bglog = PX.process(np.concatenate([bg640c, np.ones((H, W, 1), np.float32)], -1), bg_pal, 1, "area", outline=False, final_clean=True)
    bgi, n_chk = dechecker(bgi, np.ones((H, W), bool))
    bgi, n_or, _ = PX.final_orphans(bgi, np.zeros((H, W), bool))
    log["bg"] = {"colors": len(bg_pal), "dechecker": n_chk, "orphans_fixed": n_or}

    # 전역 팔레트: 배경 | 발광 램프 | 인물별 팔레트
    gpal = [tuple(c) for c in bg_pal]
    ramp_ids = {}
    for nm, c in ramp.items():
        gpal.append(tuple(int(v) for v in c))
        ramp_ids[nm] = len(gpal) - 1
    glow_ids = {}
    for gsp in dict.fromkeys(g_["spirit"] for g_ in spec.get("glows", [])):   # v2.9 손 인서트: 파츠마다 자기 발광색(이음매 Glow)
        if gsp == spec["spirit"]:
            glow_ids[gsp] = dict(ramp_ids)
            continue
        glow_ids[gsp] = {}
        for nm, c in spirit_ramp(spirit_colors(gsp)).items():
            gpal.append(tuple(int(v) for v in c))
            glow_ids[gsp][nm] = len(gpal) - 1
            ramp_ids[f"{gsp}:{nm}"] = len(gpal) - 1
    final = bgi.astype(np.int32).copy()
    region = np.zeros((H, W), np.int16)              # 0 배경, 1 빛, 2+ 인물
    # 빛 칸 → 램프(밝기 순)
    if light.any():
        rl = lab_of(np.array([ramp[n] for n in ("accent", "glow", "core", "mid", "shade")]))
        ll = lab640[light]
        d = ((ll[:, None, :] - rl[None]) ** 2).sum(-1)
        ids = np.array([ramp_ids[n] for n in ("accent", "glow", "core", "mid", "shade")])[d.argmin(1)]
        final[light] = ids
        region[light] = 1
    fig_out = {}
    faces = {f["id"]: f for f in spec.get("faces", [])}
    spirit_mask = np.zeros((H, W), bool)
    for fi_, f in enumerate(spec["figures"]):
        face = faces.get(f["id"])
        if f.get("role") == "prop" and f.get("palette") is None:    # v2.9 손 인서트: 총·파츠 = 소품 인물(외곽 1px·닫힘·고아 검사 그대로), 팔레트는 마스크 안에서 뽑음
            m2_ = cv2.resize(masks[f["id"]].astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0
            c2_ = cv2.resize(crop, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
            f["_pal"] = PX.fit_palette([np.concatenate([c2_, m2_[..., None].astype(np.float32)], -1)], f.get("colors", 24),
                                       merge_de=f.get("merge_de", 4.0))
        full, fpal, flog, finfo, ctx = process_figure(crop, masks[f["id"]], f, face, scale, ss, spec.get("method", "mode_line"))
        off = len(gpal)
        gpal += [tuple(int(v) for v in c) for c in fpal]
        m = full >= 0
        final[m] = full[m] + off
        region[m] = 2 + fi_
        if f.get("role") == "spirit":
            spirit_mask |= m
        if finfo is not None:
            finfo["scale"] = scale
            finfo["jaw_src"] = face.get("jaw_pts_src")
        fig_out[f["id"]] = {"full": full, "pal": fpal, "log": flog, "fi": finfo, "ctx": ctx, "off": off, "fig": f}
        log[f"fig_{f['id']}"] = flog
    gpal = np.array(gpal, np.uint8)
    # 합성 뒤 배경 고아(인물 가장자리에 붙어 외톨이가 된 배경 칸) → 배경 이웃 최다색
    n_bo = 0
    for _ in range(3):
        orb = R3.orphans(final.astype(np.int16), np.zeros((H, W), bool)) & (region == 0)
        if not orb.any():
            break
        for y, x in zip(*np.nonzero(orb)):
            v = [final[y + dy, x + dx] for dy, dx in R3.N8 if 0 <= y + dy < H and 0 <= x + dx < W and region[y + dy, x + dx] == 0]
            if v:
                vals, cnt = np.unique(v, return_counts=True)
                final[y, x] = vals[cnt.argmax()]
                n_bo += 1
    log["bg_orphans_after_composite_fixed"] = n_bo

    # ⑤ 새긴 글자·아지랑이(발광 램프만)
    R = np.zeros((H, W), np.uint8)
    R[light] = 150
    text_boxes = []
    engr = np.zeros((H, W), bool)
    for eg in spec.get("engrave", []):
        gm = glyph_mask(eg["text"], eg.get("dir", "h"))
        x0, y0 = eg["xy"]
        gh, gw = gm.shape
        stroke = np.zeros((H, W), bool)
        stroke[y0:y0 + gh, x0:x0 + gw] = gm
        ring1 = cv2.dilate(stroke.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring1 &= ~stroke
        gbox = np.zeros((H, W), bool)                     # v2.8: 획 사이 칸은 소품 면 색 — Glow 는 글자 상자 바깥 1px 만
        gbox[y0:y0 + gh, x0:x0 + gw] = True
        ring1 &= ~gbox
        prop = box_mask([xywh2box(eg["prop_box"])]) if eg.get("prop_box") else np.ones((H, W), bool)
        ring2 = (cv2.dilate((stroke | ring1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(stroke | ring1) & prop
        ring3 = (cv2.dilate((stroke | ring1 | ring2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(stroke | ring1 | ring2) & prop
        for msk, nm, rv in ((ring3, "shade", 70), (ring2, "core", 150), (ring1, "glow", 230), (stroke, "accent", 255)):
            msk = msk & (region < 2)                    # 인물 위에는 찍지 않는다(인물 영역 = 인물 팔레트만)
            final[msk] = ramp_ids[nm]
            R[msk] = np.maximum(R[msk], rv)
            engr |= msk
        ys, xs = np.nonzero(stroke | ring1 | gbox)
        text_boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    person = np.zeros((H, W), bool)
    for fo in fig_out.values():
        if fo["fig"].get("role") != "prop":
            person |= fo["full"] >= 0
    glow_log = []
    for gl in spec.get("glows", []):
        ids_ = glow_ids[gl["spirit"]]
        stroke = np.zeros((H, W), np.uint8)
        if gl.get("line"):
            cv2.polylines(stroke, [np.int32(gl["line"])], bool(gl.get("closed")), 1, thickness=1, lineType=cv2.LINE_8)
        for pt in gl.get("pts", []):
            stroke[pt[1], pt[0]] = 1
        stroke = stroke > 0
        fillm = poly_mask([gl["poly"]]) if gl.get("poly") and not gl.get("on_dark") else np.zeros((H, W), bool)
        if gl.get("on_dark"):                              # 결합부 띠(poly) 안 소품의 어두운 선 칸 = 이음매 → 그 칸만 발광색(자리 정확)
            Lf_ = lab_of(np.array(gpal, np.uint8))[:, 0][final]
            stroke |= poly_mask([gl["poly"]]) & (Lf_ <= gl.get("L_max", 40)) & (region >= 2)
        ring = np.zeros((H, W), bool)
        if gl.get("ring", 1) and stroke.any():
            ring = (cv2.dilate(stroke.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~stroke & ~fillm
            if gl.get("ring_within"):
                ring &= poly_mask([gl["ring_within"]])
        for msk, nm, rv in ((fillm & ~stroke, gl.get("fill", "core"), 150), (ring, gl.get("ring_color", "core"), 150),
                            (stroke, gl.get("stroke", "glow"), 230)):
            msk = msk & ~person
            final[msk] = ids_[nm]
            R[msk] = np.maximum(R[msk], rv)
            engr |= msk
        glow_log.append({"spirit": gl["spirit"], "px": int(((stroke | ring | fillm) & ~person).sum()), "_note": gl.get("_note", "")})
    log["glows"] = glow_log
    haze_px = 0
    if spec.get("haze"):
        hz = spec["haze"]
        rng = np.random.default_rng(hz.get("seed", 1))
        avoid = np.zeros((H, W), bool)
        for fo in fig_out.values():
            if fo["fi"] is not None:
                avoid |= box_mask([fo["fi"]["face_box"]], grow=3) | box_mask(fo["fi"]["eye_boxes"], grow=3)
        avoid |= cv2.dilate((region >= 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for tb in text_boxes:
            avoid |= box_mask([tb], grow=2)
        for ab_ in hz.get("avoid_boxes", []):           # 전구 둘레·벽 한가운데
            avoid |= box_mask([xywh2box(ab_)])
        avoid |= region == 1
        placed = 0
        tries = 0
        groups_log = []
        for gi, gr in enumerate(hz.get("groups", [])):  # v2.9: 세로 1px 물결 3~4개를 나란히 한 무리, 끊김 없음, 밝은 두 단만
            bx0, by0, bx1, by1 = xywh2box(gr["box"])
            ng = gr.get("n", 3)
            sp_ = gr.get("spacing", 4)
            cols = gr.get("colors", ["glow", "core"])
            ok_ = False
            for _t in range(400):
                x0g = int(rng.integers(bx0 + 1, max(bx0 + 2, bx1 - 1 - sp_ * (ng - 1))))
                ybase = int(rng.integers(by0 + 10, max(by0 + 11, by1)))
                lines_ = []
                hts = list(rng.permutation(gr["heights"])) if gr.get("heights") else []
                for li in range(ng):
                    if gr.get("wave") == "step":               # v2.9: 진폭 1px·반주기 ≥3px 계단 물결, 줄마다 높이(6/8/10)·윗끝 다르게
                        L_ = int(hts[li % len(hts)]) if hts else int(rng.integers(gr.get("len", [6, 11])[0], gr.get("len", [6, 11])[1]))
                        yb = ybase - int(rng.integers(0, 2))
                        hp_ = int(rng.integers(gr.get("half_period", [3, 5])[0], gr.get("half_period", [3, 5])[1]))
                        ph_ = int(rng.integers(0, 2 * hp_))
                        lines_.append([(yb - t, x0g + li * sp_ + ((t + ph_) // hp_) % 2) for t in range(L_)])
                        continue
                    L_ = int(rng.integers(gr.get("len", [6, 11])[0], gr.get("len", [6, 11])[1]))
                    yb = ybase - int(rng.integers(0, 3))
                    ph = rng.uniform(0, 2 * np.pi)
                    lines_.append([(yb - t, x0g + li * sp_ + int(round(np.sin(ph + t * 2 * np.pi / 6)))) for t in range(L_)])
                if any(not (0 <= py < H and 0 <= px < W) or avoid[py, px] for ln_ in lines_ for py, px in ln_):
                    continue
                ok_ = True
                break
            if not ok_:
                groups_log.append({"group": gi, "placed": False})
                continue
            pm = np.zeros((H, W), bool)
            for li, ln_ in enumerate(lines_):
                col = cols[li % len(cols)]
                for py, px in ln_:
                    final[py, px] = ramp_ids[col]
                    R[py, px] = max(R[py, px], {"glow": 200, "core": 150, "mid": 90}[col])
                    pm[py, px] = True
                haze_px += len(ln_)
                placed += 1
            avoid |= cv2.dilate(pm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            groups_log.append({"group": gi, "placed": True, "x": x0g, "y_bottom": ybase, "lines": ng})
        boxes = [xywh2box(b) for b in hz.get("boxes", [])]
        while boxes and placed < hz.get("n", 12) and tries < 4000:
            tries += 1
            bx0, by0, bx1, by1 = boxes[rng.integers(len(boxes))]
            L_ = int(rng.integers(hz.get("len", [4, 9])[0], hz.get("len", [4, 9])[1]))
            if hz.get("vertical", True):                  # v2.8: 세로로 올라가는 1px 끊긴 물결(높이 4~8)
                x = int(rng.integers(bx0 + 1, max(bx0 + 2, bx1 - 1)))
                y = int(rng.integers(by0 + L_, max(by0 + L_ + 1, by1)))      # 아래 끝
                ph = rng.uniform(0, 2 * np.pi)
                brk = int(rng.integers(2, L_ - 1)) if L_ >= 6 else -1
                pts = [(y - t, x + int(round(np.sin(ph + t * 2 * np.pi / 6)))) for t in range(L_) if t != brk]
            else:
                x = int(rng.integers(bx0, max(bx0 + 1, bx1 - L_)))
                y = int(rng.integers(by0 + 1, max(by0 + 2, by1 - 1)))
                ph = rng.uniform(0, 2 * np.pi)
                brk = int(rng.integers(3, L_ - 3))
                pts = [(y + int(round(np.sin(ph + t * 2 * np.pi / 8))), x + t) for t in range(L_) if t != brk]
            if any(not (0 <= py < H and 0 <= px < W) or avoid[py, px] for py, px in pts):
                continue
            col = ["glow", "core", "mid"][placed % 3]
            for py, px in pts:
                final[py, px] = ramp_ids[col]
                R[py, px] = max(R[py, px], {"glow": 200, "core": 150, "mid": 90}[col])
            pm = np.zeros((H, W), bool)
            for py, px in pts:
                pm[py, px] = True
            avoid |= cv2.dilate(pm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # 조각끼리 붙지 않게
            placed += 1
            haze_px += L_
        log["haze"] = {"pieces": placed, "px": haze_px, "groups": groups_log}

    rgb = gpal[final]
    # ⑥ _M
    G = spirit_mask.astype(np.uint8) * 255
    B = (spirit_mask & ~ndimage.binary_erosion(spirit_mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]), border_value=1)).astype(np.uint8) * 255
    Mk = np.stack([R, G, B, np.full((H, W), 255, np.uint8)], -1)
    Image.fromarray(rgb).save(out / f"{key}.png")
    Image.fromarray(Mk).save(out / f"{key}_M.png")
    used = np.unique(final)
    (out / f"palette_{key}.json").write_text(json.dumps({"key": key, "colors": [PX.rgb2hex(gpal[i]) for i in used]}, indent=1), encoding="utf-8")

    # ⑦ 검사
    gates = {"key": key, "items": {}}
    it = gates["items"]
    for fid, fo in fig_out.items():
        f = fo["fig"]
        a = fo["full"]
        R3.HAIR_IDS = tuple(sorted(fo["ctx"]["hair_ids"])) if f.get("g13_hair_mass", True) else ()   # 전역 — 인물마다 다시
        # (a) 실루엣 닫힘·두께는 인물마다(얼굴 없는 손도)
        th = thickness_stats(a, fo["pal"])
        g12a = R3.g12_lines(a, fo["pal"], a >= 0, np.zeros((H, W), bool))
        itm = {"role": f.get("role"), "outline_closed": g12a["outline_closed"], "open_samples": g12a["open_samples"],
               "thickness": th, "black_edge_px": R3.g13_outline(a, fo["pal"], (0, 0, 0, 0), np.zeros((H, W), bool))["black_edge_px"]}
        lc = set(R3.line_cols(fo["pal"], 45.0).tolist())
        orph = R3.orphans(a, np.zeros((H, W), bool) if fo["fi"] is None else
                          np.pad(fo["ctx"]["keep_o"], ((fo["ctx"]["origin"][1], H - fo["ctx"]["origin"][1] - fo["ctx"]["keep_o"].shape[0]),
                                                       (fo["ctx"]["origin"][0], W - fo["ctx"]["origin"][0] - fo["ctx"]["keep_o"].shape[1]))))
        itm["orphans"] = int(orph.sum())
        itm["orphan_samples"] = [[int(x), int(y)] for y, x in zip(*np.nonzero(orph))][:8]
        itm["hair_clumps_info"] = hair_clumps(a, fo["pal"], fo["ctx"]["hair_ids"])
        itm["pass"] = bool(g12a["outline_closed"] == 1.0 and th["pass"] and itm["black_edge_px"] == 0 and itm["orphans"] == 0)
        # COSTUME_SKIN(v2.8): 옷 영역(인물 − 피부 다각형) 안 피부 램프 색 0
        cx_ = fo["ctx"]
        if f.get("role") == "prop":
            itm["COSTUME_SKIN"] = {"pass": True, "note": "소품(prop) — 피부 없음"}
        elif cx_["skin_m"] is not None and cx_["skin_ramp_ids"]:
            ox_, oy_ = cx_["origin"]
            loc = cx_["local"]
            creg = (loc >= 0) & ~cx_["skin_m"] & cx_["cost_m"]
            bad = creg & np.isin(loc, cx_["skin_ramp_ids"])
            ys_, xs_ = np.nonzero(bad)
            itm["COSTUME_SKIN"] = {"costume_px": int(creg.sum()), "skin_ramp_px": int(bad.sum()),
                                   "skin_ramp": [PX.rgb2hex(fo["pal"][i]) for i in cx_["skin_ramp_ids"]],
                                   "samples": [[int(x + ox_), int(y + oy_)] for y, x in zip(ys_[:6], xs_[:6])],
                                   "costume_ramp": [PX.rgb2hex(fo["pal"][i]) for i in cx_["cost_ids"]],
                                   "pass": bool(bad.sum() == 0)}
        else:
            itm["COSTUME_SKIN"] = {"pass": False, "note": "skin_polys_640·skin_ramp 없음 — 스펙에 넣어야 잴 수 있다"}
        itm["pass"] = bool(itm["pass"] and itm["COSTUME_SKIN"]["pass"])
        # v2.9 HAND_FRAGMENTS·SKIN_SPECKLE·OUTLINE_DARK — 인물 지역 좌표(local)에서 잰다
        ox_, oy_ = cx_["origin"]
        loc = cx_["local"]
        hb = [shift_box(b, ox_, oy_) for b in (fo["fi"]["hands"] if fo["fi"] is not None else [])] + \
             [shift_box(tuple(b), ox_, oy_) for b in cx_["hand_boxes_640"]]
        if hb:
            hf = hand_fragments(loc, fo["pal"], hb, cx_["skin_m"])
            hf["boxes"] = [[b[0] + ox_, b[1] + oy_, b[2] + ox_, b[3] + oy_] for b in hb]
            hf["samples"] = [[x + ox_, y + oy_, k] for x, y, k in hf["samples"]]
            for d_ in hf["fingers"]:
                d_["xy"] = [d_["xy"][0] + ox_, d_["xy"][1] + oy_]
        else:
            hf = {"pass": True, "note": "손 상자 없음(손이 안 나옴)"}
        itm["HAND_FRAGMENTS"] = hf
        if f.get("role") == "prop":
            itm["SKIN_SPECKLE"] = {"pass": True, "note": "소품(prop) — 피부 없음"}
        elif cx_["skin_m"] is not None and cx_["skin_ramp_ids"]:
            sreg = cx_["skin_m"] & (loc >= 0) & ~cx_["skip_g"] & ~cx_["nose_keep"]
            sps = skin_speckles(loc, sreg, cx_["skin_ramp_ids"])
            itm["SKIN_SPECKLE"] = {"clumps_1to3": len(sps), "px": int(sum(len(t[0]) for t in sps)),
                                   "samples": [[int(t[1][0]) + ox_, int(t[0][0]) + oy_] for t in sps[:8]], "pass": len(sps) <= 15}
        else:
            itm["SKIN_SPECKLE"] = {"pass": False, "note": "skin_polys_640·skin_ramp 없음"}
        od = outline_dark_stat(loc, fo["pal"], cx_, cx_["eprot"] if fo["fi"] is not None else None)
        od["samples_640"] = [[x + ox_, y + oy_] for x, y in od.pop("bad_samples")]
        od["pass"] = od["ratio"] >= 0.95
        itm["OUTLINE_DARK"] = od
        itm["pass"] = bool(itm["pass"] and hf["pass"] and itm["SKIN_SPECKLE"]["pass"] and od["pass"])
        if fo["fi"] is not None:
            j14 = fo["ctx"]["info"]["metrics_v2"]["gates_v22"]["items"]["J14"]
            fg = face_gates(a, fo["pal"], fo["fi"], fo["ctx"], {**f, "near": faces[fid].get("near", "l")}, j14, None)
            itm["face"] = fg
            itm["pass"] = bool(itm["pass"] and fg["pass"])
        it[f"FIG_{fid}"] = itm
    # 장면 수치
    figm = region >= 2
    pal_ok = True
    out_pal = 0
    for fo in fig_out.values():
        m = (fo["full"] >= 0) & ~engr                     # 소품 위 이음매 빛(glows)은 발광 램프 — 인물 팔레트 밖으로 세지 않는다
        out_pal += int(((final[m] < fo["off"]) | (final[m] >= fo["off"] + len(fo["pal"]))).sum())
    nsp = len(set(used.tolist()) & set(ramp_ids.values()))
    ncol = len(used) - nsp
    bg_orph = int((R3.orphans(final.astype(np.int16), np.zeros((H, W), bool)) & ~figm & (region == 0)).sum())
    lab_f = lab_of(gpal[final[figm]])[:, 0]
    lab_b = lab_of(gpal[final[region == 0]])[:, 0]
    it["SCENE"] = {"colors_scene": ncol, "colors_spirit_light": nsp, "colors_total": len(used),
                   "figure_out_of_palette_px": out_pal, "bg_orphans": bg_orph, "dither_3x3_bg": checker3(final, region == 0),
                   "dither_3x3_fig": checker3(final, figm), "checker_2x2_info": checkers(final, region == 0), "alpha_semi": 0,
                   "L_range_fig": round(L_range(lab_f), 1), "L_range_bg": round(L_range(lab_b), 1),
                   "bg_over_fig": round(L_range(lab_b) / max(L_range(lab_f), 1e-3), 3),
                   "repeat_pattern": "사람 판정(배경 반점·머리 톱니)"}
    sc = it["SCENE"]
    sc["pass"] = bool(ncol <= 64 and nsp <= 16 and out_pal == 0 and bg_orph <= 50 and sc["dither_3x3_bg"] == 0
                      and sc["dither_3x3_fig"] == 0 and sc["bg_over_fig"] <= 0.60)
    # V 구역(안전 영역): 얼굴 상자·글자 상자가 안전 영역 안이고 가림 구역과 겹치지 않음
    fboxes = [fo["fi"]["face_box"] for fo in fig_out.values() if fo["fi"] is not None]
    hboxes = [hb for fo in fig_out.values() if fo["fi"] is not None for hb in fo["fi"]["hands"]]
    vz = {}
    for nm, bs in (("face", fboxes), ("text", text_boxes), ("hand_fingers", hboxes)):
        for i, b in enumerate(bs):
            inside = b[0] >= SAFE[0] and b[1] >= SAFE[1] and b[2] <= SAFE[2] and b[3] <= SAFE[3]
            ov = {k_: overlap(b, o) for k_, o in OCCL.items()}
            vz[f"{nm}{i}"] = {"box": list(b), "in_safe": inside, "occl_overlap": ov, "pass": bool(inside and not any(ov.values()))}
    eyes_y = [round((fo["fi"]["P"]["eye_l"][1] + fo["fi"]["P"]["eye_r"][1]) / 2, 1) for fo in fig_out.values() if fo["fi"] is not None]
    tops = {}
    for fo in fig_out.values():
        if fo["fig"].get("role") == "spirit":
            ys_ = np.nonzero((fo["full"] >= 0).any(1))[0]
            tops[fo["fig"]["id"]] = int(ys_.min())
    it["VZONE"] = {"boxes": vz, "eye_y": eyes_y, "eye_y_ok": all(90 <= y <= 140 for y in eyes_y), "spirit_top_y": tops,
                   "top_ok": all(v >= 24 for v in tops.values()),
                   "pass": bool(all(v["pass"] for k_, v in vz.items() if not k_.startswith("hand")) and all(90 <= y <= 140 for y in eyes_y))}
    # 눈 상자 안 이물(합성 뒤 — 머리·홍조·손은 G11, 여기서는 새긴 글자 빛·아지랑이·배경 색)
    eb_all = [b for fo in fig_out.values() if fo["fi"] is not None for b in fo["fi"]["eye_boxes"]]
    em = box_mask(eb_all)
    it["EYE_FOREIGN_COMPOSITE"] = {"light_px": int((em & (region == 1)).sum() + np.isin(final[em], list(ramp_ids.values())).sum()),
                                   "pass": bool(not np.isin(final[em], list(ramp_ids.values())).any())}
    # FX_M_R: 발광 램프 칸(새긴 글자·아지랑이·전구) = _M R>0 칸
    fx = np.isin(final, list(ramp_ids.values()))
    it["FX_M_R"] = {"fx_px": int(fx.sum()), "fx_without_R": int((fx & (R == 0)).sum()), "R_without_fx": int((~fx & (R > 0)).sum()),
                    "pass": bool(not (fx & (R == 0)).any() and not (~fx & (R > 0)).any())}
    # FX_SPECK(v2.9): 인물 밖 효과 조각(전구 빛·새긴 글자 제외) — 높이 ≥6, L ≥35, 3개 이상 무리, 홀로 떨어진 ≤5칸 0
    fxo = fx & (region == 0) & ~engr
    lbf, nf = ndimage.label(fxo, structure=np.ones((3, 3)))
    grp, _ng = ndimage.label(cv2.dilate(fxo.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    Lp = lab_of(gpal)[:, 0]
    pieces, bad_ = [], []
    for i in range(1, nf + 1):
        ys_, xs_ = np.nonzero(lbf == i)
        g_ = int(grp[ys_[0], xs_[0]])
        gsize = len(set(lbf[(grp == g_) & fxo].tolist()))
        pc = {"xy": [int(xs_.min()), int(ys_.min())], "px": int(len(ys_)), "h": int(ys_.max() - ys_.min() + 1),
              "L_min": round(float(Lp[final[ys_, xs_]].min()), 1), "group_n": gsize, "group": g_}
        pc["ok"] = bool(pc["h"] >= 6 and pc["L_min"] >= 35 and gsize >= 3 and not (gsize == 1 and pc["px"] <= 5))
        pieces.append(pc)
        if not pc["ok"]:
            bad_.append(pc)
    it["FX_SPECK"] = {"pieces": len(pieces), "groups": len({p_["group"] for p_ in pieces}),
                      "bad": bad_[:10], "bad_n": len(bad_), "pass": not bad_}
    it["BG_STRAY_LINE"] = bg_stray_lines(final, gpal, figm)   # v2.9
    fails = [k_ for k_, v in it.items() if isinstance(v, dict) and v.get("pass") is False]
    gates["failed"] = fails
    gates["pass"] = not fails
    gates["text_boxes"] = [list(b) for b in text_boxes]
    gates["face_boxes"] = [list(b) for b in fboxes]
    (out / f"gates_{key}.json").write_text(json.dumps(gates, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    (out / f"log_{key}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")

    # ⑧ 미리보기
    k6 = 6
    for fo in fig_out.values():
        if fo["fi"] is None:
            continue
        fb = fo["fi"]["face_box"]
        x0, y0, x1, y1 = fb[0] - 8, fb[1] - 8, fb[2] + 8, fb[3] + 8
        hb = fo["fi"]["hands"]
        for b in hb:
            x0, y0, x1, y1 = min(x0, b[0] - 2), min(y0, b[1] - 2), max(x1, b[2] + 2), max(y1, b[3] + 2)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        im = Image.fromarray(up(rgb[y0:y1, x0:x1], k6))
        for b in fo["fi"]["eye_boxes"]:
            draw_box(im, shift_box(b, x0, y0), (0, 255, 255), k6)
        draw_box(im, shift_box(fo["fi"]["mouth_box"], x0, y0), (255, 0, 255), k6)
        draw_box(im, shift_box(fb, x0, y0), (80, 255, 120), k6)
        for b in hb:
            draw_box(im, shift_box(b, x0, y0), (255, 200, 0), k6)
        hd = cv2.resize(crop_u8[int(y0 / scale):int(y1 / scale), int(x0 / scale):int(x1 / scale)], ((x1 - x0) * k6, (y1 - y0) * k6), interpolation=cv2.INTER_AREA)
        cat = np.concatenate([hd, np.full((hd.shape[0], 8, 3), 40, np.uint8), np.array(im)], 1)
        Image.fromarray(cat).save(out / f"face_{key}_{fo['fig']['id']}_x6.png")
        ox, oy = fo["ctx"]["origin"]                      # 단계 비교(×4): 축소 직후 | process 정리 뒤 | r3 보정 뒤(최종)
        row = []
        for nm_, st_ in (("raw", fo["ctx"]["stages"]["raw"]), ("process", fo["ctx"]["stages"]["process"]), ("final", fo["ctx"]["local"])):
            sub = st_[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            im_ = np.where(sub[..., None] >= 0, fo["pal"][np.clip(sub, 0, None)], 40).astype(np.uint8)
            row.append(up(im_, 4))
            row.append(np.full((im_.shape[0] * 4, 6, 3), 255, np.uint8))
        Image.fromarray(np.concatenate(row[:-1], 1)).save(out / f"stages_{key}_{fo['fig']['id']}_x4.png")
    # 실루엣 두께 히트맵(×2): 1px 초록·2px 노랑·3px+ 빨강, 열린 칸 보라
    heat = (rgb * 0.35).astype(np.uint8)
    for fo in fig_out.values():
        for (y, x, t, sh, f_, r_) in R3.thickness(fo["full"], fo["pal"]):
            heat[y, x] = (60, 220, 90) if t == 1 else ((240, 210, 40) if t == 2 else (255, 40, 40))
        g = R3.g12_lines(fo["full"], fo["pal"], fo["full"] >= 0, np.zeros((H, W), bool))
        for x, y in g["open_samples"]:
            heat[y, x] = (200, 60, 255)
    Image.fromarray(up(heat, 2)).save(out / f"sil_{key}_x2.png")
    hd2 = cv2.resize(crop_u8, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
    Image.fromarray(np.concatenate([hd2, np.full((8, W * 2, 3), 40, np.uint8), up(rgb, 2)], 0)).save(out / f"cmp_{key}_x2.png")
    lay = layout_sheets(out, key, rgb, spec, {"face_boxes": fboxes, "text_boxes": text_boxes})
    print(f"[{key}] pass={gates['pass']} failed={fails} colors={len(used)}")
    if publish is not None:
        if not gates["pass"]:
            print(f"[중단] {key}: 자동 검사 실패 {fails} — {publish} 에 쓰지 않았다", file=sys.stderr)
            sys.exit(2)
        PX.check_out_dir(publish, allow_assets)
        for fn in (f"{key}.png", f"{key}_M.png"):
            shutil.copy2(out / fn, publish / fn)
        print(f"[반영] {key} → {publish}")
    return gates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--publish", type=Path)
    ap.add_argument("--allow-assets", action="store_true")
    a = ap.parse_args()
    run(a.spec, a.out, a.allow_assets, a.publish)


if __name__ == "__main__":
    C.cli_main(main)
