"""표정별 감은 눈 칸(매니페스트 blink.per_expr) 만들기·검사·반영.

칸 = 160² RGBA. anchors.eye_box 안 그림 칸(표정 그림이 불투명한 곳) 알파 255, 그 밖은 0(b7: 눈 상자가 실루엣 밖으로 나가는 인물). 게임은 칸을 '그 표정 그림'(base_0 + 표정 오버레이) 위에 겹친다.
만드는 법(표정마다):
  S  = base_0 + 표정 오버레이,  B2 = base_0 + base 띠 칸 2(neutral 감김)
  D  = 눈 상자 안 B2 ≠ base_0 (neutral 감은 눈이 바꾸는 칸) — 1칸 넓힘
  E  = 눈 상자 안 S ≠ base_0 (표정이 바꾼 칸). E 의 8-연결 덩어리 중 D 에 닿는 것 = 표정 눈(지움), 안 닿는 것 = 눈썹·홍조·주름(그대로)
  칸 = base_0 의 눈 상자에서 D 칸을 둘레 피부로 메운 '눈 없는 얼굴' 위에, B2 감은 눈의 가운데 줄을 1px 호로 긋고(열마다 1칸,
       2행 이상 뛰면 세로 1칸으로 이음), 그 위에 '그대로' 칸을 S 에서 옮긴다. 스펙 keep/drop 상자·px·clear(b7) 로 손보정.
검사(칸을 S 위에 겹친 그림, 눈 상자 반쪽마다):
  G11 감김 = 흰자(L≥80, 채도<12)·홍채색(B2 가 지운 눈 칸의 유채색) 0칸(b8: B2 와 같은 칸은 세지 않음)
  G12 = 눈 상자 안 고아 칸·1~2칸 선 조각이 S 보다 늘지 않음(표정 그대로 칸 제외)
  G13 = 눈 상자 안 선색(L<35) 2×2 가 '그대로' 칸 밖에 0
  LINE1PX(v2.9) = pixelize.v29_bars 통과, 호 두께 = 열마다 정확히 1칸
  KEEP = 표정이 바꾼 눈썹·홍조 칸이 칸 안에서 모두 그대로
  스펙 grow [왼,위,오른,아래](b7): 칸 불투명 상자만 eye_box 보다 넓힌다(눈 찾기·호는 eye_box 그대로)
  스펙 tilt [왼 눈, 오른 눈](b7): 코 쪽 끝을 그 칸 수만큼 낮게 기울인 호(분노·집중이 눈꺼풀 기울기에 있는 표정)
  스펙 from_b2 [[x0,y0,x1,y1(,"lit"|"skin")]](b8): 상자 안을 neutral 감은 칸 색으로(호는 그대로, "lit" 이면 B2 어두운 칸은 피부, "skin" 이면 호 밖 전부 피부) — 네모 자국·세로 띠 손보정
                   b9 "hair": 상자 안 표정 그림·B2 가 모두 어두운 칸(머리)만 표정 그림 색으로 되돌림(머리 위 밝은 막대·피부 홈 손보정)
  NEWFRAG(b7) = 표정 그림 S 와 비교해 칸이 새로 만든 3칸 이하 선(L≤55) 조각 0. 만들 때 자동으로 둘레 밝은 색으로 지운다(스펙 keep_new_frags 로 끔)
  python blink_cells.py ../specs/blink_example_hero.json            → <preview>/{batch|blink_r1}/blink_per_expr/{key}/ (칸·검사 json·시트)
  python blink_cells.py ../specs/blink_example_hero.json --publish  → <portraits>/{key}/por_{key}_{expr}_blink2.png(+.meta) 와 매니페스트 per_expr
  (.meta 는 Unity 용: 설정 meta_template, 없으면 그 인물 폴더의 por_{key}_base.png.meta 를 본떠 새 guid 로 만든다. 둘 다 없으면 만들지 않는다)
"""
import json
import secrets
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aipx_config as C  # noqa: E402
import pixelize as px  # noqa: E402
import r3fix  # noqa: E402

N8 = np.ones((3, 3), bool)


def rgba(p):
    return np.array(Image.open(p).convert("RGBA"))


def over(dst, src):
    o = dst.copy()
    m = src[..., 3] > 0
    o[m] = src[m]
    return o


def lab_of(rgb):
    return r3fix._lab(np.asarray(rgb, np.float32).reshape(-1, 3) / 255.0)


def diff(a, b):
    return np.abs(a.astype(int) - b.astype(int))[..., :3].sum(-1) > 0


def load(key):
    man = C.manifest()
    e = C.manifest_entry(key, man)
    d = C.PORTRAITS / Path(e["folder"]).name
    strip = rgba(d / e["base"]["file"])
    return man, e, d, strip


def eye_split(D, box):
    """D 를 눈 둘(왼·오)로: 8-연결 덩어리를 가로 중심으로 상자 반쪽에 나눈다."""
    x0, y0, x1, y1 = box
    mid = (x0 + x1) / 2
    lb, n = ndimage.label(D, N8)
    eyes = [np.zeros_like(D), np.zeros_like(D)]
    for k in range(1, n + 1):
        c = lb == k
        if c.sum() < 4:
            continue
        xs = np.nonzero(c.any(0))[0]
        eyes[0 if xs.mean() < mid else 1] |= c
    return eyes


def center_arc(dark):
    """감은 눈 덩어리(dark) → 열마다 가운데 1칸, 이웃 열과 2행 이상 뛰면 세로로 이음(4-연결 아님 8-연결 1px 선)."""
    cols = np.nonzero(dark.any(0))[0]
    pts = []
    for x in cols:
        ys = np.nonzero(dark[:, x])[0]
        pts.append((int(x), int(round((ys.min() + ys.max()) / 2.0 + 0.01))))
    out = set(pts)
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        if xb - xa == 1 and abs(yb - ya) >= 2:
            s = 1 if yb > ya else -1
            for y in range(ya + s, yb, s):           # 세로 이음은 앞 열에(끝 1칸 전까지)
                out.add((xa, y))
    return sorted(out)


def fill_skin(img, hole, skin_ok):
    """hole 칸을 가까운(위·아래 우선) skin_ok 칸 색으로 메운다."""
    o = img.copy()
    todo = hole.copy()
    H, W = hole.shape
    src = skin_ok & ~hole
    for _ in range(40):
        if not todo.any():
            break
        nxt = todo.copy()
        for y, x in zip(*np.nonzero(todo)):
            cands = []
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and src[yy, xx]:
                    cands.append(tuple(o[yy, xx]))
            if cands:
                vals, cnt = np.unique(np.array(cands), axis=0, return_counts=True)
                o[y, x] = vals[cnt.argmax()]
                nxt[y, x] = False
        src = src | (todo & ~nxt)
        todo = nxt
    return o


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)] + [255], np.uint8)


def eye_masks(S, inbox, box, iris_cols, cfg, common):
    """표정 그림 S 에서 눈 반쪽마다 뜬 눈 칸을 찾는다.
    핵심 = 흰자(무채색 L≥white_L, 그늘진 회색 포함) + 홍채색. 핵심 상자를 위 lash_up·옆 lash_x·아래 lash_dn 만큼 넓힌 R 안에서
    '흔한 색'(base_0 눈 밖에 많이 쓰인 밝은 색 = 피부·머리·홍조)이 아닌 칸과 어두운 칸(L≤45)을 눈으로 본다.
    R 안의 눈썹은 스펙 keep 상자로 지킨다."""
    x0, y0, x1, y1 = box
    lb = lab_of(S[..., :3]).reshape(160, 160, 3)
    Lm = lb[..., 0]
    white = (Lm >= cfg.get("white_L", 50)) & (np.hypot(lb[..., 1], lb[..., 2]) < 12) & inbox
    iris = np.zeros((160, 160), bool)
    com = np.zeros((160, 160), bool)
    for y, x in zip(*np.nonzero(inbox)):
        t = tuple(S[y, x, :3].tolist())
        iris[y, x] = t in iris_cols
        com[y, x] = t in common
    dark = (Lm <= 45) & inbox
    up, lx, dn = cfg.get("lash_up", 4), cfg.get("lash_x", 4), cfg.get("lash_dn", 2)
    halves = [(x0, (x0 + x1) // 2), ((x0 + x1) // 2, x1)]
    keepm = np.zeros((160, 160), bool)
    for bx in cfg.get("keep", []):
        keepm[bx[1]:bx[3], bx[0]:bx[2]] = True
    out = []
    for hi, (hx0, hx1) in enumerate(halves):
        core = (white | iris).copy()
        core[:, :hx0] = False
        core[:, hx1:] = False
        lab_, n = ndimage.label(core, N8)
        if n:
            sizes = ndimage.sum(core, lab_, range(1, n + 1))
            core = np.isin(lab_, [k + 1 for k, s_ in enumerate(sizes) if s_ >= 4])
        if not core.any() or (cfg.get("skip_eye") and hi in cfg["skip_eye"]):
            out.append(None)
            continue
        ys, xs = np.nonzero(core)
        t, b_, l, r = ys.min(), ys.max(), xs.min(), xs.max()
        R = np.zeros_like(core)
        R[max(t - up, y0):min(b_ + 1 + dn, y1), max(l - lx, x0):min(r + 1 + lx, x1)] = True
        m = core | (R & (dark | ~com | iris | white))
        for bx in cfg.get("add_eye", []):
            if bx[0] < hx1 and bx[2] > hx0:
                sub = (slice(bx[1], bx[3]), slice(bx[0], bx[2]))
                m[sub] |= (dark | ~com | iris | white)[sub]
        for bx in cfg.get("drop_eye", []):
            m[bx[1]:bx[3], bx[0]:bx[2]] = False
        m &= inbox & ~keepm
        out.append({"mask": m, "core": (int(l), int(t), int(r), int(b_))})
    return out


def arc_pts(l, r, yc, rise, tilt=0, nose="r"):
    """l..r 를 잇는 위로 볼록한(∩) 1px 호. 양끝 yc, 가운데 yc-rise. 열마다 1칸, 2행 이상 뛰면 앞 열에 세로 1칸.
    b7 tilt: 코 쪽 끝(nose "r"=오른 끝·"l"=왼 끝)을 tilt 칸 낮춘다(바깥 끝 yc 그대로, 코 쪽으로 갈수록 내려감 — 눈꺼풀 기울기형 분노).
    가운데 처짐(rise)은 기울인 현(弦)에 더해지므로 rise -1·tilt 1 이면 바깥 yc, 가운데 yc+2, 코 쪽 yc+1(‿ 유지)."""
    w = max(r - l, 1)
    pts = []
    for x in range(l, r + 1):
        t = (x - l) / w * 2 - 1
        u = (x - l) / w if nose == "r" else (r - x) / w
        pts.append((x, int(round(yc - rise * (1 - t * t) + tilt * u + 1e-6))))
    out = set(pts)
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        if abs(yb - ya) >= 2:
            s = 1 if yb > ya else -1
            for y in range(ya + s, yb, s):
                out.add((xa if s < 0 else xb, y))
    return sorted(out)


def make(spec):
    key = spec["key"]
    man, e, d, strip = load(key)
    base0 = strip[:, :160]
    b2 = over(base0, strip[:, 320:480])
    ex, ey, ew, eh = e["anchors"]["eye_box"]
    box = (ex, ey, ex + ew, ey + eh)
    inbox = np.zeros((160, 160), bool)
    inbox[ey:ey + eh, ex:ex + ew] = True
    D0 = diff(b2, base0) & inbox
    L2 = lab_of(b2[..., :3])[:, 0].reshape(160, 160)
    Lb = lab_of(base0[..., :3])[:, 0].reshape(160, 160)
    labb = lab_of(base0[..., :3]).reshape(160, 160, 3)
    chroma = np.hypot(labb[..., 1], labb[..., 2])
    dark2 = D0 & (L2 <= 45)
    if spec.get("arc_color"):
        arc_rgba = hexc(spec["arc_color"])
    else:                                                # neutral 감은 눈(B2) 최빈 어두운 색
        v, c = np.unique(b2[dark2], axis=0, return_counts=True)
        arc_rgba = v[c.argmax()]
    # 홍채색 = neutral 뜬 눈 칸(D0)의 유채색 중 눈 밖(D0 2칸 넓힘 밖)에서 드문 색(피부·머리 제외)
    far = ~ndimage.binary_dilation(D0, N8, iterations=2) & (base0[..., 3] > 0)
    iris_cols = set()
    cand = base0[D0 & (chroma >= 15) & (Lb > 20)][:, :3]
    if len(cand):
        v, c = np.unique(cand, axis=0, return_counts=True)
        for col, n_in in zip(v.tolist(), c.tolist()):
            n_out = int((np.abs(base0[..., :3].astype(int) - np.array(col)).sum(-1) == 0)[far].sum())
            if n_out <= max(2, n_in // 2):
                iris_cols.add(tuple(col))
    iris_cols |= {tuple(h) for h in (hexc(x)[:3].tolist() for x in spec.get("iris_extra", []))}
    # 흔한 색 = base_0 에서 neutral 눈(D0 3칸 넓힘) 밖에 15칸 이상 쓰인 밝은(L>45) 색 + 스펙 common_extra
    far3 = ~ndimage.binary_dilation(D0, N8, iterations=3) & (base0[..., 3] > 0)
    v, c = np.unique(base0[far3][:, :3], axis=0, return_counts=True)
    Lv = lab_of(v)[:, 0]
    common = {tuple(col) for col, n_, l_ in zip(v.tolist(), c.tolist(), Lv.tolist()) if n_ >= 15 and l_ > 45}
    common |= {tuple(hexc(x)[:3].tolist()) for x in spec.get("common_extra", [])}
    whites = lambda img: (lambda lb_: (lb_[..., 0] >= 80) & (np.hypot(lb_[..., 1], lb_[..., 2]) < 12))(
        lab_of(img[..., :3]).reshape(160, 160, 3))
    exprs = e["expressions"]
    res = {}
    for name, cfg in spec["exprs"].items():
        cfg = {**spec.get("defaults", {}), **cfg}
        S = over(base0, rgba(d / exprs[name]))
        g_ = cfg.get("grow", [0, 0, 0, 0])               # b7: 칸 상자만 넓힘 [왼, 위, 오른, 아래](눈 찾기는 eye_box 그대로) — 상자 끝에서 잘려 남는 조각을 덮는다(위로 넓혀도 된다)
        inbox_c = np.zeros((160, 160), bool)
        inbox_c[max(ey - g_[1], 0):ey + eh + g_[3], max(ex - g_[0], 0):ex + ew + g_[2]] = True
        lbS = lab_of(S[..., :3]).reshape(160, 160, 3)
        com_e = common | {tuple(x) for x in S[diff(S, base0) & ~ndimage.binary_dilation(D0, N8, iterations=6)][:, :3].tolist()}   # 표정이 눈 밖에 새로 쓴 색(홍조 등)
        ems = eye_masks(S, inbox, box, iris_cols, cfg, com_e)
        hole = np.zeros((160, 160), bool)
        for em in ems:
            if em:
                hole |= em["mask"]
        opq = S[..., 3] > 0                              # b7: 실루엣 — 투명 칸과 그에 닿은 외곽선 칸은 지우지도 메우지도 않는다(눈이 얼굴 끝에 붙은 인물)
        sil = opq & ndimage.binary_dilation(~opq, N8)
        for cb in cfg.get("clear", []):                  # b7: {"clear": [[x0,y0,x1,y1, ["#hex",…]]]} 상자 안 그 색(뜬 눈의 눈두덩 주름 등)도 지우고 메운다
            cm = np.zeros((160, 160), bool)
            cm[cb[1]:cb[3], cb[0]:cb[2]] = True
            if len(cb) > 4:
                cm &= np.isin(S[..., 0].astype(int) * 65536 + S[..., 1].astype(int) * 256 + S[..., 2], [int(h_.lstrip("#"), 16) for h_ in cb[4]])
            hole |= cm & inbox
        if cfg.get("keep_same"):                         # b7: {"keep_same": true} 표정·neutral 뜬 눈·neutral 감은 칸이 모두 같은 칸(눈을 덮은 앞머리 등)은 지우지 않는다
            hole &= ~((S == b2).all(-1) & (S == base0).all(-1))
        sil_hole = hole & sil & (b2[..., 3] > 0)         # 실루엣 위 눈 칸(속눈썹·홍채가 얼굴 끝에 닿음) → neutral 감은 칸의 같은 자리(얼굴 외곽선색)
        hole &= opq & ~sil
        cell_img = S.copy()
        cell_img[sil_hole] = b2[sil_hole]                # 메움: 같은 열 아래로 내려가 처음 만나는 밝은(L>45) 칸 색(볼 피부·머리 가닥이 이어진다)
        for y, x in sorted(zip(*np.nonzero(hole)), reverse=True):
            if not dark2[y, x] and tuple(b2[y, x, :3].tolist()) in common:
                cell_img[y, x] = b2[y, x]                # neutral 감은 칸이 그 자리에 둔 얼굴(피부·얼굴선·머리)
                continue
            yy = y + 1
            while yy < 160 and opq[yy, x] and (hole[yy, x] or lbS[yy, x, 0] <= 45 or tuple(S[yy, x, :3].tolist()) not in common):
                yy += 1                                  # 홍조·눈물처럼 표정이 새로 쓴 색은 건너뛴다(투명 칸에 닿으면 멈춤)
            if yy < 160 and opq[yy, x]:
                cell_img[y, x] = S[yy, x]
            elif b2[y, x, 3] > 0:                        # b7: 아래로 메울 밝은 칸이 없으면(머리 덩어리 옆) neutral 감은 칸 그 자리 색
                cell_img[y, x] = b2[y, x]
        arcpix = np.zeros((160, 160), bool)
        arcs = cfg.get("arcs")
        for i, em in enumerate(ems):
            if arcs and i < len(arcs) and arcs[i]:
                pts = [tuple(p) for p in arcs[i]]
            elif em:
                l, t, r, b_ = em["core"]
                f = cfg.get("arc_at", 0.55)
                yc = int(round(t + (b_ - t) * f)) + (cfg.get("arc_dy", [0, 0])[i])
                ext = cfg.get("arc_ext", [1, 1])
                rr = cfg.get("rise", [-1, -1])[i]               # 음수 = 아래로 굽은 ‿(감은 눈꺼풀), 양수 = ∩(눈웃음과 헷갈려 기본 아님)
                rise = rr if (r - l) >= 9 else (1 if rr > 0 else -1 if rr < 0 else 0)
                pts = arc_pts(l - ext[0], r + ext[1], yc, rise, cfg.get("tilt", [0, 0])[i], "r" if i == 0 else "l")   # b7: 왼 눈은 오른 끝, 오른 눈은 왼 끝이 코 쪽
            else:
                continue
            for x, y in pts:
                if inbox[y, x]:
                    arcpix[y, x] = True
        cell_img[arcpix] = arc_rgba
        for fb in cfg.get("from_b2", []):                # b8: {"from_b2": [[x0,y0,x1,y1("lit"|"skin")]]} 상자 안을 neutral 감은 칸(B2) 색으로 — 아래 칸을 끌어올려 생긴 네모 자국·세로 띠.
            fm = np.zeros((160, 160), bool)             #   호(arcpix)는 그대로. "lit" = B2 밝은(L>45) 칸만 옮기고 어두운 칸(B2 감은 눈 선·눈꼬리)은 그 상자 B2 밝은 최빈색(피부)으로
            fm[fb[1]:fb[3], fb[0]:fb[2]] = True
            fm &= opq & ~arcpix
            md = fb[4] if len(fb) > 4 else ""          #   "skin" = 호 밖 모든 칸을 그 상자 B2 밝은 최빈색(피부)으로(호 둘레에 끌어올린 그늘·홍채 조각)
            if md == "hair":                             #   b9: "hair" = 표정 그림 S 와 B2 가 모두 어두운(L≤50) 칸(머리)을 S 색으로 되돌린다 — 그 밖 칸은 그대로
                hm = fm & (lbS[..., 0] <= 50) & (L2 <= 50)
                cell_img[hm] = S[hm]
                continue
            dk =(L2 <= 45) if md == "lit" else np.ones_like(fm) if md == "skin" else np.zeros_like(fm)   # dk = 피부 최빈색으로 칠할 칸
            lit = fm & (L2 > 55)                         # 최빈색을 고르는 칸 = 상자 안 B2 밝은 칸
            if (fm & dk).any() and lit.any():
                v_, c_ = np.unique(b2[lit], axis=0, return_counts=True)
                cell_img[fm & dk] = v_[c_.argmax()]
            cell_img[fm & ~dk] = b2[fm & ~dk]
            hole |= fm
        # 눈을 지우며 잘린 선의 1~2칸 조각(S 에는 없던 것)·고아 칸 → 같은 열 아래 밝은 칸 색
        for _ in range(3):
            (iS_, iC_), pal_ = to_idx([S, cell_img])
            chg_ = ndimage.binary_dilation(diff(cell_img, S), N8) & inbox & ~arcpix
            fr_ = [f_ for f_ in r3fix.small_line_frags(iC_, pal_, inbox) if chg_[f_[1], f_[0]]]
            orp_ = r3fix.orphans(iC_, np.zeros_like(inbox)) & chg_
            bad = np.zeros_like(inbox)
            lcs_ = r3fix.line_cols(pal_, 45.0)
            dk_ = np.isin(iC_, lcs_)
            lbl_, _n = ndimage.label(dk_ & inbox, N8)
            for x_, y_, _s in fr_:
                bad |= lbl_ == lbl_[y_, x_]
            bad |= orp_
            bad &= ~arcpix & ~sil & opq
            nf_ = np.zeros_like(inbox)                   # b7: 표정 그림과 비교해 새로 생긴 3칸 이하 선 조각(눈썹·눈꺼풀이 상자 끝·keep 경계에서 잘린 것)
            if not cfg.get("keep_new_frags"):
                for fr in new_frags(S, cell_img, inbox_c):
                    for x_, y_ in fr:
                        nf_[y_, x_] = True
            nf_ &= inbox_c & ~arcpix & opq
            if not bad.any() and not nf_.any():
                break
            Lc_ = lab_of(cell_img[..., :3])[:, 0].reshape(160, 160)
            for y, x in zip(*np.nonzero(nf_)):              # 둘레 밝은(L>55) 칸 최빈색으로 지운다
                nb_ = [tuple(cell_img[y + a, x + b]) for a in (-1, 0, 1) for b in (-1, 0, 1)
                       if (a or b) and cell_img[y + a, x + b, 3] > 0 and Lc_[y + a, x + b] > 55 and not nf_[y + a, x + b]]
                if nb_:
                    v_, c_ = np.unique(np.array(nb_), axis=0, return_counts=True)
                    cell_img[y, x] = v_[c_.argmax()]
            hole |= nf_
            bad &= ~nf_
            for y, x in zip(*np.nonzero(orp_ & ~arcpix)):    # 고아 칸 = 8이웃 최빈색
                nb_ = [tuple(cell_img[y + a, x + b]) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and cell_img[y + a, x + b, 3] > 0]   # b7: 투명 이웃은 빼고
                v_, c_ = np.unique(np.array(nb_), axis=0, return_counts=True)
                cell_img[y, x] = v_[c_.argmax()]
            bad &= ~orp_
            for y, x in sorted(zip(*np.nonzero(bad)), reverse=True):
                yy = y + 1
                while yy < 160 and opq[yy, x] and (bad[yy, x] or lbS[yy, x, 0] <= 45 or tuple(S[yy, x, :3].tolist()) not in common):
                    yy += 1
                if yy < 160 and opq[yy, x]:
                    cell_img[y, x] = cell_img[yy, x]
            hole |= bad
        for x, y, c in cfg.get("px", []):
            cell_img[y, x] = S[y, x] if c == "expr" else hexc(c)
        keep = inbox & ~hole & ~arcpix & diff(S, base0)
        cell = np.zeros_like(base0)
        cell[inbox_c] = cell_img[inbox_c]
        cell[inbox_c, 3] = 255
        cell[inbox_c & ~opq] = 0                           # b7: 상자 안이라도 그림 밖(투명)은 알파 0 — base 띠 감은 칸과 같다
        cell[arcpix & ~opq] = 0
        res[name] = {"cell": cell, "S": S, "opq": opq, "keep": keep & ~diff(cell_img, S), "E": diff(S, base0) & inbox,
                     "arcpix": arcpix, "hole": hole, "inbox_c": inbox_c}
    return {"key": key, "e": e, "d": d, "man": man, "base0": base0, "b2": b2, "box": box, "inbox": inbox,
            "iris_cols": iris_cols, "whites": whites, "res": res, "arc_rgba": arc_rgba, "skips": spec.get("skip", {})}


def new_frags(S, F, ib, Lmax=55.0, nmax=3):
    """b7: 감은 칸이 새로 만든 작은 선 조각 — F(표정+칸)의 어두운(L≤55 — 예: 갈색 눈꺼풀 L≈48 도 선으로) 8-연결 덩어리 중 nmax 칸 이하이고
    눈 상자(+1칸)에 닿는데, 표정 그림 S 에 똑같은 덩어리(같은 칸 묶음)가 없는 것. 덩어리마다 [[x,y],…]."""
    def line(img):
        L = lab_of(img[..., :3])[:, 0].reshape(160, 160)
        return (L <= Lmax) & (img[..., 3] > 0)
    lS, lF = line(S), line(F)
    labS, _ = ndimage.label(lS, N8)
    labF, n = ndimage.label(lF, N8)
    near = ndimage.binary_dilation(ib, N8)
    out = []
    for k, sl in enumerate(ndimage.find_objects(labF), 1):
        c = labF == k
        sz = int(c.sum())
        if sz > nmax or not (c & near).any():
            continue
        ks = np.unique(labS[c])
        if len(ks) == 1 and ks[0] > 0 and int((labS == ks[0]).sum()) == sz:
            continue                                     # 표정 그림에도 같은 조각이 있었다
        out.append([[int(x), int(y)] for y, x in zip(*np.nonzero(c))])
    return out


def to_idx(frames):
    cols, out = {}, []
    for f in frames:
        i = np.full(f.shape[:2], -1, int)
        for y, x in zip(*np.nonzero(f[..., 3] > 0)):
            i[y, x] = cols.setdefault(tuple(int(v) for v in f[y, x, :3]), len(cols))
        out.append(i)
    return out, np.array(sorted(cols, key=cols.get), np.float32).reshape(-1, 3)


def check(M):
    x0, y0, x1, y1 = M["box"]
    halves = [(x0, y0, (x0 + x1) // 2, y1), ((x0 + x1) // 2, y0, x1, y1)]
    e = M["e"]
    mx, my, mw, mh = e["anchors"]["mouth_box"]
    out = {}
    for name, r in M["res"].items():
        S, cell, keep = r["S"], r["cell"], r["keep"]
        F = over(S, cell)
        (iS, iF), pal = to_idx([S, F])
        lab = r3fix._lab(pal / 255.0)
        cheek = iS[y1:my, mx:mx + mw]
        cheek = cheek[cheek >= 0]
        if len(cheek) < 10:                              # 입 상자 위끝이 눈 상자 아래끝 이하(겹침): 눈 상자 아래 띠
            cheek = iS[y1:y1 + 10, x0:x1]
            cheek = cheek[cheek >= 0]
        if len(cheek) == 0:                              # 그래도 없으면 얼굴 상자 안 가장 많은 색
            cheek = iS[y0:y1, x0:x1]
            cheek = cheek[cheek >= 0]
        if len(cheek) == 0:
            raise ValueError(f"{M['key']}: 뺨 색을 잡을 칸이 없다 — anchors(eye·mouth_box)를 확인한다")
        sk0 = int(np.bincount(cheek).argmax())
        skin = [i for i in range(len(pal)) if np.linalg.norm(lab[i] - lab[sk0]) < 18 and lab[i, 0] > 50]
        wh = M["whites"](F)
        iris = np.zeros((160, 160), bool)
        for y, x in zip(*np.nonzero(M["inbox"])):
            iris[y, x] = tuple(F[y, x, :3].tolist()) in M["iris_cols"]
        g11 = []
        nb2 = ~(F[..., :3] == M["b2"][..., :3]).all(-1)  # b8: neutral 감은 칸(B2)과 같은 칸은 뜬 눈이 아니다(예: 눈 밑 분홍 홍조가 홍채색으로 잡히는 인물)
        for hb in halves:
            sl = (slice(hb[1], hb[3]), slice(hb[0], hb[2]))
            g11.append({"white": int((wh[sl] & ~keep[sl] & nb2[sl]).sum()), "iris": int((iris[sl] & ~keep[sl] & nb2[sl]).sum())})
        bars = [px.v29_bars(iF, pal, hb, skin) for hb in halves]
        ib = M["inbox"]
        chg = diff(F, S)
        near = ndimage.binary_dilation(chg, N8)
        orph = r3fix.orphans(iF, np.zeros_like(ib)) & ib & near           # 칸이 바꾼 자리(+1) 둘레의 고아·조각만
        frF = [f_ for f_ in r3fix.small_line_frags(iF, pal, ib) if near[f_[1], f_[0]]]
        lc = r3fix.line_cols(pal, 35.0)
        dk = np.isin(iF, lc) & ib
        sq2 = dk[:-1, :-1] & dk[1:, :-1] & dk[:-1, 1:] & dk[1:, 1:]
        ch4 = chg[:-1, :-1] | chg[1:, :-1] | chg[:-1, 1:] | chg[1:, 1:]
        B2 = M["b2"]                                     # b7: base 띠 감은 칸(neutral 감은 눈)과 네 칸이 다 같은 2×2 는 base 그대로라 세지 않는다
        same = (F[..., :4] == B2[..., :4]).all(-1)
        s4 = same[:-1, :-1] & same[1:, :-1] & same[:-1, 1:] & same[1:, 1:]
        dkall = np.isin(iF, lc)                          # b7: 눈 상자 밖으로 이어진 큰 어두운 면(머리 덩어리, 40칸 이상)의 2×2 는 선 두께가 아니다
        lb_, _ = ndimage.label(dkall, N8)
        big = np.isin(lb_, [i for i, a in enumerate(np.bincount(lb_.ravel())) if i and a >= 40 and ((lb_ == i) & ~ib).any()])
        bg4 = big[:-1, :-1] & big[1:, :-1] & big[:-1, 1:] & big[1:, 1:]
        sq = [[int(x), int(y)] for y, x in zip(*np.nonzero(sq2 & ch4 & ~s4 & ~bg4))]
        ap = r["arcpix"]
        thick = max((int(ap[:, x].sum()) for x in range(160) if ap[:, x].any()), default=0)
        keep_ok = bool((F[keep] == S[keep]).all())
        mb = px.v29_mouth_black(iF, pal, (mx, my, mx + mw, my + mh), skin)
        nfr = new_frags(S, F, r["inbox_c"])
        o = {"G11": {"eyes": g11, "pass": all(g["white"] == 0 and g["iris"] == 0 for g in g11)},
             "G12": {"orphans": [[int(x), int(y)] for y, x in zip(*np.nonzero(orph))][:8], "frags": frF[:8], "pass": not orph.any() and not frF},
             "G13": {"sq2x2": sq[:6], "pass": not sq},
             "NEWFRAG": {"frags": nfr[:8], "pass": not nfr},
             "LINE1PX": {"bars": bars, "arc_max_per_col": thick, "pass": all(b["pass"] for b in bars) and thick == 1},
             "MOUTH_BLACK(표정 그림, 칸 무관)": {"black_px": mb["black_px"]},
             "KEEP": {"kept_px": int(keep.sum()), "expr_px_in_box": int(r["E"].sum()), "pass": keep_ok},
             "ALPHA": {"pass": bool((cell[..., 3][r["inbox_c"] & r["opq"]] == 255).all() and (cell[..., 3][~(r["inbox_c"] & r["opq"])] == 0).all())}}
        o["pass"] = all(v["pass"] for v in o.values() if isinstance(v, dict) and "pass" in v)
        out[name] = o
    return out


def face_crop(img, box, pad=(14, 12, 14, 34)):
    x0, y0, x1, y1 = box
    return img[max(y0 - pad[1], 0):min(y1 + pad[3], 160), max(x0 - pad[0], 0):min(x1 + pad[2], 160)]


def sheet(M, chk, path, S=4):
    rows = list(M["res"].items())
    tiles = []
    for name, r in rows:
        a = face_crop(r["S"], M["box"])
        b = face_crop(over(r["S"], r["cell"]), M["box"])
        tiles.append((name, a, b))
    th, tw = tiles[0][1].shape[:2]
    full = 160 * 2 // 2                               # 1080p 대화창 크기 감(×2 = 320px) 전신도 함께
    cw = tw * S * 2 + 16 + 160 * 2 + 160 * 2 + 30
    ch = th * S + 22
    out = Image.new("RGB", (cw, ch * len(tiles) + 30), (34, 34, 38))
    dr = ImageDraw.Draw(out)
    dr.text((6, 6), f"{M['key']} blink.per_expr — 왼쪽: 표정 / 오른쪽: 감은 눈 칸(blink2) 겹침 · ×{S} 얼굴, ×2 전신", fill=(255, 255, 255))
    for i, (name, a, b) in enumerate(tiles):
        y = 30 + i * ch
        ok = chk[name]["pass"]
        dr.text((6, y), f"{name}  {'PASS' if ok else 'FAIL ' + ','.join(k for k, v in chk[name].items() if isinstance(v, dict) and not v.get('pass', True))}",
                fill=(120, 255, 120) if ok else (255, 110, 110))
        out.paste(Image.fromarray(a).convert("RGB").resize((tw * S, th * S), Image.NEAREST), (6, y + 16))
        out.paste(Image.fromarray(b).convert("RGB").resize((tw * S, th * S), Image.NEAREST), (6 + tw * S + 8, y + 16))
        x = 6 + tw * S * 2 + 20
        for img in (M["res"][name]["S"], over(M["res"][name]["S"], M["res"][name]["cell"])):
            im = Image.fromarray(img).resize((320, 320), Image.NEAREST)
            bg = Image.new("RGB", (320, 320), (34, 34, 38))
            bg.paste(im, (0, 0), im)
            out.paste(bg.crop((40, 40, 300, 300)).resize((min(ch - 18, 260),) * 2, Image.NEAREST), (x, y + 16))
            x += min(ch - 18, 260) + 6
    out.save(path)


def write_meta(png: Path, key: str):
    tp = C.path(C.CFG["meta_template"]) if C.CFG.get("meta_template") else png.parent / f"por_{key}_base.png.meta"
    if not tp.exists():
        return
    guid = secrets.token_hex(16)
    sid = secrets.token_hex(16)
    iid = str(secrets.randbelow(2 ** 62) + 2 ** 60)
    tmpl = tp.read_text(encoding="utf-8")
    lines = tmpl.splitlines()
    o, skip = [], False
    for ln in lines:
        if ln.startswith("guid: "):
            ln = "guid: " + guid
        elif ln.strip().startswith("spriteID: "):
            ln = ln.split("spriteID:")[0] + "spriteID: " + sid
        elif ln.strip().startswith("internalID: ") and ln.startswith("    internalID"):
            ln = ln.split("internalID:")[0] + "internalID: " + iid
        if ln.strip() == "secondaryTextures:":
            o.append(ln.replace("secondaryTextures:", "secondaryTextures: []"))
            skip = True
            continue
        if skip:
            if ln.startswith("    - name:") or ln.startswith("      texture:"):
                continue
            skip = False
        o.append(ln)
    Path(str(png) + ".meta").write_text("\n".join(o) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    sp = Path(sys.argv[1])
    spec = C.load_json(sp, "깜빡임 스펙 파일")
    M = make(spec)
    chk = check(M)
    key = M["key"]
    outd = C.PREVIEW / spec.get("batch", "blink_r1") / "blink_per_expr" / key   # 스펙 "batch" = 미리보기 판 폴더
    outd.mkdir(parents=True, exist_ok=True)
    for name, r in M["res"].items():
        Image.fromarray(r["cell"]).save(outd / f"por_{key}_{name}_blink2.png")
    (outd / f"check_{key}.json").write_text(json.dumps({"skip": M["skips"], "cells": chk}, ensure_ascii=False, indent=1), encoding="utf-8")
    sheet(M, chk, outd.parent / f"sheet_{key}.png")
    for n, c in chk.items():
        print(key, n, "PASS" if c["pass"] else "FAIL", {k: v.get("pass") for k, v in c.items() if isinstance(v, dict)})
    if "--publish" in sys.argv:
        bad = [n for n, c in chk.items() if not c["pass"]]
        if bad:
            print(f"[중단] {key}: 깜빡임 칸 검사 실패 {bad} — 매니페스트·포트레이트 폴더에 반영하지 않았다", file=sys.stderr)
            return 2                                     # pixelize --publish·manifest_add 와 같게 rc=2
        man, e = M["man"], M["e"]
        for name, r in M["res"].items():
            p = M["d"] / f"por_{key}_{name}_blink2.png"
            Image.fromarray(r["cell"]).save(p)
            if not Path(str(p) + ".meta").exists():
                write_meta(p, key)
            e["blink"].setdefault("per_expr", {})[name] = p.name
            if not spec.get("keep_disabled_on") and name in e["blink"].get("disabled_on", []):   # b7: "keep_disabled_on": true 면 끔 목록을 그대로 둔다(칸이 잘못되면 정지 그림으로)
                e["blink"]["disabled_on"].remove(name)
        mp = C.MANIFEST
        mp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print("반영:", list(M["res"]))


if __name__ == "__main__":
    C.cli_main(main)
