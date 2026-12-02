"""face 공통: 인물 포트레이트 그림 읽기·보이는 그림(views)·코·입 보호.

출발점(stage):
  orig        = 게임 포트레이트(설정 portraits_dir)
  line        = 앞 단계 보정본(설정 face.line_dir/{key}/) 있으면 그것, 없으면 orig
  face        = 이 판 보정본(<preview>/{FACE_OUT}/fixed/{key}/) 있으면 그것, 없으면 line
  prev:<판>   = <preview>/<판>/fixed/{key}/ 있으면 그것, 없으면 line (지난 판 위에서 다시 시작할 때)
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

import aipx_config as C

HERE = Path(__file__).resolve().parent
PREV = C.PREVIEW
LINE = C.path(C.CFG["face"]["line_dir"]) if C.CFG["face"]["line_dir"] else None

OUT = PREV / os.environ.get("FACE_OUT", C.CFG["face"]["out"])    # 판 이름: 환경변수 FACE_OUT(폴더 이름) > 설정 face.out
FIX = OUT / "fixed"
KEYS = list(C.CFG["face"]["keys"])


def spec_path(key):
    """blink_{key}.json(깜빡임 칸 스펙) — 설정 face.blink_spec_dirs 를 차례로 찾는다."""
    for d in C.CFG["face"]["blink_spec_dirs"]:
        p = C.find(Path(d) / f"blink_{key}.json")
        if p.exists():
            return p
    return C.find(Path(C.CFG["face"]["blink_spec_dirs"][0]) / f"blink_{key}.json")


def manifest():
    return C.manifest()


def rgba(p):
    return np.array(Image.open(p).convert("RGBA"))


def over(dst, src):
    o = dst.copy()
    m = src[..., 3] > 0
    o[m] = src[m]
    return o


def pdir(key):
    return C.PORTRAITS / key


def src_file(key, name, stage="line"):
    """stage 별 출발 파일(모듈 설명 참고)."""
    if stage == "face" and (FIX / key / name).exists():
        return FIX / key / name
    if stage.startswith("prev:"):
        p = PREV / stage[5:] / "fixed" / key / name
        return p if p.exists() else src_file(key, name, "line")
    if stage in ("line", "face") and LINE and (LINE / key / name).exists():
        return LINE / key / name
    return pdir(key) / name


def files_of(key, e=None):
    """대상 파일 이름: 띠, 표정 오버레이, extra(redface), 표정별 blink2."""
    e = e or C.manifest_entry(key)
    out = [e["base"]["file"]] + list(e["expressions"].values())
    for v in (e.get("extra_files") or {}).values():
        out.append(v["file"])
    for v in (e["blink"].get("per_expr") or {}).values():
        out.append(v if isinstance(v, str) else v["closed"])
    return [f for f in dict.fromkeys(out) if (pdir(key) / f).exists()]


def load_all(key, stage="line"):
    e = C.manifest_entry(key)
    return e, {f: rgba(src_file(key, f, stage)) for f in files_of(key, e)}


def views(key, imgs, e):
    """화면에 보이는 그림 160²: base_0..6, 표정 S, 표정+blink2."""
    strip = imgs[e["base"]["file"]]
    b0 = strip[:, :160]
    v = {"base_0": b0}
    for i in range(1, 7):
        v[f"base_{i}"] = over(b0, strip[:, 160 * i:160 * (i + 1)])
    for n, f in e["expressions"].items():
        v[n] = over(b0, imgs[f])
    for n, f in (e["blink"].get("per_expr") or {}).items():
        f = f if isinstance(f, str) else f["closed"]
        if f in imgs:
            v[f"{n}_blink2"] = over(v[n], imgs[f])
    for n, x in (e.get("extra_files") or {}).items():
        if x["file"] in imgs:
            v[n.replace(f"por_{key}_", "")] = over(b0, imgs[x["file"]])
    return v


def eye_box(e):
    x, y, w, h = e["anchors"]["eye_box"]
    return x, y, x + w, y + h


_EM = {}


def patch_bc(bc, spec):
    """blink 스펙 추가 키(blink_cells 는 모름)를 감싸서 적용한다 — blink_cells.py 는 고치지 않는다.
    core_min_L: 눈 덩어리(흰자+홍채) 찾기에서 L 이 이보다 낮은 홍채색은 뺀다(머리 가닥 갈색이 홍채로 잡혀 호가 콧등을 넘는 인물 예)."""
    if "orig" not in _EM:
        _EM["orig"] = bc.eye_masks
    thr = spec.get("core_min_L")
    zw = spec.get("core_zone_white")
    if not thr and not zw:
        bc.eye_masks = _EM["orig"]
        return

    def em(S, inbox, box, iris_cols, cfg, common):
        ic = {c for c in iris_cols if bc.lab_of(np.array([c], np.uint8))[0, 0] >= thr} if thr else iris_cols
        ib = inbox
        if zw:                                           # core_zone_white: 눈 덩어리는 흰자 덩어리(2칸+) 상자 x±5·y±3 안에서만(눈 사이 분홍 그늘이 홍채로 잡히는 인물 예)
            from scipy import ndimage as nd
            lb = bc.lab_of(S[..., :3]).reshape(160, 160, 3)
            wh = (lb[..., 0] >= 80) & (np.hypot(lb[..., 1], lb[..., 2]) < 12) & inbox
            lab_, n = nd.label(wh, np.ones((3, 3), bool))
            z = np.zeros_like(inbox)
            for i, sl in enumerate(nd.find_objects(lab_), 1):
                if (lab_[sl] == i).sum() >= 2:
                    z[max(sl[0].start - 3, 0):sl[0].stop + 3, max(sl[1].start - 5, 0):sl[1].stop + 5] = True
            if z.any():
                ib = inbox & z
        out = _EM["orig"](S, ib, box, ic, cfg, common)
        if ib is inbox:
            return out
        # 지울 칸(mask)은 원래 규칙대로 eye_box 전체에서 다시 — 덩어리 상자(core)만 좁힌 것을 쓴다
        x0, y0, x1, y1 = box
        lb = bc.lab_of(S[..., :3]).reshape(160, 160, 3)
        Lm = lb[..., 0]
        white = (Lm >= cfg.get("white_L", 50)) & (np.hypot(lb[..., 1], lb[..., 2]) < 12) & inbox
        iris = np.zeros((160, 160), bool)
        com = np.zeros((160, 160), bool)
        for y, x in zip(*np.nonzero(inbox)):
            t = tuple(S[y, x, :3].tolist())
            iris[y, x] = t in ic
            com[y, x] = t in common
        dark = (Lm <= 45) & inbox
        up, lx, dn = cfg.get("lash_up", 4), cfg.get("lash_x", 4), cfg.get("lash_dn", 2)
        keepm = np.zeros((160, 160), bool)
        for bx in cfg.get("keep", []):
            keepm[bx[1]:bx[3], bx[0]:bx[2]] = True
        for o in out:
            if not o:
                continue
            l, t, r, b_ = o["core"]
            R = np.zeros((160, 160), bool)
            R[max(t - up, y0):min(b_ + 1 + dn, y1), max(l - lx, x0):min(r + 1 + lx, x1)] = True
            core = (white | iris) & R
            m = core | (R & (dark | ~com | iris | white))
            for bx in cfg.get("drop_eye", []):
                m[bx[1]:bx[3], bx[0]:bx[2]] = False
            o["mask"] = m & inbox & ~keepm
        return out
    bc.eye_masks = em


# ── 코·입 보호(face r1 nose) ─────────────────────────────────────────────
# 작은 코 선은 160칸에서 1~3칸 조각이 되어 눈 자동 정리(EYE_FRAG·EYE_NOISE, 눈 상자+2 안)나 눈 다시 찍기(8×8 블록)에 잡티로 지워진다.
# 매니페스트 anchors(eye_box·mouth_box)로 코·입 자리를 잡고, 그 안에서 출발점 그림의 코·입 표시(피부보다 어두운 작은 덩어리)가
# 바뀐 칸만 출발점 값으로 되돌린다. 눈(흰자 둘레, 큰 선·홍채 덩어리)은 건드리지 않는다.
NOSE_PAD_X = 7          # 입 상자 좌우로 넓힌 폭(3/4 측면 코는 입 상자 x 언저리에 있음)
NOSE_MAX = 24           # 코·입 표시 덩어리 최대 칸 수(이보다 크면 눈·외곽선·머리)
FEAT_DL = 12            # 피부보다 이만큼(L) 어두우면 표시(선·그늘) — 지움·옅어짐 판정
MARK_DL = 40            # 코·입 덩어리를 묶는 선색 문턱(볼 그늘 띠와 이어져 덩어리가 커지는 것 방지)
GAP_DL = 60             # 긴 선 끊김 되돌림은 이만큼 어두운 선색만


def nose_zone(e):
    """160² 코·입 자리: 눈 상자 아래 1/3 ~ 입 상자 위, 입 상자 x±NOSE_PAD_X + 입 상자.
    입 상자가 눈 상자와 겹치는 인물(마스코트형 작은 캐릭터)은 눈 상자 아래 2/3 ~ 입 상자 아래."""
    ex, ey, ew, eh = e["anchors"]["eye_box"]
    mx, my, mw, mh = e["anchors"]["mouth_box"]
    z = np.zeros((160, 160), bool)
    y0 = ey + eh // 3
    if my < ey + eh:                           # 입 상자가 얼굴 아래 반을 다 덮는 인물: 입 상자 오른쪽 반 + 둘레만(왼쪽 볼·머리 끝 제외)
        y0 = ey + 2 * eh // 3
        z[y0:my + mh, mx + mw // 2 - 8:min(mx + mw + NOSE_PAD_X, 160)] = True
        return z
    z[y0:max(my, y0), max(mx - NOSE_PAD_X, 0):min(mx + mw + NOSE_PAD_X, 160)] = True
    z[max(my, y0):my + mh, mx:mx + mw] = True
    return z


def _lum(a):
    a = a[..., :3].astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def eye_whites(imgs):
    """흰자(밝고 채도 낮음) 칸을 둘레 2칸 넓힌 마스크 — 여러 그림(뜬 눈 그림)의 합집합. 감은 칸은 뜬 눈 그림의 흰자로 눈 자리를 잡는다."""
    from scipy import ndimage
    w = np.zeros((160, 160), bool)
    for img in imgs:
        a = img[..., :3].astype(np.float64)
        sat = (a.max(-1) - a.min(-1)) / np.maximum(a.max(-1), 1)
        w |= (img[..., 3] > 0) & (_lum(img) >= 190) & (sat < 0.2)
    return ndimage.binary_dilation(w, np.ones((5, 5), bool))


def nose_marks(img, e, zone=None, white=None, after=None, hair_hexes=None):
    """img(160² 보이는 그림)의 코·입 표시 칸: 자리 안, 피부보다 FEAT_DL 어두운 칸 덩어리(8이웃) 중
    NOSE_MAX 칸 이하이고 흰자 둘레(white, 없으면 img 의 흰자)에 닿지 않는 것.
    after(보정 뒤 그림)를 주면, 큰 덩어리(외곽선·머리와 이어진 긴 코 선)에서 보정 뒤 밝아져 선이 끊긴 칸
    (보정 뒤 8이웃에 표시 칸 2개 이상)도 더한다 — 선색(GAP_DL), 흰자 둘레 4칸 밖, 실루엣 3칸 안, 눈 상자 중간 아래, 머리색 아님만."""
    from scipy import ndimage
    zone = nose_zone(e) if zone is None else zone
    opq = img[..., 3] > 0
    L = _lum(img)
    zs = zone & opq
    if not zs.any():
        return np.zeros_like(zone)
    vals, cnt = np.unique(img[zs][:, :3], axis=0, return_counts=True)
    skinL = _lum(vals[cnt.argmax()][None])[0]
    feat = opq & (L < skinL - MARK_DL)
    white = eye_whites([img]) if white is None else white
    inner = ndimage.binary_erosion(opq, np.ones((7, 7), bool))            # 실루엣 3칸 안(외곽선·머리 끝 제외)
    hair = np.zeros_like(zone)
    for h in hair_hexes or []:
        hv = np.array([int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.float64)
        hair |= np.abs(img[..., :3].astype(np.float64) - hv).max(-1) < 30
    lab_, n = ndimage.label(feat, np.ones((3, 3), bool))
    out = np.zeros_like(zone)
    for i, sl in enumerate(ndimage.find_objects(lab_), 1):
        c = lab_[sl] == i
        if c.sum() > NOSE_MAX:
            continue
        m = np.zeros_like(zone)
        m[sl] = c
        if not (m & zone).any() or (m & white).any():
            continue
        out |= m
    if after is not None:
        La = _lum(after)
        fa = (after[..., 3] > 0) & (La < skinL - FEAT_DL)
        nb = ndimage.convolve(fa.astype(int), np.ones((3, 3), int), mode="constant") - fa
        gap = feat & ~fa & (nb >= 2) & (L < skinL - GAP_DL)
        far = ~ndimage.binary_dilation(white, np.ones((5, 5), bool))          # 흰자 둘레 4칸 밖(눈꺼풀 선 제외)
        ex, ey, ew, eh = e["anchors"]["eye_box"]
        low = np.zeros_like(zone)
        low[ey + eh // 2:] = True
        out |= gap & far & low & ~hair
    return out & zone & inner


def layer_of(key, e, view):
    """(파일, x 오프셋). view = base_N(베이스 띠 칸 N) · 표정 이름 · {표정}_blink2 · extra_files 이름."""
    if view.startswith("base_"):
        return e["base"]["file"], 160 * int(view[5:])
    if view.endswith("_blink2"):
        f = e["blink"]["per_expr"][view[:-7]]
        return (f if isinstance(f, str) else f["closed"]), 0
    if view in e["expressions"]:
        return e["expressions"][view], 0
    for n, x in (e.get("extra_files") or {}).items():
        if n.replace(f"por_{key}_", "") == view:
            return x["file"], 0
    raise KeyError(view)


def nose_lost(key, e, sv, nv, base_mk, zone):
    """그림마다 base_0 코 표시 칸이 지워졌거나(피부 밝기로) 옅어진(L+12 이상) 칸 수 {그림: (지움, 옅어짐)} — 0 인 그림은 뺀다."""
    zs = zone & (sv["base_0"][..., 3] > 0)
    if not zs.any() or not base_mk.any():
        return {}
    vals, cnt = np.unique(sv["base_0"][zs][:, :3], axis=0, return_counts=True)
    sk = _lum(vals[cnt.argmax()][None])[0]
    out = {}
    for n in sv:
        if n not in nv:
            continue
        Ls, Ln = _lum(sv[n]), _lum(nv[n])
        gone = int((base_mk & (Ln >= sk - FEAT_DL) & (Ls < sk - FEAT_DL)).sum())
        light = int((base_mk & (Ln - Ls > FEAT_DL)).sum())
        if gone or light:
            out[n] = (gone, light)
    return out


def nose_guard_restore(key, e, start, imgs):
    """imgs(파일→그림, 제자리 수정)에서 출발점(start) 그림의 코·입 표시 칸이 바뀐 곳을 출발점 값으로 되돌린다.
    보이는 그림(views)마다 표시를 찾고, 그 칸을 가진 덮개(layer_of)를 되돌린다(알파 포함). → ({파일: 칸 수}, 자리 마스크)"""
    zone = nose_zone(e)
    sv = views(key, start, e)
    nv0 = views(key, imgs, e)
    from scipy import ndimage
    try:
        import face_ref
        sp = face_ref.spec_of(key)
        hh = list(sp.get("hair_colors") or []) + ([sp["hair_hex"]] if sp.get("hair_hex") else [])
    except Exception:  # noqa: BLE001
        hh = []
    mx, my, mw, mh = e["anchors"]["mouth_box"]
    mbox = np.zeros((160, 160), bool)
    mbox[my:my + mh, mx:mx + mw] = True
    w0 = eye_whites([sv["base_0"], nv0["base_0"]])
    base_mk = nose_marks(sv["base_0"], e, zone, w0, nv0["base_0"], hh)
    near_base = ndimage.binary_dilation(base_mk, np.ones((5, 5), bool)) | mbox   # base_0 밖 그림: base_0 코 둘레 2칸 또는 입 상자 안만(눈 안쪽 끝 조각 제외)
    nose_set = ndimage.binary_dilation(base_mk, np.ones((3, 3), bool)) & zone & ~w0   # 코 칸 + 둘레 1칸(보정이 코 옆에 덧칠한 칸까지)
    lost = nose_lost(key, e, sv, nv0, base_mk, zone)
    if not lost:                                           # 코가 지워지거나 옅어진 그림이 없으면 그대로(원화대로 덧그리기만 한 인물 포함)
        return {}, zone
    rest = {}
    for n in sorted(sv, key=lambda v: (v != "base_0", v.endswith("_blink2"))):   # base_0 → 띠 칸·표정 → 감은 칸
        par = [n]                                          # 흰자를 볼 뜬 눈 그림: 자기 + base_0 + (감은 칸이면) 그 표정
        if n.endswith("_blink2"):
            par.append(n[:-7])
        par.append("base_0")
        white = eye_whites([v[p] for p in par for v in (sv, nv0) if p in v])
        f, ox = layer_of(key, e, n)
        if f not in imgs or f not in start:
            continue
        nv = views(key, imgs, e)[n]
        diff = (sv[n] != nv).any(-1)
        mk = nose_marks(sv[n], e, zone, white, nv, hh) & diff
        if n != "base_0":
            mk &= near_base
        mk |= nose_set & diff                              # 코 칸(+둘레 1칸)은 모든 그림에서 출발점과 같게(감은 칸에서 코가 사라지거나 덧칠이 섞이지 않게)
        if n != "base_0":                                  # 덮개가 가진 칸만(전·후 어느 쪽이든 그 덮개에 칸이 있음)
            own = (start[f][:, ox:ox + 160, 3] > 0) | (imgs[f][:, ox:ox + 160, 3] > 0)
            mk &= own
        if not mk.any():
            continue
        A = imgs[f][:, ox:ox + 160]
        A[mk] = start[f][:, ox:ox + 160][mk]
        rest[f] = rest.get(f, 0) + int(mk.sum())
    return rest, zone
