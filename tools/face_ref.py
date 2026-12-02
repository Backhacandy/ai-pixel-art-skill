"""원화 대조: 원화(art_src)를 포트레이트 160² 좌표로 맞춘 비교 그림. pixelize.run_portrait_r1 과 같은 정렬(key_background → fit_frame → portrait_affine).
  ref(key, name, ss) → (ss*160)² RGBA float(0~1). name = "base" 또는 표정 이름(스펙 expressions), "blink_closed" 등.
  python face_ref.py KEY… → <preview>/{FACE_OUT}/_work/ref/{key}_{name}.png (160², 블록 평균)
  인물 spec 위치: 설정 face.spec_paths[key], 없으면 specs/{key}_r1.json"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pixelize as px  # noqa: E402
from face_common import OUT, KEYS  # noqa: E402
import aipx_config as C  # noqa: E402


def spec_of(key):
    sp = C.CFG["face"]["spec_paths"].get(key)
    p = C.find(sp) if sp else C.SPECS / f"{key}_r1.json"
    if not p.is_file():
        have = sorted(set(C.CFG["face"]["spec_paths"]) | {q.name[:-8] for q in C.SPECS.glob("*_r1.json")})
        C.fail(f"{key} 의 인물 스펙 파일이 없습니다: {p} (설정 face.spec_paths 또는 specs/KEY_r1.json). "
               f"있는 키: {', '.join(have) or '(없음)'}")
    return C.load_json(p, "인물 스펙 파일")


@lru_cache(None)
def affine(key, ss):
    sp = spec_of(key)
    tol, pockets = sp.get("bg_tol", 0.11), sp.get("bg_pockets", False)
    src = C.path(sp["src_dir"], C.ART)
    lm = dict(sp["landmarks"])
    lm["eye_mid"] = [(lm["eye_l"][0] + lm["eye_r"][0]) / 2, (lm["eye_l"][1] + lm["eye_r"][1]) / 2]
    b = px.key_background(px.load_rgba(src / sp["base"]), tol, pockets=pockets)
    if sp.get("alpha_from"):
        a = px.key_background(px.load_rgba(src / sp["alpha_from"]), tol, pockets=False)
        b = px.load_rgba(src / sp["base"])
        b[..., 3] = a[..., 3]
    tgt, _, _ = px.fit_frame(np.ascontiguousarray(b[..., 3]), lm, dict(sp["target"]))
    return px.portrait_affine(lm, tgt, ss), sp


def src_name(sp, name):
    if name == "base":
        return sp["base"]
    v = (sp.get("expressions") or {}).get(name)
    if v is None and name.startswith("blink"):
        bl = sp.get("blink") or []
        i = {"blink_half": 0, "blink_closed": 1, "blink_narrow": 2}.get(name, 1)
        v = bl[i] if i < len(bl) else None
    if isinstance(v, dict):
        v = v.get("file")
    return v


@lru_cache(None)
def ref(key, name="base", ss=8):
    cp = OUT / "_work" / "ref8" / f"{key}_{name}_{ss}.png"
    if cp.exists():
        return np.asarray(Image.open(cp).convert("RGBA"), np.float32) / 255.0
    r = _ref(key, name, ss)
    if r is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.clip(r, 0, 1) * 255 + .5).astype(np.uint8)).save(cp)
        r = np.asarray(Image.open(cp).convert("RGBA"), np.float32) / 255.0
    return r


def _ref(key, name="base", ss=8):
    M, sp = affine(key, ss)
    f = src_name(sp, name)
    if not f or not (C.path(sp["src_dir"], C.ART) / f).exists():
        return None
    tol, pockets = sp.get("bg_tol", 0.11), sp.get("bg_pockets", False)
    img = px.key_background(px.load_rgba(C.path(sp["src_dir"], C.ART) / f), tol, pockets=sp.get("edit_bg_pockets", pockets) if name != "base" else pockets)
    return px.warp(img, M, (160 * ss, 160 * ss))


def ref160(key, name="base"):
    r = ref(key, name, 8)
    if r is None:
        return None
    b = r.reshape(160, 8, 160, 8, 4)
    a = b[..., 3].mean((1, 3))
    rgb = (b[..., :3] * b[..., 3:4]).sum((1, 3)) / np.maximum(b[..., 3].sum((1, 3)), 1e-6)[..., None]
    out = np.zeros((160, 160, 4), np.uint8)
    out[..., :3] = np.clip(rgb * 255 + .5, 0, 255)
    out[..., 3] = (a > 0.5) * 255
    return out


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return print(__doc__)
    keys = sys.argv[1:] or KEYS
    for k in keys:                                       # 없는 키면 폴더를 만들기 전에 끝낸다
        spec_of(k)
    d = OUT / "_work" / "ref"
    d.mkdir(parents=True, exist_ok=True)
    for k in keys:
        sp = spec_of(k)
        for n in ["base"] + list(sp.get("expressions") or {}):
            r = ref160(k, n)
            if r is not None:
                Image.fromarray(r).save(d / f"{k}_{n}.png")
        print(k, "ok")


if __name__ == "__main__":
    C.cli_main(main)
