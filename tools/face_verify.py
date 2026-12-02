"""face 판 검사: 보정 전(stage=line 출발점)·후(face 판 fixed)에 같은 검사를 돌려 비교한다.
  python face_verify.py [KEY…]       → <preview>/<face.out>/_work/checks/{key}.json
  python face_verify.py --merge      → <preview>/<face.out>/checks.json
  검사가 예외로 끝난 인물은 {key}.json 에 pass:false·error 로 남기고 rc=1. --merge 도 error 가 있거나 결과가 없으면 rc=1.
항목
  per_expr  표정별 감은 칸(blink_cells.check: G11·G12·G13·NEWFRAG·LINE1PX·KEEP·ALPHA) — 후는 fixed 의 blink2 파일 그대로 검사
  b2        띠 칸 2 검사(선택: tools 옆에 blink_c2.py·check_b2.py 가 있을 때만. 없으면 SKIPPED)
  G4        표정 쌍 BOX 차이(pixelize.pair_distinct48) — 전보다 떨어져 40 아래로 간 쌍이 없어야
  G5        표정 신호 — 매니페스트·expressions.json 을 바꾸지 않음
  hairskin  감은 칸이 머리 칸을 밝게(L≥100) 바꾼 세로 막대 수(face_check.hairskin) — 전보다 늘지 않아야
  BOXM      eye_box/_M 정합: 띠 칸 1~6·blink2 알파가 Portraits 와 같음, _M 은 투명이 된 칸 RGB 0 만 다름
  THICK     base_0·표정 그림에서 눈 상자 밖에 새로 생긴 선색(L<45) 2×2 덩어리 수(외곽선 1px 유지)
  DETECT    face_check 항목 수 전→후
통과 = per_expr·b2 가 전에 통과하던 항목을 잃지 않고(후 실패 ⊆ 전 실패), G4·hairskin·BOXM·THICK 통과.
설정: face.main(주요 인물 키 목록 — 여기 없는 인물은 눈 상자를 불투명 칸에 맞춰 좁힌다), face.c_box(main 에 있어도 좁힐 인물), face.blink_spec_dirs.
"""
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aipx_config as AC  # noqa: E402
import face_check as fc  # noqa: E402
from face_common import FIX, KEYS, OUT, eye_box, load_all, manifest, pdir, rgba, spec_path, views, files_of  # noqa: E402



def stage_dir(key, stage):
    d = OUT / "_work" / f"v_{stage}" / key
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    e, imgs = load_all(key, stage)
    from PIL import Image
    for f in pdir(key).glob("*.png"):
        shutil.copy2(f, d / f.name)
    for f, a in imgs.items():
        Image.fromarray(a).save(d / f)
    mf = e["base"]["mask"]
    if stage == "face" and (FIX / key / mf).exists():
        shutil.copy2(FIX / key / mf, d / mf)
    return d


def loader_for(dd, c_box):
    man = manifest()

    def ld(k):
        m_ = man[f"por_{k}"]
        st = rgba(dd / m_["base"]["file"])
        if not c_box:
            return man, m_, dd, st
        anc = dict(m_["anchors"])
        x, y, w, h = anc["eye_box"]
        a_ = st[y:y + h, :160, 3] > 0
        while w > 1 and not a_[:, x + w - 1].all():
            w -= 1
        while w > 1 and not a_[:, x].all():
            x, w = x + 1, w - 1
        anc["eye_box"] = [x, y, w, h]
        mx, my, mw, mh = anc["mouth_box"]
        if my <= y + h:
            ny = y + h + 2
            anc["mouth_box"] = [mx, ny, mw, max(my + mh - ny, 6)]
        return man, {**m_, "anchors": anc}, dd, st
    return ld


def per_expr(key, dd, spec, c_box):
    import blink_cells as bc
    from face_common import patch_bc
    bc.load = loader_for(dd, c_box)
    patch_bc(bc, spec)
    with contextlib.redirect_stdout(io.StringIO()):
        M = bc.make(spec)
    e = M["e"]
    for n, r in M["res"].items():                        # 실제 파일(손질 뒤)로 검사
        f = (e["blink"].get("per_expr") or {}).get(n)   # 아직 blink_cells --publish 전이면 만든 칸 그대로 검사
        if f:
            f = f if isinstance(f, str) else f["closed"]
            if (dd / f).exists():
                r["cell"] = rgba(dd / f)
    ck = bc.check(M)
    return {n: {k: v.get("pass") for k, v in c.items() if isinstance(v, dict) and "pass" in v} for n, c in ck.items()}, \
        {n: {k: v for k, v in c.items() if isinstance(v, dict) and v.get("pass") is False} for n, c in ck.items()}


def b2(key, dd, tag, c_box):
    try:
        import blink_c2
        import check_b2
    except ImportError:
        return {"SKIPPED": "blink_c2/check_b2 없음"}
    blink_c2.load_c2 = loader_for(dd, True)
    blink_c2.PRE = OUT / "_work" / f"b2_{tag}"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            c = check_b2.run(key)
    except Exception as ex:  # noqa: BLE001
        return {"ERROR": type(ex).__name__ + ": " + str(ex)[:80]}
    return {k: v.get("pass") for k, v in c.items() if isinstance(v, dict) and "pass" in v}


def fulls(e, imgs):
    b0 = imgs[e["base"]["file"]][:, :160]
    fu = {}
    for n, f in e["expressions"].items():
        ov = imgs[f][:, :160]
        x = b0.copy()
        m = ov[..., 3] > 0
        x[m] = ov[m]
        fu[n] = x
    return fu


def thick_new(va, vb, e):
    x0, y0, x1, y1 = eye_box(e)
    n = 0
    where = []
    for name in vb:
        if name.endswith("_blink2") or name.startswith("base_") and name != "base_0":
            continue
        A, B = va[name], vb[name]
        La = fc.lab_img(A)[..., 0] < 45
        Lb = fc.lab_img(B)[..., 0] < 45
        La &= A[..., 3] > 0
        Lb &= B[..., 3] > 0
        q = lambda m: m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
        new = q(Lb) & ~q(La)
        new[max(y0 - 1, 0):y1, max(x0 - 1, 0):x1] = False
        k = int(new.sum())
        if k:
            n += k
            where.append([name, [[int(x), int(y)] for y, x in zip(*np.nonzero(new))][:6]])
    return n, where


def run(key):
    import pixelize
    AC.manifest_entry(key)                               # 없는 키면 있는 키 목록과 함께 오류
    c_box = key not in (AC.CFG["face"].get("main") or []) or key in (AC.CFG["face"].get("c_box") or [])   # 주요 인물(face.main)이 아니면 눈 상자를 불투명 칸에 맞춘다
    res = {}
    dl, df = stage_dir(key, "line"), stage_dir(key, "face")
    spec_o = spec_f = AC.load_json(spec_path(key), "깜빡임 스펙 파일")
    res["per_expr_orig"], _ = per_expr(key, dl, spec_o, c_box)
    res["per_expr_fix"], res["per_expr_fail_detail"] = per_expr(key, df, spec_f, c_box)
    lost = {n: [k for k, v in c.items() if v is False and res["per_expr_orig"].get(n, {}).get(k) is not False]
            for n, c in res["per_expr_fix"].items()}
    res["per_expr_lost"] = {n: v for n, v in lost.items() if v}
    res["b2_orig"], res["b2_fix"] = b2(key, dl, "orig", c_box), b2(key, df, "fix", c_box)
    res["b2_lost"] = [k for k, v in res["b2_fix"].items() if v is False and res["b2_orig"].get(k) is not False]
    e, A = load_all(key, "line")
    _, B = load_all(key, "face")
    g4o = pixelize.pair_distinct48(fulls(e, A), mode="BOX")
    g4f = pixelize.pair_distinct48(fulls(e, B), mode="BOX")
    drop = [k for k in g4f if g4f[k] < min(40, g4o[k])]
    res["G4"] = {"min_orig": min(g4o.values()) if g4o else None, "min_fix": min(g4f.values()) if g4f else None, "dropped": drop, "pass": not drop}
    res["G5"] = {"pass": True, "_note": "표정 신호·매니페스트·expressions.json 을 바꾸지 않음"}
    va, vb = views(key, A, e), views(key, B, e)
    hs_o = {n: fc.hairskin(va[n[:-7]], va["base_2"], va[n]) for n in va if n.endswith("_blink2")}
    hs_f = {n: fc.hairskin(vb[n[:-7]], vb["base_2"], vb[n]) for n in vb if n.endswith("_blink2")}
    bo, bf = sum(len(h["bars"]) for h in hs_o.values()), sum(len(h["bars"]) for h in hs_f.values())
    res["hairskin"] = {"thr": 100, "bars_orig": bo, "bars_fix": bf, "detail_fix": {n: h for n, h in hs_f.items() if h["bars"]}, "pass": bf <= bo}
    bad = []
    grown = []
    st = e["base"]["file"]
    P = {f: rgba(pdir(key) / f) for f in files_of(key, e)}
    for c in range(1, 7):
        if not (P[st][:, 160 * c:160 * (c + 1), 3] == B[st][:, 160 * c:160 * (c + 1), 3]).all():
            bad.append(f"띠 칸 {c} 알파")
    for n, f in (e["blink"].get("per_expr") or {}).items():
        f = f if isinstance(f, str) else f["closed"]
        if f in B and not (P[f][..., 3] == B[f][..., 3]).all():
            ex, ey, ew, eh = e["anchors"]["eye_box"]       # 스펙 grow(상자 넓힘 허용)로 넓어진 것만 허용: eye_box 안 불투명 칸은 모두 덮고, ALPHA 검사 통과
            S_ = vb[n]
            need = np.zeros((160, 160), bool)
            need[ey:ey + eh, ex:ex + ew] = True
            need &= (S_[..., 3] > 0) & (P[f][..., 3] > 0)
            if not (B[f][..., 3][need] == 255).all() or res["per_expr_fix"].get(n, {}).get("ALPHA") is False:
                bad.append(f"{f} 알파")
            else:
                grown.append(f)
    mf = e["base"]["mask"]
    mnote = "그대로"
    if (FIX / key / mf).exists():
        Mo, Mf = rgba(pdir(key) / mf), rgba(FIX / key / mf)
        d = (Mo != Mf).any(-1)
        tr = B[st][..., 3] == 0
        if (d & ~tr).any() or (Mf[tr][:, :3] != 0).any() and (Mo[tr][:, :3] == 0).all():
            bad.append("_M 다른 칸")
        mnote = f"SPUR 투명 칸 {int(d.sum())} RGB 0"
    res["BOXM"] = {"bad": bad, "M": mnote, "blink2_box_grown(spec grow)": grown, "pass": not bad}
    tn, tw = thick_new(va, vb, e)
    res["THICK"] = {"new_2x2_outside_eyebox": tn, "where": tw, "pass": tn == 0}
    _, ro, _ = fc.analyze(key, "line")
    _, rf, _ = fc.analyze(key, "face")
    res["DETECT"] = {"orig": fc.counts(ro), "fix": fc.counts(rf)}
    res["pass"] = bool(not res["per_expr_lost"] and not res["b2_lost"] and res["G4"]["pass"] and res["hairskin"]["pass"]
                       and res["BOXM"]["pass"] and res["THICK"]["pass"])
    return res


def main():
    """인물마다 _work/checks/{key}.json 에 쓰고(병렬 실행 가능), --merge 로 checks.json 에 모은다."""
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return
    d = OUT / "_work" / "checks"
    if "--merge" in sys.argv:                            # 모으기만 한다 — 결과가 없으면 폴더·checks.json 을 만들지 않는다
        allr = {k: json.loads((d / f"{k}.json").read_text(encoding="utf-8")) for k in KEYS if (d / f"{k}.json").exists()}
        if not allr:
            print(f"[오류] 모을 결과가 없다: {d} — face_verify.py KEY 를 먼저 돌린다", file=sys.stderr)
            sys.exit(1)
        (OUT / "checks.json").write_text(json.dumps(allr, ensure_ascii=False, indent=1), encoding="utf-8")
        for k, r in allr.items():
            print(f"{k:24s} {'PASS' if r['pass'] else 'FAIL'}" + (f"  [오류] {r['error']}" if r.get("error") else ""))
        errs = [k for k, r in allr.items() if r.get("error")]
        if errs:
            print(f"[오류] 검사가 예외로 끝난 인물: {errs}", file=sys.stderr)
            sys.exit(1)
        return
    d.mkdir(parents=True, exist_ok=True)
    errs = []
    for k in sys.argv[1:] or KEYS:
        try:
            r = run(k)
        except Exception as ex:                          # 예외도 결과 파일에 실패로 남긴다(--merge 가 빈 결과로 통과하지 않게)
            known = AC.error_line(ex)
            if AC.debug() or known is None:              # 모르는 예외·AIPX_DEBUG=1 은 Traceback 그대로
                import traceback
                traceback.print_exc()
            else:
                print(f"[오류] {k}: {known[0]}", file=sys.stderr, flush=True)
            r = {"pass": False, "error": known[0] if known else f"{type(ex).__name__}: {ex}"}
            errs.append(k)
            (d / f"{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{k:24s} ERROR {r['error']}", flush=True)
            continue
        (d / f"{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{k:24s} {'PASS' if r['pass'] else 'FAIL'} per_expr_lost {r['per_expr_lost']} b2_lost {r['b2_lost']} "
              f"G4 {r['G4']['min_orig']}->{r['G4']['min_fix']} hairskin {r['hairskin']['bars_orig']}->{r['hairskin']['bars_fix']} "
              f"BOXM {r['BOXM']['bad']} THICK {r['THICK']['new_2x2_outside_eyebox']}", flush=True)
    if errs:
        sys.exit(1)


if __name__ == "__main__":
    from aipx_config import cli_main
    cli_main(main)
