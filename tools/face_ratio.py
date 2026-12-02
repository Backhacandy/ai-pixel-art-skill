"""얼굴 비율: 원화와 픽셀 결과의 얼굴 비율을 같은 방법으로 잰다(남자 비율·얼굴 길이 고정 확인 — 원화 대비 ±2%).
  잰 것(160² 칸 좌표, 모두 base_0):
    W      얼굴 폭 = 볼 높이(랜드마크 face_l.y)에서 얼굴 가운데부터 좌우로 피부가 끊기는 곳까지(안쪽 폭)
    EY     눈 높이선 = 두 눈 덩어리(흰자+홍채) 가운데 y
    CH     턱 = 턱 x(랜드마크 chin.x)±1 열에서 입 상자 아래로 내려가며 처음 만나는 어두운 선(L<45) — 없으면 피부 끝
    TOP    머리 꼭대기 = 얼굴 가운데 열의 첫 불투명 행
    EH/EW  눈 덩어리 높이·폭(두 눈 평균, face_check.eye_cores)
  비율: lower = (CH-EY)/W(눈→턱 / 얼굴 폭), head = (CH-TOP)/W, eye = EH/(CH-TOP)(눈 높이 / 머리 높이), eyeW = EW/W
  원화 쪽: face_ref.ref160(정렬 160², 블록 평균)에 같은 규칙. 랜드마크로 잰 값(lm_*)도 함께 — 균일 배율이므로 원화 비율 그대로다.
  python face_ratio.py [--stage face|line|orig|prev:<판>] [KEY…] → <preview>/{FACE_OUT}/ratio_{stage}.json
  (KEY 를 주면 그 파일의 해당 인물 항목만 갱신)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import face_check as fc  # noqa: E402
import face_ref  # noqa: E402
from face_common import KEYS, OUT  # noqa: E402

OUT2 = OUT


def lm160(key):
    M, sp = face_ref.affine(key, 8)
    lm = dict(sp["landmarks"])
    lm["eye_mid"] = [(lm["eye_l"][0] + lm["eye_r"][0]) / 2, (lm["eye_l"][1] + lm["eye_r"][1]) / 2]
    f = lambda p: [round((M[0, 0] * p[0] + M[0, 2] + 0.5) / 8 - 0.5, 2), round((M[1, 1] * p[1] + M[1, 2] + 0.5) / 8 - 0.5, 2)]
    return {k: f(v) for k, v in lm.items()}, float(M[0, 0] / 8), sp


def skin_mask(img, skinlab):
    lb = fc.lab_img(img)
    ds = np.linalg.norm(lb - skinlab, axis=-1)
    return (ds < 18) & (lb[..., 0] > 50) & (img[..., 3] > 0), lb


def measure(img, C, L, mbox=None):
    sk, lb = skin_mask(img, C.skinlab)
    dark = (lb[..., 0] < 45) & (img[..., 3] > 0)
    r = {}
    cores = fc.eye_cores(img, lb, C.box, C.skinlab, C.hairlab)
    cs = [c for c in cores if c]
    if cs:
        ys = [(c["bbox"][1] + c["bbox"][3]) / 2 for c in cs]
        r["EY"] = round(float(np.mean(ys)), 2)
        r["EH"] = round(float(np.mean([c["h"] for c in cs])), 2)
        r["EW"] = round(float(np.mean([c["w"] for c in cs])), 2)
        r["eye_bbox"] = [c["bbox"] for c in cs]
    else:
        r["EY"] = L["eye_mid"][1]
    # 얼굴 폭: 볼 높이 행, 얼굴 가운데(face_l~face_r 중점)에서 좌우로
    yc = int(round(L["face_l"][1]))
    xc = int(round((L["face_l"][0] + L["face_r"][0]) / 2))
    ws = []
    for y in (yc - 1, yc, yc + 1):
        if not sk[y, xc]:
            cand = [x for x in range(xc - 6, xc + 7) if sk[y, x]]
            if not cand:
                continue
            x_ = min(cand, key=lambda x: abs(x - xc))
        else:
            x_ = xc
        l_ = x_
        while l_ - 1 >= 0 and (sk[y, l_ - 1] or (not dark[y, l_ - 1] and img[y, l_ - 1, 3] > 0 and sk[y, max(l_ - 3, 0):l_ - 1].any())):
            l_ -= 1
        r_ = x_
        while r_ + 1 < 160 and (sk[y, r_ + 1] or (not dark[y, r_ + 1] and img[y, r_ + 1, 3] > 0 and sk[y, r_ + 2:min(r_ + 4, 160)].any())):
            r_ += 1
        ws.append(r_ - l_ + 1)
    r["W"] = float(np.median(ws)) if ws else None
    # 턱
    cx = int(round(L["chin"][0]))
    y_start = int(mbox[3]) if mbox else int(round(L["mouth"][1])) + 3
    chs = []
    for x in (cx - 1, cx, cx + 1):
        y = y_start
        while y < 159 and not dark[y, x] and img[y, x, 3] > 0:
            y += 1
        chs.append(y)
    r["CH"] = float(np.median(chs))
    col = img[:, xc - 2:xc + 3, 3].max(1) > 0
    r["TOP"] = int(np.argmax(col)) if col.any() else None
    W, EY, CH, TOP = r["W"], r["EY"], r["CH"], r["TOP"]
    if W:
        r["lower"] = round((CH - EY) / W, 3)
        r["head"] = round((CH - TOP) / W, 3) if TOP is not None else None
        if "EH" in r:
            r["eye"] = round(r["EH"] / (CH - TOP), 3)
            r["eyeW"] = round(r["EW"] / W, 3)
    return r


def run(key, stage):
    C = fc.Ctx(key, stage)
    L, s, sp = lm160(key)
    mx, my, mw, mh = C.e["anchors"]["mouth_box"]
    pix = measure(C.v["base_0"], C, L, (mx, my, mx + mw, my + mh))
    src = measure(face_ref.ref160(key, "base"), C, L, (mx, my, mx + mw, my + mh))
    lmW = abs(L["face_r"][0] - L["face_l"][0])
    lmr = {"W": round(lmW, 2), "EY": L["eye_mid"][1], "CH": L["chin"][1], "lower": round((L["chin"][1] - L["eye_mid"][1]) / lmW, 3)}
    M_, _ = face_ref.affine(key, 8)
    return {"age": sp.get("age"), "scale": round(s, 4), "sx_sy": [round(float(M_[0, 0]) / 8, 5), round(float(M_[1, 1]) / 8, 5)], "lm": lmr, "src": src, "pix": pix,
            "d_lower": round(pix["lower"] - src["lower"], 3) if pix.get("lower") and src.get("lower") else None}


def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        return print(__doc__)
    stage = "face"
    if "--stage" in a:
        i = a.index("--stage")
        stage = a[i + 1]
        del a[i:i + 2]
    keys = a or KEYS
    import aipx_config as AC
    for k in keys:                                       # 없는 키면 폴더를 만들기 전에 끝낸다
        AC.manifest_entry(k)
    OUT2.mkdir(parents=True, exist_ok=True)
    res = {}
    for k in keys:
        res[k] = run(k, stage)
        p, s_ = res[k]["pix"], res[k]["src"]
        print(f"{k:24s} {res[k]['age']:8s} W {s_.get('W')}/{p.get('W')}  CH-EY {s_['CH']-s_['EY']:.1f}/{p['CH']-p['EY']:.1f}  "
              f"lower {s_.get('lower')}/{p.get('lower')} lm {res[k]['lm']['lower']}  head {s_.get('head')}/{p.get('head')}  "
              f"EH {s_.get('EH')}/{p.get('EH')} EW {s_.get('EW')}/{p.get('EW')} eye {s_.get('eye')}/{p.get('eye')}")
    jp = OUT2 / f"ratio_{stage}.json"                  # KEY 를 주면 기존 파일에 그 인물 항목만 덮어쓴다
    old = json.loads(jp.read_text(encoding="utf-8")) if a and jp.exists() else {}
    jp.write_text(json.dumps({**old, **res}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"→ {jp}")


if __name__ == "__main__":
    from aipx_config import cli_main
    cli_main(main)
