"""codex CLI(ChatGPT 로그인, image_generation)로 원화 1장씩 생성·편집.

  python gen_codex.py ref   example_hero --n 3                       # 기준 그림 후보(공통 스타일 + 인물)
  python gen_codex.py edit  example_hero smirk soft ... --ref FILE   # 기준 그림을 -i 로 넣어 표정·깜빡임·입 편집
  python gen_codex.py ref   example_hero --n 2 --design FILE         # 이전 기준 그림을 디자인 참고(-i)로 넣고 새 구도·조명으로 다시 그림
  python gen_codex.py ref   example_hero --n 3 --bg auto             # 인물 색 중 회색 배경(#9AA0A6)과 ΔE<20 → 크로마 배경
  python gen_codex.py check                                          # 얼굴 묶음 배정·묶음별 미소녀 문구 검사만(생성 없음)
  python gen_codex.py reillust example_hero --n 4 --bg chroma        # 원화 다시 짜기: style.txt + prompts/reillust_{key}.txt(얼굴 문단 포함)
                                                                     #   → art_src/{key}/{key}__reillust__vNN.png (기존 ref 번호와 따로)

- 원화는 설정 art_src/{key}/ 에 저장(git 밖 권장). 이름: {key}__ref__v{nn}.png / {key}__expr__{e}__v{nn}.png
- 쓴 프롬프트 전문은 prompts/generation_log.jsonl 에 1줄씩 남긴다(사용자 정보 없음).
- 체인 편집 금지: edit 은 항상 확정 기준 그림 1장만 입력으로 넣는다.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aipx_config as C

HERE = Path(__file__).resolve().parent
PROMPTS = C.PROMPTS
LOG = PROMPTS / "generation_log.jsonl"
ART = C.ART
GEN = Path(C.CFG["codex_images"]).expanduser()
CODEX = C.codex_cmd()
GRAY = C.CFG["default_bg"]
BG = dict(C.CFG["bg_overrides"])
CHROMA = ("#00FF00", "#FF00FF")
CHROMA_TXT = (" — a pure chroma-key background: perfectly flat, no shading, no gradient, no floor, no shadow on it, "
              "and the background color must not tint or rim-light the character")


def _lab(h: str):
    """sRGB HEX → CIE Lab(D65). gen 단계용 가벼운 변환(skimage 없이)."""
    c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c]
    x = (0.4124 * c[0] + 0.3576 * c[1] + 0.1805 * c[2]) / 0.95047
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    z = (0.0193 * c[0] + 0.1192 * c[1] + 0.9505 * c[2]) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    return (116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z)))


def de(a: str, b: str) -> float:
    return sum((p - q) ** 2 for p, q in zip(_lab(a), _lab(b))) ** 0.5


def subject_file(key: str, reillust: bool = False) -> Path:
    f = PROMPTS / (f"reillust_{key}.txt" if reillust else f"{key}.txt")
    if not f.is_file():
        pre = "reillust_" if reillust else ""
        have = sorted(q.stem[len(pre):] for q in PROMPTS.glob(f"{pre}*.txt")
                      if reillust or (q.stem not in ("edit", "style") and not q.stem.startswith(("reillust_", "edit+"))))
        C.fail(f"인물 프롬프트 파일이 없습니다: {f}. 있는 키: {', '.join(have) or '(없음)'}")
    return f


def pick_bg(key: str, mode: str, reillust: bool = False) -> tuple[str, dict]:
    """인물 프롬프트의 HEX 중 회색 배경과 ΔE<20 인 색이 있거나 mode=chroma 면
    크로마(#00FF00/#FF00FF 중 인물 색과 최소 ΔE 가 큰 쪽). 반환 (배경 HEX, 근거)."""
    hexes = sorted(set(re.findall(r"#[0-9A-Fa-f]{6}", subject_file(key, reillust).read_text(encoding="utf-8"))))
    near = {h: round(de(h, GRAY), 1) for h in hexes if de(h, GRAY) < 20}
    why = {"subject_hex": hexes, "near_gray_de20": near}
    if mode == "gray" or (mode == "auto" and not near):
        return BG.get(key, GRAY), why
    if mode.startswith("#"):
        return mode.upper(), why
    far = {c: round(min([de(h, c) for h in hexes] or [999]), 1) for c in CHROMA}
    why["chroma_min_de"] = far
    return max(far, key=far.get), why

WRAP = ("Use your image generation tool to produce exactly one image, square format (1024x1024 if you can choose). "
        "Do not run shell commands, do not write files, do not ask questions. After the image is generated, reply only 'done'.\n\n")


def build_ref_prompt(key: str, bg: str | None = None, reillust: bool = False) -> str:
    bg = bg or BG.get(key, GRAY)
    style = (PROMPTS / "style.txt").read_text(encoding="utf-8").replace(
        "{BG}", bg + (CHROMA_TXT if bg in CHROMA else ""))
    # reillust: 인물 파일이 얼굴 문단("Face (for this character only, replaces any face rule above)")을 직접 가진다
    style = style.replace("{FACE}", "" if reillust else face_part(key).strip())
    subj = subject_file(key, reillust).read_text(encoding="utf-8")
    out = style.strip() + "\n" + subj.strip()
    bad = moe_words(key, out)
    if bad:
        sys.exit(f"{key}({face_group(key)}) 프롬프트에 미소녀풍 얼굴 문구 {bad} — 빼고 다시")
    return out


# young·heroine 이 아닌 묶음(male·mature·plain)에 미소녀 문구가 섞이면 생성하지 않는다.
MOE_GROUPS = ("young", "heroine")
MOE_WORDS = ("pretty", "cute", "girl", "no wrinkles", "no cheekbone lines", "no nasolabial")
GROUPS = ("heroine", "young", "male", "mature", "plain")      # v2.4: J14 열과 1:1
ROSTER_GLOB = C.PORTRAITS                                      # 설정 portraits_dir/{key}/por_{key}_base.png = 게임 포트레이트 전원


def moe_words(key: str, text: str) -> list[str]:
    if face_group(key) in MOE_GROUPS:
        return []
    low = text.lower()
    return [w for w in MOE_WORDS if w in low]


def roster() -> list[str]:
    return sorted(p.name[4:-9] for p in ROSTER_GLOB.glob("*/por_*_base.png"))


def load_groups() -> dict:
    """v2.4: 묶음 이름이 J14 열과 같고, 게임 포트레이트 전원이 배정돼 있어야 한다. 아니면 생성 거부."""
    g = {k: v for k, v in json.loads((PROMPTS / "face_groups.json").read_text(encoding="utf-8")).items()
         if not k.startswith("_")}
    wrong = {k: v for k, v in g.items() if v not in GROUPS}
    miss = [k for k in roster() if k not in g]
    if wrong or (miss and ROSTER_GLOB.exists()):
        sys.exit(f"face_groups.json 거부 — 모르는 묶음 {wrong}, 빠진 인물 {miss} (묶음: {'/'.join(GROUPS)})")
    return g


def face_group(key: str) -> str:
    """v2.4: 인물별 얼굴 문구 묶음 = J14 열. heroine·young 은 J14 필수, plain 만 참고."""
    g = load_groups()
    if key not in g:
        sys.exit(f"face_groups.json 에 {key} 없음 — {'/'.join(GROUPS)} 중 하나를 먼저 정할 것")
    return g[key]


def face_part(key: str) -> str:
    return (PROMPTS / "face" / f"{face_group(key)}.txt").read_text(encoding="utf-8")


DESIGN = ("The attached image shows this character's established design. Keep the same art style, the same face shape, "
          "the same eyes, the same body build and the same outfit, but draw a NEW image that follows the framing, "
          "hair placement and lighting instructions below exactly (they override the attached image).\n\n")


RESTYLE = ("The attached image shows this character's established design. Keep the character design: the same hairstyle, "
           "hair color, eye color, outfit, accessories and body build. But redraw the character as a NEW image in the new "
           "art style described below ({RESTYLE_FACE}gradient irises with catchlights, thinner clean lines) and follow the "
           "framing and lighting below exactly. Do not copy the attached image's face style or line weight.\n\n")
# r4: 미소녀풍 얼굴 변경(큰 눈·갸름한 턱)은 young 묶음만. 나머지는 선·채색만 새 화풍으로.
RESTYLE_FACE = {"young": "prettier anime face, larger eyes, slimmer jaw, smaller nose and mouth, ",
                "heroine": "a beautiful refined adult face, large anime eyes about one third of the face width, "
                           "keep the adult jaw and the full body build, ",
                "male": "a handsome refined face, keep it clearly masculine, ",
                "mature": "keep the face proportions and age signs, ",
                "plain": "keep the face proportions and impression, "}


def build_edit_prompt(key: str, e: str) -> str:
    ex = C.load_json(PROMPTS / "expressions.json", "표정 문구 파일")
    if f"{e}+{key}" not in ex and e not in ex:
        have = sorted(k for k in ex if "+" not in k and not k.startswith("_"))
        C.fail(f"표정 라벨 {e!r} 이(가) 없습니다 (prompts/expressions.json 또는 prompts/{e}.txt). 있는 라벨: {', '.join(have) or '(없음)'}")
    phrase = ex.get(f"{e}+{key}") or ex[e]
    tpl = PROMPTS / f"edit+{key}.txt"                   # 인물별 편집 틀(예: 앞머리가 눈 위 절반을 덮는 인물)
    return (tpl if tpl.exists() else PROMPTS / "edit.txt").read_text(encoding="utf-8").strip().replace("{EXPR}", phrase)


def next_name(d: Path, stem: str) -> Path:
    n = 1
    while (d / f"{stem}__v{n:02d}.png").exists():
        n += 1
    return d / f"{stem}__v{n:02d}.png"


def run_one(key: str, kind: str, label: str, prompt: str, images: list[Path], retries=1) -> Path | None:
    d = ART / key
    d.mkdir(parents=True, exist_ok=True)
    stem = {"ref": f"{key}__ref", "reillust": f"{key}__reillust"}.get(kind, f"{key}__expr__{label}")
    for attempt in range(retries + 1):
        cmd = [CODEX, "exec"]
        for im in images:
            cmd += ["-i", str(im)]
        cmd += ["--skip-git-repo-check", "-s", "read-only", "-"]
        t0 = time.time()
        p = subprocess.run(cmd, input=WRAP + prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ART))
        out = (p.stdout or "") + (p.stderr or "")
        m = re.search(r"session id:\s*([0-9a-f-]{36})", out)
        src = None
        if m and (GEN / m.group(1)).exists():
            pngs = sorted((GEN / m.group(1)).glob("*.png"), key=lambda q: q.stat().st_mtime)
            src = pngs[-1] if pngs else None
        tok = re.search(r"tokens used\s*\n?\s*([\d,]+)", out)
        if src:
            dst = next_name(d, stem)
            shutil.copy2(src, dst)
            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "key": key, "kind": kind, "label": label,
                   "file": dst.name, "inputs": [i.name for i in images], "sec": round(time.time() - t0, 1),
                   "tokens": tok.group(1) if tok else None, "prompt": prompt}
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[ok] {dst.name} {rec['sec']}s", flush=True)
            return dst
        print(f"[fail {attempt}] {key} {label}: rc={p.returncode}\n{out[-800:]}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["ref", "edit", "check", "reillust"])
    ap.add_argument("key", nargs="?")
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--design", type=Path, help="ref: 디자인 참고 이미지(-i)")
    ap.add_argument("--restyle", type=Path, help="ref: 디자인 참고(-i)는 옷·머리·체격만, 화풍은 style.txt 로 새로")
    ap.add_argument("--bg", default="gray", help="ref 배경: gray | auto(회색과 ΔE<20 인 인물 색이 있으면 크로마) | chroma | #RRGGBB")
    a = ap.parse_args()
    if a.kind == "check":
        return check_all()
    if not a.key:
        C.fail(f"{a.kind} 에는 KEY 가 필요합니다. 사용법: python gen_codex.py {a.kind} KEY …", 2)
    jobs = []
    if a.kind == "reillust":
        bg, why = pick_bg(a.key, a.bg, reillust=True)
        print(f"[bg] {a.key}: {bg} {why}", flush=True)
        pr = build_ref_prompt(a.key, bg, reillust=True)
        jobs = [(a.key, "reillust", f"n{i}", pr, []) for i in range(a.n)]
    elif a.kind == "ref":
        bg, why = pick_bg(a.key, a.bg)
        print(f"[bg] {a.key}: {bg} {why}", flush=True)
        pr = build_ref_prompt(a.key, bg)
        if a.restyle:
            rs = RESTYLE.replace("{RESTYLE_FACE}", RESTYLE_FACE[face_group(a.key)])
            jobs = [(a.key, "ref", f"r{i}", rs + pr, [a.restyle]) for i in range(a.n)]
        elif a.design:
            jobs = [(a.key, "ref", f"d{i}", DESIGN + pr, [a.design]) for i in range(a.n)]
        else:
            jobs = [(a.key, "ref", f"c{i}", pr, []) for i in range(a.n)]
    else:
        if not a.ref:
            C.fail("edit 에는 --ref 기준 그림이 필요합니다. 사용법: python gen_codex.py edit KEY LABEL… --ref <기준 그림.png>", 2)
        if not a.ref.is_file():
            C.fail(f"--ref 기준 그림 파일이 없습니다: {a.ref}")
        if not a.labels:
            C.fail("edit 에는 표정 LABEL 이 하나 이상 필요합니다. 사용법: python gen_codex.py edit KEY LABEL… --ref <기준 그림.png>", 2)
        jobs = [(a.key, "edit", e, (PROMPTS / f"{e}.txt").read_text(encoding="utf-8").strip()
                 if (PROMPTS / f"{e}.txt").exists() else build_edit_prompt(a.key, e), [a.ref]) for e in a.labels]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: run_one(*j), jobs))
    print("생성:", sum(r is not None for r in res), "/", len(res))


def check_all():
    """묶음 배정과, 원화 프롬프트(prompts/{key}.txt)가 있는 인물의 실제 조립 결과에 미소녀 문구가 새는지."""
    g = load_groups()
    by = {gr: sorted(k for k, v in g.items() if v == gr) for gr in GROUPS}
    print(f"[check] 배정 {len(g)}명 / 게임 포트레이트 {len(roster())}명")
    for gr in GROUPS:
        print(f"  {gr:8s} {len(by[gr]):2d}  {' '.join(by[gr])}")
    for k in sorted(g):
        if not (PROMPTS / f"{k}.txt").exists():
            continue
        out = build_ref_prompt(k) + RESTYLE.replace("{RESTYLE_FACE}", RESTYLE_FACE[g[k]])
        print(f"  [prompt] {k:12s} {g[k]:8s} 미소녀 문구 {moe_words(k, out) or '없음'}")
    print("[check] 통과")


if __name__ == "__main__":
    C.cli_main(main)
