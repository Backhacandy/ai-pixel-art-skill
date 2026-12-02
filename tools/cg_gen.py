"""CG 원화 생성(codex CLI image_generation) — 이벤트 CG 1536×1024 원화.

  python cg_gen.py example_meeting --n 4                          # 후보 4장(참조 = 등장인물 확정 기준 원화)
  python cg_gen.py example_meeting --edit FILE --fix "..."        # 고른 1장 수정 편집(최대 2회, 체인 금지 — 항상 고른 원본 1장)
  python cg_gen.py example_meeting --show                         # 조립된 프롬프트만 출력

- 프롬프트: prompts/cg/cg_{key}.json {scene, light, bg, common?, refs?, ref_note?, framing_extra?}
  + prompts/cg/{common|cg_common.txt} 의 {SCENE}·{LIGHT}·{BG} 자리.
- 참조 그림(-i): cg_{key}.json 의 refs(설정 art_src 기준 상대 경로) 또는 설정 cg.refs[key]. 설명 문장: ref_note 또는 설정 cg.ref_notes[key].
- 원화는 설정 art_src/cg/ 에 cg_{key}__v{nn}.png 로 저장(git 밖 권장).
- 프롬프트 전문은 prompts/cg/cg_generation_log.jsonl 에 1줄씩(사용자 정보 없음). 실존 작가·작품 이름 금지.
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
PROMPTS = C.PROMPTS / "cg"
LOG = PROMPTS / "cg_generation_log.jsonl"
ART = C.ART
OUT = ART / "cg"
GEN = Path(C.CFG["codex_images"]).expanduser()
CODEX = C.codex_cmd()


def scene(key: str) -> dict:
    f = PROMPTS / f"cg_{key}.json"
    if not f.exists():
        sys.exit(f"[오류] CG 장면 파일이 없다: {f} — KEY 는 'cg_' 를 뺀 이름(예: example_meeting)")
    return json.loads(f.read_text(encoding="utf-8"))


def refs_of(key: str) -> list[Path]:
    """참조 그림 = 등장인물 확정 기준 원화(포트레이트 info.json source.base 와 같은 파일)."""
    r = scene(key).get("refs") or C.CFG["cg"]["refs"].get(key, [])
    return [C.path(p, ART) for p in r]


WRAP = ("Use your image generation tool to produce exactly one image in landscape format, 1536x1024. "
        "Do not run shell commands, do not write files, do not ask questions. After the image is generated, reply only 'done'.\n\n")
BANNED = re.compile(r"\b(ghibli|kyoto animation|makoto shinkai|toriyama|clamp|pixiv|artstation|genshin|fate/|nikke)\b", re.I)


def build(key: str) -> str:
    sc = scene(key)
    common = (PROMPTS / sc.get("common", "cg_common.txt")).read_text(encoding="utf-8").strip()
    p = common.replace("{SCENE}", sc["scene"].strip()).replace("{LIGHT}", sc["light"]).replace("{BG}", sc["bg"])
    note = sc.get("ref_note") or C.CFG["cg"]["ref_notes"].get(key, "")
    p = (note + "\n" + p) if note else p
    if sc.get("framing_extra"):                     # 1차 후보가 구도 수치를 무시했을 때 덧붙이는 구도 보강
        p += "\n" + sc["framing_extra"].strip()
    if BANNED.search(p):
        sys.exit(f"프롬프트에 실존 작가·작품 이름: {BANNED.search(p).group(0)}")
    return p


def next_name(stem: str) -> Path:
    n = 1
    while (OUT / f"{stem}__v{n:02d}.png").exists():
        n += 1
    return OUT / f"{stem}__v{n:02d}.png"


def run_one(key: str, label: str, prompt: str, images: list[Path], retries=1) -> Path | None:
    OUT.mkdir(parents=True, exist_ok=True)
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
        if src:
            dst = next_name(f"cg_{key}" if label.startswith("c") else f"cg_{key}__{label}")
            shutil.copy2(src, dst)
            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "key": f"cg_{key}", "label": label, "file": dst.name,
                   "inputs": [i.name for i in images], "sec": round(time.time() - t0, 1), "prompt": prompt}
            PROMPTS.mkdir(exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[ok] {dst.name} {rec['sec']}s", flush=True)
            return dst
        print(f"[fail {attempt}] {key} {label}: rc={p.returncode}\n{out[-600:]}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key", help="prompts/cg/cg_{key}.json 의 key")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--edit", type=Path, help="고른 후보 1장(수정 편집 입력)")
    ap.add_argument("--fix", help="수정 편집 지시(영어)")
    ap.add_argument("--label", default="fix")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    pr = build(a.key)
    REFS = {a.key: refs_of(a.key)}
    if a.show:
        print(pr)
        return
    if a.edit:
        if not a.fix:
            sys.exit("--fix 필요")
        txt = ("The first attached image is the scene to edit. Keep everything the same (composition, camera, characters, "
               "clothes, colors, lighting, background, art style) except this change: " + a.fix.strip() +
               "\nThe other attached images are the character design references.\n\nOriginal scene description for context:\n" + pr)
        jobs = [(a.key, f"{a.label}{i}", txt, [a.edit] + REFS[a.key]) for i in range(a.n)]
    else:
        jobs = [(a.key, f"c{i}", pr, REFS[a.key]) for i in range(a.n)]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: run_one(*j), jobs))
    print("생성:", sum(r is not None for r in res), "/", len(res))


if __name__ == "__main__":
    C.cli_main(main)
