"""배경 원화 생성(codex CLI image_generation) — 패럴럭스 레이어별 원화.

  python bg_gen.py example_street far mid --n 2      # 레이어별 후보 n장(레이어 = prompts/bg/bg_{place}.json 의 layers 키)
  python bg_gen.py example_street mid --show         # 조립된 프롬프트만 출력

- 원화는 설정 art_src/bg/ 에 bg_{place}__{layer}__v{nn}.png 로 저장(git 밖 권장).
- 프롬프트 = prompts/bg/bg_common.txt 의 {LAYER} 자리에 prompts/bg/bg_{place}.json 의 레이어 문구.
- 참조(-i)는 art_src/bg/ 안의 배치 참조 그림(지금 배경을 키운 것)만. 체인 편집 없음.
- 쓴 프롬프트 전문은 prompts/bg/bg_generation_log.jsonl 에 1줄씩(사용자 정보 없음). 실존 작가·작품 이름 금지.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aipx_config as C

HERE = Path(__file__).resolve().parent
PROMPTS = C.PROMPTS / "bg"
LOG = PROMPTS / "bg_generation_log.jsonl"
OUT = C.ART / "bg"
GEN = Path(C.CFG["codex_images"]).expanduser()
CODEX = C.codex_cmd()
WRAP = ("Use your image generation tool to produce exactly one image in landscape format, 1536x1024. "
        "Do not run shell commands, do not write files, do not ask questions. After the image is generated, reply only 'done'.\n\n")
BANNED = re.compile(r"\b(ghibli|shinkai|miyazaki|blade runner|hollow knight|dead cells|katana zero|celeste|octopath|"
                    r"studio|pixiv|artstation|in the style of)\b", re.I)


def build(place: str, layer: str) -> tuple[str, list[Path]]:
    f = PROMPTS / f"bg_{place}.json"
    if not f.is_file():
        have = sorted(q.stem[3:] for q in PROMPTS.glob("bg_*.json"))
        C.fail(f"배경 장소 파일이 없습니다: {f}. 있는 장소: {', '.join(have) or '(없음)'}")
    sc = C.pick(C.load_json(f, "배경 장소 파일").get("layers") or {}, layer, f"{place} 의 레이어")
    p = (PROMPTS / "bg_common.txt").read_text(encoding="utf-8").strip().replace("{LAYER}", sc["layer"].strip())
    if BANNED.search(p):
        raise SystemExit(f"프롬프트에 금지 이름: {BANNED.search(p).group(0)}")
    return p, [OUT / r for r in sc.get("refs", [])]


def next_name(stem: str) -> Path:
    n = 1
    while (OUT / f"{stem}__v{n:02d}.png").exists() or (OUT / f".{stem}__v{n:02d}.lock").exists():
        n += 1
    (OUT / f".{stem}__v{n:02d}.lock").touch()
    return OUT / f"{stem}__v{n:02d}.png"


def run_one(place: str, layer: str, retries=1) -> Path | None:
    prompt, refs = build(place, layer)
    for attempt in range(retries + 1):
        cmd = [CODEX, "exec"]
        for im in refs:
            cmd += ["-i", str(im)]
        cmd += ["--skip-git-repo-check", "-s", "read-only", "-"]
        t0 = time.time()
        p = subprocess.run(cmd, input=WRAP + prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(OUT))
        out = (p.stdout or "") + (p.stderr or "")
        m = re.search(r"session id:\s*([0-9a-f-]{36})", out)
        src = None
        if m and (GEN / m.group(1)).exists():
            pngs = sorted((GEN / m.group(1)).glob("*.png"), key=lambda q: q.stat().st_mtime)
            src = pngs[-1] if pngs else None
        if src:
            dst = next_name(f"bg_{place}__{layer}")
            shutil.copy2(src, dst)
            (OUT / f".{dst.stem}.lock").unlink(missing_ok=True)
            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "place": place, "layer": layer, "file": dst.name,
                   "inputs": [i.name for i in refs], "sec": round(time.time() - t0, 1), "prompt": prompt}
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[ok] {dst.name} {rec['sec']}s", flush=True)
            return dst
        print(f"[fail {attempt}] {place} {layer}: rc={p.returncode}\n{out[-600:]}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("place")
    ap.add_argument("layers", nargs="+")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.show:
        for l in a.layers:
            print(f"== {l}\n{build(a.place, l)[0]}\n")
        return
    for l in a.layers:                                   # 없는 장소·레이어면 생성 전에 끝낸다
        build(a.place, l)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a.place, l) for l in a.layers for _ in range(a.n)]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: run_one(*j), jobs))


if __name__ == "__main__":
    C.cli_main(main)
