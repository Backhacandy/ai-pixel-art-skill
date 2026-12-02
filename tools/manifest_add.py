"""픽셀화 판(pixelize --out 폴더)을 게임 포트레이트 폴더와 매니페스트(portraits.json)에 넣는다.

blink_cells·face_* 도구는 게임 포트레이트 폴더(설정 portraits_dir)와 매니페스트(설정 manifest)를 읽는다.
pixelize --publish 가 검사를 통과하면 이 도구와 같은 일을 자동으로 한다. 검사에 실패했지만 사용자가 예외로
승인했거나, 시험 폴더에서 끝까지 돌려 볼 때는 이 도구를 직접 쓴다.

  python manifest_add.py KEY --from <preview>/face_r1/KEY [--allow-assets] [--accept-fail] [--anchors]

- 복사: por_{KEY}.info.json 의 files(base 띠·표정·_M·glow) → <portraits>/{KEY}/
- 매니페스트 항목 por_{KEY}: folder, size, base{file,mask}, expressions, blink{frames,disabled_on}, talk{frames}, anchors.
  이미 있는 항목은 blink(per_expr·disabled_on)·anchors·그 밖의 키를 지키고 파일·표정 목록만 바꾼다.
  --anchors 를 주면 anchors 를 pixelize 제안값(anchors_proposal)으로 바꾼다(얼굴 크기가 바뀌었을 때).
  mouth_box 위끝이 eye_box 아래끝보다 위면 [주의] 를 낸다(pixelize 제안값은 이미 눈 상자 아래로 잘려 있다).
- disabled_on 기본값: 깜빡임 스펙(blink_{KEY}.json)의 skip 표정. 스펙이 없으면 빈 목록.
- 게임 폴더(설정 game_dirs)에는 --allow-assets 없이 쓰지 않는다. gates_{KEY}.json 이 실패면 --accept-fail 없이 멈춘다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aipx_config as C  # noqa: E402


def _check_out(p: Path, allow_assets: bool):
    p = p.resolve()
    if not allow_assets and any(str(p).lower().startswith(str(g.resolve()).lower()) for g in C.GAME_DIRS):
        sys.exit(f"[거부] 게임 에셋 폴더에 쓰려면 --allow-assets: {p}")


def _skip_exprs(key: str) -> list:
    for d in C.CFG["face"]["blink_spec_dirs"]:
        p = C.find(Path(d) / f"blink_{key}.json")
        if p and p.exists():
            return list((json.loads(p.read_text(encoding="utf-8")).get("skip") or {}).keys())
    return []


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(C.BASE.resolve()).as_posix() + "/"
    except ValueError:
        return p.resolve().as_posix() + "/"


def _warn_overlap(key: str, a: dict):
    """mouth_box 위끝이 eye_box 아래끝보다 위면 알린다(뺨 색은 눈 상자 아래 띠로 대신 잡는다)."""
    eb, mb = a.get("eye_box"), a.get("mouth_box")
    if eb and mb and mb[1] < eb[1] + eb[3]:
        print(f"[주의] {key}: anchors.mouth_box 위끝 {mb[1]} 이 eye_box 아래끝 {eb[1] + eb[3]} 보다 위다 — "
              "마스코트형 작은 캐릭터처럼 일부러 겹친 게 아니면 mouth_box 를 고치거나 --anchors 로 새 제안값을 넣는다")


def update_manifest(key: str, info: dict, folder: Path, anchors: bool = False) -> dict:
    """매니페스트에 por_{key} 항목을 만들거나 갱신하고 저장한다. 갱신한 항목을 돌려준다."""
    man = C.manifest()
    k = f"por_{key}"
    old = man.get(k) or {}
    prop = {a: v for a, v in (info.get("anchors_proposal") or {}).items() if not a.startswith("_")}
    e = dict(old)
    e["folder"] = _rel(folder)
    e["size"] = info.get("size", [160, 160])
    e["base"] = {"file": info["base"]["file"], "mask": info["base"]["mask"]}
    e["expressions"] = dict(info.get("expressions") or {})
    bl = dict(old.get("blink") or {})
    bl.setdefault("frames", [1, 2, 3])
    bl.setdefault("disabled_on", [x for x in _skip_exprs(key) if x in e["expressions"]])
    e["blink"] = bl
    e.setdefault("talk", {"frames": [4, 5, 6]})
    if anchors or "anchors" not in old:
        e["anchors"] = prop
    _warn_overlap(key, e.get("anchors") or {})
    man[k] = e
    C.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    C.MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return e


def add(key: str, src: Path, allow_assets: bool, accept_fail: bool, anchors: bool) -> int:
    info_p = src / f"por_{key}.info.json"
    if not info_p.exists():
        print(f"[오류] {info_p} 없음 — pixelize.py portrait 를 먼저 돌린다", file=sys.stderr)
        return 1
    info = json.loads(info_p.read_text(encoding="utf-8"))
    gp = src / f"gates_{key}.json"
    if gp.exists():
        g = json.loads(gp.read_text(encoding="utf-8"))
        if not g.get("pass", False):
            if not accept_fail:
                print(f"[중단] {key}: 자동 검사 실패 {g.get('failed')} — 예외로 승인했으면 --accept-fail", file=sys.stderr)
                return 2
            print(f"[주의] {key}: 자동 검사 실패 {g.get('failed')} 를 --accept-fail 로 넣는다(판 REPORT 에 이유를 적는다)")
    dst = C.PORTRAITS / key
    _check_out(dst, allow_assets)
    _check_out(C.MANIFEST, allow_assets)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in info.get("files") or []:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
            n += 1
    e = update_manifest(key, info, dst, anchors)
    print(f"[반영] {key}: {n} 파일 → {dst}, 매니페스트 {C.MANIFEST} 의 por_{key} (표정 {list(e['expressions'])})")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key")
    ap.add_argument("--from", dest="src", type=Path, required=True, help="pixelize --out 폴더(por_{KEY}.info.json 이 있는 곳)")
    ap.add_argument("--allow-assets", action="store_true", help="게임 에셋 폴더에 쓰기 허용(승인 뒤)")
    ap.add_argument("--accept-fail", action="store_true", help="자동 검사 실패를 예외로 넣는다(사용자 승인·시험용)")
    ap.add_argument("--anchors", action="store_true", help="이미 있는 항목의 anchors 도 pixelize 제안값으로 바꾼다")
    a = ap.parse_args()
    sys.exit(add(a.key, a.src, a.allow_assets, a.accept_fail, a.anchors))


if __name__ == "__main__":
    C.cli_main(main)
