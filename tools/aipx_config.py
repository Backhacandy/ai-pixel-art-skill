"""설정 읽기 — 모든 도구가 경로·프로젝트 전용 값을 여기서 받는다.

찾는 순서: 환경변수 AIPX_CONFIG → 현재 폴더의 aipx_config.json → tools/../config.json → tools/config.json.
설정 파일 안의 상대 경로는 그 설정 파일이 있는 폴더 기준이다(작업 폴더의 aipx_config.json 이면 그 폴더).
스펙·프롬프트처럼 스킬에 들어 있는 파일은 find() 가 설정 폴더 → 스킬 폴더 → 현재 폴더 순으로 찾는다.
설정 파일이 없으면 현재 폴더 기준 기본값을 쓴다.
예시는 config.example.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULTS = {
    "art_src": "art_src",                       # 원화(고해상도) 저장 폴더. git 밖 권장
    "portraits_dir": "Assets/Sprites/Portraits",  # 게임 포트레이트 폴더: {key}/por_{key}_base.png …
    "cg_dir": "Assets/Sprites/CG",
    "manifest": "Assets/Sprites/_Manifest/portraits.json",
    "preview_dir": "_preview",                  # 검토 판(<묶음>_rNN) 이 생기는 곳
    "fonts_dir": "Assets/Fonts",                # cg_pixel 글자 그림용(없으면 PIL 기본 글꼴)
    "label_font": None,                         # 시트 글자용 TTF(한글이면 한글 글꼴). 없으면 PIL 기본
    "asset_root": "Assets/Sprites",             # bg_pixel 의 spec 상대 경로 기준, 게임 폴더 판정 기준
    "game_dirs": ["Portraits", "CG", "Characters", "Environments", "UI", "VFX"],   # asset_root 아래. --allow-assets 없이 쓰기 거부
    "prompts_dir": None,                        # 없으면 tools/../prompts
    "specs_dir": None,                          # 없으면 tools/../specs
    "codex": None,                              # codex CLI 실행 파일. 없으면 PATH 의 codex(Windows 는 codex.cmd)
    "codex_images": "~/.codex/generated_images",
    "default_bg": "#9AA0A6",                    # 원화 기본 회색 배경
    "bg_overrides": {},                         # {key: "#RRGGBB"} 인물별 기본 배경
    "face": {
        "keys": [],                             # face_* 도구 기본 대상 인물
        "out": "face_r1",                       # face_* 출력 판 이름(환경변수 FACE_OUT 이 우선)
        "line_dir": None,                       # 앞 단계(외곽선 보정) 판의 fixed 폴더. 있으면 stage=line 출발점
        "spec_paths": {},                       # {key: pixelize spec 경로} face_ref 가 원화·크롭을 찾는 곳
        "blink_spec_dirs": ["specs"],           # blink_{key}.json 을 찾을 폴더들(설정 폴더 → 스킬 폴더 순, 또는 절대)
        "female": [],                           # face_gap 미간 기준(여성)
        "child": [],                            # face_gap 미간 기준(아이)
        "main": [],                             # face_verify: 주요 인물 키. 여기 없는 인물은 눈 상자를 불투명 칸에 맞춰 좁힌다(c_box)
        "c_box": [],                            # face_verify: main 에 있어도 눈 상자를 좁힐 인물
    },
    "cg": {
        "refs": {},                             # {cg_key: [원화 참조 그림 경로(art_src 기준)…]}
        "ref_notes": {},                        # {cg_key: "Reference image 1 is …"}
    },
    "bg_preview": "bg_r1",                      # bg_pixel 출력 판 이름(--batch 가 우선)
    "palette_json": None,                       # cg_pixel: spirits{name:{core,glow,shade,accent,form}} 이 든 JSON(선택)
    "spirits": {},                              # cg_pixel: {name: {core,glow,shade,accent,form}} 발광 색(선택). 없으면 기본 빛 색
}


# ------------------------------------------------------------------ 오류 처리(모든 CLI 공통)
class AipxError(Exception):
    """사용자가 고칠 수 있는 입력 오류. cli_main 이 '[오류] …' 한 줄로 내고 rc 로 끝낸다(사용법 오류는 rc=2)."""

    def __init__(self, msg: str, rc: int = 1):
        super().__init__(msg)
        self.rc = rc


def debug() -> bool:
    """AIPX_DEBUG=1 이면 오류를 감싸지 않고 Traceback 을 그대로 보인다."""
    return os.environ.get("AIPX_DEBUG", "").strip() not in ("", "0")


def fail(msg: str, rc: int = 1):
    raise AipxError(msg, rc)


def error_line(ex: BaseException) -> tuple[str, int] | None:
    """알려진 입력 오류 → (한 줄 문구, rc). 모르는 예외는 None(그대로 올린다)."""
    if isinstance(ex, AipxError):
        return str(ex), ex.rc
    if isinstance(ex, json.JSONDecodeError):
        return f"JSON 형식이 깨졌습니다: {ex.msg} (줄 {ex.lineno}, 칸 {ex.colno})", 1
    if isinstance(ex, FileNotFoundError):
        return f"파일이 없습니다: {ex.filename or ex}", 1
    if isinstance(ex, KeyError):
        return f"없는 키입니다: {ex.args[0]!r}" if ex.args else "없는 키입니다", 1
    return None


def cli_main(fn, *args, **kw):
    """CLI 진입점 감싸개. fn() 의 반환값(정수)을 종료 코드로 쓴다. 입력 오류는 Traceback 없이 '[오류] …' 와 rc."""
    try:
        rc = fn(*args, **kw)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as ex:                              # SystemExit 는 Exception 이 아니라 그대로 지나간다
        r = None if debug() else error_line(ex)
        if r is None:
            raise
        print(f"[오류] {r[0]}", file=sys.stderr, flush=True)
        sys.exit(r[1])
    sys.exit(rc if isinstance(rc, int) else 0)


def load_json(p, what: str = "JSON 파일"):
    """JSON 파일 읽기. 없거나 깨졌으면 경로가 든 AipxError('<what>이 없습니다: <경로>')."""
    p = Path(p)
    if not p.is_file():
        fail(f"{what}이 없습니다: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as ex:
        fail(f"{what}의 JSON 형식이 깨졌습니다: {p} (줄 {ex.lineno}, 칸 {ex.colno}: {ex.msg})")


def pick(d: dict, k, what: str):
    """d[k] — 없으면 '<what> <k>가 없습니다. 있는 것: …' AipxError."""
    if k not in d:
        fail(f"{what} {k!r}이(가) 없습니다. 있는 것: {', '.join(map(str, d)) or '(없음)'}")
    return d[k]


def no_nan(o):
    """JSON 에 쓸 값의 NaN·inf → None(표준 JSON 의 null)."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: no_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [no_nan(v) for v in o]
    return o


def _find() -> Path | None:
    env = os.environ.get("AIPX_CONFIG")
    if env:
        return Path(env).expanduser().resolve()
    for p in (Path.cwd() / "aipx_config.json", HERE.parent / "config.json", HERE / "config.json"):
        if p.exists():
            return p.resolve()
    return None


def _merge(a: dict, b: dict) -> dict:
    o = dict(a)
    for k, v in b.items():
        o[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return o


def _load_config() -> dict:
    if not CONFIG_FILE:
        return {}
    try:
        d = load_json(CONFIG_FILE, "설정 파일")
        if not isinstance(d, dict):
            fail(f"설정 파일은 JSON 객체({{…}})여야 합니다: {CONFIG_FILE}")
        return d
    except AipxError as ex:                              # 모듈 읽는 중이라 cli_main 밖 — 여기서 바로 끝낸다
        if debug():
            raise
        hint = " (환경변수 AIPX_CONFIG 확인)" if os.environ.get("AIPX_CONFIG") else ""
        print(f"[오류] {ex}{hint}", file=sys.stderr, flush=True)
        sys.exit(1)


CONFIG_FILE = _find()
CFG = _merge(DEFAULTS, _load_config())
BASE = CONFIG_FILE.parent if CONFIG_FILE else Path.cwd()


def path(value, base: Path | None = None) -> Path | None:
    """경로 문자열 → 절대 Path. 상대 경로는 base(없으면 설정 파일 폴더) 기준. 설정 키 이름은 받지 않는다(key() 를 쓴다)."""
    if value is None:
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ((base or BASE) / p).resolve()


def key(name: str) -> Path | None:
    """설정 키 이름 → 그 값의 절대 Path."""
    return path(CFG.get(name))


def find(value, *bases: Path) -> Path | None:
    """상대 경로를 bases → 설정 폴더 → 스킬 폴더 → 현재 폴더 순으로 찾아 처음 있는 것. 없으면 설정 폴더 기준 경로."""
    if value is None:
        return None
    p = Path(str(value)).expanduser()
    if p.is_absolute():
        return p
    for b in (*bases, BASE, HERE.parent, Path.cwd()):
        q = (b / p).resolve()
        if q.exists():
            return q
    return path(p)


ART = key("art_src")
PORTRAITS = key("portraits_dir")
CG_DIR = key("cg_dir")
MANIFEST = key("manifest")
PREVIEW = key("preview_dir")
FONTS = key("fonts_dir")
ASSET_ROOT = key("asset_root")
GAME_DIRS = [ASSET_ROOT / d for d in CFG["game_dirs"]]
PROMPTS = find(CFG["prompts_dir"]) if CFG["prompts_dir"] else HERE.parent / "prompts"
SPECS = find(CFG["specs_dir"]) if CFG["specs_dir"] else HERE.parent / "specs"


def codex_cmd() -> str:
    if CFG["codex"]:
        return str(path(CFG["codex"]))
    import shutil
    return shutil.which("codex") or shutil.which("codex.cmd") or "codex"


def label_font(size: int = 13):
    from PIL import ImageFont
    f = CFG.get("label_font")
    if f:
        try:
            return ImageFont.truetype(str(path(f)), size)
        except OSError:
            pass
    return ImageFont.load_default()


def manifest() -> dict:
    return load_json(MANIFEST, "매니페스트 파일") if MANIFEST.exists() else {}


def manifest_entry(key: str, m: dict | None = None) -> dict:
    """매니페스트의 por_{key} 항목. 없으면 있는 키 목록이 든 오류."""
    m = manifest() if m is None else m
    k = f"por_{key}"
    if k not in m:
        have = ", ".join(sorted(x[4:] for x in m if x.startswith("por_"))) or "(없음 — 먼저 manifest_add.py 로 등록)"
        fail(f"매니페스트에 {k}가 없습니다 ({MANIFEST}). 있는 키: {have}")
    return m[k]
