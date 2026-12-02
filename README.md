# ai-pixel-art — AI 원화 → 픽셀 포트레이트 스킬

Claude Code 스킬. GPT(codex CLI)로 고해상도 캐릭터 원화를 뽑고, 그것을 **한 번에 축소·양자화**해 게임용 160px 픽셀 포트레이트(표정·깜빡임·말하기 칸 포함), 640×360 CG, 패럴랙스 배경 레이어로 바꾼다. 결과는 원화와 겹쳐 대조하며 검사하고, 사용자가 확인 화면을 보고 승인한 뒤에만 게임 폴더에 넣는다.

## 무엇을 하나

- **원화 생성**: `gen_codex.py`(포트레이트 기준 원화·표정 편집), `cg_gen.py`(CG), `bg_gen.py`(배경 레이어). 프롬프트는 `prompts/` 의 틀을 조합한다.
- **픽셀화**: `pixelize.py`(포트레이트·CG, 인물 팔레트 고정·디더 없음·sel-out·눈/선/외곽선 보정), `cg_pixel.py`, `bg_pixel.py`, `blink_cells.py`(표정별 감은 눈 칸).
- **검사·대조**: `face_ref.py`(원화를 160² 좌표로), `face_zoom.py`(원화|픽셀 확대), `face_check.py`, `face_verify.py`, `face_gap.py`(미간), `face_ratio.py`(얼굴 비율), `face_nose.py`(지워진 코 되살리기), `cg_gates_summary.py`.
- **규칙**: HD 일러스트 금지, 그림자 코 유지, 미간·비율 유지, 체인 편집 금지, 승인 뒤 반영 등은 `SKILL.md` 에 있다.

## 필요한 것

- Python 3.10 이상
- `pip install -r requirements.txt` (numpy, Pillow, opencv-python, scipy, scikit-image, scikit-learn)
- 원화 생성을 하려면 [codex CLI](https://github.com/openai/codex) 설치 + 이미지 생성이 되는 계정으로 로그인(`codex login`). 원화를 직접 그리거나 다른 곳에서 만들어 넣으면 codex 없이 픽셀화·검사만 쓸 수 있다.
- Claude Code

## 설치

1. 이 폴더를 통째로 복사한다.
   - 모든 프로젝트에서 쓰기: `~/.claude/skills/ai-pixel-art/`
   - 한 프로젝트에서만 쓰기: `<프로젝트>/.claude/skills/ai-pixel-art/`
2. `config.example.json` 을 같은 폴더의 `config.json` 으로 복사하고 경로를 자기 프로젝트에 맞게 고친다(상대 경로는 config.json 폴더 기준). 작업 폴더에 `aipx_config.json` 을 두거나 환경변수 `AIPX_CONFIG` 로 위치를 줘도 된다.
   - `art_src`: 원화 저장 폴더(용량이 크니 git 밖 권장)
   - `preview_dir`: 검토 판이 생기는 폴더
   - `portraits_dir`·`cg_dir`·`manifest`: 게임 폴더(승인 뒤 `--publish --allow-assets` 로만 쓴다)
   - `label_font`: 한글 라벨을 쓰려면 한글 TTF 경로
3. 패키지 설치: `pip install -r requirements.txt`
4. 확인: `cd tools && python gen_codex.py check`

## 사용 예

Claude Code 에서 이렇게 말하면 스킬이 불린다:

- "example_hero 포트레이트 기준 원화 후보 4장 뽑고 픽셀로 바꿔서 비교 화면 만들어 줘"
- "example_hero 의 화남 표정이 이빨이 보여. 고쳐서 새 판으로 보여 줘"
- "등대 계단 CG 원화 뽑아서 640×360 픽셀로 바꿔 줘"

직접 실행(스킬 폴더의 `tools/` 에서):

```
python gen_codex.py ref example_hero --n 4 --bg auto
python gen_codex.py edit example_hero soft surprised sad blink_half blink_closed talk_half talk_open --ref <art_src>/example_hero/example_hero__ref__v01.png
python pixelize.py portrait ../specs/example_hero_r1.json --out <preview>/face_r1/example_hero --compare
# 사용자가 판을 승인하면 게임 폴더·매니페스트에 넣는다(검사 통과: pixelize --publish, 예외 승인: 아래)
python manifest_add.py example_hero --from <preview>/face_r1/example_hero --allow-assets --accept-fail
python blink_cells.py ../specs/blink_example_hero.json
# 원화에 따라 일부 표정이 FAIL 로 나올 수 있다. 그때 --publish 는 반영 없이 rc 2 로 끝나는 게 정상이다 → check_{key}.json·sheet_{key}.png 를 보고 스펙 exprs.grow 등을 고친다
python face_check.py example_hero
python face_verify.py example_hero
python face_ref.py example_hero
python face_zoom.py example_hero base_0,surprised --S 12
```

편집 라벨은 스펙(`specs/example_hero_r1.json` 의 expressions·blink·talk 파일 이름)과 맞춘다. blink_cells·face_* 는 게임 포트레이트 폴더와 매니페스트를 읽으므로 그 전에 판을 넣어 둔다(references/formats.md 2절).

예시 인물 `example_hero`(가상, 20세 등대지기 견습생)의 프롬프트·스펙이 들어 있다. 자기 인물은 `prompts/example_hero.txt`, `specs/example_hero_r1.json`, `specs/blink_example_hero.json` 을 복사해 만든다. 스펙의 `landmarks` 는 실제 원화를 보고 다시 잰다.

## 폴더

```
SKILL.md            스킬 본문(절대 규칙·절차)
references/         도구 인자표·프롬프트 틀·파일 형식·검사 기준
tools/              파이썬 도구(설정은 aipx_config.py 가 읽는다)
prompts/            프롬프트 틀과 예시 인물·CG·배경
specs/              픽셀화·깜빡임·CG·배경 스펙 예시
config.example.json 설정 예시
```

## 주의

- 생성 프롬프트에 실존 작가·스튜디오·작품 이름을 넣지 않는다(cg_gen·bg_gen 은 막는다).
- 아이 인물은 나이에 맞게, 성적 표현 금지(`Modest, childlike, non-sexualized`).
- pixelize 는 메모리를 많이 쓴다. 한 번에 하나씩 돌린다.

## English summary

A Claude Code skill for turning AI-generated source art into game pixel art. It generates high-resolution character art with the codex CLI (GPT image generation), downsamples and quantizes it in one pass into 160px pixel portraits with expression, blink and talk frames (plus 640×360 CGs and parallax background layers), checks the result against the source art, and publishes to game folders only after the user approves a review page.
Requirements: Python 3.10+, `pip install -r requirements.txt`, and the codex CLI (logged in) for generation. Install by copying this folder to `~/.claude/skills/ai-pixel-art/` or `<project>/.claude/skills/ai-pixel-art/`, then copy `config.example.json` to `config.json` and edit the paths. Docs are in Korean. A fictional example character, `example_hero`, is included.

## License

MIT — Copyright (c) 2026 Backhacandy. `LICENSE` 참고.
