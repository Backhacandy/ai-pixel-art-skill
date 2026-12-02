---
name: ai-pixel-art
description: 게임용 픽셀 포트레이트·표정·깜빡임 칸·CG·배경을 AI 원화(GPT·codex CLI)로 새로 만들거나 다시 만들 때 쓴다. 인물 원화를 다시 뽑거나, 표정·눈썹·입·코를 고치거나, 픽셀 결과를 원화와 대조해 검사하거나, 검토 판(<preview>/…_rNN)을 사용자에게 보여 주고 게임 폴더에 반영하려 할 때. Use when creating or regenerating pixel-art character portraits, expressions, blink frames, CGs or backgrounds from AI-generated source art.
---

# AI 원화 → 픽셀 아트

## 개요

GPT(codex CLI)로 **고해상도 원화**를 뽑고, 도구로 **한 번에 축소·양자화**해 160px 픽셀 포트레이트(또는 640×360 CG)를 만든 뒤, **원화와 겹쳐 대조하며 보정**하고, **사용자 승인 뒤에만** 게임 폴더에 넣는다.

핵심 원칙: **최종물은 픽셀이다. 원화는 재료일 뿐이고, 모든 보정은 원화와 겹쳐 보며 한다.**

참고 파일(필요할 때만 읽는다):
- [references/tools.md](references/tools.md) — 도구별 인자·입출력·PC 제약
- [references/prompts.md](references/prompts.md) — 생성 규격, 프롬프트 틀, 표정 문구
- [references/formats.md](references/formats.md) — 게임 파일 형식, 원화 이름, 판 폴더 이름
- [references/checks.md](references/checks.md) — 자동 검사(G·J·S·CG) 기준 요약

## 설정 (처음 한 번)

모든 도구는 `tools/aipx_config.py` 로 경로를 받는다. `config.example.json` 을 스킬 폴더의 `config.json`(또는 작업 폴더의 `aipx_config.json`, 또는 환경변수 `AIPX_CONFIG` 경로)로 복사해 고친다. 상대 경로는 설정 파일 폴더 기준이다.

이 문서의 줄임말:
- `<tools>` = 이 스킬의 `tools/` (도구는 여기서 실행한다)
- `<art_src>` = 설정 `art_src` (원화. git 밖 권장)
- `<preview>` = 설정 `preview_dir` (검토 판이 생기는 곳)
- `<portraits>`·`<cg>`·`<manifest>` = 설정 `portraits_dir`·`cg_dir`·`manifest` (게임 폴더)

예시 인물은 가상 인물 `example_hero` 하나다(`prompts/example_hero.txt`, `specs/example_hero_r1.json`). 자기 인물은 이 둘을 복사해 만든다.

## 언제 쓰나

- 새 인물 포트레이트, 또는 기존 인물 원화를 다시 뽑는다.
- 표정·깜빡임·말하기 칸을 새로 만들거나 고친다(눈썹 튐, 이빨, 홍조, 코 사라짐 등).
- CG·배경 원화를 뽑아 픽셀로 바꾼다.
- 픽셀 결과를 검사하거나 사용자 확인 화면(view.html)을 만든다.

쓰지 않는 때: 게임 코드·셰이더·UI 레이아웃, 효과 애니메이션.

## 절대 규칙

어기면 사용자가 거부할 결과가 나온다. 예외는 사용자가 그 판에서 직접 말한 경우뿐이다.

1. **HD 일러스트 금지.** 원화를 그대로(또는 고해상도로 다듬어) 게임에 넣지 않는다. 최종은 픽셀이다. 코드로 얼굴을 새로 그리는 것도 하지 않는다(대개 뭉개진 얼굴이 된다).
2. **코를 지우지 않는다.** 코는 **그림자 코**: 그 인물 그림에 이미 있는 피부 그늘색 s1 중심 + 콧망울 끝만 s2. 진한 선색 점 코 금지. 자동 잡티 정리는 눈·코·입 보호 영역(`face_common.nose_mouth_guard`)을 켠 도구로만. 지워졌으면 `face_nose.py` 로 되돌린다.
3. **미간을 좁히지 않는다.** 두 눈 안쪽 끝 사이 빈 열 수는 원화·base 와 같거나 넓어야 한다(`face_gap.py`). 화남·집중에서도 미간 칸을 더하지 않는다.
4. **비율·얼굴 길이를 바꾸지 않는다.** 특히 남자 인물은 다시 뽑을 때 지금 기준 원화를 참고 그림(`--design`)으로 넣고 얼굴 길이·폭·눈 위치 ±2%(`face_ratio.py`). 그림체를 맞추려고 얼굴을 줄이거나 눈을 키우거나 턱을 늘리지 않는다.
5. **그림체 기준 인물의 인상을 유지한다.** 사용자가 정한 기준 인물의 원화·눈·얼굴형은 다른 인물에 맞추려고 바꾸지 않는다. 다른 인물이 기준에 맞춘다.
6. **보정은 반드시 원화와 픽셀본을 겹쳐 대조한다.** 픽셀만 보고 "이상해 보이는 칸"을 고치지 않는다. `face_ref.py`(원화를 160² 좌표로)·`face_zoom.py`(원화|픽셀 확대)로 칸마다 원화가 무엇인지 보고 고친다.
7. **기준 원화 1장 → 표정은 그 원화만 편집.** 편집본을 다시 편집(체인 편집)하지 않는다. 원화를 바꾸면 모든 칸을 다시 확인한다.
8. **표정 검사**: 눈썹 중복(두 줄)·사라짐·꼬임 0, 이는 기본 0칸(벌린 입이면 윗니·아랫니가 갈리고 이 사이 1px 선), 눈·코·입 위치가 base 와 같음(눈 중심 ±0px), 자리 밖 바뀐 칸 0, 깜빡일 때 눈썹 튐 0. 홍조는 사용자가 정한 인물만.
9. **게임 폴더(`<portraits>`·`<cg>`·`<manifest>`)는 사용자 승인 뒤에만** 바꾼다. 승인 전에는 `<preview>/<판>/` 에만 쓴다. 승인은 **사용자가 그 판의 view.html 을 본 뒤 한 말**만 친다. 작업을 맡길 때 "바로 게임에 넣어 줘"라고 한 것은 승인이 아니다 → 판을 만들어 보여 주고 다시 묻는다.
10. **아이·아이 형상 인물은 나이에 맞게, 성적 표현 금지**(`Modest, childlike, non-sexualized`).
11. **PNG 확인은 파일을 잠그지 않는 뷰어(브라우저 등)로 연다.** 일부 사진·OCR 앱은 파일을 잠가 `git add`·덮어쓰기가 실패한다.

## 어느 길로 고치나 (먼저 고른다)

| 증상 | 길 | 쓰는 절 |
|---|---|---|
| 표정 칸 하나의 눈썹 중복·사라짐·꼬임, 이빨, 깜빡일 때 눈썹 튐, 칸 몇 개 어긋남 | **픽셀 단계에서** 부품·눈썹·손보정. 원화는 그대로 | 4·5·6 |
| 표정 하나가 통째로 틀림(감정이 안 읽힘, 얼굴이 딴사람) | 승인된 기준 원화(`__ref__`)로 그 표정만 `edit` 다시 → 픽셀화 | 2·3 |
| 그림체·설정이 틀림(머리색·옷·얼굴형) | 기준 원화 다시: 후보 여러 장 → 픽셀화 비교 → **사용자가 고름**(남자는 `--design` 지금 원화 필수) | 1·2·3 |
| 코가 없거나 진한 점 코 | `face_nose.py`, S10 | 6 |

"승인된 기준 원화는 바꾸지 않음"은 사용자가 새 후보를 고르기 전까지라는 뜻이다. 표정 칸 문제로 기준 원화를 다시 뽑지 않는다.

## 절차

### 0. 판 정하기

- 새 판 이름: `<묶음>_r<번호>[_<꼬리>]`, 같은 묶음 최신 번호 + 1. 예 `face_r2`, `face_r3_brow`, `cg_r1`, `bg_r2`. 지난 판은 덮어쓰지 않는다.
- 출발점(앞 판의 `fixed` 또는 `<portraits>`)을 판 `REPORT.md` 에 적는다.
- 대상 인물의 얼굴 묶음(`prompts/face_groups.json`: young/heroine/male/mature/plain)과 캐릭터 설정 고정 항목을 확인한다.

### 1. 설정·프롬프트

- 인물 파일 `prompts/{key}.txt` 를 틀(references/prompts.md 4절)대로 쓴다. `style.txt` 는 한 번 정하면 바꾸지 않는다(모든 인물 그림체가 흔들린다).
- 표정 문구는 `prompts/expressions.json`(인물 전용은 `"{expr}+{key}"`). `edit` 는 `prompts/{label}.txt` 가 있으면 그 파일을, 없으면 edit.txt + expressions.json 을 쓴다.
- 표정 규칙(이 0칸, 미간 칸 더하지 않음)이 문구보다 우선한다. 예시 `angry`·`pain` 문구에 "clenched teeth"·"crease between the brows" 가 있으면 다시 뽑을 때 다문 입·"inner ends lowered" 로 바꾼다.
- 배정 확인: `cd <tools>; python gen_codex.py check`

### 2. 원화 생성 (codex CLI → `<art_src>`)

```
cd <tools>
python gen_codex.py ref example_hero --n 4 --bg auto                                     # 기준 원화 후보
python gen_codex.py ref example_hero --n 4 --design <art_src>/example_hero/example_hero__ref__v01.png   # 지금 원화 지키며 다시
python gen_codex.py edit example_hero soft angry blink_closed --ref <art_src>/example_hero/example_hero__ref__v01.png
```
- `--n` 은 `ref`·`reillust` 만(`edit` 는 라벨당 1장).
- 결과: `<art_src>/{key}/{key}__ref__vNN.png`, `{key}__expr__{label}__vNN.png`(번호 자동 증가). 쓴 파일 이름을 판 `REPORT.md` 에 적는다.
- 1장 약 30초. codex 로그인이 안 되면 사용자에게 ChatGPT 에서 직접 생성해 같은 이름으로 넣을지 묻는다.
- 기준 원화 후보는 픽셀화해 160·×3 으로 비교한 뒤 **사용자가 고른다**.

### 3. 픽셀화

```
cd <tools>
python pixelize.py portrait ../specs/example_hero_r1.json --out <preview>/face_r1/example_hero --compare
```
- 스펙은 `specs/example_hero_r1.json` 을 복사해 `key`·`src_dir`·`base`·`expressions`·`talk`·`blink`·`landmarks`(원화 px)·`hair_hex` 를 고친다. 키는 references/tools.md 2절.
- **스펙 안 `"version"` 은 `"r5"` 그대로 둔다.** pixelize 는 version 이 r1·r2·b1·r3·r4·r5 일 때만 지금 흐름을 탄다. 판 번호는 파일 이름·`--out` 에만 쓴다.
- 새 원화로 다시 변환하면 **코도 새로 나온다.** 앞 판 코와 나란히 보이고 사용자에게 묻는다.
- 그대로 쓰는 것: 면적 평균 한 번 축소, 인물 팔레트(사람 ≤24, 발광 인물 ≤32 + Glow ≤8) 고정, **디더 없음**, 고아 픽셀 정리, sel-out, r3fix G11~G13.
- 회색 배경 원화가 G3 에 걸리면 크로마 편집 1장을 스펙 `alpha_from` 으로. 원화의 검은 속눈썹은 스펙 `pin` 으로 고정.
- **한 번에 하나씩**(동시 3개 이상이면 MemoryError 가 날 수 있다). 인물당 수 분.
- 결과 `gates_{key}.json` 의 G1~G13·J 를 본다(references/checks.md).
- **5·6단계 도구(blink_cells·face_*)는 게임 포트레이트 폴더(`<portraits>/{key}/`)와 매니페스트(`<manifest>` 의 `por_{key}`)를 읽는다.** 새 인물은 사용자가 이 판을 승인한 뒤 넣는다:
  - 검사 통과: `python pixelize.py portrait SPEC --out <preview>/face_r1/KEY --publish <portraits>/KEY --allow-assets` — 파일 복사 + 매니페스트 항목 자동 생성.
  - 검사 실패를 사용자가 예외로 승인: `python manifest_add.py KEY --from <preview>/face_r1/KEY --allow-assets --accept-fail` (이유를 판 REPORT 에).
  - 게임 폴더 없이 시험만 할 때는 작업 폴더 `aipx_config.json` 의 `portraits_dir`·`manifest` 를 시험 폴더로 돌린다.

### 4. 표정 = 바탕 얼굴 + 부품

표정을 통째로 다시 그리지 않는다. **base 칸 0(바탕) 위에 눈·입·눈썹 부품만 바꿔 얹는다.** (이 절의 부품 합성 도구는 포함돼 있지 않다. 필요하면 판마다 작은 스크립트를 만든다.)
- 눈: base / 반감음 / 감음 / 아래눈꺼풀 1칸 올림 / 표정 칸 눈 상자.
- 눈썹: 바탕(원화) 눈썹 획 1개를 **세로로만** 옮긴다(바깥 끝 0칸, 안쪽 끝 n칸). 굵기·색·길이 같음. 피부 위에만. 앞머리에 가린 눈썹은 그리지 않는다.
- 입: 다문 입·웃음·한쪽 웃음·꽉 다묾·물결·벌림. **이 0칸.** 웃음·화남·부끄러움은 다문 입, 아픔·이 악묾은 꺾인 입선. 입을 벌리는 것은 소리침·놀람·울음뿐(이는 입 폭/2 이하, 윗니·아랫니 구분, 입 안은 순검정 아닌 입 안 색).
- 코: 건드리지 않는다(보호 영역).
- 감정 수단 순서: 눈꺼풀 > 눈썹 각도 > 입꼬리 > 시선 > 몸짓.

칸 단위 손보정은 판 스크립트(`face_rNN_이름.py` + `.json` 짝)로 남긴다: 원화|base|앞판|새판 확대 → 칸 색 표 → json 작업 → 실행 → view. 손보정 색 바꿈은 base·표정·깜빡임 칸에 같이 적용한다.

### 5. 깜빡임 칸

- base 띠 칸 1~3(반감김→감김→거의 뜸)은 neutral 눈. 원화 편집 `blink_closed` 1장 → 칸 2, 중간 칸은 눈꺼풀 1~2px 내림.
- 표정마다 감김 칸 `por_{id}_{expr}_blink2.png` 를 만들고 **그 표정의 눈썹을 넣는다**(안 넣으면 깜빡일 때 눈썹이 neutral 로 튄다). 감은 호는 1px, eye_box 전부 불투명.
```
cd <tools>
python blink_cells.py ../specs/blink_example_hero.json     # 만들기 + 검사 → <preview>/{batch}/blink_per_expr/{key}/
```
- 감은 눈 표정 등은 `blink.disabled_on`(표정의 절반까지).

### 6. 원화 대조 검사

자동 검사 + **원화를 겹친 눈 검사** 둘 다 한다.
```
cd <tools>
python face_ref.py example_hero                                   # 원화를 160² 좌표로
python face_zoom.py example_hero base_0,surprised --stage face --S 12   # 원화|픽셀 확대(base_0 = 베이스 칸 0, 표정은 매니페스트 expressions 이름)
FACE_OUT=face_r1 python face_check.py --stage face example_hero   # FACE_OUT = <preview> 아래 판 이름(경로 아님)
python face_verify.py example_hero; python face_verify.py --merge
python face_gap.py example_hero; python face_ratio.py example_hero   # 미간·비율
python face_nose.py example_hero                                  # 코가 지워졌으면 되돌림
```
(PowerShell 은 `$env:FACE_OUT='face_r1'; python …`.) 출발점은 `--stage orig|line|face|prev:<판>`(face_common.py docstring).

눈으로 볼 것(references/checks.md 3절): 눈썹 중복·사라짐·꼬임, 이 위아래 구분, 눈·코·입 위치, 미간, 코가 남았는지(S10), 앞머리 위 비친 눈썹, 외곽선 뚫림.

결과를 판 `REPORT.md` 에 표로 적는다: 검사 이름·지금 → 새 판 수치·남은 문제와 이유·사용자에게 물을 것.

### 7. 확대 비교 화면 `<preview>/<판>/view.html`

사용자는 이 화면으로 판단한다. 반드시 넣을 것:
- 배율 단추 ×1·×2·**×3(기본)**·×4, `image-rendering: pixelated`(nearest 정수배).
- 인물마다 **원화(face_ref) | 지금 | 새 판 | 바뀐 칸(diff)** 나란히.
- 표정 단추 + "넘겨 보기", 깜빡임 재생(뜸→반감김→감김→반감김, disabled_on 표정은 뜬 칸).
- 검사 수치 표(지금 → 새 판), 사용자 질문 목록.

만드는 법: 판 폴더에 짧은 `view_<판>.py` 를 두고 정적 HTML 을 만든다(그림 경로는 상대 경로). `face_nose.py` 가 만드는 view.html 을 본보기로 써도 된다. 파일을 잠그지 않는 브라우저로 연다.

### 8. 사용자 승인 → 반영

- 사용자에게 view.html 경로와 질문만 전한다. **승인 전에는 게임 폴더를 건드리지 않는다.**
- 승인 뒤:
  - 변환 판: `python pixelize.py portrait SPEC --out <preview>/<판>/KEY --publish <portraits>/KEY --allow-assets` (`gates_{key}.json` 의 `pass`(G1~G10·J9, R6 은 스펙에 있을 때)가 참일 때만 복사, 실패면 종료코드 2)
  - 매니페스트 항목만 만들거나 다시 맞출 때: `python manifest_add.py KEY --from <판 폴더> --allow-assets [--anchors]` (references/formats.md 2절)
  - 깜빡임: `python blink_cells.py SPEC --publish` (모든 칸 검사 통과 때만 `<portraits>` + `<manifest>` 의 blink.per_expr, 실패면 종료코드 2)
  - 손보정 판(`fixed/{key}`)은 파일 단위로 `<portraits>` 에 복사한다.
- 게임 엔진이 메타 파일을 쓰면(Unity `.meta` 등) 새 파일에는 메타가 필요하다. 덮어쓰기는 기존 메타 그대로.

### 9. 기록

- 원화(`<art_src>`)는 용량이 크니 git 에 넣지 않는다. 원화 이름은 판 REPORT 에 남긴다.
- 판 폴더가 무시 목록에 걸리는지 `git check-ignore -v <경로>` 로 확인한다.

## CG

1. 장면 지문 → `prompts/cg/cg_{key}.json`(scene, light, bg, refs, ref_note). 예시 `cg_example_meeting.json`.
2. `python cg_gen.py example_meeting --show` 로 프롬프트 확인 → `--n 4`. 등장인물 확정 기준 원화가 참조 그림으로 들어간다. 고칠 때 `--edit 후보.png --fix "…"`(고른 후보 1장만, 체인 금지).
3. `python cg_pixel.py ../specs/cg_example_meeting.json --out <preview>/cg_r1/example_meeting` → `cmp_{key}_x2.png`(원화 대조), `face_{key}_{인물id}_x6.png`(스펙 `faces[]` 에 얼굴 랜드마크가 있는 인물마다), `layout_1080p_{key}_{a,b}.png`(+ `layout.lines` 가 있으면 `_c…`), `gates_{key}.json`. 한 번에 하나씩.
4. 인물 영역은 그 인물 포트레이트 팔레트만. 얼굴 폭 ≥40이면 G11~G13 도 포트레이트처럼. 기준은 references/checks.md 5절. 요약: `python cg_gates_summary.py <preview>/cg_r1/example_meeting/gates_cg_example_meeting.json`
5. view.html·승인 → `--publish <cg> --allow-assets`.

## 배경

1. `prompts/bg/bg_{place}.json` 레이어 정의 → `python bg_gen.py example_street far mid --n 2` (`--show` 로 먼저 확인).
2. `python bg_pixel.py ../specs/bg_example_street.json [--batch bg_r2]` → `<preview>/{batch}/{place}/`(레이어, 타일셋, `_N`, `check.json`). 원화 레이어 배경은 마젠타 `#FF00FF` 크로마(레이어 `chroma: true` 면 투명으로 뺀다).
3. `check.json`: 이음 seam, 고아 픽셀, 색 수, 캐릭터가 서는 띠 밝기와 스프라이트 대비.
4. view.html·승인 뒤 반영.

## 흔한 실수

| 실수 | 바로잡기 |
|---|---|
| 생성 프롬프트에 "pixel art" 를 넣음 | 원화는 cel shading 일러스트. 픽셀은 pixelize 가 만든다(생성기 픽셀은 크기가 섞인다) |
| 표정 편집본을 또 편집 | 항상 승인된 `__ref__` 원화를 `--ref` 로 |
| 자동 정리로 잡티를 지웠더니 코가 사라짐 | 보호 영역 켠 도구만, `face_nose.py` 로 되돌림, S10 확인 |
| 화남 표정에서 눈썹을 안쪽으로 모음 | 안쪽 끝을 **아래로**만 옮긴다. 미간 칸은 그대로 |
| 남자 얼굴을 다른 인물처럼 줄이거나 눈을 키움 | 비율 고정. 그림체(선·명암·색)만 맞춘다 |
| 픽셀만 보고 "이상한 칸"을 칠함 | 원화 겹침(face_zoom)으로 그 칸 원화를 먼저 본다 |
| 깜빡임 칸에 neutral 눈썹 | 감김 칸에 그 표정 눈썹(blink_cells KEEP) |
| 웃음·화남에 흰 이빨 사각 | 이 0칸. 벌린 입은 소리침·놀람·울음만 |
| pixelize 여러 개 동시 실행 | 하나씩 |
| 스펙 version 을 판 번호로 바꿈 | `"r5"` 그대로 |
| 승인 전에 `--publish` | 미리보기 판까지만. 승인 뒤 반영 |
| 지난 판 폴더에 덮어쓰기 | 새 `_rNN` 폴더 |

## 끝낼 때 남길 것

- `<preview>/<판>/`: `fixed/{key}/`(또는 변환 결과), `REPORT.md`(출발점·원화 파일 이름·검사 수치·질문), `view.html`.
- 사용자에게: view.html 경로, 고를 것·물을 것만. 반영 여부는 사용자 답을 받은 뒤.
