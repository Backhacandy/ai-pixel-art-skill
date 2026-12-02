# 원화 프롬프트

실제 파일: 스킬의 `prompts/`(또는 설정 `prompts_dir`). gen_codex.py·cg_gen.py·bg_gen.py 가 읽는다.

## 1. 생성 규격

| 대상 | 크기 | 규칙 |
|---|---|---|
| 포트레이트 원화 | 1024² | 머리~가슴 중간 흉상, 3/4 우향(facing right, 약 25°), 좌상단 45° 광원, 단색 배경, 효과·글자 금지 |
| CG 원화 | 1536×1024 | → 1536×864 크롭 → 640×360 |
| 배경 원화 | 1536×1024 가로 | 레이어별 |

- **"pixel art" 를 그리게 하지 않는다.** 원화는 `Polished anime character illustration: clean cel shading, not pixel art…`(style.txt). 픽셀은 pixelize 가 만든다(생성기가 그린 픽셀은 크기가 섞인 mixel 이 된다).
- 배경: 기본 `--bg gray`. 인물 색이 회색에 가까우면 `--bg auto` 또는 `chroma`(초록 #00FF00, 머리·옷이 초록이면 마젠타 #FF00FF). 게임판은 투명.
- 아이·아이 형상 인물: `Modest, childlike, non-sexualized` 를 반드시 넣는다. 성적 표현 금지.
- 실존 작가·스튜디오·작품 이름, "in the style of" 금지(cg_gen·bg_gen 은 코드로 막는다).

## 2. 파일 구성

| 파일 | 역할 |
|---|---|
| `style.txt` | 공통 스타일. `{BG}`·`{FACE}` 자리. 한 번 정하면 바꾸지 않는다 |
| `face/{young,heroine,male,mature,plain}.txt` | 얼굴 묶음 문구. 끝에 공통 꼬리 문장 |
| `face_groups.json` | `{key: 묶음}`. `gen_codex.py check` 로 배정 확인 |
| `{key}.txt` | 인물 파일(Subject 이하 틀). 예: `example_hero.txt` |
| `edit.txt`, `edit+{key}.txt` | 표정 편집 틀(`{EXPR}`) |
| `expressions.json` | `{표정: 영어 문장}`, 인물 전용은 `"{표정}+{key}"` 키, `signal`(G5 표정 신호) |
| `{label}.txt`, `reillust_{key}.txt` | 표정 하나 전용 프롬프트, 다시 그리기 |
| `cg/cg_common.txt`, `cg/cg_{key}.json` | CG 공통 틀({SCENE}·{LIGHT}·{BG}) + 장면 |
| `bg/bg_common.txt`, `bg/bg_{place}.json` | 배경 공통 틀({LAYER}) + 레이어 |
| `generation_log.jsonl` | 생성 기록(도구가 씀) |

## 3. 얼굴 묶음 공통 꼬리

```
Rendering is exactly the same as the rest of the series: smooth soft face planes with no wrinkles,
no cheekbone lines, no nasolabial lines, no marks, moles or spots (except the age signs listed below);
the nose is only a small shadow; the jaw is shown by the outline, not by inner lines; clean thin eyebrows.
```
- male: `Keep the face length, face width and eye position exactly as in the attached image of this character.` — 비율 고정 문장. 지우지 않는다.
- plain·mature 에 "without idealizing…", "not as a young anime face" 같은 문장을 넣지 않는다(그림체가 어긋난다).

## 4. 인물 파일 틀

```
Subject: {나이·형상}, {역할}; {성격 2~3단어}. This is {his/her} neutral base expression: {눈썹}, {눈}, {입}.
Face shape: {형용사 1~2개}; not {피할 것 1개}.
Hair: {색} hair (#{기본}, shadows #{그늘}, highlights #{광택}) in {커트}: {외곽 한 줄},
  in a few big clean clumps, no spiky or upward-sticking strands, no antenna strands, no thin loose strands
  across the face; {귀·앞머리 위치}.
Eyes: {색} eyes (#{홍채}) with a 3-step {색} gradient, {뜬 정도}; {calm|sharp|gentle|tired}
  shown only by the shape of the upper eyelid line; a dark pupil and a white catchlight inside the iris; {눈썹}.
Clothes: {옷 2~3개, 각 #색}, each in one solid flat color (no pattern); {소품 1개까지}. Modest{아이: ", childlike, non-sexualized"}.
Body: {성인 "about two and a half face widths wide" / 아이 "a small child's narrow shoulders, about two face widths"}.
Do not draw glow, {자주 생기는 오류 1~2개}.
```
- `Face shape` 실루엣 형용사(square/heavy/hooked/broad/flat/bulky…)는 **2개까지**.
- 캐릭터 설정 고정 항목(머리색·길이·소매·앞머리·흉터 위치 등)은 빠짐없이 넣는다.
- 앞머리가 눈썹을 덮는 인물: `eyebrows hidden under the bangs, no see-through hair`.
- 예시: `prompts/example_hero.txt`(가상 인물, 20세 등대지기 견습생).

## 5. 기준 원화 다시 뽑기 — 참고 그림

- `gen_codex.py ref KEY --design 지금기준원화.png` : 이전 기준 그림의 화풍·얼굴형을 지키며 새로.
- `gen_codex.py ref KEY --restyle 지금기준원화.png` : 옷·머리·체격만 참고, 화풍은 style.txt 로 새로.
- 남자 인물은 지금 기준 원화를 참고 그림으로 **반드시** 넣는다(얼굴 길이·폭·눈 위치 ±2%).
- `--design`/`--restyle` 은 1장만 받는다. 그림체 기준 시트를 두 번째 그림으로 넣고 싶으면 도구를 고쳐야 한다. 그때 넣을 문장:
  `Use the second image only for line, shading, color, hair and catchlight rendering. Do NOT copy the eye size, face roundness, nose, mouth or body proportions.`

## 6. 표정 편집 (기준 원화만 입력, 체인 편집 금지)

공통 틀(`edit.txt`):
```
Edit this image. Keep the same character, same pose, same framing, same camera, same lighting, same colors,
same hair, same clothes and the same background. Do not move or resize the head.
Change only the facial expression: {EXPR}.
```

`expressions.json` 예시 값 중 주의할 것:
- `soft`: 감은 호 눈 + 다문 입 웃음(홍채가 보이는 반달 금지).
- `angry`: 예시 문구의 "clenched teeth", "a crease between the brows" 는 이 0칸·미간 규칙과 충돌한다. 다시 뽑을 때는 `prompts/angry.txt`(있으면 edit 가 우선 사용)나 문구를 "mouth closed in a tight line, inner ends of the eyebrows lowered, no crease between the brows" 쪽으로 쓴다.
- `pain`: "clenched teeth showing only one thin line" → 픽셀에서는 꺾인 입선(이 칸 0)으로 정리.
- `blink_*`·`talk_*` 는 base 띠 깜빡임·입 칸의 원본이다.

표정 규칙(문구보다 우선):
- **이는 기본 0칸.** 웃음·비웃음·아픔·부끄러움·화남 모두 입을 다문다. 아픔·이 악묾은 꺾인 입선. 입을 벌리는 것은 소리침·놀람·울음뿐(입 안은 순검정 아닌 입 안 색 1~2단).
- **홍조는 정한 인물만.** 나머지 인물의 embarrassed·soft·sad 에서는 "no blush" 를 프롬프트에 쓴다.
- 감정은 입보다 눈 둘레로: 눈꺼풀 1~2칸 > 눈썹 각도(미간 칸은 더하지 않는다) > 입꼬리 > 시선 > 몸짓.
- 인물마다 필요한 표정 키는 매니페스트 `expressions` 목록 그대로.

## 7. CG·배경 프롬프트

- CG: `prompts/cg/cg_{key}.json`(scene, light, bg, refs, ref_note) + `cg_common.txt`. 장면은 대본 지문에서 가져온다. 등장인물 확정 기준 원화를 참조 그림으로 넣고 `the same characters as the reference images: same faces, hair colors, eye colors and clothes` 를 붙인다. 원화에서 얼굴 폭 ≥96px(픽셀화 뒤 ≥40). 예: `cg_example_meeting.json`.
- 배경: `prompts/bg/bg_{place}.json`(layers.{레이어}.{layer, refs}) + `bg_common.txt`({LAYER}). 타일 레이어는 "left edge and right edge must match exactly" 를 넣는다. 예: `bg_example_street.json`.
