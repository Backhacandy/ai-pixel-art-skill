# 도구 인자표

줄임말: `<tools>` = 스킬의 `tools/`(도구는 여기서 실행), `<art_src>`·`<preview>`·`<portraits>`·`<cg>`·`<manifest>` = 설정 값(`config.example.json`, `tools/aipx_config.py` DEFAULTS).

쓰기 전에 `python <도구> --help` 를 한 번 본다(argparse 도구는 usage, 나머지는 파일 머리 설명). 표에 없는 옵션은 없는 것이다.

## 0. 설정 (aipx_config.py)

- 찾는 순서: 환경변수 `AIPX_CONFIG` → 현재 폴더 `aipx_config.json` → 스킬 폴더 `config.json` → `tools/config.json`. 없으면 현재 폴더 기준 기본값.
- 상대 경로는 설정 파일이 있는 폴더 기준(작업 폴더의 `aipx_config.json` 이면 그 폴더). 스펙·프롬프트처럼 스킬에 든 파일(`face.spec_paths`, `face.blink_spec_dirs`, `prompts_dir`, `specs_dir`, CG 스펙의 `palette`·`portrait_info`, `palette_json`)은 설정 폴더 → 스킬 폴더 → 현재 폴더 순으로 찾는다.
- 주요 키: `art_src, portraits_dir, cg_dir, manifest, preview_dir, fonts_dir, label_font, asset_root, game_dirs, prompts_dir, specs_dir, codex, codex_images, default_bg, bg_overrides, bg_preview, palette_json, spirits, face{keys,out,line_dir,spec_paths,blink_spec_dirs,female,child,main,c_box}, cg{refs,ref_notes}`.
- `game_dirs`(asset_root 아래) 에는 `--allow-assets` 없이 쓰지 않는다.

## 1. 원화 생성 (codex CLI, 표준 라이브러리만)

### gen_codex.py — 포트레이트 원화
```
python gen_codex.py {ref|edit|check|reillust} [key] [labels…] [--n 3] [--ref FILE] [--workers 3]
                    [--design FILE] [--restyle FILE] [--bg gray|auto|chroma|#RRGGBB]
```
| 서브명령 | 하는 일 | 결과 |
|---|---|---|
| `ref KEY --n 4` | 기준 원화 후보. `--design` 이전 기준 그림을 디자인 참고로, `--restyle` 옷·머리·체격만 참고하고 화풍은 style.txt 로 | `<art_src>/{key}/{key}__ref__vNN.png` |
| `edit KEY soft angry … --ref FILE` | 기준 원화 편집으로 표정·깜빡임·말하기. `--ref` 필수, 라벨마다 1장. `prompts/{label}.txt` 가 있으면 그 파일을 프롬프트로 | `<art_src>/{key}/{key}__expr__{label}__vNN.png` |
| `reillust KEY` | `prompts/reillust_{key}.txt` 로 다시 그리기 | `{key}__reillust__vNN.png` |
| `check` | 생성 없이 얼굴 묶음 배정 검사(face_groups.json) | 출력만 |

- 프롬프트: `prompts/style.txt`({BG}·{FACE}) + `face/{묶음}.txt` + `{key}.txt`. 편집은 `edit.txt`({EXPR}) 또는 `edit+{key}.txt`, 표정 문구는 `expressions.json` 의 `"{expr}+{key}"` → `"{expr}"` 순.
- 막는 것: young·heroine 이 아닌 묶음에 미소녀 문구(pretty, cute, girl, no wrinkles…)가 있으면 거부. `--bg auto` 는 인물 색이 기본 회색과 ΔE<20 이면 크로마(#00FF00/#FF00FF 중 먼 쪽).
- 호출: `codex exec [-i 참고그림…] --skip-git-repo-check -s read-only -` (프롬프트는 stdin). 결과는 설정 `codex_images`(기본 `~/.codex/generated_images/<session>/`)의 최신 png 를 복사. 실패 시 1번 재시도.
- 기록: `prompts/generation_log.jsonl` (t, key, kind, label, file, inputs, sec, tokens, prompt).

### cg_gen.py — CG 원화 (1536×1024)
```
python cg_gen.py KEY [--n 4] [--workers 4] [--show] [--edit 후보.png --fix "영어 지시" [--label fix]]
```
- KEY 는 `cg_` 를 뺀 이름(예: `example_meeting` → `prompts/cg/cg_example_meeting.json`, 결과 `cg_example_meeting__v01.png`).
- 프롬프트: `prompts/cg/cg_{key}.json`(scene, light, bg, refs, ref_note) + `prompts/cg/cg_common.txt`. 참조 그림 = json `refs` 또는 설정 `cg.refs[key]`(art_src 기준).
- `--edit` 는 고른 후보 1장만 입력(체인 금지). 금지어(실존 작가·스튜디오·작품 이름)가 있으면 종료.
- 결과: `<art_src>/cg/cg_{key}__vNN.png`, 편집은 `cg_{key}__{label}__vNN.png`.

### bg_gen.py — 배경 원화 레이어
```
python bg_gen.py PLACE LAYER [LAYER…] [--n 1] [--jobs 3] [--show]
```
- 프롬프트: `prompts/bg/bg_{place}.json`(layers.{레이어}.{layer, refs}) + `prompts/bg/bg_common.txt`({LAYER}). 금지어: 실존 작가·스튜디오·게임 이름, "in the style of".
- 결과: `<art_src>/bg/bg_{place}__{layer}__vNN.png`.

## 2. 픽셀화

### pixelize.py — 포트레이트·CG 변환 (cv2·numpy·PIL·scipy·skimage·sklearn)
```
python pixelize.py {portrait|cg} SPEC --out DIR [--method area|nearest|mode|mode_line] [--compare]
                   [--allow-assets] [--publish GAME_DIR]
```
- 예: `python pixelize.py portrait ../specs/example_hero_r1.json --out <preview>/face_r1/example_hero --compare`
- 기본 `--method mode_line`. 스펙 `version` 이 r1·r2·b1·r3·r4·r5 면 지금 흐름(`run_portrait_r1` + r3fix G11~G13). **그 밖 값은 구형 흐름 → version 은 `"r5"` 로 둔다.**
- 결과(`--out`): `por_{key}_base.png`(base 띠)·`por_{key}_neutral.png`(기본 얼굴 160²)·표정 `por_{key}_{표정}.png`·각 `_M.png`·glow, `por_{key}.info.json`·`palette_{key}.json`(+`.png`), `gates_{key}.json`, `anchors_proposal_{key}.json`, `stages_{key}_face_x8.png`·`methods_{key}_x4.png`, `--compare` 면 `cmp_{key}_{name}_x4.png`(원화|직후|보정).
- 게임 폴더(`--publish`·manifest_add)로는 info.json `files` 의 그림만 복사한다: `por_{key}_base`·`por_{key}_neutral`·표정 각각과 그 `_M`(glow 가 있으면 glow).
- 제안 앵커: `eye_box` = 깜빡임 칸 차이 영역, `mouth_box` = talk 칸 차이 영역. talk 차이가 눈 상자까지 닿으면 `mouth_box` 위끝을 `eye_box` 아래끝으로 자르고 원래 값을 `_mouth_box_talkdiff` 에 남긴다([주의] 출력).
- 게임 폴더는 `--allow-assets` 없이 거부. `--publish` 는 자동 검사 `gates_{key}.json` 의 `pass`(G1~G10·J9, R6 은 스펙에 있을 때 — 하나라도 실패하면 거짓)가 참일 때만 복사하고 매니페스트 `por_{key}` 항목을 만들거나 갱신, 실패 시 종료코드 2.

### manifest_add.py — 판을 게임 포트레이트·매니페스트에 넣기
```
python manifest_add.py KEY --from <preview>/face_r1/KEY [--allow-assets] [--accept-fail] [--anchors]
```
- `por_{KEY}.info.json` 의 files 를 `<portraits>/KEY/` 로 복사하고 `<manifest>` 의 `por_KEY` 를 만들거나 갱신(형식 references/formats.md 2절).
- `gates_{KEY}.json` 실패면 `--accept-fail`(사용자 예외 승인·시험용) 없이 종료코드 2. 게임 폴더는 `--allow-assets` 없이 거부.
- blink_cells·face_* 는 이 항목이 있어야 돈다.
- `anchors.mouth_box` 위끝이 `eye_box` 아래끝보다 위면 [주의] 를 낸다. 마스코트형 작은 캐릭터처럼 일부러 겹친 게 아니면 고치거나 `--anchors` 로 새 제안값을 넣는다(겹쳐도 blink_cells·face_check 는 뺨 색을 눈 상자 아래 띠에서 잡아 돈다).
- 스펙 주요 키(`specs/example_hero_r1.json`): `version, key, label, kind, ss, colors, palette_merge_de, target{eye_mid,face_w,face_w_min,face_cx,eye_dy_max}, age, spirit, eye_box_k, src_dir, base, expressions{표정:파일}, talk, blink, landmarks{eye_l,eye_r,mouth,chin,face_l,face_r}(원화 px), cloth_probe_src, hair_hex, hair_colors`. 선택: `touchup_final[{px,from,to,frames}], alpha_from, pin, g8_ref, neutral_exception`.

### cg_pixel.py — CG 640×360 변환·검사
```
python cg_pixel.py SPEC --out DIR [--publish <cg> --allow-assets]
```
- 결과(`{key}` = 스펙 `key`, 예 `cg_example_meeting`): 게임용 `{key}.png`(640×360)·`{key}_M.png`(R 빛·G 발광 인물·B 그 외곽선), `palette_{key}.json`, `mask_{key}_debug.png`(인물 마스크 확인용), `gates_{key}.json`·`log_{key}.json`, `sil_{key}_x2.png`(실루엣 두께), `cmp_{key}_x2.png`(원화 대조), 배치 시트 `layout_1080p_{key}_{a,b}.png`(+`_guide`).
- `--publish <cg> --allow-assets` 는 `gates_{key}.json` 의 `pass` 가 참일 때만 `{key}.png`·`{key}_M.png` 를 복사하고, 실패면 종료코드 2.
  - 얼굴 확대 `face_{key}_{인물id}_x6.png`·단계 비교 `stages_{key}_{인물id}_x4.png` 는 스펙 `faces[]` 에 그 `id` 의 얼굴 랜드마크가 있는 인물마다 1장씩 생긴다(얼굴 없는 인물·소품은 없음).
  - `layout_1080p_{key}_c.png`(대사 시트)는 스펙 `layout.lines` 가 있을 때만 생긴다 — 첫 줄이 `_c`, 둘째 줄부터 `_c2`·`_c3`….
- 스펙 예시 `specs/cg_example_meeting.json`: `figures[].palette`·`portrait_info` 는 그 인물 포트레이트 판 결과 파일(설정 파일 폴더 기준 상대 경로, 없으면 종료). 먼저 그 인물의 `pixelize.py portrait` 를 돌린다.
- 선택 키: `spirit`(발광 색 이름 — 설정 `spirits` 또는 `palette_json` 의 spirits 에서 찾음, 없으면 기본 등불 빛 색), `spirit_colors`({core,glow,shade,accent,form} 직접), `layout`({narration, lines[{name, text, portrait, expr, name_style}]} 배치 시트 글, 없으면 빈 시트).
- 요약: `python cg_gates_summary.py <gates json 경로 1개>`.

### bg_pixel.py — 배경 레이어·타일·_N
```
python bg_pixel.py SPEC [--batch 판이름]
```
- 출력 `<preview>/{--batch 또는 설정 bg_preview}/{place}/`. 스펙의 상대 경로는 설정 `asset_root`·`art_src/bg` 기준. `check.json`(표준 JSON): seam·orphan·색 수·band_L. 이음 자리 두 열이 모두 투명하면(가장자리가 빈 far 레이어 등) seam 값은 `null`.
- 레이어 `env_{place}_parallax_{suffix}.png` 는 늘 쓴다. `layers.{이름}.normal: true` 인 레이어만 `…_{suffix}_N.png`(노멀맵)도 쓴다.
- 스펙에 `tiles` 가 있을 때만 `env_{place}_tileset.png` 를 만든다. 키: `src`(art_src/bg 기준), `base`(지금 타일셋, asset_root 기준), `top`·`fill`(덮을 칸 번호, 16열), `lip`([턱 RGB, 그늘 RGB]), 선택 `gain`·`contrast`. `{base}_N.png` 가 있으면 바꾼 칸만 새로 계산한 `env_{place}_tileset_N.png` 도 쓴다. 예시 스펙에는 `normal`·`tiles` 가 없어 레이어 PNG 와 check.json 만 나온다.

## 3. 깜빡임

### blink_cells.py — 표정별 감김 칸 (blink.per_expr)
```
python blink_cells.py SPEC             # 칸 만들기 + 검사 → <preview>/{batch}/blink_per_expr/{key}/
python blink_cells.py SPEC --publish   # 모든 칸 검사 통과 시 <portraits> + <manifest> (승인 뒤만), 하나라도 실패면 반영 없이 종료코드 2
```
- 스펙 예시 `specs/blink_example_hero.json`. 키: `key, skip, exprs{표정:{grow,tilt,keep,from_b2,clear}}, batch, defaults, arc_color, keep_disabled_on`. 다른 폴더의 스펙은 설정 `face.blink_spec_dirs` 에 더한다.
- 검사: G11(감김: 흰자·홍채 0) · G12 · G13 · LINE1PX · KEEP(표정 눈썹·홍조 유지) · NEWFRAG 0 · ALPHA(eye_box 전부 불투명).

## 4. 검사·대조 (원화와 겹쳐 보기)

출력 판 이름 = 환경변수 `FACE_OUT` → 설정 `face.out`. 대상 인물 = 인자 → 설정 `face.keys`. 인물 스펙 = 설정 `face.spec_paths[key]` → `specs/{key}_r1.json`.

| 도구 | 명령 | 하는 일 |
|---|---|---|
| face_common.py | (import 전용) | 단계(stage: orig·line·face·prev:<판>) 그림 읽기, 코·입 보호 칸 |
| face_ref.py | `python face_ref.py KEY…` | 원화를 160² 좌표로 맞춘 비교 그림 → `<preview>/<판>/_work/ref/{key}_{name}.png` |
| face_zoom.py | `python face_zoom.py KEY VIEW[,VIEW…] [--stage line\|face] [--box x0,y0,x1,y1] [--S 12] [--noref] [--tag T]` | 눈·눈썹 좌표 격자 확대 + 같은 자리 원화 → `_work/zoom_{key}_{view}{T}.png`. VIEW 없이 부르면 사용법을, 없는 VIEW 를 주면 있는 VIEW 목록을 내고 종료코드 2. VIEW = `base_N`(베이스 띠 칸 N, 예 `base_0`)·표정 이름(매니페스트 expressions)·`{표정}_blink2`(**`blink_cells.py … --publish` 로 깜빡임 칸을 넣은 뒤에만** 있다) |
| face_check.py | `python face_check.py [--stage …] [KEY…]` | EYE_NOISE·EYE_FRAG·LID_GAP·EYE_ASYM·BROW_GAP·BROW_THICK·SPUR·MISCOLOR → `detect_{stage}.json/.md` |
| face_verify.py | `python face_verify.py [KEY…]` 후 `--merge` | 보정 전·후 같은 검사(per_expr G11~13, G4, G5, hairskin, BOXM…) → `_work/checks/{key}.json` → `--merge` 로 `checks.json` PASS/FAIL. 검사가 예외로 끝나면 그 인물을 `pass:false`·`error` 로 남기고 종료코드 1(`--merge` 도 error 가 있거나 결과가 없으면 1). 설정 `face.main` 에 없는 인물은 눈 상자를 불투명 칸에 맞춰 좁혀 잰다(`face.c_box` 는 main 인물 중 좁힐 것). blink.per_expr 가 아직 없으면 blink_cells 가 만든 칸으로 잰다 |
| face_ratio.py | `python face_ratio.py [--stage …] [KEY…]` | 원화와 픽셀의 얼굴 폭·눈 높이·턱·머리 비율(±2%) → `<preview>/<판>/ratio_{stage}.json`(KEY 를 주면 그 인물 항목만 갱신) |
| face_gap.py | `python face_gap.py [--stage …] [KEY…]` | 미간(두 눈 안쪽 끝 사이 빈 열) — 원화와 같거나 넓어야 → `<preview>/<판>/gap_{stage}.json`(KEY 를 주면 그 인물 항목만 갱신) |
| face_nose.py | `FACE_OUT=<판> python face_nose.py [KEY…]` | 지워진 코·입 칸을 보정 전 값으로 되돌림 → `<preview>/<판>_nose/` + view.html |
| r3fix.py | (pixelize 가 import) | G11 눈·G12 선 연결·G13 외곽선 두께 보정 |
| cg_gates_summary.py | `python cg_gates_summary.py GATES.json` | CG 검사 요약 |

## 5. 손보정 판 스크립트 (포함 안 됨, 직접 만든다)

이름 `face_rNN_이름.py` + `face_rNN_이름.json`. 상수 `SRC = 앞 판 fixed`, `OUT = <preview>/face_rNN_이름`. 명령 예:
- `zoom KEY 대상[@표정] x0 y0 x1 y1 [배율]` — 원화|base|앞판|새판 확대(face_ref·face_common 사용)
- `txt KEY 대상 x0 y0 x1 y1` — 칸 색 글자표
- `run [keys]` — json 작업(칸 칠하기·옮기기·바꾸기) 적용, base 에서 바꾼 색은 표정·깜빡임 칸에도 전파
- `view` — view.html

## 6. 오류와 종료코드

- 잘못된 입력(없는 스펙·설정 파일, 깨진 JSON, 매니페스트에 없는 KEY, 없는 VIEW·라벨·레이어)은 Traceback 없이 `[오류] …` 로 끝난다. `[오류]`·`[거부]`·`[중단]` 문구는 stderr 로 나온다.
- 있는 것 목록은 매니페스트 KEY(`있는 키: …`)·face_zoom VIEW(`있는 VIEW: …`)·bg_gen 장소·레이어에만 붙는다. 스펙 JSON 안에 필요한 키가 빠지면 `[오류] 없는 키입니다: 'landmarks'` 처럼 키 이름만 나온다.
- 종료코드:

| rc | 경우 |
|---|---|
| 1 | 입력 오류(위 `[오류]`), `[거부]`(게임 에셋 폴더에 쓰는데 `--allow-assets` 없음) |
| 2 | 사용법 오류(인자 빠짐·틀린 옵션·argparse 오류, face_zoom 의 VIEW 없음·없는 VIEW, gen_codex edit 의 `--ref` 없음) |
| 2 | `[중단]` 검사 실패로 반영 안 함(pixelize·cg_pixel `--publish`, manifest_add(`--accept-fail` 없음), blink_cells `--publish`) |
- `AIPX_DEBUG=1` 이면 오류를 감싸지 않고 Traceback 을 그대로 보인다.

## 7. PC 제약

- scipy·sklearn 불러오기만 수십 초. pixelize 는 인물당 수 분.
- **pixelize·cg_pixel 은 한 번에 하나.** 여러 개 동시에 돌리면 MemoryError 가 날 수 있다. 생성(codex)은 `--workers` 로 병렬 가능.
