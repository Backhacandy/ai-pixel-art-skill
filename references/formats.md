# 파일 형식과 이름

도구가 이 형식을 전제로 읽고 쓴다. 게임 쪽 불러오기 코드는 이 형식에 맞춰 직접 만든다.

## 1. 게임용 포트레이트 (`<portraits>/{id}/`)

| 파일 | 크기 | 내용 |
|---|---|---|
| `por_{id}_base.png` | 1120×160 (160×160 7칸) | 0 = 베이스(몸·옷·머리·neutral 얼굴, 불투명). 1~3 = 깜빡임 오버레이(반감김 → 감김 → 거의 뜸, `eye_box` 안만). 4~6 = 입 오버레이(다묾 → 반 벌림 → 벌림, `mouth_box` 안만) |
| `por_{id}_{expr}.png` | 160×160 | 표정 오버레이. neutral 과 다른 칸(눈·눈썹·입 둘레)만 담고 나머지 투명. 게임은 base 칸 0 위에 알파 합성 |
| `por_{id}_{expr}_blink2.png` | 160×160 | 표정별 감김 칸(blink per_expr). eye_box 안 전부 불투명 |
| `*_M.png` | 같은 크기, 불투명 RGB | R = 발광, G = 금속, B = 림 |
| `por_{id}_base_glow.png` | 164×164 (사방 2px) | 발광 인물의 Glow 층 |

- 7칸은 표정 7종이 **아니다**. 게임은 칸 0을 바탕으로 쓰고 1~6은 깜빡임(예: 10fps)·말하기 애니메이션에 쓴다.
- 표정 오버레이는 `face_box`(눈썹 위 4px ~ 턱 아래 2px, 귀 포함) 밖을 투명으로 둔다. 예외(손으로 얼굴 가림 등)는 인물마다 정해 적는다.
- 알파는 0·255만. 반투명(번짐·유령 효과)은 그림에 굽지 않고 Glow 층·표시 설정으로 한다.

## 2. 매니페스트 (`<manifest>`, JSON)

blink_cells·face_* 도구와 게임이 읽는 인물 목록. `{ "por_{id}": 항목, … }`.

```json
{
 "por_example_hero": {
  "folder": "Assets/Sprites/Portraits/example_hero/",
  "size": [160, 160],
  "base": {"file": "por_example_hero_base.png", "mask": "por_example_hero_base_M.png"},
  "expressions": {"soft": "por_example_hero_soft.png", "surprised": "por_example_hero_surprised.png", "sad": "por_example_hero_sad.png"},
  "blink": {"frames": [1, 2, 3], "disabled_on": ["soft"], "per_expr": {"surprised": "por_example_hero_surprised_blink2.png"}},
  "talk": {"frames": [4, 5, 6]},
  "anchors": {"eye_box": [64, 58, 50, 19], "mouth_box": [88, 93, 12, 8], "coord": "px, 좌상단 원점 [x,y,w,h]"}
 }
}
```

만드는 법(직접 쓰지 않는다):
- `pixelize.py portrait … --publish <portraits>/{id} --allow-assets` — 검사 통과 시 파일 복사와 함께 항목을 만들거나 갱신한다.
- `manifest_add.py {id} --from <pixelize --out 폴더> --allow-assets [--accept-fail] [--anchors]` — 같은 일을 따로. 검사 실패를 예외 승인했을 때·시험할 때.
- 두 도구 모두 `por_{id}.info.json` 으로 `base`·`expressions` 를 채우고, 새 항목의 `anchors` 는 pixelize 제안값(`anchors_proposal`), `blink.disabled_on` 은 깜빡임 스펙의 `skip` 표정으로 시작한다. 이미 있는 항목의 `blink`(per_expr·disabled_on)·`anchors`·그 밖의 키는 지킨다(`--anchors` 를 주면 anchors 를 바꾼다).
- `blink.per_expr` 는 `blink_cells.py … --publish` 가 채운다. `folder` 는 설정 파일 폴더 기준 상대 경로(도구는 마지막 폴더 이름만 쓴다).

- `expressions`: 인물마다 필요한 표정 키 목록. 이 목록을 그대로 만든다.
- `anchors.eye_box`, `anchors.mouth_box`: 얼굴 크기가 바뀌면 인물마다 다시 잰다.
- `blink.per_expr`: 표정마다 감김 칸을 따로 쓸 때. 감김 칸에는 **그 표정의 눈썹**을 넣는다.
- `blink.disabled_on`: 깜빡이지 않는 표정(감은 눈 표정 등). 표정의 절반까지만.

## 3. 깜빡임·입 칸 만드는 법

- 원화 편집으로 "눈 감음" 1장, "입 벌림" 1장만 만든다(`blink_closed`, `talk_open`).
- 픽셀화 뒤 `eye_box`·`mouth_box`만 잘라 각각 칸 2(감김)·칸 6(벌림)에 넣는다.
- 중간 칸(1·3, 4·5)은 픽셀 단계에서 만든다(위 눈꺼풀 행 1~2px 내림, 입 세로 1px).
- 눈이 없는 인물(마스코트형 작은 캐릭터·빛 덩어리 등)은 발광 점 밝기 변화로 대신하거나 깜빡임 칸을 비운다.

## 4. 원화 파일 (`<art_src>`, git 밖 권장)

| 이름 | 뜻 |
|---|---|
| `{id}/{id}__ref__v{nn}.png` | 기준 원화(neutral). 승인 뒤 바꾸지 않는다 |
| `{id}/{id}__expr__{expr}__v{nn}.png` | 표정 편집본(기준 원화를 직접 편집) |
| `{id}/{id}__expr__blink_closed__v{nn}.png` | 깜빡임 원본(눈 감음) |
| `{id}/{id}__expr__bg_chroma__v{nn}.png` | 크로마 배경 편집본(`alpha_from` 용) |
| `{id}/{id}__reillust__v{nn}.png` | 다시 그리기 후보 |
| `{id}/{id}__extra__{키}__v{nn}.png` | 별도 파일(홍조층·손만 그림 등) |
| `cg/cg_{cg_key}__v{nn}.png` | CG 원화 |
| `bg/bg_{place}__{layer}__v{nn}.png` | 배경 원화 |

- 버전 `v{nn}` 은 올리기만 한다. 덮어쓰지 않는다.
- 크로마 배경: 포트레이트 원화는 초록 `#00FF00`, 머리·옷이 초록·회색에 가까우면 마젠타 `#FF00FF`(pixelize 가 둘 다 뺀다). 배경 원화 레이어(`bg/…`)는 늘 마젠타 `#FF00FF` — bg_pixel 은 레이어 `chroma: true` 일 때 마젠타만 투명으로 뺀다. 게임판은 투명.

## 5. 판(회차) 폴더와 이름

결과는 `<preview>/<판 이름>/` 에 둔다.

```
<preview>/<판 이름>/
  fixed/{id}/        게임과 같은 이름·형식의 결과(base·표정·_M·glow)
  REPORT.md          출발점·원화 파일 이름·검사 수치·판정·질문
  view.html          확대 비교 화면
  _work/             face_* 도구의 중간 그림(ref, zoom, checks)
```

- 이름 = `<묶음>_r<번호>[_<꼬리>]`. 번호는 같은 묶음 안에서 하나씩 올린다. 지난 판을 덮어쓰지 않는다.
  - 예: `face_r1`, `face_r2_brow`, `face_r3_nose`, `blink_r1`, `cg_r1`, `bg_r1`
- 어느 판이 최신 출발점인지는 REPORT.md 에 적고, 다음 판 스크립트의 `SRC` 에 그 판을 쓴다(설정 `face.line_dir`, `--stage prev:<판>`).
