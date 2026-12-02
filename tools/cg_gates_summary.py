"""cg_pixel 검사 결과(gates_{key}.json) 요약 출력.
  python cg_gates_summary.py <preview>/<판>/<key>/gates_<key>.json
"""
import json
import sys

import aipx_config as C


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    g = C.load_json(sys.argv[1], "CG 검사 결과 파일")
    if not isinstance(g, dict) or not {"key", "pass", "items"} <= set(g):
        C.fail(f"CG 검사 결과(gates_KEY.json) 형식이 아닙니다: {sys.argv[1]} — cg_pixel.py 가 만든 gates_<key>.json 을 준다")
    print(g["key"], "PASS" if g["pass"] else f"FAIL {g['failed']}")
    for k, v in g["items"].items():
        if k.startswith("FIG_"):
            print(f" {k}: pass={v['pass']} closed={v['outline_closed']} thick={v['thickness']} black={v['black_edge_px']} "
                  f"orph={v['orphans']} {v['orphan_samples'][:3]} clumps={v['hair_clumps_info']}")
            cs = v.get("COSTUME_SKIN", {})
            print(f"   COSTUME_SKIN pass={cs.get('pass')} skin_ramp_px={cs.get('skin_ramp_px')} costume_px={cs.get('costume_px')} ramp={cs.get('costume_ramp')}")
            hf = v.get("HAND_FRAGMENTS", {})
            print(f"   HAND_FRAGMENTS pass={hf.get('pass')} frags_le2={hf.get('frags_le2')} {hf.get('samples', [])[:4]} finger_w_min={hf.get('finger_w_min')} n_fingers={len(hf.get('fingers', []))}")
            sp = v.get("SKIN_SPECKLE", {})
            print(f"   SKIN_SPECKLE pass={sp.get('pass')} clumps={sp.get('clumps_1to3')} {sp.get('samples', [])[:4]}")
            od = v.get("OUTLINE_DARK", {})
            print(f"   OUTLINE_DARK pass={od.get('pass')} ratio={od.get('ratio')} boundary={od.get('boundary_px')} {od.get('samples_640', [])[:4]}")
            f = v.get("face")
            if f:
                print(f"   G6 {f['G6']}")
                g11 = f["G11"]
                print(f"   G11 pass={g11['pass']} lr={g11['lr']} lash_frags={g11['lash_frags_n']}")
                for e in g11["eyes"]:
                    print("     ", {x: e.get(x) for x in ("role", "hl_blobs", "iou", "iris_parts", "pupil_px", "iris_h", "iris_w",
                                                         "open_w160", "foreign_px", "foreign_samples", "pass_cg")})
                g12 = f["G12"]
                print(f"   G12 pass={g12['pass']} closed={g12['a_outline_closed']} gaps={g12['b_gaps_face']} {g12['b_gap_samples'][:3]}"
                      f" frags={g12['c_frags_face']} brows={g12['d_seethrough_brows']} jaw={g12['e_jaw'].get('ratio')} "
                      f"covered={g12['e_jaw'].get('hand_covered_pts')}")
                g13 = f["G13"]
                print(f"   G13 pass={g13['pass']} {g13['thickness']} 2x2={g13['inner_2x2']} mouth2x2={g13['mouth_2x2']}")
                print(f"   BLUSH pass={f['BLUSH']['pass']} rows={f['BLUSH']['nose_rows']}")
                ff = f.get("FACE_FRAGMENTS", {})
                print(f"   FACE_FRAGMENTS pass={ff.get('pass')} face_x_hand_px={ff.get('face_x_hand_px')} frags_le2={ff.get('frags_le2')} hand_info={ff.get('hand_boxes_frags_le2_info')}")
                print(f"   SAME pass={f['SAME']['pass']} cg={f['SAME']['cg']} diff={f['SAME']['diff']}")
        elif isinstance(v, dict):
            print(f" {k}: {json.dumps(v, ensure_ascii=False)[:400]}")


if __name__ == "__main__":
    C.cli_main(main)
