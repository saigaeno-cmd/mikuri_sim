"""スライドの「地図」と書いた枠に、そのページの条件での最適ポート配置の地図（OSM 標準タイルの背景）を入れる。

  python scripts/insert_slide_maps.py --pptx 研究報告.pptx --out 研究報告_地図入り.pptx --data 図用データ.pkl \
      --map 8=S1 9=B5 10=D2 11=S1

--data：{ケースID: 結果（S, assign, init, cands, k, caps, sel, ref）} の pickle（make_research_slides.py と同じ形）。
--map：ページ番号=ケースID。枠（文字が「地図」だけの図形）の位置・大きさに合わせて地図を貼り、枠の文字は消す。
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loaders import load_config, load_network  # noqa: E402
from src.osm_map import port_map  # noqa: E402

NOTE = {"S1": "基本ケース：3か所・容量5台", "B5": "ポート5か所・容量5台", "D2": "3か所・容量10台",
        "A2": "高位24%：3か所・容量5台", "B6": "ポート6か所・容量5台", "B8": "ポート8か所・容量5台"}


def load_results(files) -> dict:
    """pickle を読んで {ケースID: 結果} に。1ケースだけの pickle はファイル名の末尾（prep_b5 → B5）をIDにする。"""
    D = {}
    for f in files:
        d = pickle.load(open(f, "rb"))
        D.update(d if "S" not in d else {Path(f).stem.split("_")[-1].upper(): d})
    return D


def dest_points(cfg) -> list:
    """目的地4か所（駅・イオンは既存ポート、公園・エニタイムは①の固定ポート）。"""
    oc = cfg["opt_time"]
    out = []
    for key, name in (("station", "南栗橋駅"), ("aeon", "イオン"), ("park", "公園"), ("anytime", "エニタイム")):
        p = cfg["destinations"][key].get("port") or oc["dest_ports"][key]
        out.append((name, p["lat"], p["lon"], "#262626"))
    return out


def case_note(cid, R) -> str:
    fl = R.get("sel") or R.get("ref") or {}
    return NOTE.get(cid, cid) + (f"・{fl['合計']}台" if fl else "") + ("" if R.get("sel") else "（参考）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pptx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="pickle（複数可。後のものが優先）")
    ap.add_argument("--map", nargs="+", required=True, help="ページ番号=ケースID")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "osm_tiles"))
    a = ap.parse_args()
    D = load_results(a.data)
    cfg = load_config()
    net = load_network(cfg)
    dests = dest_points(cfg)
    prs = Presentation(a.pptx)
    for item in a.map:
        page, cid = item.split("=")
        s = prs.slides[int(page) - 1]
        frame = next((x for x in s.shapes if x.has_text_frame and x.text_frame.text.strip() == "地図"), None)
        if frame is None:
            print(f"p.{page}：「地図」の枠がありません（スキップ）")
            continue
        R = D[cid]
        cs = R["cands"].iloc[R["S"]]
        note = case_note(cid, R)
        aspect = frame.width / frame.height
        png = port_map(net.houses, R["assign"], list(zip(cs["lat"], cs["lon"])), dests, aspect=aspect,
                       cache_dir=a.cache, width_in=frame.width / 914400, port_note=note)
        pic = s.shapes.add_picture(png, frame.left, frame.top, frame.width, frame.height)
        frame.text_frame.text = ""
        # 枠線を地図の上に見せるため、枠を最前面へ（塗りなし）
        frame.fill.background()
        sp = s.shapes._spTree
        sp.remove(frame._element)
        sp.append(frame._element)
        print(f"p.{page}：{cid}（{note}）の地図を入れました")
    prs.save(a.out)
    print("保存:", a.out)


if __name__ == "__main__":
    main()
