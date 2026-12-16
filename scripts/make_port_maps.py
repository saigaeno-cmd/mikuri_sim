"""ケースごとのポート配置の地図（OSM 標準タイルの背景）を PNG で保存する。

  python scripts/make_port_maps.py --data D2.pkl prep_b6.pkl --case D2 B6 --out data/output/thesis/maps

--data・ケースIDの読み方は insert_slide_maps.py と同じ。ポートの下に容量と初期配置の台数を書く。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.insert_slide_maps import case_note, dest_points, load_results  # noqa: E402
from src.loaders import load_config, load_network  # noqa: E402
from src.osm_map import port_map  # noqa: E402

# ポートごとの色（住宅の色分けが見分けやすいよう、色相を離す）
PAL = ["#1A2B80", "#D9730D", "#0F8C7A", "#7B3FA0", "#C62828", "#2E7D32", "#6D4C41", "#0277BD"]
NAME = {"S1": "基本_3か所_容量5台", "D2": "3か所_容量10台", "B5": "5か所_容量5台", "B6": "6か所_容量5台",
        "B8": "8か所_容量5台", "A2": "高位24%_3か所_容量5台"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--case", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "output" / "thesis" / "maps"))
    ap.add_argument("--aspect", type=float, default=4 / 3)
    ap.add_argument("--width", type=float, default=8.0, help="幅（インチ、300dpi）")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "osm_tiles"))
    a = ap.parse_args()
    D = load_results(a.data)
    cfg = load_config()
    net = load_network(cfg)
    dests = dest_points(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cid in a.case:
        R = D[cid]
        cs = R["cands"].iloc[R["S"]]
        k = len(R["S"])
        dn = R["init"][k:].sum(axis=1)                 # 目的地側ポートの初期配置（dests と同じ順）
        ds = [(n + (f"（初期{int(dn[i])}台）" if i < len(dn) and dn[i] else ""), *rest) for i, (n, *rest) in enumerate(dests)]
        png = port_map(net.houses, R["assign"], list(zip(cs["lat"], cs["lon"])), ds, aspect=a.aspect,
                       cache_dir=a.cache, width_in=a.width, port_note=case_note(cid, R),
                       palette=PAL, labels=[f"容量{c:.0f}・初期{int(n)}台" for c, n in zip(R["caps"], R["init"].sum(axis=1))])
        f = out / f"ポート配置_{NAME.get(cid, cid)}.png"
        f.write_bytes(png.getvalue())
        print(f"{cid}：{case_note(cid, R)} → {f}")


if __name__ == "__main__":
    main()
