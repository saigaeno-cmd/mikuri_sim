"""シミュレーションで使っている地図データ（道路網・住宅・目的地・ポート候補地）を GIS で開ける形で出力する。

  python scripts/export_map_data.py [--out data/output/map_data]

出力：
  シミュレーション地図データ.gpkg  … レイヤーごと（QGIS などで開く）
  geojson/*.geojson                … 同じ内容をレイヤーごとの GeoJSON で
  地図データ一覧.png               … 全レイヤーを OSM 標準タイルの上に重ねた確認用の図
  README.md                        … レイヤーと列の説明
すべて WGS84（EPSG:4326）。道路網は事前計算（scripts/precompute_network.py）の結果をそのまま使う。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loaders import load_config  # noqa: E402

PROC = ROOT / "data" / "processed"
HW_JA = {"footway": "歩道", "path": "小道", "pedestrian": "歩行者専用", "steps": "階段", "residential": "住宅地の道路",
         "service": "敷地内の道路", "tertiary": "一般道（3次）", "secondary": "一般道（2次）", "primary": "幹線道路",
         "unclassified": "その他の道路", "living_street": "生活道路", "cycleway": "自転車道", "track": "農道など",
         "corridor": "通路"}


def _edges(path: Path, label: str) -> gpd.GeoDataFrame:
    """有向グラフの辺を、向きを問わない1本ずつに（往復の2本を1本に）。"""
    G = ox.load_graphml(path)
    _, e = ox.graph_to_gdfs(G)
    e = e.reset_index()
    e["pair"] = [tuple(sorted((u, v))) + (k,) for u, v, k in zip(e["u"], e["v"], e["key"])]
    e = e.drop_duplicates("pair").drop(columns=["pair"])
    hw = e["highway"].map(lambda x: x[0] if isinstance(x, list) else x)
    out = gpd.GeoDataFrame({
        "ネットワーク": label,
        "道路種別": hw,
        "道路種別_和": hw.map(lambda x: HW_JA.get(x, x)),
        "名称": e["name"].map(lambda x: "・".join(x) if isinstance(x, list) else x),
        "長さ_m": e["length"].round(1),
        "osmid": e["osmid"].map(lambda x: ",".join(map(str, x)) if isinstance(x, list) else str(x)),
        "u": e["u"].astype(str), "v": e["v"].astype(str),
    }, geometry=e.geometry.values, crs="EPSG:4326")
    return out


def _points(rows: list[dict]) -> gpd.GeoDataFrame:
    df = pd.DataFrame(rows)
    return gpd.GeoDataFrame(df.drop(columns=["lat", "lon"]), geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
                            crs="EPSG:4326").assign(lat=df["lat"].values, lon=df["lon"].values)


def build_layers(cfg) -> dict[str, gpd.GeoDataFrame]:
    L = {}
    L["歩行ネットワーク"] = _edges(PROC / "walk.graphml", "歩行")
    L["走行ネットワーク"] = _edges(PROC / "bike.graphml", "走行（自転車・キックボード・4輪）")
    h = pd.read_csv(PROC / "houses_snapped.csv")
    L["住宅"] = _points([{"住宅ID": r.house_id, "街区": r.街区, "区画": r.区画, "道路までの距離_m": r.snap_offset_m,
                          "lat": r.lat, "lon": r.lon} for r in h.itertuples(index=False)])
    c = pd.read_csv(PROC / "candidates.csv")
    L["ポート候補地"] = _points([{"候補ID": int(r.cand_id), "lat": r.lat, "lon": r.lon} for r in c.itertuples(index=False)])
    rows = []
    oc = cfg["opt_time"]
    for key, d in cfg["destinations"].items():
        for i, e in enumerate(d.get("entrances", [])):
            rows.append({"目的地": key, "名称": d["label"], "種類": "施設（徒歩の最終目的地）" + (f"{i + 1}" if i else ""),
                         "lat": e["lat"], "lon": e["lon"]})
        p = d.get("port") or oc["dest_ports"].get(key)
        if p:
            rows.append({"目的地": key, "名称": d.get("port_label", d["label"] + "側ポート"),
                         "種類": "目的地側ポート" + ("（確定）" if d.get("port") else "（入口の近くに固定）"),
                         "lat": p["lat"], "lon": p["lon"]})
    L["目的地"] = _points(rows)
    nr = ROOT / "data" / "raw" / "new_roads.geojson"
    if nr.exists():
        g = gpd.read_file(nr)
        L["新規街区の道路（計画）"] = g.to_crs("EPSG:4326") if g.crs else g.set_crs("EPSG:4326")
    return L


def overview_png(L, out: Path, cache_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import present  # noqa: F401（日本語フォント）
    from src.osm_map import _merc, basemap
    z = 17
    import numpy as np
    b = np.vstack([L["住宅"].total_bounds, L["目的地"].total_bounds])
    lon0, lat0 = b[:, 0].min() - 0.002, b[:, 1].min() - 0.0015
    lon1, lat1 = b[:, 2].max() + 0.002, b[:, 3].max() + 0.0015
    img, ox_, oy_ = basemap(lat0, lat1, lon0, lon1, z, cache_dir)
    px0, py1 = _merc(lat0, lon0, z)
    px1, py0 = _merc(lat1, lon1, z)
    crop = img.crop((int(px0 - ox_), int(py0 - oy_), int(px1 - ox_), int(py1 - oy_)))
    w = 10.0
    fig = plt.figure(figsize=(w, w * (py1 - py0) / (px1 - px0)), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, extent=(px0, px1, py1, py0), alpha=0.55)
    ax.set_xlim(px0, px1)
    ax.set_ylim(py1, py0)
    ax.axis("off")

    def lines(g, **kw):
        for geom in g.geometry:
            for part in getattr(geom, "geoms", [geom]):
                lo, la = part.xy
                x, y = _merc(list(la), list(lo), z)
                ax.plot(x, y, **kw)

    lines(L["歩行ネットワーク"], color="#7A8BDB", lw=0.6, zorder=2)
    lines(L["走行ネットワーク"], color="#1A2B80", lw=1.1, zorder=3)
    if "新規街区の道路（計画）" in L:
        lines(L["新規街区の道路（計画）"], color="#D9730D", lw=1.0, ls="--", zorder=4)
    for name, col in (("既存街区", "#2E7D32"), ("新規街区", "#C62828")):
        g = L["住宅"][L["住宅"]["街区"] == name]
        x, y = _merc(g["lat"], g["lon"], z)
        ax.scatter(x, y, s=7, c=col, zorder=5, label=f"住宅：{name}（{len(g)}戸）")
    x, y = _merc(L["ポート候補地"]["lat"], L["ポート候補地"]["lon"], z)
    ax.scatter(x, y, s=14, marker="^", c="#7B3FA0", edgecolors="white", lw=0.4, zorder=6,
               label=f"ポート候補地（{len(L['ポート候補地'])}か所）")
    d = L["目的地"]
    for kind, mk, col in (("施設", "D", "#262626"), ("目的地側ポート", "s", "#0F8C7A")):
        g = d[d["種類"].str.startswith(kind)]
        x, y = _merc(g["lat"], g["lon"], z)
        ax.scatter(x, y, s=45, marker=mk, c=col, edgecolors="white", lw=0.8, zorder=7, label=kind)
        if kind == "施設":
            for xi, yi, n in zip(x, y, g["名称"]):
                ax.annotate(n, (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize=6.5, weight="bold",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=8)
    ax.plot([], [], color="#1A2B80", lw=1.1, label=f"走行ネットワーク（{len(L['走行ネットワーク'])}区間）")
    ax.plot([], [], color="#7A8BDB", lw=0.6, label=f"歩行ネットワーク（{len(L['歩行ネットワーク'])}区間）")
    if "新規街区の道路（計画）" in L:
        ax.plot([], [], color="#D9730D", lw=1.0, ls="--", label="新規街区の道路（計画図）")
    ax.legend(loc="lower left", fontsize=6.5, framealpha=0.92)
    ax.text(0.99, 0.01, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
    fig.savefig(out, dpi=200)
    plt.close(fig)


README = """# シミュレーションの地図データ

`scripts/export_map_data.py` で出力（座標系はすべて WGS84・EPSG:4326）。
`シミュレーション地図データ.gpkg` を QGIS などで開くと、下のレイヤーが入っている。`geojson/` は同じ内容のレイヤー別ファイル。

| レイヤー | 件数 | 列 |
|---|---|---|
{rows}

## 元データ
- 道路網：OpenStreetMap（`data/raw/map.osm`）に、新規街区の区画道路・歩行者専用通路（計画図 251024_plan-土地 A1.pdf をデジタイズ）を統合した `data/raw/map_merged.osm` から、osmnx で作成（`data/processed/walk.graphml`・`bike.graphml`）。
- 歩行ネットワーク：歩行できる道すべて。
- 走行ネットワーク：自転車・キックボード・4輪が通る道。階段・通路・歩行者専用道・小道を除き、歩道は横断歩道だけ通れる（`config.yaml` の `network`）。新規街区の歩行者専用通路は通れない。
- 住宅：既存街区171戸（`houses.gpkg`）＋新規街区59区画（`houses_new_lots_59.geojson`）。「道路までの距離_m」は最寄りの歩行ネットワークまでの距離。
- ポート候補地：住宅の凸包から50m以内の道路上に20m以上離して自動で置いた地点（②配置評価・修論の比較で使う）。
- 目的地：施設＝徒歩の最終目的地、目的地側ポート＝駅西口ポート・モビリティステーション（確定）と、公園・エニタイムの入口近くに固定したポート。
- 道路の属性（道路種別・名称・osmid）は OSM のもの。© OpenStreetMap contributors（ODbL）。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "output" / "map_data"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "osm_tiles"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "geojson").mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    L = build_layers(cfg)
    gpkg = out / "シミュレーション地図データ.gpkg"
    gpkg.unlink(missing_ok=True)
    rows = []
    for name, g in L.items():
        g.to_file(gpkg, layer=name, driver="GPKG")
        (out / "geojson" / f"{name}.geojson").write_text(g.to_json(ensure_ascii=False, drop_id=True), encoding="utf-8")
        rows.append(f"| {name} | {len(g)} | {', '.join(c for c in g.columns if c != 'geometry')} |")
        print(f"{name}: {len(g)}")
    (out / "README.md").write_text(README.format(rows="\n".join(rows)), encoding="utf-8")
    overview_png(L, out / "地図データ一覧.png", Path(a.cache))
    print("保存:", out)
    print(json.dumps({k: len(v) for k, v in L.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
