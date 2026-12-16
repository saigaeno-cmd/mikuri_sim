"""OpenStreetMap の標準タイル（カラー）を背景に、ポート配置を描いた地図画像を作る（スライド用）。

タイルは tile.openstreetmap.org から取得し、cache_dir に保存して再利用する（利用規約に沿って少数のみ取得）。
地図には「© OpenStreetMap contributors」を必ず入れる。
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np

TILE = 256
URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
UA = "mikuri-sim-research/1.0 (academic study; low volume)"


def _merc(lat, lon, z):
    """緯度経度 → ズーム z の全体ピクセル座標。"""
    n = 2 ** z * TILE
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    lr = np.radians(np.asarray(lat, float))
    y = (1.0 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2.0 * n
    return x, y


def _tile(z, x, y, cache_dir: Path):
    from PIL import Image
    f = cache_dir / f"{z}_{x}_{y}.png"
    if not f.exists():
        import requests
        r = requests.get(URL.format(z=z, x=x, y=y), headers={"User-Agent": UA}, timeout=30)
        r.raise_for_status()
        f.write_bytes(r.content)
    return Image.open(f).convert("RGB")


def basemap(lat_min, lat_max, lon_min, lon_max, z, cache_dir):
    """範囲を覆うタイルをつないだ画像と、その左上の全体ピクセル座標。"""
    from PIL import Image
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    x0, y1 = _merc(lat_min, lon_min, z)
    x1, y0 = _merc(lat_max, lon_max, z)
    tx0, tx1 = int(x0 // TILE), int(x1 // TILE)
    ty0, ty1 = int(y0 // TILE), int(y1 // TILE)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(_tile(z, tx, ty, cache_dir), ((tx - tx0) * TILE, (ty - ty0) * TILE))
    return img, tx0 * TILE, ty0 * TILE


def port_map(houses, assign, ports, dests, *, aspect, cache_dir, z=17, width_in=3.55, dpi=300, labels=None,
             pad_m=60, port_note=None, palette=None):
    """ポート配置の地図（PNG のバイト列）。
    houses：DataFrame(lat, lon)、assign：住宅ごとの使うポート（-1＝使わない）、ports：[(lat, lon)]、
    dests：[(名前, lat, lon, 色)]、aspect：幅/高さ（スライドの枠に合わせて切り出す）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import present  # noqa: F401（日本語フォント）
    pts_lat = np.r_[houses["lat"].to_numpy(), [p[0] for p in ports], [d[1] for d in dests]]
    pts_lon = np.r_[houses["lon"].to_numpy(), [p[1] for p in ports], [d[2] for d in dests]]
    dlat = pad_m / 111_000
    dlon = pad_m / (111_000 * math.cos(math.radians(float(pts_lat.mean()))))
    la0, la1 = pts_lat.min() - dlat, pts_lat.max() + dlat
    lo0, lo1 = pts_lon.min() - dlon, pts_lon.max() + dlon
    # 枠の縦横比に合わせて範囲を広げる（ピクセル座標で）
    px0, py1 = _merc(la0, lo0, z)
    px1, py0 = _merc(la1, lo1, z)
    w, h = px1 - px0, py1 - py0
    if w / h < aspect:
        c = (px0 + px1) / 2
        px0, px1 = c - h * aspect / 2, c + h * aspect / 2
    else:
        c = (py0 + py1) / 2
        py0, py1 = c - w / aspect / 2, c + w / aspect / 2
    n = 2 ** z * TILE
    lon_a = px0 / n * 360 - 180
    lon_b = px1 / n * 360 - 180
    lat_a = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py1 / n))))
    lat_b = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py0 / n))))
    img, ox, oy = basemap(lat_a, lat_b, lon_a, lon_b, z, cache_dir)
    crop = img.crop((int(px0 - ox), int(py0 - oy), int(px1 - ox), int(py1 - oy)))
    fig = plt.figure(figsize=(width_in, width_in / aspect), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, extent=(px0, px1, py1, py0))
    ax.set_xlim(px0, px1)
    ax.set_ylim(py1, py0)
    ax.axis("off")
    pal = palette or ["#1A2B80", "#3F57C4", "#7A8BDB", "#0F6E8C", "#5E2A84", "#B04A00", "#2E7D32", "#6D4C41"]
    hx, hy = _merc(houses["lat"].to_numpy(), houses["lon"].to_numpy(), z)
    a = np.asarray(assign)
    cols = [pal[x % len(pal)] if x >= 0 else "#8C8C8C" for x in a]
    ax.scatter(hx, hy, s=6, c=cols, lw=0.3, edgecolors="white", zorder=3, alpha=0.95)
    for j, (la, lo) in enumerate(ports):
        x, y = _merc(la, lo, z)
        ax.scatter(x, y, s=150, marker="s", c=pal[j % len(pal)], edgecolors="white", lw=1.2, zorder=5)
        ax.text(x, y, f"P{j + 1}", color="white", fontsize=6.5, weight="bold", ha="center", va="center", zorder=6)
        if labels:
            dpx = [np.hypot(*(np.subtract(_merc(d[1], d[2], z), (x, y)))) for d in dests]
            up = bool(dpx) and min(dpx) < 40           # 目的地が近いときは注記を上に出す（目的地名と重ねない）
            ax.annotate(labels[j], (x, y), xytext=(0, 9 if up else -9), textcoords="offset points", ha="center",
                        va="bottom" if up else "top",
                        fontsize=5.5, weight="bold", color=pal[j % len(pal)], zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    for name, la, lo, col in dests:
        x, y = _merc(la, lo, z)
        ax.scatter(x, y, s=70, marker="D", c=col, edgecolors="white", lw=1.0, zorder=5)
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7, weight="bold", color="#262626",
                    zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(0.99, 0.01, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5,
            color="#262626", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=7)
    if port_note:
        ax.text(0.01, 0.99, port_note, transform=ax.transAxes, ha="left", va="top", fontsize=7, weight="bold",
                color="#1A2B80", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1A2B80", lw=0.6, alpha=0.92),
                zorder=7)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return buf
