"""研究室の結果報告テンプレート（A4）で、シミュレーションの分析結果をまとめたスライドを作る。

  python scripts/make_research_slides.py --template 研究_結果報告テンプレート_v2.pptx --data 図用データ.pkl
    --out data/output/thesis/研究報告_シミュレーション分析.pptx

--data：図に使う1回分の結果（S1・A2・D2・E1）。無ければ計算して保存する（数分）。
表の数値は data/output/thesis/比較.csv・全回.csv（scripts/run_thesis_cases.py の結果、各10回）。
"""
from __future__ import annotations

import argparse
import copy
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NAVY, LNAVY, GRAY, INK, RED, SUB = "1A2B80", "B1B5D8", "8C8C8C", "262626", "C00000", "595959"
ALT, BOXBG = "F2F2F2", "EEF0F7"
FONT = "游ゴシック"
T = data_dir = None


def f1(v):
    """小数1桁（-0.0 は 0.0）。"""
    v = round(float(v), 1)
    return f"{0.0 if v == 0 else v:.1f}"


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- 複製・書き換え
def dup(prs, src):
    """テンプレートのスライド src を末尾に複製（図形・画像を含む。グラフは複製しない）。"""
    s = prs.slides.add_slide(src.slide_layout)
    for shp in list(s.shapes):
        shp._element.getparent().remove(shp._element)
    rid = {}
    for rel in src.part.rels.values():
        if "image" in rel.reltype:
            rid[rel.rId] = s.part.relate_to(rel._target, rel.reltype)
    for shp in src.shapes:
        if shp.shape_type == 3:            # グラフは作り直す
            continue
        el = copy.deepcopy(shp._element)
        for e in el.iter():
            for k, v in list(e.attrib.items()):
                if k.endswith("}embed") and v in rid:
                    e.set(k, rid[v])
        s.shapes._spTree.append(el)
    return s


def blank(prs):
    """タイトルのみのレイアウトの新しいスライド（タイトル・番号はレイアウトから）。"""
    lay = next(l for l in prs.slide_layouts if l.name == "タイトルのみ")
    s = prs.slides.add_slide(lay)
    return s


def shp(slide, name):
    return next(x for x in slide.shapes if x.name == name)


def drop(slide, *names):
    for x in list(slide.shapes):
        if x.name in names:
            x._element.getparent().remove(x._element)


def set_lines(shape, lines):
    """テキストを差し替える（段落の書式はテンプレートの段落を流用）。"""
    tf = shape.text_frame
    ps = tf.paragraphs
    tmpl = [copy.deepcopy(p._p) for p in ps]
    body = tf._txBody
    for p in ps:
        body.remove(p._p)
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = copy.deepcopy(tmpl[min(i, len(tmpl) - 1)])
        rs = p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        for r in rs[1:]:
            p.remove(r)
        if rs:
            rs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = line
        body.append(p)


def title(slide, text):
    ph = next(x for x in slide.placeholders if x.placeholder_format.type == 1)
    ph.text_frame.text = text


def tb(slide, x, y, w, h, lines, size=16, color=INK, bold=False, align="l", anchor="t", bullets=False):
    """テキストボックス（游ゴシック）。lines：文字列か [(文字, {size, color, bold})] / 文字列のリスト。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    lines = [lines] if isinstance(lines, str) else lines
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        txt, st = (ln, {}) if isinstance(ln, str) else ln
        if bullets and not st.get("nob"):
            txt = "・" + txt
        r = p.add_run()
        r.text = txt
        f = r.font
        f.name = FONT
        f.size = Pt(st.get("size", size))
        f.bold = st.get("bold", bold)
        f.color.rgb = rgb(st.get("color", color))
        r._r.get_or_add_rPr().insert(0, etree.fromstring(
            f'<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{FONT}"/>'))
    return box


def rect(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None, lw=1.0):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def heading(slide, x, y, w, text):
    rect(slide, x, y + 0.05, 0.08, 0.36, fill=NAVY)
    tb(slide, x + 0.2, y, w - 0.2, 0.46, text, size=20, color=NAVY, bold=True, anchor="m")


def band(slide, text):
    rect(slide, 0.60, 6.62, 9.63, 0.50, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
    tb(slide, 0.80, 6.62, 9.23, 0.50, text, size=18, color="FFFFFF", bold=True, align="c", anchor="m")


def note(slide, text, y=6.22):
    tb(slide, 0.60, y, 9.63, 0.30, text, size=12, color=SUB)


def stat_box(slide, x, y, w, h, value, unit, label):
    rect(slide, x, y, w, h, fill="FFFFFF", line=LNAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, lw=1.25)
    tb(slide, x + 0.25, y + 0.1, w - 0.5, h * 0.55, [(value, {"size": 40, "bold": True, "color": NAVY})], anchor="m")
    tb(slide, x + 0.25 + 0.3 * len(value) * 0.6 + 0.25, y + 0.25, 1.4, h * 0.45, unit, size=16, color=NAVY, bold=True,
       anchor="m")
    tb(slide, x + 0.25, y + h * 0.62, w - 0.5, h * 0.32, label, size=12, color=SUB, anchor="m")


def read_box(slide, x, y, w, h, head, lines):
    rect(slide, x, y, w, h, fill="FFFFFF", line=LNAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, lw=1.25)
    tb(slide, x + 0.25, y + 0.12, w - 0.5, 0.36, head, size=16, color=NAVY, bold=True)
    tb(slide, x + 0.25, y + 0.55, w - 0.5, h - 0.65, lines, size=12, color=INK, bullets=True)


def table(slide, df, x, y, w, h, col_w=None, fs=12, left_cols=(), hl_rows=()):
    """研究用の表：ネイビーのヘッダー＋白太字、交互行、グレー罫線、中央揃え。"""
    nr, nc = len(df) + 1, len(df.columns)
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h)).table
    gt.first_row = True
    tblPr = gt._tbl.tblPr
    for k in ("bandRow", "firstRow"):
        tblPr.set(k, "0")
    if col_w:
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(w * cw / sum(col_w))
    for i in range(nr):
        gt.rows[i].height = Inches(h / nr)
        for j in range(nc):
            c = gt.cell(i, j)
            txt = str(df.columns[j]) if i == 0 else str(df.iat[i - 1, j])
            c.text = ""
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j in left_cols and i > 0) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = txt
            r.font.name = FONT
            r.font.size = Pt(fs)
            r.font.bold = i == 0 or (i - 1) in hl_rows
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else (NAVY if (i - 1) in hl_rows else INK))
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else ("FFFFFF" if i % 2 else ALT))
            tcPr = c._tc.get_or_add_tcPr()
            for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag[2:],
                                      w="6350")
                sf = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}solidFill")
                etree.SubElement(sf, "{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr", val="BFBFBF")
    return gt


def style_chart(ch, ytitle, xtitle, legend=True, pct=False, ymax=None):
    ch.font.name = FONT
    ch.font.size = Pt(12)
    ch.font.color.rgb = rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("D9D9D9")
    va.format.line.fill.background()
    ca.format.line.color.rgb = rgb(GRAY)
    for ax, t in ((va, ytitle), (ca, xtitle)):
        ax.has_title = True
        ax.axis_title.text_frame.text = t
        r = ax.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(12)
        r.font.bold = False
        r.font.name = FONT
        r.font.color.rgb = rgb(SUB)
        ax.tick_labels.font.size = Pt(12)
    if pct:
        va.tick_labels.number_format = '0%'
        va.tick_labels.number_format_is_linked = False
    if ymax is not None:
        va.maximum_scale = ymax
        va.minimum_scale = 0


# ---------------------------------------------------------------- 図（地図）
def map_png(net, cfg, D, ports_from="S1", w=4.6, h=2.75, show_houses_by_port=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import present  # noqa: F401（日本語フォント）
    from src.sheet import _roads
    from src.loaders import resolve
    xs, ys = _roads(resolve(cfg["paths"]["processed_dir"]))
    R = D[ports_from]
    fig = plt.figure(figsize=(w, h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.plot(xs, ys, color="#D5DAE1", lw=0.6, zorder=1)
    hh = net.houses
    pal = ["#1A2B80", "#5B6DC8", "#8E9BE0", "#B1B5D8"]
    a = np.asarray(R["assign"])
    cols = [pal[x % 4] if (x >= 0 and show_houses_by_port) else "#B9BFC9" for x in a]
    ax.scatter(hh["lon"], hh["lat"], s=5, c=cols, lw=0, zorder=2)
    cs = R["cands"].iloc[R["S"]]
    for j, (_, p) in enumerate(cs.iterrows()):
        ax.scatter(p["lon"], p["lat"], s=70, marker="s", c="#1A2B80", edgecolors="white", lw=1, zorder=4)
        ax.annotate(f"P{j + 1}", (p["lon"], p["lat"]), xytext=(5, 3), textcoords="offset points", fontsize=7,
                    color="#1A2B80", weight="bold", zorder=5)
    lab = {"station": "南栗橋駅", "aeon": "イオンスタイル", "park": "公園", "anytime": "エニタイム"}
    pts = [hh[["lon", "lat"]].to_numpy()]
    for d in lab:
        dd = cfg["destinations"][d]
        p = dd.get("port") or cfg["opt_time"]["dest_ports"][d]
        ax.scatter(p["lon"], p["lat"], s=55, marker="D", c="#C00000" if d == "station" else "#262626",
                   edgecolors="white", lw=1, zorder=4)
        ax.annotate(lab[d], (p["lon"], p["lat"]), xytext=(5, -9), textcoords="offset points", fontsize=7,
                    color="#262626", zorder=5)
        pts.append([[p["lon"], p["lat"]]])
    pts = np.vstack(pts)
    ax.set_xlim(pts[:, 0].min() - 0.0005, pts[:, 0].max() + 0.0012)
    ax.set_ylim(pts[:, 1].min() - 0.0004, pts[:, 1].max() + 0.0004)
    ax.set_aspect(1 / np.cos(np.radians(pts[:, 1].mean())))
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return buf


def fit_picture(slide, buf, left, top, width, height):
    """縦横比を保って枠に収め、枠の中央に置く。"""
    from PIL import Image
    im = Image.open(buf)
    buf.seek(0)
    r = im.width / im.height
    w, h = (width, int(width / r)) if width / height < r else (int(height * r), height)
    return slide.shapes.add_picture(buf, left + (width - w) // 2, top + (height - h) // 2, w, h)


def compute_data(path):
    import yaml
    from src import opt_multi as om, thesis
    from src.ui import load_all
    cfg, sv, net, *_ = load_all()
    cfg["simulation"]["n_households"] = len(net.houses)
    spec = yaml.safe_load(open(ROOT / "data/conditions/thesis_cases.yaml", encoding="utf-8"))
    cases = {c["id"]: c for c in spec["cases"]}
    out = {}
    for cid in ("S1", "A2", "D2", "E1"):
        R = thesis.run_case(net, cfg, sv, thesis.case_params(spec["base"], cases[cid]), seed=0)
        keep = {k: R[k] for k in ("S", "assign", "init", "station_need", "saving", "sel", "ref", "dests") if k in R}
        keep["cands"] = R["cands"][["lat", "lon"]].copy()
        keep["ms"] = {k: v for k, v in R["ms"].items() if k != "_用途別"}
        keep["k"], keep["caps"] = R["L"].k, R["L"].caps
        if cid in ("S1", "A2", "D2"):
            keep["curve"] = om.fleet_curve(R, [5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        out[cid] = keep
    pickle.dump(out, open(path, "wb"))
    return out


# ---------------------------------------------------------------- 本体
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/output/thesis/研究報告_シミュレーション分析.pptx"))
    ap.add_argument("--date", default="2026/12/09 研究室報告")
    a = ap.parse_args()
    from src.loaders import load_config, load_network
    cfg = load_config()
    net = load_network(cfg)
    D = pickle.load(open(a.data, "rb")) if Path(a.data).exists() else compute_data(a.data)
    comp = pd.read_csv(ROOT / "data/output/thesis/比較.csv")
    allr = pd.read_csv(ROOT / "data/output/thesis/全回.csv")
    C = comp.set_index("ID")
    reps = int(allr.groupby("ID")["回"].count().max())
    med = allr.groupby("ID").median(numeric_only=True)
    ach = allr.groupby("ID")["達成"].mean()
    prs = Presentation(a.template)
    tpl = list(prs.slides)
    t_title, t_over, t_data, t_flow, t_chart, t_table, t_disc = tpl
    oc = cfg["opt_time"]

    # 1 表紙
    set_lines(shp(t_title, "タイトル 6"), ["新規住宅街区のシェアモビリティ", "ポート配置と台数のシミュレーション"])
    set_lines(shp(t_title, "テキスト ボックス 3"), a.date)

    # 2 研究概要
    s = dup(prs, t_over)
    title(s, "研究概要：容量が充足率を決めるかを検証した")
    set_lines(shp(s, "TextBox 9"), "どの配置・台数・容量で需要に応えられるか")
    set_lines(shp(s, "TextBox 12"), "実証の規模（ポート数・台数・区画）の根拠")
    set_lines(shp(s, "TextBox 14"), "シミュレーションの条件")
    set_lines(shp(s, "TextBox 16"), "対象")
    set_lines(shp(s, "TextBox 17"), f"南栗橋BLP街区{len(net.houses)}戸・目的地4か所（駅・イオン・公園・エニタイム）")
    set_lines(shp(s, "TextBox 19"), "モビリティ")
    set_lines(shp(s, "TextBox 20"), "電動アシスト自転車・電動キックボード・4輪（用途別）")
    set_lines(shp(s, "TextBox 22"), "評価指標")
    set_lines(shp(s, "TextBox 23"), "充足率・必要台数・駅ポート必要容量・移動時間・費用")
    set_lines(shp(s, "TextBox 26"), "対象地域とポート配置")
    drop(s, "TextBox 28")
    fr = shp(s, "Rectangle 27")
    fit_picture(s, map_png(net, cfg, D), fr.left, fr.top, fr.width, fr.height)
    set_lines(shp(s, "TextBox 29"), f"13ケース × {reps}回 ＝ {13 * reps}回のシミュレーション")
    set_lines(shp(s, "TextBox 30"), ["期間：2026年9〜11月の3か月（91日、平年値の天気）",
                                    "場所：埼玉県久喜市 南栗橋BLP街区（既存171戸＋新規59戸）"])
    set_lines(shp(s, "TextBox 32"), "ポートの容量（区画）が台数と充足率を決めるかを確かめた")

    # 3 前提条件
    s = blank(prs)
    title(s, "前提条件：需要・車両・運用は全ケースで固定した")
    heading(s, 0.60, 0.85, 9.63, "シミュレーション実行の前提条件")
    pre = pd.DataFrame([
        ("対象", f"既存街区171戸＋新規街区59戸（{len(net.houses)}戸）。道路網はOSM＋新規街区の計画図"),
        ("目的地", "南栗橋駅・イオンスタイル・公園・エニタイム（指定の座標）"),
        ("需要", "230戸の時間帯別・目的地別の移動需要（平日推計）× 転換率。休日も同じ表"),
        ("車両", "電動アシスト自転車・電動キックボード・4輪モビリティ。用途ごとに使える車種を固定"),
        ("走行速度", "走行経路ごとの実測値（行き・帰り別、測っていない区間は車種の平均）"),
        ("運用", f"夜間に1回、初期配置に戻す／手続き{oc['procedure_sec']}秒／ポート容量{oc['port_cap']}台"),
        ("利用しない条件", "借りられない・反対方向のポートへ1分以上歩く場合は徒歩"),
        ("期間・繰り返し", f"9〜11月の3か月（平日59日・休日32日）×{reps}回（乱数を変える）"),
    ], columns=["項目", "条件"])
    table(s, pre, 0.60, 1.40, 9.63, 3.70, col_w=[1.6, 8.0], fs=12, left_cols=(1,))
    rect(s, 0.60, 5.30, 9.63, 0.85, fill=BOXBG, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    tb(s, 0.90, 5.36, 9.03, 0.32, "仮定の値（実証で置き換える）", size=16, color=NAVY, bold=True)
    tb(s, 0.90, 5.72, 9.03, 0.40, "需要表は図からの読み取り・4輪の区画・滞在時間・反対方向の判定（1分）・天気の倍率",
       size=12, color=INK)
    band(s, "条件をそろえ、容量・ポート数・需要量だけを変えて比べた")

    # 4 シミュレーションの内容①：1回の移動
    s = blank(prs)
    title(s, "シミュレーション内容①：移動を4区間で計算")
    heading(s, 0.60, 0.85, 9.63, "住宅から目的地までの移動（片道）")
    steps = [("自宅", "徒歩", "ポートまで"), ("ポート", "手続き", f"{oc['procedure_sec']}秒"),
             ("走行", "実測速度", "経路別"), ("目的地ポート", "徒歩", "施設まで")]
    x0, cw, gap = 0.60, 2.13, 0.37
    for i, (h1, h2, h3) in enumerate(steps):
        x = x0 + i * (cw + gap)
        rect(s, x, 1.45, cw, 1.30, fill="FFFFFF", line=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1, lw=1.5)
        o = rect(s, x - 0.08, 1.33, 0.46, 0.46, fill=NAVY, shape=MSO_SHAPE.OVAL)
        tb(s, x - 0.08, 1.33, 0.46, 0.46, f"{i + 1:02d}", size=12, color="FFFFFF", bold=True, align="c", anchor="m")
        tb(s, x + 0.1, 1.62, cw - 0.2, 0.4, h1, size=16, color=NAVY, bold=True, align="c")
        s.shapes.add_connector(1, Inches(x + 0.2), Inches(2.08), Inches(x + cw - 0.2), Inches(2.08)).line.color.rgb = rgb(GRAY)
        tb(s, x + 0.1, 2.15, cw - 0.2, 0.5, [h2, h3], size=12, color=INK, align="c")
        if i < 3:
            tri = rect(s, x + cw + 0.08, 1.95, 0.22, 0.3, fill=GRAY, shape=MSO_SHAPE.ISOSCELES_TRIANGLE)
            tri.rotation = 90
    tb(s, 0.60, 2.85, 9.63, 0.32, "移動時間 ＝ 徒歩（自宅→ポート）＋ 手続き ＋ 走行 ＋ 徒歩（ポート→施設）。比べる相手は「徒歩だけ」の時間",
       size=12, color=SUB)
    heading(s, 0.60, 3.30, 9.63, "利用できないときの扱い")
    rules = [("借りられない", "希望車種が無ければ、その用途で使える他の車種。無ければ徒歩（貸出失敗）"),
             ("返せない", "到着ポートが満車なら返却失敗。車両は夜まで使えない"),
             ("反対方向", "目的地と反対方向のポートへ1分以上歩くなら使わない（なす角90度超）"),
             ("夜間の再配置", "毎晩、全車両を初期配置に戻す（作業時間・費用を計上）")]
    for i, (h1, body) in enumerate(rules):
        x = 0.60 + (i % 2) * 4.92
        y = 3.85 + (i // 2) * 1.12
        rect(s, x, y, 4.71, 0.98, fill=BOXBG, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        tb(s, x + 0.2, y + 0.1, 4.3, 0.34, h1, size=16, color=NAVY, bold=True)
        tb(s, x + 0.2, y + 0.48, 4.3, 0.45, body, size=12, color=INK)
    band(s, "利用できない人は徒歩として、移動時間と充足率に数えた")

    # 5 シミュレーションの内容②：需要と用途
    s = blank(prs)
    title(s, "シミュレーション内容②：6用途の需要を再現")
    heading(s, 0.60, 0.85, 4.75, "時間帯別の需要（往路・平日）")
    from src.demand import demand_table
    tab = demand_table(cfg)
    o = tab[tab["direction"] == "outbound"].pivot_table(index="hour", columns="destination", values="trips",
                                                          aggfunc="sum").reindex(range(5, 23)).fillna(0)
    cd = CategoryChartData()
    cd.categories = [f"{h}" for h in o.index]
    names = {"station": "南栗橋駅", "aeon": "イオン", "park": "公園", "anytime": "エニタイム"}
    for k in ("station", "aeon", "park", "anytime"):
        cd.add_series(f"{names[k]}（{tab[(tab.direction == 'outbound') & (tab.destination == k)].trips.sum():.0f}）",
                      [round(float(v), 1) for v in o[k]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.60), Inches(1.35), Inches(4.75), Inches(4.65), cd)
    ch = gf.chart
    style_chart(ch, "トリップ/時", "時刻（時）")
    for ser, col in zip(ch.series, (NAVY, "5B6DC8", "8E9BE0", LNAVY)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    ch.plots[0].gap_width = 40
    heading(s, 5.60, 0.85, 4.63, "利用用途と使える車種")
    up = pd.DataFrame([("1 住宅⇔駅", "", "○", "○"), ("2 駅⇔イオン", "○", "", "○"), ("3 住宅⇔イオン", "○", "", "○"),
                       ("4 駅⇔公園", "○", "", ""), ("5 住宅⇔エニタイム", "○", "○", "○"), ("6 住宅⇔公園", "○", "", "")],
                      columns=["用途", "自転車", "キック", "4輪"])
    table(s, up, 5.60, 1.40, 4.63, 2.70, col_w=[2.2, 0.9, 0.9, 0.9], fs=12, left_cols=(0,))
    tb(s, 5.60, 4.15, 4.63, 0.3, "○ 使える。自転車＝電動アシスト自転車、キック＝電動キックボード", size=12, color=SUB)
    rect(s, 5.60, 4.60, 4.63, 1.40, fill=BOXBG, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    tb(s, 5.85, 4.68, 4.2, 0.32, "需要の決め方", size=16, color=NAVY, bold=True)
    tb(s, 5.85, 5.05, 4.2, 0.9, ["②転換率型：全住宅 × 転換率（12%・24%）", "①時間短縮型：徒歩より○分以上早い住宅が必ず使う",
                                 "駅⇔イオン・駅⇔公園は回数を固定"], size=12, bullets=True)
    note(s, "出典：街区230戸の時間帯別・目的地別 移動需要（平日推計・公的統計ベース、図から読み取り）。（ ）内は日計トリップ")
    band(s, "朝6〜7時の駅への需要が1日の中で最も集中する")

    # 6 シミュレーションのフロー
    s = dup(prs, t_flow)
    title(s, "シミュレーションのフロー：4段階で決めた")
    cards = [("データ準備", "道路網・距離行列・需要表・実測速度"), ("需要の生成", "目的地ごとの往復を時間帯に配る"),
             ("ポートの選定", f"候補{len(net.candidates)}か所から上限以内を選ぶ"), ("台数の探索", "3か月で目標を満たす最小台数")]
    for (h1, body), (tn, bn) in zip(cards, (("TextBox 9", "TextBox 11"), ("TextBox 17", "TextBox 19"),
                                              ("TextBox 25", "TextBox 27"), ("TextBox 33", "TextBox 35"))):
        set_lines(shp(s, tn), h1)
        set_lines(shp(s, bn), body)
    set_lines(shp(s, "TextBox 37"), "選定と探索の方法・使ったツール")
    set_lines(shp(s, "TextBox 38"), [
        "ポートの選定：容量まで埋めたときの1日の利用回数が最大の組み合わせ（多いときは1か所ずつ足す近似）",
        "台数の探索：車種ごとの台数を変え、日ごとの乱数をそろえて比較（逐次判定で打ち切り）",
        "1日の計算：利用希望を時刻順に処理するイベント型モンテカルロ（貸出・返却・満車・電池交換）",
        "ツール：Python（numpy・pandas・networkx・OSMnx）、Streamlit（画面）"])
    set_lines(shp(s, "TextBox 40"), "同じ乱数で比べ、条件の違いだけが結果に出るようにした")

    # 7 分析方法：比べたケース
    s = blank(prs)
    title(s, "分析方法：基本ケースから1つずつ条件を変えた")
    heading(s, 0.60, 0.85, 9.63, f"比べたケース（各{reps}回）")
    cs = pd.DataFrame([("基本", "S1", "転換率12%・ポート3か所・容量5台・3車種・目標80%"),
                       ("A 需要の量", "A2", "転換率24%"), ("B ポート数", "B1〜B8", "ポート上限1・2・4・5・6・8か所"),
                       ("C 車種構成", "C2", "4輪なし（自転車・キックボード）"),
                       ("D 容量", "D2・D3", "ポート容量10台／駅ポート上限なし"),
                       ("E 需要の考え方", "E1・E2", "①時間短縮型（徒歩3分・4分短縮／1分・2分短縮）")],
                      columns=["比較", "ID", "変える条件（基本ケースから1つだけ）"])
    table(s, cs, 0.60, 1.40, 9.63, 3.20, col_w=[1.8, 1.2, 6.6], fs=12, left_cols=(2,), hl_rows=(0,))
    rect(s, 0.60, 4.85, 9.63, 1.20, fill=BOXBG, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    tb(s, 0.90, 4.93, 9.03, 0.32, "見る指標", size=16, color=NAVY, bold=True)
    tb(s, 0.90, 5.30, 9.03, 0.7, ["充足率＝利用できた回数 ÷ 利用希望（3か月）。目標80%を満たす最小台数",
                                 "駅ポート必要容量・平均／最大／最小の移動時間と短縮時間・年間費用"], size=12, bullets=True)
    band(s, "変える条件を1つに絞り、何が台数と充足率に効くかを分けた")

    # 8 結果①：台数と充足率
    s = dup(prs, t_chart)
    title(s, "分析結果①：基本ケースは45台で頭打ちになる")
    set_lines(shp(s, "TextBox 6"), "台数と充足率")
    cd = CategoryChartData()
    sizes = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    cd.categories = [str(n) for n in sizes]

    def curve(cid):
        c = D[cid]["curve"].drop_duplicates("合計台数").set_index("合計台数")["充足率"]
        return [float(c[n]) if n in c.index else None for n in sizes]
    cd.add_series("基本（容量5台）", curve("S1"))
    cd.add_series("高位24%", curve("A2"))
    cd.add_series("容量10台", curve("D2"))
    cd.add_series("目標80%", [0.8] * len(sizes))
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.60), Inches(1.35), Inches(5.78), Inches(4.75), cd)
    ch = gf.chart
    style_chart(ch, "充足率（3か月）", "合計台数（台）", pct=True, ymax=1.0)
    for ser, col, wdt in zip(ch.series, (LNAVY, "8E9BE0", NAVY, GRAY), (2.5, 2.5, 3.5, 1.5)):
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(wdt)
        ser.smooth = False
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
    ch.series[3].marker.style = None
    from pptx.enum.chart import XL_MARKER_STYLE
    ch.series[3].marker.style = XL_MARKER_STYLE.NONE
    ch.series[3].format.line.dash_style = 4
    set_lines(shp(s, "TextBox 9"), f"{float(D['S1']['curve']['充足率'].max()):.0%}")
    set_lines(shp(s, "TextBox 10"), "基本ケースの最大（45台で頭打ち）")
    set_lines(shp(s, "TextBox 12"), f"{int(med.loc['D2', '合計台数'])} 台")
    set_lines(shp(s, "TextBox 13"), f"容量10台で80%に必要な最小台数（{reps}回の中央値）")
    set_lines(shp(s, "TextBox 15"), "読み取れること")
    set_lines(shp(s, "TextBox 16"), "45台で区画（住宅側15＋駅25＋イオン5）がすべて埋まり、それ以上は置けない")
    set_lines(shp(s, "TextBox 17"), "データ：シミュレーション（9〜11月の3か月、1回目の乱数）。表の値は10回の中央値")
    set_lines(shp(s, "TextBox 19"), "台数を増やしても、容量が上限を決めて80%に届かない")

    # 9 結果②：ポート数
    s = dup(prs, t_chart)
    title(s, "分析結果②：ポート5か所以上で目標80%に届く")
    set_lines(shp(s, "TextBox 6"), f"ポート数と充足率（各{reps}回の中央値）")
    ids = ["B1", "B2", "S1", "B4", "B5", "B6", "B8"]
    ks = [1, 2, 3, 4, 5, 6, 8]
    cd = CategoryChartData()
    cd.categories = [f"{k}か所" for k in ks]
    vals = [float(med.loc[i, "充足率"]) for i in ids]
    cd.add_series("充足率（中央値）", vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.60), Inches(1.35), Inches(5.78), Inches(4.75), cd)
    ch = gf.chart
    style_chart(ch, "充足率（3か月）", "ポート数上限（住宅側）", legend=False, pct=True, ymax=1.0)
    ch.plots[0].gap_width = 60
    for i, pt in enumerate(ch.series[0].points):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(NAVY if ach[ids[i]] >= 0.5 else LNAVY)
    pl = ch.plots[0]
    pl.has_data_labels = True
    pl.data_labels.number_format = '0%'
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(12)
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    set_lines(shp(s, "TextBox 9"), "5 か所")
    set_lines(shp(s, "TextBox 10"), f"半数以上の回で80%を達成（{int(ach['B5'] * reps)}/{reps}回）")
    set_lines(shp(s, "TextBox 12"), f"{int(med.loc['B6', '合計台数'])} 台")
    set_lines(shp(s, "TextBox 13"), f"6か所なら{reps}回とも達成する台数")
    set_lines(shp(s, "TextBox 15"), "読み取れること")
    set_lines(shp(s, "TextBox 16"), "ポートが増えると住宅に近くなり、区画の合計も増えて充足率が上がる")
    set_lines(shp(s, "TextBox 17"), f"濃い色＝半数以上の回で80%を達成。データ：シミュレーション（各{reps}回、9〜11月）")
    set_lines(shp(s, "TextBox 19"), "ポートを増やすと区画が増え、5か所以上で80%に届く")

    # 10 結果③：容量10台
    s = dup(prs, t_chart)
    title(s, "分析結果③：容量10台なら3か所・23台で足りる")
    set_lines(shp(s, "TextBox 6"), "目標80%に必要な台数")
    ids3 = ["B6", "B8", "D2"]
    labs3 = ["6か所・容量5台", "8か所・容量5台", "3か所・容量10台"]
    cd = CategoryChartData()
    cd.categories = labs3
    cd.add_series("必要台数", [float(med.loc[i, "合計台数"]) for i in ids3])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.60), Inches(1.35), Inches(5.78), Inches(4.75), cd)
    ch = gf.chart
    style_chart(ch, "必要台数（台）", "配置（目標80%を達成したケース）", legend=False)
    ch.plots[0].gap_width = 70
    for i, pt in enumerate(ch.series[0].points):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(NAVY if ids3[i] == "D2" else LNAVY)
    pl = ch.plots[0]
    pl.has_data_labels = True
    pl.data_labels.number_format = '0'
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(12)
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    set_lines(shp(s, "TextBox 9"), f"{int(med.loc['D2', '合計台数'])} 台")
    set_lines(shp(s, "TextBox 10"), "容量10台・3か所で80%に必要な台数")
    set_lines(shp(s, "TextBox 12"), f"{med.loc['D2', '年間総費用(万円)']:.0f} 万円")
    set_lines(shp(s, "TextBox 13"), f"年間費用（6か所は{med.loc['B6', '年間総費用(万円)']:.0f}万円）")
    set_lines(shp(s, "TextBox 15"), "読み取れること")
    set_lines(shp(s, "TextBox 16"), "ポートを増やすより、1か所の区画を広げるほうが台数・費用とも少ない")
    set_lines(shp(s, "TextBox 17"), f"データ：シミュレーション（各{reps}回の中央値、9〜11月）。年間費用は車両・ポート・用地・作業の合計")
    set_lines(shp(s, "TextBox 19"), "同じ80%でも、区画を広げるほうが台数・費用を抑えられる")

    # 11 結果④：朝の駅ポート
    s = dup(prs, t_chart)
    title(s, "分析結果④：朝の駅への集中で貸出失敗が出る")
    set_lines(shp(s, "TextBox 6"), "時間帯別の利用（基本ケース）")
    hr = np.array(D["S1"]["ms"]["_hourly"])
    hrs = list(range(5, 24))
    cd = CategoryChartData()
    cd.categories = [str(h) for h in hrs]
    cd.add_series("利用できた", [round(float(hr[h, 1]), 1) for h in hrs])
    cd.add_series("利用できなかった", [round(float(hr[h, 0] - hr[h, 1]), 1) for h in hrs])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.60), Inches(1.35), Inches(5.78), Inches(4.75), cd)
    ch = gf.chart
    style_chart(ch, "件/日", "時刻（時）")
    for ser, col in zip(ch.series, (NAVY, LNAVY)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    ch.plots[0].gap_width = 40
    f7 = 1 - hr[7, 1] / hr[7, 0]
    set_lines(shp(s, "TextBox 9"), f"{f7:.0%}")
    set_lines(shp(s, "TextBox 10"), "7時台に借りられなかった割合")
    set_lines(shp(s, "TextBox 12"), f"{int(med.loc['S1', '駅ポート必要容量'])} 台")
    set_lines(shp(s, "TextBox 13"), f"駅ポート必要容量（容量は{int(cfg['station_port']['max_slots'])}台）")
    set_lines(shp(s, "TextBox 15"), "読み取れること")
    set_lines(shp(s, "TextBox 16"), "朝に住宅側の車両が駅へ出払い、駅ポートも満車になって返せなくなる")
    set_lines(shp(s, "TextBox 17"), "データ：シミュレーション（基本ケース、9〜11月の3か月、1回目の乱数）")
    set_lines(shp(s, "TextBox 19"), "朝の駅ポートの満車と住宅側の在庫不足が制約になる")

    # 12 結果⑤：需要の考え方と移動時間
    s = blank(prs)
    title(s, "分析結果⑤：時間短縮型だけが移動時間を短くする")
    tb(s, 0.60, 0.85, 9.63, 0.45, "需要の決め方で、移動時間の短縮と駅ポートの必要容量が大きく変わる", size=16, color=NAVY, bold=True)
    tt = []
    for i, lab in (("S1", "②転換率型・基本"), ("D2", "②容量10台"), ("B6", "②ポート6か所"), ("E1", "①時間短縮（3分・4分）"),
                   ("E2", "①時間短縮（1分・2分）")):
        tt.append((lab, f1(med.loc[i, '平均短縮移動時間']), f1(med.loc[i, '最大短縮時間']),
                   f1(med.loc[i, '最小短縮時間']), f"{med.loc[i, '平均移動時間']:.1f}", f"{med.loc[i, '最大移動時間']:.1f}",
                   f"{med.loc[i, '最小移動時間']:.1f}", f"{int(med.loc[i, '駅ポート必要容量'])}"))
    tdf = pd.DataFrame(tt, columns=["ケース", "平均短縮", "最大短縮", "最小短縮", "平均移動", "最大移動", "最小移動", "駅必要容量"])
    table(s, tdf, 0.60, 1.45, 9.63, 3.00, col_w=[2.6, 1, 1, 1, 1, 1, 1, 1.1], fs=12, left_cols=(0,), hl_rows=(3,))
    tb(s, 0.60, 4.52, 9.63, 0.3, f"単位：分（駅必要容量は台）。各{reps}回の中央値。短縮＝徒歩だけの時間−実際の時間（マイナス＝徒歩より遅い）",
       size=12, color=SUB)
    read_box(s, 0.60, 4.95, 4.71, 1.45, "②転換率型", ["平均短縮は0分前後。徒歩のほうが早い", "住宅も一定割合で使うため"])
    read_box(s, 5.52, 4.95, 4.71, 1.45, "①時間短縮型", [f"平均{med.loc['E1', '平均短縮移動時間']:.1f}分短縮。ただし駅に集中し",
                                                    f"駅ポートは約{int(med.loc['E1', '駅ポート必要容量'])}台必要"])
    band(s, "需要の決め方を選択モデルに近づけることが今後の課題")

    # 13 結果⑥：総合比較
    s = blank(prs)
    title(s, "分析結果⑥：容量10台が台数・費用とも最も少ない")
    tb(s, 0.60, 0.85, 9.63, 0.4, f"全13ケースの比較（各{reps}回の中央値。台数＝目標80%を満たす最小台数）", size=16, color=NAVY, bold=True)
    rows = []
    for i, r in C.iterrows():
        ok = ach[i]
        n = (f"{round(med.loc[i, '合計台数']):.0f}" if ok == 1 else f"{int(med.loc[i, '合計台数'])}（{int(ok * reps)}/{reps}）"
             if ok > 0 else "達成不可")
        rows.append((i, r["ケース"].replace("（低位12%・3か所・3車種）", ""), f"{med.loc[i, '充足率']:.0%}", n,
                     f"{int(med.loc[i, '駅ポート必要容量'])}", f1(med.loc[i, '平均短縮移動時間']),
                     f"{med.loc[i, '年間総費用(万円)']:.0f}"))
    cdf = pd.DataFrame(rows, columns=["ID", "ケース", "充足率", "台数（達成回）", "駅必要容量", "平均短縮(分)", "年間費用(万円)"])
    hl = [list(C.index).index("D2")]
    table(s, cdf, 0.60, 1.35, 9.63, 4.70, col_w=[0.6, 3.2, 0.9, 1.5, 1.0, 1.1, 1.2], fs=12, left_cols=(1,), hl_rows=hl)
    note(s, "達成不可＝容量まで埋めても80%に届かない。（ ）＝80%を達成した回数")
    band(s, "台数より先に、ポートの容量（区画）の確保を検討すべき")

    # 14 考察・今後に向けて
    s = dup(prs, t_disc)
    set_lines(shp(s, "TextBox 10"), "台数より、ポートの容量（区画）が充足率を決める")
    set_lines(shp(s, "TextBox 11"), ["基本ケースは45台で区画が埋まり77%で頭打ち",
                                     f"容量10台なら3か所・{int(med.loc['D2', '合計台数'])}台で80%（年{med.loc['D2', '年間総費用(万円)']:.0f}万円）"])
    set_lines(shp(s, "TextBox 15"), "朝の駅集中への対応が実証規模を左右する")
    set_lines(shp(s, "TextBox 16"), ["7時台は借りられない人が多く、駅ポートは約30台必要",
                                     "時間短縮型の需要では駅ポートが約50台必要"])
    set_lines(shp(s, "TextBox 20"), "限界：需要と行動は仮定の値に依存する")
    set_lines(shp(s, "TextBox 21"), ["需要表は図からの読み取り・休日も平日と同じ・転換率は暫定",
                                     "反対方向1分・滞在時間・4輪の区画は仮定"])
    set_lines(shp(s, "TextBox 26"), ["需要の決め方（選択モデル）", "大域的な感度分析"])
    set_lines(shp(s, "TextBox 29"), ["容量配分・再配置の比較", "実証で需要・速度を測る"])
    set_lines(shp(s, "TextBox 32"), ["3か所×容量10台・23台案", "6か所×容量5台・36台案"])

    # 15 付録：基本ケースの配置と台数
    s = blank(prs)
    title(s, "付録：基本ケースの配置と初期台数")
    heading(s, 0.60, 0.85, 5.3, "ポート配置（基本ケース・1回目）")
    fit_picture(s, map_png(net, cfg, D, w=5.3, h=4.6), Inches(0.60), Inches(1.35), Inches(5.3), Inches(4.75))
    heading(s, 6.15, 0.85, 4.08, "ポートごとの初期台数")
    R = D["S1"]
    init = R["init"]
    k = R["k"]
    names = [f"P{j + 1}" for j in range(k)] + ["南栗橋駅", "イオン", "公園", "エニタイム"][:init.shape[0] - k]
    idf = pd.DataFrame({"ポート": names, "自転車": init[:, 0], "キック": init[:, 1], "4輪": init[:, 2],
                        "収納": [("なし" if not np.isfinite(c) or c >= 900 else f"{int(c)}") for c in R["caps"]]})
    table(s, idf, 6.15, 1.40, 4.08, 2.9, col_w=[1.6, 1, 1, 0.9, 0.9], fs=12)
    tb(s, 6.15, 4.4, 4.08, 1.5, ["住宅の色＝使うポート（P1〜P3）", "◆＝目的地（赤：南栗橋駅）",
                                 "台数は毎晩戻す初期配置"], size=12, color=SUB, bullets=True)
    note(s, "データ：シミュレーション（基本ケース・1回目の乱数）。道路網：OpenStreetMap＋新規街区の計画図")

    # テンプレートの見本ページ（2〜7枚目）を削除
    sldIdLst = prs.slides._sldIdLst
    for sl in tpl[1:]:
        for sid in list(sldIdLst):
            if prs.part.related_part(sid.rId) is sl.part:
                prs.part.drop_rel(sid.rId)
                sldIdLst.remove(sid)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    prs.save(a.out)
    print("保存:", a.out, len(prs.slides), "枚")


if __name__ == "__main__":
    main()
