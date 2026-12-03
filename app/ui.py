"""Оформление приложения по макету «Помощник по Стамбулу»: CSS, HTML-блоки и графики Altair.

Здесь только внешний вид. Логика (модели, проверки, RAG) остаётся в pipeline.py и rag.py.
"""
from __future__ import annotations

import html

import altair as alt
import pandas as pd

# ---------- палитра из дизайн-системы ----------
BOSPHORUS = "#0B4A5E"   # шапка, карточка «Итог», маркер оценки
IZNIK = "#0E5C73"       # основной цвет, кнопки, ссылки
IZNIK_LIGHT = "#E3EEF1"
SAND = "#F4F1EA"        # фон страницы
SAND_DARK = "#ECE7DB"
CLAY = "#B5502F"        # акцент: своё (район, объявление, параметры)
CLAY_TEXT = "#8F3A1D"
INK = "#14262B"
MUTED = "#55656B"
LINE = "#D9D2C1"
NEUTRAL = "#7F9299"     # остальные столбцы и линии графиков
NEUTRAL_LIGHT = "#C9D3D6"
GRID = "#E4DFD1"
AXIS = "#B9B29F"
FONT = "Manrope"

VERDICT = {  # цвета вердикта по цене: ромб и текст
    "below": {"fill": "#1B4F82", "text": "#1B4F82", "word": "ниже"},
    "inside": {"fill": "#17603F", "text": "#17603F", "word": "в диапазоне"},
    "above": {"fill": "#C27A00", "text": "#7A4F00", "word": "выше"},
}

TOURIST_DISTRICTS = {"Fatih", "Beyoglu", "Besiktas", "Kadikoy", "Sisli", "Uskudar"}

# ---------- иконки (контурные SVG из макета) ----------
ICONS = {
    "doc": "M6 3h9l4 4v14H6zM14 3v5h5M9 13h6M9 17h6",
    "link": "M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1",
    "calendar": "M4 6h16v14H4zM4 10h16M8 3v4M16 3v4",
    "check": "M5 12.5l4.5 4.5L19 7.5",
    "up": "M12 19V5M6 11l6-6 6 6",
    "down": "M12 5v14M6 13l6 6 6-6",
    "equal": "M5 9h14M5 15h14",
    "house": "M4 21V8l8-5 8 5v13M9 21v-6h6v6M8 11h.01M12 11h.01M16 11h.01",
    "info": "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 11v5M12 8h.01",
    "chat": "M21 12a8 8 0 0 1-11.5 7.2L4 20l1-4.5A8 8 0 1 1 21 12z",
    "x": "M6 6l12 12M18 6L6 18",
    "tag": "M3 12V4h8l10 10-8 8L3 12zM7.5 8h.01",
    "plane": "M2 16l20-6-20-6 4 6-4 6zM6 10h8",
    "bus": "M5 4h14v12H5zM5 11h14M8 19v-3M16 19v-3M8 14h.01M16 14h.01",
    "key": "M15 7a4 4 0 1 1-3.9 5H3v3h3v3h3v-3h2.1A4 4 0 0 1 15 7zM16 10h.01",
    "shield": "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z",
    "coins": "M8 8a5 3 0 1 0 10 0a5 3 0 1 0-10 0M8 8v4c0 1.7 2.2 3 5 3s5-1.3 5-3V8M6 14v3c0 1.7 2.2 3 5 3 1.4 0 2.6-.3 3.5-.8",
    "passport": "M6 3h12v18H6zM12 8a3 3 0 1 0 0 6 3 3 0 0 0 0-6M9 17h6",
}


def icon(name: str, size: int = 18, color: str = "currentColor", stroke: float = 2) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
            f'style="flex:none"><path d="{ICONS[name]}"/></svg>')


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def money(x: float, sign: bool = False) -> str:
    """5071.2 -> «5 071 ₺» (неразрывные пробелы); со sign: «+350 ₺» / «−763 ₺»."""
    s = f"{abs(x):,.0f}".replace(",", " ")
    prefix = ("+" if x >= 0 else "−") if sign else ("−" if x < 0 else "")
    return f"{prefix}{s} ₺"


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


# ---------- CSS ----------
CSS = f"""
<style>
@import url("https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap");
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: {SAND}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMain"] {{ overflow-x: hidden; }}
.block-container {{ max-width: 1100px; padding: 0 2rem 4rem; }}
h1, h2, h3, h4 {{ font-weight: 800 !important; letter-spacing: -0.02em; color: {INK}; }}
:focus-visible {{ outline: 3px solid {CLAY} !important; outline-offset: 2px; }}

/* шапка на всю ширину */
.ist-hero {{ position: relative; overflow: hidden; margin: -16px calc(50% - 50vw) 0; background-color: {BOSPHORUS};
  background-image: radial-gradient(circle at 1px 1px, rgba(255,255,255,.09) 1px, transparent 0); background-size: 20px 20px; }}
.ist-hero .inner {{ position: relative; max-width: 1100px; margin: 0 auto; padding: 72px 2rem 56px; }}
.ist-hero h1 {{ margin: 0; font-size: 36px; line-height: 1.1; color: #fff !important; padding: 0; }}
.ist-hero p {{ margin: 12px 0 0; max-width: 660px; font-size: 16.5px; line-height: 1.5; color: {IZNIK_LIGHT}; }}
.ist-hero .chips {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 22px; }}
.ist-hero .chip {{ display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
  background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.28); color: #fff; font-size: 13px; font-weight: 600; }}
.ist-hero svg.skyline {{ position: absolute; right: 0; bottom: 0; width: 100%; height: 80px; opacity: .13; }}

/* вкладки */
[data-testid="stTabs"] [role="tablist"] {{ gap: 28px; border-bottom: 1px solid {LINE} !important; box-shadow: none !important; }}
[data-testid="stTabs"] button[role="tab"] {{ padding: 14px 2px; }}
[data-testid="stTabs"] button[role="tab"] p {{ font-size: 15px; font-weight: 600; color: {MUTED}; }}
[data-testid="stTabs"] button[aria-selected="true"] p {{ color: {IZNIK}; font-weight: 700; }}
[data-baseweb="tab-highlight"] {{ background: {CLAY} !important; height: 3px !important; }}
[data-baseweb="tab-border"] {{ display: none; }}

/* карточки: st.container(key="card_…") */
[class*="st-key-card"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 20px; }}
.st-key-form {{ position: sticky; top: 1rem; }}

/* метрики, раскрывающиеся блоки, формы */
[data-testid="stMetric"] {{ background: {SAND}; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 16px; }}
[data-testid="stMetricValue"] {{ font-weight: 800; font-size: 1.6rem; font-variant-numeric: tabular-nums; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ font-weight: 600; color: {MUTED}; }}
[data-testid="stExpander"] details {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; }}
[data-testid="stExpander"] summary p {{ font-weight: 700; }}
[data-testid="stForm"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 20px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 13.5px; font-weight: 700; color: {INK}; }}

/* поля: белый фон и тёмная рамка задаёт тема (.streamlit/config.toml) */
/* подсказки Streamlit «Press Enter to submit form» и счётчик символов внутри поля закрывают текст */
[data-testid="InputInstructions"] {{ display: none !important; }}
[data-testid="stCheckbox"] p, [data-testid="stToggle"] p {{ font-size: 14.5px; }}
[data-testid="stExpander"] summary {{ background: {SAND}; border-radius: 12px; }}
[data-testid="stTabs"] {{ --st-divider: {LINE}; }}
hr {{ border-color: {LINE} !important; }}

/* кнопки */
.stButton > button, [data-testid="stFormSubmitButton"] > button {{ border-radius: 12px; min-height: 46px; font-weight: 700; }}
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"], .stButton > button[kind="primary"] {{
  min-height: 54px; font-size: 1.05rem; font-weight: 800; background: {IZNIK}; border-color: {IZNIK}; }}
.st-key-examples .stButton > button {{ min-height: 44px; border-radius: 999px; background: #fff; border: 1px solid {LINE};
  color: {INK}; font-weight: 600; justify-content: flex-start; text-align: left; }}
.st-key-examples .stButton > button p {{ white-space: normal; text-align: left; }}
.st-key-examples .stButton > button:hover {{ border-color: {IZNIK}; color: {IZNIK}; }}

/* плашки: цвет, значок и слово */
[data-testid="stAlertContainer"] {{ border-radius: 12px; border: 1px solid; color: {INK}; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ background: #E3F2EA; border-color: #9CCDB2; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ background: #FBF1D3; border-color: #E3C16F; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background: #E4EEF8; border-color: #A9C6E3; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ background: #FBE7E4; border-color: #E3A39C; }}
[data-testid="stAlertContentSuccess"] strong {{ color: #17603F; }}
[data-testid="stAlertContentWarning"] strong {{ color: #7A4F00; }}
[data-testid="stAlertContentInfo"] strong {{ color: #1B4F82; }}
[data-testid="stAlertContentError"] strong {{ color: #9A231B; }}
/* отказ: нейтральный серый, не красный */
[class*="st-key-refused"] [data-testid="stAlertContainer"] {{ background: {SAND_DARK} !important; border-color: {LINE} !important; }}
[class*="st-key-refused"] [data-testid="stAlertContentWarning"] strong {{ color: {INK}; }}

/* HTML-блоки */
.ist-h {{ margin: 0; font-size: 19px; line-height: 1.3; font-weight: 800; letter-spacing: -.01em; color: {INK}; }}
.ist-sub {{ margin: 4px 0 0 !important; font-size: 13.5px !important; line-height: 1.45; color: {MUTED}; }}
.ist-note {{ display: flex; gap: 8px; align-items: center; font-size: 12.5px !important; line-height: 1.4; color: {MUTED};
  margin: 6px 0 0 !important; }}
.ist-summary h2.lbl {{ display: flex !important; align-items: center; gap: 8px; margin: 0 !important; padding: 0 !important;
  font-size: 15px !important; font-weight: 700 !important; color: #CFE3E8 !important; text-transform: uppercase;
  letter-spacing: .06em; }}
h2.ist-section-title {{ display: flex !important; align-items: center; gap: 10px; margin: 8px 0 4px !important;
  padding: 0 !important; font-size: 20px !important; line-height: 1.25 !important; font-weight: 800; letter-spacing: -.01em;
  color: {INK}; scroll-margin-top: 0; }}
h3.ist-h {{ padding: 0 !important; font-size: 19px !important; line-height: 1.3 !important; }}
.ist-tiles {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 14px 0 6px; }}
.ist-tile {{ display: flex; flex-direction: column; gap: 4px; padding: 14px 16px; border-radius: 12px; background: {SAND};
  border: 1px solid {LINE}; min-width: 0; }}
.ist-tile.main {{ background: {IZNIK_LIGHT}; border-color: #B5CFD6; }}
.ist-tile .l {{ font-size: 13px; font-weight: 600; color: {MUTED}; }}
.ist-tile .v {{ font-size: 25px; line-height: 1.25; font-weight: 800; color: {INK}; font-variant-numeric: tabular-nums;
  letter-spacing: -.01em; white-space: nowrap; }}
.ist-tile .v.small {{ font-size: 19px; padding-top: 4px; }}
.ist-tile .s {{ font-size: 12.5px; line-height: 1.4; color: {MUTED}; }}
.ist-step {{ flex: none; margin-right: 12px; width: 28px; height: 28px; border-radius: 50%; background: {IZNIK}; color: #fff; font-size: 14px;
  font-weight: 800; display: inline-flex; align-items: center; justify-content: center; }}
.ist-hint {{ display: flex; gap: 10px; align-items: center; padding: 10px 12px; border-radius: 10px; background: #EFE9DA;
  font-size: 13.5px; line-height: 1.4; color: {INK}; color: {INK}; }}
.ist-badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.ist-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 999px; background: #fff;
  border: 1px solid {LINE}; font-size: 13.5px; font-weight: 600; color: {INK}; }}
.ist-badge b.up {{ color: #17603F; }} .ist-badge b.down {{ color: #9A231B; }}
.ist-footer {{ margin-top: 32px; padding-top: 16px; border-top: 1px solid {LINE}; font-size: 12.5px; line-height: 1.5; color: {MUTED}; }}

/* телефон: одна колонка, кнопка «Оценить цену» внизу */
@media (max-width: 640px) {{
  .block-container {{ padding: 0 1rem 5rem; }}
  .ist-hero .inner {{ padding: 64px 1rem 40px; }}
  .ist-hero h1 {{ font-size: 28px; }}
  .st-key-form {{ position: static; }}
  .st-key-evaluate {{ position: sticky; bottom: 0; z-index: 10; background: #fff; padding: 12px 0 8px; }}
  .ist-summary .grid {{ grid-template-columns: 1fr !important; }}
  .ist-summary .hero-price {{ font-size: 44px !important; }}
  .ist-tiles {{ grid-template-columns: 1fr; }}
}}
</style>
"""

SKYLINE = (
    '<svg class="skyline" viewBox="0 0 1100 80" preserveAspectRatio="xMaxYMax slice" aria-hidden="true">'
    '<g fill="#fff"><path d="M640 80V52Q640 26 690 26Q740 26 740 52V80Z"/>'
    '<path d="M600 80V62Q600 46 625 46Q650 46 650 62V80Z"/><path d="M730 80V62Q730 46 755 46Q780 46 780 62V80Z"/>'
    '<path d="M590 80V30L594 10L598 30V80Z"/><path d="M776 80V30L780 10L784 30V80Z"/>'
    '<path d="M900 80V34H908L903 26L920 8L937 26L932 34H940V80Z"/>'
    '<path d="M280 80V58Q280 40 310 40Q340 40 340 58V80Z"/><path d="M346 80V36L349 18L352 36V80Z"/>'
    '<path d="M1010 80V60Q1010 46 1035 46Q1060 46 1060 60V80Z"/><path d="M1064 80V40L1067 24L1070 40V80Z"/>'
    "</g></svg>")


def hero(n_docs: int = 18) -> str:
    chips = [("doc", f"{n_docs} официальных документов"), ("link", "У каждого ответа есть источник"),
             ("calendar", "Цены Airbnb, сентябрь–октябрь 2026")]
    chips_html = "".join(f'<span class="chip">{icon(i, 15, "#fff")}{esc(t)}</span>' for i, t in chips)
    return (f'<div class="ist-hero">{SKYLINE}<div class="inner"><h1>Помощник по Стамбулу</h1>'
            "<p>Проверьте цену жилья за ночь и получите ответы по официальным документам: виза, транспорт, "
            f'аренда, безопасность, налоги</p><div class="chips">{chips_html}</div></div></div>')


def section_title(text: str, step: int | None = None) -> str:
    badge = f'<span class="ist-step">{step}</span>' if step else ""
    return f'<h2 class="ist-section-title">{badge}{esc(text)}</h2>'


def heading(title: str, sub: str | None = None) -> str:
    """Заголовок-вывод над графиком и строка пояснения."""
    s = f'<h3 class="ist-h">{esc(title)}</h3>'
    if sub:
        s += f'<p class="ist-sub">{esc(sub)}</p>'
    return s


def hint(text: str) -> str:
    return f'<div class="ist-hint"><span style="color:{IZNIK};display:flex">{icon("info", 18)}</span>{esc(text)}</div>'


def model_note(text: str = "Оценка модели, а не реальные объявления") -> str:
    return f'<p class="ist-note">{icon("info", 14)}{esc(text)}</p>'


def footer() -> str:
    return ('<div class="ist-footer">Учебный проект курса Generative AI. Цены из котировок Airbnb на '
            "сентябрь–октябрь 2026, оценка ориентировочная, приложение не определяет мошенничество.</div>")


def empty_result() -> str:
    items = [("house", "Тип жилья по описанию"), ("tag", "Цена за ночь и обычный диапазон"),
             ("doc", "Ответ по документам с источником")]
    li = "".join(f'<li style="display:flex;gap:10px;align-items:center;font-size:15px;color:{INK}">'
                 f'<span style="width:32px;height:32px;border-radius:50%;background:{IZNIK_LIGHT};display:flex;'
                 f'align-items:center;justify-content:center;color:{IZNIK}">{icon(i, 17)}</span>{esc(t)}</li>'
                 for i, t in items)
    return (f'<div style="background:#fff;border:1.5px dashed {AXIS};border-radius:16px;padding:32px 28px;'
            'display:flex;flex-direction:column;gap:16px">'
            f'<h2 class="ist-section-title" style="margin:0">Здесь появится итог</h2>'
            f'<p style="margin:0;font-size:15px;line-height:1.55;color:{MUTED}">Заполните параметры жилья и нажмите '
            "«Оценить цену». Описание, цена из объявления и вопрос по документам нужны не обязательно.</p>"
            f'<p style="margin:0;font-size:13.5px;font-weight:700;color:{INK}">Вы получите:</p>'
            f'<ul style="list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px">{li}</ul></div>')


# ---------- карточка «Итог» ----------
def _summary_item(icon_name: str, label: str, value: str, sub: str) -> str:
    return (f'<div style="display:flex;gap:12px;align-items:flex-start;min-width:0">'
            f'<span style="flex:none;width:36px;height:36px;border-radius:50%;background:rgba(255,255,255,.14);'
            f'display:flex;align-items:center;justify-content:center">{icon(icon_name, 18, "#fff")}</span>'
            f'<div style="display:flex;flex-direction:column;gap:3px;min-width:0">'
            f'<span style="font-size:13px;font-weight:600;color:#CFE3E8">{esc(label)}</span>'
            f'<span style="font-size:18px;line-height:1.25;font-weight:800;color:#fff">{esc(value)}</span>'
            f'<span style="font-size:13.5px;line-height:1.4;color:#CFE3E8">{esc(sub)}</span></div></div>')


def summary_card(price_res: dict | None, items: list[tuple[str, str, str, str]]) -> str:
    """Тёмная карточка «Итог»: крупная оценка и до трёх пунктов (значок, подпись, значение, пояснение)."""
    if price_res:
        top = (f'<div style="display:flex;flex-direction:column;gap:4px">'
               f'<span style="font-size:13px;font-weight:600;color:#CFE3E8">Оценка за ночь</span>'
               f'<div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap">'
               f'<span class="hero-price" style="font-size:56px;line-height:1;font-weight:800;letter-spacing:-.03em;'
               f'color:#fff;font-variant-numeric:tabular-nums">{money(price_res["price"])}</span>'
               f'<span style="font-size:15px;color:#CFE3E8">за ночь</span></div>'
               f'<span style="font-size:15px;color:#fff;font-weight:600;margin-top:4px">Обычный диапазон '
               f'{money(price_res["low"])} – {money(price_res["high"])}</span></div>')
    else:
        top = ('<div style="display:flex;flex-direction:column;gap:6px">'
               '<span style="font-size:30px;line-height:1.15;font-weight:800;color:#fff">Не удалось посчитать</span>'
               '<span style="font-size:15px;color:#CFE3E8">Цена, диапазон и тип жилья появятся после '
               "исправления ввода.</span></div>")
    grid = "".join(_summary_item(*it) for it in items)
    cols = max(1, len(items))
    body = (f'<div style="height:1px;background:rgba(255,255,255,.22)"></div>'
            f'<div class="grid" style="display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:18px">'
            f"{grid}</div>") if items else ""
    return (f'<section class="ist-summary" style="background:{BOSPHORUS};background-image:radial-gradient(circle at 1px 1px,'
            'rgba(255,255,255,.07) 1px,transparent 0);background-size:20px 20px;border-radius:16px;padding:26px;'
            'display:flex;flex-direction:column;gap:20px">'
            f'<h2 class="lbl">{icon("check", 18, "#CFE3E8", 2.5)}Итог</h2>'
            f"{top}{body}</section>")


def price_tiles(res: dict, district: str) -> str:
    """Три плитки: оценка, обычный диапазон, медиана по району (без обрезки длинных значений)."""
    tiles = [("main", "Оценка за ночь", money(res["price"]), "", "модель"),
             ("", "Обычный диапазон", f"{num(res['low'])} – {money(res['high'])}", "small",
              "около 80% похожих объявлений"),
             ("", "Медиана по району", money(res["baseline"]), "", district)]
    return '<div class="ist-tiles">' + "".join(
        f'<div class="ist-tile {c}"><span class="l">{esc(l)}</span><span class="v {vc}">{esc(v)}</span>'
        f'<span class="s">{esc(sub)}</span></div>' for c, l, v, vc, sub in tiles) + "</div>"


# ---------- шкала цены ----------
def verdict_of(asking: float | None, res: dict) -> str | None:
    if not asking:
        return None
    if asking < res["low"]:
        return "below"
    if asking > res["high"]:
        return "above"
    return "inside"


def price_scale(res: dict, asking: float | None) -> str:
    """HTML-полоса: обычный диапазон, оценка модели, медиана района и ромб с ценой из объявления."""
    vals = [res["low"], res["high"], res["price"], res["baseline"]] + ([asking] if asking else [])
    lo = max(0, (min(vals) * 0.85) // 1000 * 1000)
    hi = -(-(max(vals) * 1.1) // 1000) * 1000
    pos = lambda v: f"{(v - lo) / (hi - lo) * 100:.1f}%"  # noqa: E731
    parts = [
        f'<span style="position:absolute;top:0;left:{pos(res["price"])};transform:translateX(-50%);font-size:13.5px;'
        f'font-weight:800;color:{BOSPHORUS};white-space:nowrap">Оценка {money(res["price"])}</span>',
        f'<div style="position:absolute;top:30px;left:0;right:0;height:12px;border-radius:6px;background:{GRID}"></div>',
        f'<div style="position:absolute;top:30px;left:{pos(res["low"])};width:{(res["high"] - res["low"]) / (hi - lo) * 100:.1f}%;'
        'height:12px;border-radius:6px;background:#8FC0CE;border:1px solid #5E9DB0;box-sizing:border-box"></div>',
        f'<div style="position:absolute;top:34px;left:{pos(res["baseline"])};width:2px;height:16px;margin-left:-1px;'
        f'background:{MUTED}"></div>',
        f'<div style="position:absolute;top:24px;left:{pos(res["price"])};width:4px;height:24px;margin-left:-2px;'
        f'border-radius:2px;background:{BOSPHORUS}"></div>',
        f'<span style="position:absolute;top:54px;left:{pos(res["low"])};transform:translateX(-50%);font-size:12.5px;'
        f'font-weight:600;color:{MUTED}">{num(res["low"])}</span>',
        f'<span style="position:absolute;top:54px;left:{pos(res["high"])};transform:translateX(-50%);font-size:12.5px;'
        f'font-weight:600;color:{MUTED}">{num(res["high"])}</span>',
        f'<span style="position:absolute;top:54px;left:0;font-size:11.5px;color:{MUTED}">{num(lo)}</span>',
        f'<span style="position:absolute;top:54px;right:0;font-size:11.5px;color:{MUTED}">{num(hi)}</span>',
    ]
    legend = [
        f'<span style="width:4px;height:14px;border-radius:2px;background:{BOSPHORUS}"></span>Оценка модели {money(res["price"])}',
        '<span style="width:22px;height:10px;border-radius:5px;background:#8FC0CE;border:1px solid #5E9DB0"></span>'
        f'Обычный диапазон {num(res["low"])} – {money(res["high"])}',
        f'<span style="width:2px;height:14px;background:{MUTED}"></span>Медиана по району {money(res["baseline"])}',
    ]
    v = verdict_of(asking, res)
    height = 76
    if v:
        c = VERDICT[v]
        p = (asking - lo) / (hi - lo)
        shift = "-86%" if p > 0.7 else ("-14%" if p < 0.3 else "-50%")
        arrow = {"below": "down", "inside": "equal", "above": "up"}[v]
        parts += [
            f'<div style="position:absolute;top:27px;left:{pos(asking)};width:16px;height:16px;margin-left:-8px;'
            f'background:{c["fill"]};border:2px solid #fff;transform:rotate(45deg);box-shadow:0 0 0 1px {c["text"]}"></div>',
            f'<span style="position:absolute;top:80px;left:{pos(asking)};transform:translateX({shift});font-size:13px;'
            f'font-weight:800;color:{c["text"]};white-space:nowrap;display:inline-flex;align-items:center;gap:6px">'
            f'{icon(arrow, 15, c["text"], 2.5)}В объявлении {money(asking)}, {c["word"]}</span>',
        ]
        legend.append(f'<span style="width:10px;height:10px;background:{c["fill"]};transform:rotate(45deg);'
                      f'box-shadow:0 0 0 1px {c["text"]}"></span>Цена в объявлении {money(asking)}')
        height = 112
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:8px;font-size:13px;color:{INK}">{x}</span>'
                  for x in legend)
    aria = (f"Шкала цены: оценка модели {num(res['price'])}, обычный диапазон {num(res['low'])} – {num(res['high'])}, "
            f"медиана по району {num(res['baseline'])}" + (f", цена в объявлении {num(asking)}" if asking else ""))
    return (f'<div role="img" aria-label="{esc(aria)}" style="position:relative;height:{height}px;margin:8px 8px 4px">'
            f'{"".join(parts)}</div><div style="display:flex;flex-wrap:wrap;gap:8px 18px;margin:4px 0 8px">{leg}</div>')


# ---------- источник ответа ----------
def source_block(s: dict) -> str:
    name = esc(s.get("source_name", ""))
    title = esc(s.get("title", ""))
    url = esc(s.get("url", "#"))
    return (f'<div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding:14px 16px;border-radius:12px;'
            f'background:{IZNIK_LIGHT};border:1px solid #B5CFD6;margin:6px 0">'
            f'<span style="flex:none;width:40px;height:40px;border-radius:10px;background:{IZNIK};display:flex;'
            f'align-items:center;justify-content:center">{icon("doc", 22, "#fff")}</span>'
            f'<div style="flex:1 1 200px;min-width:0;display:flex;flex-direction:column;gap:2px">'
            f'<span style="font-size:12px;font-weight:700;color:{MUTED};letter-spacing:.06em">ИСТОЧНИК</span>'
            f'<a href="{url}" target="_blank" rel="noopener" style="font-size:15.5px;font-weight:700;line-height:1.35;'
            f'color:{IZNIK}">{name} — {title}</a></div>'
            f'<span style="display:inline-flex;align-items:center;gap:6px;font-size:13.5px;font-weight:600;color:{INK};'
            f'background:#fff;border:1px solid #B5CFD6;border-radius:999px;padding:5px 12px">{icon("calendar", 15)}'
            f'Проверено {esc(s.get("date", ""))}</span></div>')


def question_echo(question: str) -> str:
    return (f'<p style="margin:0 0 6px;display:flex;gap:8px;align-items:flex-start;font-size:13.5px;color:{MUTED};'
            f'line-height:1.45">{icon("chat", 16)}{esc(question)}</p>')


def badges(rows: list[dict]) -> str:
    items = "".join(f'<span class="ist-badge">{esc(r["label"])} '
                    f'<b class="{"up" if r["delta"] >= 0 else "down"}">{money(r["delta"], sign=True)}</b></span>'
                    for r in rows)
    return f'<div class="ist-badges">{items}</div>'


def topic_chips(topics: list[tuple[str, str]]) -> str:
    items = "".join(f'<span class="ist-badge" style="background:{IZNIK_LIGHT};border-color:#B5CFD6">'
                    f'<span style="color:{IZNIK};display:flex">{icon(i, 16)}</span>{esc(t)}</span>' for i, t in topics)
    return f'<div class="ist-badges" style="margin:8px 0 4px">{items}</div>'


def how_cards(cards: list[tuple[str, str, str]]) -> str:
    items = "".join(
        f'<div style="background:#fff;border:1px solid {LINE};border-radius:16px;padding:20px;display:flex;'
        f'flex-direction:column;gap:8px"><span style="align-self:flex-start;padding:3px 10px;border-radius:999px;'
        f'background:{IZNIK_LIGHT};color:{IZNIK};font-size:12px;font-weight:800;letter-spacing:.06em">{esc(tag)}</span>'
        f'<h3 class="ist-h" style="font-size:17px">{esc(title)}</h3>'
        f'<p style="margin:0;font-size:14.5px;line-height:1.55;color:{INK}">{esc(text)}</p></div>'
        for tag, title, text in cards)
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px">{items}</div>')


def stat_tiles(tiles: list[tuple[str, str, str]]) -> str:
    items = "".join(
        f'<div style="flex:1 1 200px;background:{SAND};border:1px solid {LINE};border-radius:12px;padding:14px 16px;'
        f'display:flex;flex-direction:column;gap:4px"><span style="font-size:13px;font-weight:600;color:{MUTED}">'
        f'{esc(label)}</span><span style="font-size:27px;font-weight:800;color:{INK};font-variant-numeric:tabular-nums">'
        f'{esc(value)}</span><span style="font-size:12.5px;line-height:1.4;color:{MUTED}">{esc(sub)}</span></div>'
        for label, value, sub in tiles)
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin:8px 0">{items}</div>'


def numbered_list(items: list[str]) -> str:
    li = "".join(
        f'<li style="display:flex;gap:12px;align-items:flex-start;font-size:15px;line-height:1.5;color:{INK}">'
        f'<span class="ist-step" style="margin-right:0;width:26px;height:26px;font-size:13px;background:{SAND_DARK};color:{INK}">'
        f'{i}</span><span style="padding-top:2px">{esc(t)}</span></li>' for i, t in enumerate(items, 1))
    return f'<ol style="list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px">{li}</ol>'


def team(people: list[tuple[str, str]], teacher: str) -> str:
    cards = "".join(
        f'<div style="flex:1 1 220px;display:flex;gap:12px;align-items:center;background:#fff;border:1px solid {LINE};'
        f'border-radius:14px;padding:14px 16px"><span style="flex:none;width:40px;height:40px;border-radius:50%;'
        f'background:{IZNIK};color:#fff;font-weight:800;display:flex;align-items:center;justify-content:center">'
        f'{esc(n[0])}</span><div style="display:flex;flex-direction:column"><strong style="font-size:15px;color:{INK}">'
        f'{esc(n)}</strong><span style="font-size:13.5px;color:{MUTED}">{esc(r)}</span></div></div>'
        for n, r in people)
    return (f'<div style="display:flex;flex-wrap:wrap;gap:12px">{cards}</div>'
            f'<p style="margin:12px 0 0;font-size:14px;color:{MUTED}">Преподаватель: <strong style="color:{INK}">'
            f"{esc(teacher)}</strong>. Учебный проект курса Generative AI.</p>")


# ---------- графики Altair ----------
MONEY_LABEL = "replace(format(datum.price, ',.0f'), ',', ' ') + ' ₺'"
THOUSANDS_AXIS = ("datum.value >= 1000 ? replace(format(datum.value / 1000, '.2~f'), '.', ',') + ' тыс.' "
                  ": format(datum.value, '.0f')")


def style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (chart.configure(font=FONT, background="transparent", padding={"left": 14, "right": 6, "top": 6, "bottom": 4})
            .configure_view(stroke=None)
            .configure_axis(labelFont=FONT, labelFontSize=12, labelFontWeight=600, labelColor=MUTED,
                            titleFont=FONT, titleFontSize=12, titleFontWeight=500, titleColor=MUTED,
                            gridColor=GRID, gridWidth=1, domainColor=AXIS, tickColor=AXIS)
            .configure_text(font=FONT))


def _highlight(field: str = "is_user", on: str = CLAY, off: str = NEUTRAL):
    return alt.condition(f"datum.{field}", alt.value(on), alt.value(off))


def bar_ranking(df: pd.DataFrame, label_col: str = "label", mean: float | None = None,
                row: int = 34) -> alt.LayerChart:
    """Горизонтальные столбцы цены, «своё» подсвечено, подписи значений справа."""
    order = df[label_col].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label_col}:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=230, labelFontSize=13, labelColor=INK, ticks=False, domain=False)),
        tooltip=[alt.Tooltip(f"{label_col}:N", title="Район"),
                 alt.Tooltip("price:Q", title="Цена за ночь, ₺", format=",.0f")])
    xmax = float(df["price"].max()) * 1.18
    bars = base.mark_bar(size=min(20, row - 12), cornerRadiusEnd=4).encode(
        x=alt.X("price:Q", title=None, scale=alt.Scale(domain=[0, xmax], nice=False),
                axis=alt.Axis(labelExpr=THOUSANDS_AXIS, tickCount=5, grid=True, domain=False, ticks=False)),
        color=_highlight())
    text = base.mark_text(align="left", dx=6, fontSize=12.5, fontWeight=800).encode(
        x="price:Q", text=alt.Text("price_label:N"),
        color=alt.condition("datum.is_user", alt.value(CLAY_TEXT), alt.value(INK)))
    layers = [bars, text]
    if mean is not None:
        m = pd.DataFrame({"price": [mean], "t": [f"Средняя по городу {money(mean)}"]})
        rule = alt.Chart(m).mark_rule(strokeDash=[5, 4], strokeWidth=2, color=INK).encode(x="price:Q")
        layers.insert(0, rule)  # пунктир под столбцами и подписями
    return alt.layer(*layers).properties(height=max(row * len(df), 80))


def district_chart(rows: list[dict], compact: bool) -> alt.LayerChart:
    df = pd.DataFrame(rows)
    df["rank"] = range(1, len(df) + 1)
    if compact and len(df) > 9:
        user = df[df["is_user"]]
        df = pd.concat([df.head(4), user, df.tail(4)]).drop_duplicates("district")
    df["label"] = [f"{d} · ваш район" if u else d for d, u in zip(df["district"], df["is_user"])]
    df["price_label"] = [money(p) for p in df["price"]]
    return style(bar_ranking(df))


def curve_chart(points: list[dict], x_title: str, x_labels: dict | None = None) -> alt.LayerChart:
    """Линия с точками: прямые отрезки без сглаживания, своя точка крупная и акцентная."""
    df = pd.DataFrame(points)
    df["x_label"] = [x_labels.get(x, str(x)) if x_labels else str(x) for x in df["x"]]
    df["price_label"] = [money(p) for p in df["price"]]
    order = df["x_label"].tolist()
    lo, hi = float(df["price"].min()), float(df["price"].max())
    pad = max((hi - lo) * 0.25, 300)
    base = alt.Chart(df).encode(
        x=alt.X("x_label:N", sort=order, title=x_title,
                axis=alt.Axis(labelAngle=0, labelFontSize=12.5, ticks=False, domainColor=AXIS)),
        y=alt.Y("price:Q", title=None, scale=alt.Scale(domain=[max(0, lo - pad), hi + pad], nice=False),
                axis=alt.Axis(labelExpr=THOUSANDS_AXIS, tickCount=4, grid=True, domain=False, ticks=False)),
        tooltip=[alt.Tooltip("x_label:N", title=x_title), alt.Tooltip("price:Q", title="Цена за ночь, ₺", format=",.0f")])
    line = base.mark_line(strokeWidth=2.5, interpolate="linear", color=NEUTRAL)
    dots = base.transform_filter("!datum.is_user").mark_point(filled=True, size=70, fill="#fff",
                                                              stroke=NEUTRAL, strokeWidth=2.5, opacity=1)
    ring = base.transform_filter("datum.is_user").mark_point(size=520, stroke=CLAY, strokeWidth=1.5, opacity=1)
    own = base.transform_filter("datum.is_user").mark_point(filled=True, size=300, fill=CLAY, stroke="#fff",
                                                            strokeWidth=2.5, opacity=1)
    label = base.transform_filter("datum.is_user").mark_text(dy=-22, fontSize=13, fontWeight=800, color=CLAY_TEXT
                                                             ).encode(text="price_label:N")
    return style(alt.layer(line, dots, ring, own, label).properties(height=230))


def vbar_chart(df: pd.DataFrame, x: str, y: str, y_format: str, height: int = 240) -> alt.LayerChart:
    """Вертикальные столбцы от нуля, «своё»/итоговое подсвечено, подписи значений сверху."""
    order = df[x].tolist()
    df = df.assign(value_label=[money(v) if y_format == "money" else format(v, y_format) for v in df[y]])
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=12.5, labelColor=INK, labelLimit=160, ticks=False)),
        y=alt.Y(f"{y}:Q", title=None, scale=alt.Scale(zero=True),
                axis=alt.Axis(grid=True, domain=False, ticks=False, tickCount=4, labelExpr=THOUSANDS_AXIS)))
    bars = base.mark_bar(size=44, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(color=_highlight())
    text = base.mark_text(dy=-9, fontSize=13, fontWeight=800).encode(
        text=alt.Text("value_label:N"),
        color=alt.condition("datum.is_user", alt.value(CLAY_TEXT), alt.value(INK)))
    return style(alt.layer(bars, text).properties(height=height))


def grouped_bars(df: pd.DataFrame, height: int = 240) -> alt.LayerChart:
    """F1 по классам: «без порога» светлым, «с порогом» акцентом, ось от нуля до 1."""
    order = df["cls"].drop_duplicates().tolist()
    groups = ["без порога", "с порогом 70%"]
    base = alt.Chart(df).encode(
        x=alt.X("cls:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12.5, labelColor=INK,
                                                               labelLimit=200, ticks=False)),
        xOffset=alt.XOffset("group:N", sort=groups),
        y=alt.Y("f1:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(grid=True, domain=False, ticks=False, tickCount=5, format=".1f")),
        tooltip=[alt.Tooltip("cls:N", title="Класс"), alt.Tooltip("group:N", title="Вариант"),
                 alt.Tooltip("f1:Q", title="F1", format=".3f"), alt.Tooltip("n:Q", title="n в тесте")])
    bars = base.mark_bar(size=30, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        color=alt.Color("group:N", sort=groups, scale=alt.Scale(domain=groups, range=[NEUTRAL_LIGHT, CLAY]),
                        legend=alt.Legend(title=None, orient="top", labelFontSize=12.5, symbolType="square")))
    text = base.mark_text(dy=-8, fontSize=12, fontWeight=800, color=INK).encode(text=alt.Text("f1:Q", format=".2f"))
    return style(alt.layer(bars, text).properties(height=height))
