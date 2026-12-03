"""Streamlit-приложение: помощник путешественника по Стамбулу.

Четыре раздела по задачам путешественника:
  1. «Проверить жильё»: параметры и описание объявления -> тип жилья (NLP) -> справедливая цена (ML)
     -> что важно знать по документам (RAG). Итог, шкала цены и графики.
  2. «Вопросы о поездке»: свободные вопросы по официальным документам с источником.
  3. «Цены по районам»: карта и рейтинг районов.
  4. «О проекте»: данные, качество моделей, ограничения.

Оформление (CSS, HTML-блоки, графики) вынесено в ui.py.
Запуск: streamlit run app/app.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl  # noqa: E402
import rag  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="Помощник по Стамбулу", page_icon="🕌", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
ROOM_AUTO = "Определить по описанию"
ROOM_CHOICES = {"Entire home/apt": "Квартира или дом целиком", "Hotel room": "Номер в отеле",
                "Private room": "Отдельная комната"}
ROOM_RU = {"Entire home/apt": "Квартира целиком", "Hotel room": "Номер в отеле",
           "Private/Shared room": "Отдельная комната", "Private room": "Отдельная комната"}
# Вопросы по документам, которые показываются под оценкой цены
PRE_BOOKING = [
    ("Нужно ли хозяину разрешение на посуточную аренду?",
     "Нужно ли хозяину квартиры разрешение на посуточную аренду?"),
    ("Кто отвечает за регистрацию гостей?",
     "Кто отвечает за уведомление о личности проживающих в жилье с разрешением на туристическую аренду?"),
    ("Какой налог на проживание?", "Какой налог на проживание в отеле?"),
]
EXAMPLES = [
    "Как купить İstanbulkart и где её пополнить?",
    "Сколько стоит проезд в метро Стамбула?",
    "Что делать, если потерял паспорт в Стамбуле?",
    "Нужна ли виза для граждан Кыргызстана?",
    "Что такое Tax Free и как вернуть НДС?",
    "How do I call an ambulance in Istanbul?",
]
TOPICS = [("passport", "Виза и правила пребывания"), ("plane", "Аэропорты: IST, SAW, Havaist"),
          ("bus", "Транспорт: İstanbulkart, метро, metrobus"), ("key", "Аренда жилья"),
          ("shield", "Безопасность: 112, потеря паспорта"), ("coins", "Налоги: проживание, Tax Free")]
SHORT_CLASS = {"Entire home/apt": "Квартира", "Private/Shared room": "Комната", "Hotel room": "Отель"}
TOPIC_RU = {"visa": "Виза", "airport": "Аэропорты", "transport": "Транспорт", "rental": "Аренда",
            "safety": "Безопасность", "taxes": "Налоги"}


TOPIC_ICON = {"Виза": "passport", "Аэропорты": "plane", "Транспорт": "bus", "Аренда": "key",
              "Безопасность": "shield", "Налоги": "coins"}


def html(block: str):
    st.markdown(block, unsafe_allow_html=True)


@st.cache_resource
def get_artifacts():
    return pl.load_artifacts()


@st.cache_resource
def get_rag_index():
    return rag.load_index()


@st.cache_data
def get_metrics():
    path = pl.models_dir() / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def get_rag_results() -> dict:
    """Результаты тестов RAG из docs/rag_test_results.md: {"A": (верно, всего), "B": (...)}."""
    path = ROOT / "docs" / "rag_test_results.md"
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    out = {}
    for name in ("A", "B"):
        m = re.search(rf"## Набор {name}.*?Верно: (\d+) из (\d+)", text, flags=re.S)
        if m:
            out[name] = (int(m.group(1)), int(m.group(2)))
    return out


@st.cache_data
def get_doc_topics() -> Counter:
    path = ROOT / "docs" / "sources.csv"
    if not path.exists():
        return Counter()
    df = pd.read_csv(path)
    return Counter(df["topic"].map(lambda t: TOPIC_RU.get(t, t)))


def load_models():
    try:
        return get_artifacts(), None
    except FileNotFoundError as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def ask_docs(question: str):
    """Возвращает (Answer | None, текст ошибки | None)."""
    try:
        return rag.answer(question, get_rag_index()), None
    except (FileNotFoundError, ValueError) as e:
        return None, f"Документы для ответов недоступны: {e}"


@st.cache_data(show_spinner=False)
def model_views(inputs_json: str, room_type: str | None):
    """Графики модели для введённых параметров: по районам, по гостям, по спальням, что-если."""
    inputs = json.loads(inputs_json)
    art = get_artifacts()["price"]
    return (pl.price_by_district(inputs, room_type, art),
            pl.price_curve(inputs, room_type, art, "accommodates"),
            pl.price_curve(inputs, room_type, art, "bedrooms"),
            pl.explain_price(inputs, room_type, art))


def show_sources(sources: list[dict]):
    for s in sources:
        html(ui.source_block(s))


def show_answer(res: "rag.Answer", key: str):
    """Ответ по документам: четыре состояния, у каждого свой вид."""
    if res.status == "answered":
        st.markdown(res.text)
        show_sources(res.sources)
    elif res.status == "related":
        st.warning("**Прямого ответа в документах нет.** Показан ближайший по теме фрагмент, "
                   "проверьте, отвечает ли он на ваш вопрос.", icon=":material/find_in_page:")
        st.markdown(res.text.split("\n\n", 1)[-1])
        show_sources(res.sources)
    elif res.status == "refused":
        with st.container(key=f"refused_{key}"):
            st.warning(res.text, icon=":material/shield:")
    else:
        st.info(res.text, icon=":material/help:")


def show_nlp(res: dict):
    if res["label"] is None:
        st.info(f"**Тип по описанию определить не удалось.** {res['reason']} Цена посчитана без типа.",
                icon=":material/help:")
    elif res["uncertain"]:
        st.warning(f"**Похоже на {res['label']}, но уверенность низкая.** {res['reason']} Тип не использован.",
                   icon=":material/warning:")
    else:
        st.success(f"**По описанию это {res['label']}.** Уверенность {res['confidence']:.0%}, это выше порога.",
                   icon=":material/check_circle:")


def verdict_callout(verdict: str | None, asking: float | None, res: dict):
    if verdict is None:
        return
    ratio = asking / res["price"]
    if verdict == "below":
        st.info(f"**Ниже обычного диапазона.** Это {ratio:.0%} от оценки. Проверьте, что входит в цену и "
                "нет ли скрытых сборов.", icon=":material/arrow_downward:")
    elif verdict == "above":
        st.warning(f"**Выше обычного диапазона.** Это {ratio:.0%} от оценки. Возможно, есть причины (вид, "
                   "удобства), но стоит сравнить с похожими вариантами.", icon=":material/arrow_upward:")
    else:
        st.success(f"**В пределах обычного диапазона.** Это {ratio:.0%} от оценки: типичная цена для "
                   "таких объявлений.", icon=":material/check_circle:")


def summary_items(nlp_res, room_choice, room_type, price_res, asking, question, q_res) -> list[tuple]:
    """Пункты карточки «Итог»: цена из объявления, тип жилья, ответ на вопрос."""
    items = []
    v = ui.verdict_of(asking, price_res) if price_res else None
    if v:
        word = {"below": "Ниже обычного", "inside": "В обычном диапазоне", "above": "Выше обычного"}[v]
        items.append(({"below": "down", "inside": "equal", "above": "up"}[v], "Цена в объявлении", word,
                      f"{ui.money(asking)} за ночь"))
    if nlp_res is not None and nlp_res["label"] and not nlp_res["uncertain"]:
        items.append(("house", "Тип жилья", ROOM_RU.get(nlp_res["label"], nlp_res["label"]),
                      f"{nlp_res['label']}, уверенность {nlp_res['confidence']:.0%}"))
    elif nlp_res is not None:
        items.append(("house", "Тип жилья", "Не определён", "по описанию не понять, цена посчитана без него"))
    elif room_type:
        items.append(("house", "Тип жилья", ROOM_CHOICES.get(room_type, room_type), "указан вручную"))
    elif room_choice == ROOM_AUTO:
        items.append(("house", "Тип жилья", "Не указан", "описания нет, цена посчитана без него"))
    if question.strip() and q_res is not None:
        value, sub = {"answered": ("Найден", "источник указан ниже"),
                      "related": ("Прямого ответа нет", "ниже ближайший фрагмент"),
                      "refused": ("Отказ", "помощник отвечает только по документам"),
                      }.get(q_res.status, ("Не знаю", "в документах ответа нет"))
        items.append(("doc", "Ответ на вопрос", value, sub))
    return items


def price_heading(res: dict, asking: float | None) -> str:
    v = ui.verdict_of(asking, res)
    if v == "below":
        return f"Цена в объявлении {ui.money(asking)} ниже обычного диапазона"
    if v == "above":
        return f"Цена в объявлении {ui.money(asking)} выше обычного диапазона"
    if v == "inside":
        return f"Цена в объявлении {ui.money(asking)} в обычном диапазоне"
    return f"Такое жильё обычно стоит {ui.money(res['low'])} – {ui.money(res['high'])} за ночь"


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    if 11 <= n <= 19:
        return many
    return one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many


def describe(inputs: dict, room_type: str | None) -> str:
    g, b, ba = int(inputs["accommodates"]), int(inputs["bedrooms"]), int(inputs["baths"])
    parts = [ROOM_RU.get(room_type, "").lower()] if room_type else []
    parts += [f"{g} {plural(g, 'гость', 'гостя', 'гостей')}",
              "студия" if b == 0 else f"{b} {plural(b, 'спальня', 'спальни', 'спален')}",
              f"{ba} {plural(ba, 'ванная', 'ванные', 'ванных')}"]
    return ", ".join(p for p in parts if p)


def curve_title(guests: list[dict], beds: list[dict]) -> str:
    """Заголовок-вывод: сколько добавляет следующий гость и следующая спальня."""
    def step(points):
        xs = [p["x"] for p in points]
        cur = next((i for i, p in enumerate(points) if p["is_user"]), None)
        if cur is None or cur + 1 >= len(points) or xs[cur + 1] != xs[cur] + 1:
            return None
        return points[cur + 1]["price"] - points[cur]["price"]
    dg, db = step(guests), step(beds)
    if dg is not None and db is not None:
        return (f"Ещё одна спальня меняет оценку на {ui.money(db, sign=True)}, "
                f"ещё один гость на {ui.money(dg, sign=True)}")
    return "Как цена зависит от гостей и спален"


# ----------------------------------------------------------------------------------------------
html(ui.CSS)
html(ui.hero(n_docs=sum(get_doc_topics().values()) or 18))

tab_listing, tab_ask, tab_map, tab_about = st.tabs(
    [":material/home: Проверить жильё", ":material/chat: Вопросы о поездке",
     ":material/map: Цены по районам", ":material/info: О проекте"])

art, models_error = load_models()
ss = st.session_state

# ---------------------------------- 1. Проверить жильё ---------------------------------------
with tab_listing:
    if models_error:
        st.error(models_error)
    else:
        price_art, nlp_art = art["price"], art["nlp"]
        districts = pl.known_districts(price_art)
        # Параметры вне формы: границы гостей и ванных зависят от числа спален и обновляются сразу.
        defaults = {"district": "Beyoglu" if "Beyoglu" in districts else districts[0],
                    "guests": 2, "bedrooms": 1, "baths": 1}
        for k, v in defaults.items():
            ss.setdefault(k, v)
        g_max, b_max = pl.max_guests(ss["bedrooms"]), pl.max_baths(ss["bedrooms"])
        g_min = max(1, int(ss["bedrooms"]))  # спален не больше, чем гостей
        ss["guests"] = min(max(int(ss["guests"]), g_min), g_max)
        ss["baths"] = min(int(ss["baths"]), b_max)

        left, right = st.columns([5, 7], gap="large")
        with left, st.container(key="form"):
            with st.container(key="card_params"):
                html(ui.section_title("Параметры жилья", 1))
                neighbourhood = st.selectbox("Район", districts, key="district")
                c1, c2 = st.columns(2)
                bedrooms = c1.selectbox(
                    "Спален", list(range(int(pl.LIMITS["bedrooms"][1]) + 1)), key="bedrooms",
                    format_func=lambda n: "Студия" if n == 0 else str(n),
                    help="Студия — квартира, где кровать стоит в общей комнате, без отдельной спальни. "
                         "От числа спален зависит, сколько гостей и ванных можно указать.")
                accommodates = c2.number_input(
                    "Гостей", min_value=g_min, max_value=g_max, step=1, key="guests",
                    help=f"При выбранном числе спален: от {g_min} до {g_max} гостей.")
                baths = st.number_input(
                    "Ванных комнат", min_value=1, max_value=b_max, step=1, key="baths",
                    help=f"Ванная или душевая с туалетом. При выбранном числе спален: до {b_max}.")
                kind = "Студия" if bedrooms == 0 else (
                    f"{bedrooms} {plural(bedrooms, 'спальня', 'спальни', 'спален')}")
                html(ui.hint(f"{kind} — до {g_max} {plural(g_max, 'гостя', 'гостей', 'гостей')} "
                             f"и до {b_max} {plural(b_max, 'ванной', 'ванных', 'ванных')}"))
                st.caption("Поля меняются сразу, кнопка не нужна.")

            with st.form("listing_form", border=False):
                html(ui.section_title("Описание и вопрос", 2))
                text = st.text_area("Описание из объявления (по желанию)", height=112,
                                    help="Лучше на английском: модель обучена на английских описаниях.",
                                    placeholder="Spacious apartment with a balcony and a fully equipped "
                                                "kitchen near the metro…")
                room_choice = st.selectbox(
                    "Тип жилья", [ROOM_AUTO] + list(ROOM_CHOICES) + ["Не указывать"],
                    format_func=lambda k: ROOM_CHOICES.get(k, k),
                    help="По умолчанию тип определяется по описанию. Можно указать вручную.")
                user_question = st.text_input(
                    "Ваш вопрос по документам (по желанию)",
                    placeholder="Что нужно для въезда в Турцию гражданину Кыргызстана?")

                with st.expander("Дополнительно: цена в объявлении, рейтинг, удобства"):
                    asking = st.number_input("Цена в объявлении, ₺ за ночь", min_value=0,
                                             max_value=pl.MAX_ASKING_PRICE, value=0, step=100,
                                             help="0 — не сравнивать.")
                    a2, a3 = st.columns(2)
                    rating = a2.number_input("Рейтинг, от 1 до 5", min_value=0.0, max_value=5.0, value=0.0,
                                             step=0.1, format="%.1f", help="0 — нет оценок.")
                    n_am = a3.number_input("Число удобств в объявлении", min_value=0,
                                           max_value=int(pl.LIMITS["n_amenities"][1]),
                                           value=int(price_art["median_fill"]["n_amenities"]), step=1,
                                           help="Сколько удобств всего перечислено в объявлении. Не меньше, "
                                                "чем отмечено в списке ниже.")
                    shared_bath = st.checkbox("Ванная общая с другими гостями")
                    superhost = st.checkbox("Хозяин — суперхост")
                    amenities = st.multiselect("Частые удобства", price_art["top_amenities"])

                submitted = st.form_submit_button("Оценить цену", type="primary", key="evaluate",
                                                  icon=":material/sell:", width="stretch")
            if submitted:
                ss["evaluated"] = True

        with right:
            if not ss.get("evaluated"):
                html(ui.empty_result())
            else:
                if 0 < rating < 1:
                    st.warning("Рейтинг на Airbnb бывает от 1 до 5. Значение меньше 1 считаю «нет оценок».")
                inputs = {"neighbourhood": neighbourhood, "accommodates": int(accommodates),
                          "bedrooms": int(bedrooms), "baths": int(baths), "shared_bath": shared_bath,
                          "superhost": superhost, "review_score": rating if rating >= 1 else None,
                          "n_amenities": max(int(n_am), len(amenities)), "amenities": list(amenities)}
                asking_price = float(asking) if asking > 0 else None

                # Шаг 1. NLP: тип жилья
                nlp_res, room_type = None, None
                if room_choice == ROOM_AUTO:
                    if text.strip():
                        nlp_res = pl.classify_room_type(text, nlp_art)
                        room_type = nlp_res["ml_room_type"]
                elif room_choice in ROOM_CHOICES:
                    room_type = room_choice

                # Шаг 2. ML: цена
                price_res, price_error = None, None
                try:
                    price_res = pl.predict_price(inputs, room_type, price_art)
                except ValueError as e:
                    price_error = str(e)

                # Шаг 3. RAG: вопрос пользователя
                q_res, q_err = (ask_docs(user_question) if user_question.strip() else (None, None))

                if price_error:
                    st.error(f"**Проверьте ввод.** {price_error}", icon=":material/error:")

                # Итог: всё в одной карточке
                html(ui.summary_card(price_res, summary_items(nlp_res, room_choice, room_type, price_res,
                                                              asking_price, user_question, q_res)))

                if price_res:
                    with st.container(key="card_price"):
                        html(ui.heading(price_heading(price_res, asking_price),
                                        "Обычный диапазон: сюда попадает около 80% похожих объявлений."))
                        html(ui.price_tiles(price_res, neighbourhood))
                        html(ui.price_scale(price_res, asking_price))
                        html(ui.model_note())
                    verdict_callout(ui.verdict_of(asking_price, price_res), asking_price, price_res)

                if nlp_res is not None:
                    show_nlp(nlp_res)

                if price_res:
                    by_district, by_guests, by_beds, what_if = model_views(
                        json.dumps(inputs, sort_keys=True), room_type)
                    with st.container(key="card_districts"):
                        lo, hi = by_district[0], by_district[-1]
                        rank = len(by_district) - next(i for i, r in enumerate(by_district) if r["is_user"])
                        html(ui.heading(
                            f"В других районах такое жильё стоило бы от {ui.money(lo['price'])} "
                            f"до {ui.money(hi['price'])}",
                            f"Цена за ночь по модели для тех же параметров: {describe(inputs, room_type)}. "
                            f"{neighbourhood} — {rank}-й по дороговизне из {len(by_district)}."))
                        show_all = st.toggle(f"Все {len(by_district)} районов", key="all_districts")
                        st.altair_chart(ui.district_chart(by_district, compact=not show_all),
                                        theme=None, width="stretch")
                        if not show_all:
                            st.caption("Показаны 4 самых дешёвых, 4 самых дорогих района и ваш.")
                        html(ui.model_note())

                    with st.container(key="card_curves"):
                        html(ui.heading(curve_title(by_guests, by_beds),
                                        "Как изменится оценка, если поменять один параметр. Это поведение "
                                        "модели, а не правило рынка: ступеньки не сглажены."))
                        g1, g2 = st.columns(2)
                        b = int(bedrooms)
                        g1.markdown(f"**Гостей → цена** · {'студия' if b == 0 else kind.lower()}")
                        g1.altair_chart(ui.curve_chart(by_guests, "Гостей"), theme=None, width="stretch")
                        g2.markdown("**Спален → цена**")
                        g2.altair_chart(ui.curve_chart(by_beds, "Спален", {0: "Студия"}), theme=None,
                                        width="stretch")
                        other = [r for r in what_if if r["label"] not in ("+1 гость", "+1 спальня")]
                        if other:
                            st.markdown("**Что ещё влияет на цену**")
                            html(ui.badges(other))
                        html(ui.model_note("Чувствительность модели при прочих равных, а не причинная связь"))

                if user_question.strip():
                    with st.container(key="card_answer"):
                        html(ui.section_title("Ответ на ваш вопрос"))
                        html(ui.question_echo(user_question))
                        if q_err:
                            st.error(q_err)
                        else:
                            show_answer(q_res, "form")

                html(ui.section_title("Что важно знать перед бронированием"))
                for i, (title, question) in enumerate(PRE_BOOKING):
                    with st.expander(title):
                        res, err = ask_docs(question)
                        if err:
                            st.error(err)
                        else:
                            show_answer(res, f"pre{i}")
                st.caption("Цены из котировок Airbnb в турецких лирах, в основном на даты сентября–октября "
                           "2026. Другие вопросы задайте во вкладке «Вопросы о поездке».")

# ---------------------------------- 2. Вопросы о поездке -------------------------------------
with tab_ask:
    with st.container(key="card_topics"):
        st.markdown("Ответы только из официальных документов. У каждого ответа указан источник и дата "
                    "проверки. Если ответа в документах нет, помощник так и скажет.")
        html(ui.topic_chips(TOPICS))
    st.markdown("**Попробуйте готовый вопрос**")
    with st.container(key="examples"):
        cols = st.columns(3)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
                ss["ask_q"] = ex
    q1, q2 = st.columns([5, 1], vertical_alignment="bottom")
    question = q1.text_input("Ваш вопрос", key="ask_q", placeholder="Например: Нужна ли виза в Турцию?")
    q2.button("Спросить", key="ask_btn", type="primary", width="stretch")
    if question.strip():
        res, err = ask_docs(question)
        with st.container(key="card_trip_answer"):
            if err:
                st.error(err)
            else:
                if res.status == "answered":
                    html(ui.section_title("Ответ найден"))
                html(ui.question_echo(question))
                show_answer(res, "ask")

# ---------------------------------- 3. Цены по районам ----------------------------------------
with tab_map:
    if models_error:
        st.error(models_error)
    else:
        cents = art["price"].get("district_centroids") or {}
        med = art["price"]["district_median"]
        city = float(art["price"]["global_median"])
        mine = ss.get("district", "Beyoglu")
        rows = [{"district": d, "price": float(med[d]), "is_user": d == mine,
                 "lat": cents[d][0], "lon": cents[d][1]} for d in med.index if d in cents]
        if not rows:
            st.info("В модели нет координат районов.")
        else:
            dfm = pd.DataFrame(rows).sort_values("price")
            with st.container(key="card_map"):
                html(ui.heading("Цена за ночь по районам",
                                "Типичная цена за ночь, медиана по объявлениям района. Чем больше круг, тем "
                                "выше цена. Терракотовым отмечен ваш район."))
                st.map(dfm.assign(size=dfm["price"] * 0.5,
                                  color=[ui.CLAY + "DD" if u else ui.IZNIK + "88" for u in dfm["is_user"]]),
                       latitude="lat", longitude="lon", size="size", color="color", zoom=9)
            with st.container(key="card_ranking"):
                if mine in med.index:
                    p = float(med[mine])
                    cmp = "выше" if p > city * 1.03 else "ниже" if p < city * 0.97 else "на уровне"
                    title = f"{mine} стоит {ui.money(p)} за ночь, {cmp} типичной цены по городу {ui.money(city)}"
                else:
                    title = "Медианная цена за ночь по районам"
                html(ui.heading(title, "От дешёвых к дорогим. Район, выбранный на первой вкладке, подсвечен. "
                                       "Пунктир — типичная цена по городу."))
                tourist = st.toggle("Только туристические районы", key="tourist_only",
                                    help=", ".join(sorted(ui.TOURIST_DISTRICTS)))
                view = dfm[dfm["district"].isin(ui.TOURIST_DISTRICTS)] if tourist else dfm
                view = view.assign(
                    label=[f"{d} · ваш район" if u else d for d, u in zip(view["district"], view["is_user"])],
                    price_label=[ui.money(p) for p in view["price"]])
                st.altair_chart(ui.style(ui.bar_ranking(view, mean=city, row=26 if not tourist else 34)),
                                theme=None, width="stretch")
                html(ui.model_note("Цены объявлений, а не оценка безопасности или удобства района. "
                                   "Inside Airbnb, выпуск 25.09.2026, CC BY 4.0."))

# ---------------------------------- 4. О проекте ---------------------------------------------
with tab_about:
    html(ui.section_title("Как это работает"))
    html(ui.how_cards([
        ("NLP", "Тип жилья по тексту", "Модель читает английское описание и определяет: квартира целиком, "
                                        "отдельная комната или номер в отеле. Если уверенность ниже порога, "
                                        "тип не используется."),
        ("ML", "Оценка цены", "Градиентный бустинг оценивает цену за ночь по параметрам жилья и показывает "
                              "диапазон, в который попадает около 80% похожих объявлений."),
        ("RAG", "Ответы по документам", "Помощник ищет ответ в официальных документах и показывает источник. "
                                        "Если ответа нет, он говорит «не знаю»."),
    ]))
    metrics = get_metrics()
    html(ui.section_title("Качество"))
    if metrics is None:
        st.info("Файл models/metrics.json не найден.")
    else:
        ml, nlp = metrics["ml"], metrics["nlp"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Ошибка цены (MAE)", ui.money(ml["mae_gb_final_true_room_type"]),
                  help="Средняя абсолютная ошибка модели на тесте.")
        m2.metric("Ошибка простого сравнения", ui.money(ml["mae_baseline_district_median"]),
                  help="Медиана по району. Модель должна быть заметно лучше.")
        nlp_with = nlp.get("with_threshold", {})
        if nlp_with:
            m3.metric("Тип жилья, macro-F1", f"{nlp_with['macro_f1']:.2f}",
                      help=f"При пороге уверенности {nlp['threshold']}: отвечает на "
                           f"{nlp_with['answered_share']:.0%} описаний.")

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="card_mae"):
            ratio = ml["mae_baseline_district_median"] / ml["mae_gb_final_true_room_type"]
            html(ui.heading(f"Модель ошибается в {ratio:.1f} раза меньше простого сравнения".replace(".", ","),
                            "Средняя ошибка цены за ночь, ₺. Меньше — лучше."))
            mae = pd.DataFrame([
                {"name": "Медиана по району", "mae": ml["mae_baseline_district_median"], "is_user": False},
                {"name": "Линейная модель", "mae": ml.get("mae_ridge"), "is_user": False},
                {"name": "Бустинг (итог)", "mae": ml["mae_gb_final_true_room_type"], "is_user": True},
            ]).dropna()
            st.altair_chart(ui.vbar_chart(mae, "name", "mae", "money"), theme=None, width="stretch")
            cv = ml.get("cv_5fold_train")
            if cv:
                st.caption(f"Кросс-валидация, 5 фолдов: {ui.money(cv['model_mae_mean'])} ± {cv['model_mae_std']} ₺ "
                           f"против {ui.money(cv['baseline_mae_mean'])} ± {cv['baseline_mae_std']} ₺. "
                           f"Обучающих объявлений {ui.num(metrics['data']['n_train'])}, тестовых "
                           f"{ui.num(metrics['data']['n_test'])}.")
        with c2, st.container(key="card_f1"):
            html(ui.heading("Тип жилья по описанию: точнее, когда модель уверена",
                            "F1 по трём классам, 1 — идеально."))
            no_t, with_t = nlp.get("no_threshold", {}), nlp.get("with_threshold", {})
            f1_rows = []
            for cls in (no_t.get("f1_by_class") or {}):
                n = (no_t.get("support_by_class") or {}).get(cls, 0)
                name = SHORT_CLASS.get(cls, cls)
                f1_rows.append({"cls": name, "group": "без порога", "f1": no_t["f1_by_class"][cls], "n": n})
                if cls in (with_t.get("f1_by_class") or {}):
                    f1_rows.append({"cls": name, "group": "с порогом 70%", "f1": with_t["f1_by_class"][cls],
                                    "n": with_t["support_by_class"].get(cls, 0)})
            if f1_rows:
                st.altair_chart(ui.grouped_bars(pd.DataFrame(f1_rows)), theme=None, width="stretch")
            if with_t:
                support = no_t.get("support_by_class") or {}
                counts = ", ".join(f"{SHORT_CLASS.get(c, c).lower()} {ui.num(n)}" for c, n in support.items())
                st.caption(f"С порогом модель берётся за {with_t['answered_share']:.0%} описаний. Объявлений в "
                           f"тесте: {counts}. Отелей мало, поэтому их оценка менее надёжна.")

    rag_res, topics = get_rag_results(), get_doc_topics()
    with st.container(key="card_rag"):
        a, b = rag_res.get("A"), rag_res.get("B")
        title = "Ответы по документам: проверка на вопросах"
        if a and b:
            title = f"Ответы по документам: {a[0]} из {a[1]} на своём наборе, {b[0]} из {b[1]} на независимом"
        html(ui.heading(title, "Вопросы по документам, вне документов и попытки обмана."))
        tiles = []
        if a:
            tiles.append(("Набор A", f"{a[0]} из {a[1]}", "Порог подобран на этом наборе."))
        if b:
            tiles.append(("Набор B, независимый", f"{b[0]} из {b[1]}", "Порог на нём не менялся."))
        if tiles:
            html(ui.stat_tiles(tiles))
        if topics:
            st.markdown(f"**{sum(topics.values())} документов по {len(topics)} темам**")
            html(ui.topic_chips([(TOPIC_ICON.get(t, "doc"), f"{t} · {n} {plural(n, 'документ', 'документа', 'документов')}")
                                 for t, n in topics.items()]))

    html(ui.section_title("Данные и ограничения"))
    html(ui.numbered_list([
        "Данные: Inside Airbnb, Стамбул, выпуск 25.09.2026, лицензия CC BY 4.0. Один выпуск, цены в лирах.",
        "Цены в основном на сентябрь–октябрь 2026. Объекты дороже 39 366 ₺ за ночь не оцениваются.",
        "Тип жилья определяется только по английским описаниям. На русском или турецком модель отвечает "
        "«не уверен».",
        "Поиск по документам идёт по словам, а не по смыслу: редкие формулировки вопроса могут дать «не знаю».",
        "Приложение не определяет мошенничество и не заменяет консультацию официальных служб.",
    ]))
    html(ui.section_title("Команда"))
    html(ui.team([("Kholikov Baiirbek", "ML и приложение"), ("Muratbekov Batyi", "RAG"),
                  ("Amatjanov Nurbek", "NLP")], "Наргиза Жумалиева"))

html(ui.footer())
