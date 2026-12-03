import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import pipeline as pl  # noqa: E402

AM = [f"amenity {i}" for i in range(15)]
BASE_NUM = ["accommodates", "bedrooms", "baths", "review_scores_rating", "latitude", "longitude",
            "n_amenities", "shared_bath", "superhost", "no_rating"]


def make_price_art():
    rng = np.random.default_rng(42)
    n = 300
    cat = ["room_type", "neighbourhood_cleansed"]
    num = BASE_NUM + [f"am_{i}" for i in range(15)]
    df = pd.DataFrame({
        "room_type": rng.choice(["Entire home/apt", "Private room", "Hotel room"], n),
        "neighbourhood_cleansed": rng.choice(["Beyoglu", "Kadikoy"], n)})
    for c in num:
        df[c] = rng.random(n)
    y = np.log1p(3000 + 2000 * df["accommodates"] + 500 * rng.random(n))
    pre = ColumnTransformer([
        ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                             encoded_missing_value=np.nan), cat),
        ("n", "passthrough", num)])
    model = Pipeline([("p", pre), ("m", HistGradientBoostingRegressor(
        categorical_features=[True, True] + [False] * len(num), max_iter=30, random_state=42))])
    model.fit(df[cat + num], y)
    return {"model": model, "cat": cat, "num": num,
            "median_fill": pd.Series({c: 0.5 for c in num}),
            "top_amenities": AM, "range_q10": 0.7, "range_q90": 1.5, "price_cap_try": 40000.0,
            "district_median": pd.Series({"Beyoglu": 4500.0, "Kadikoy": 4000.0}),
            "global_median": 4200.0,
            "district_centroids": {"Beyoglu": (41.03, 28.98), "Kadikoy": (40.99, 29.03)}}


def make_nlp_art():
    texts = ["entire apartment with kitchen and balcony near metro",
             "private room in shared flat with friendly host",
             "hotel room with breakfast and daily cleaning service",
             "whole flat sea view terrace modern kitchen",
             "cozy private bedroom in family home",
             "hotel suite reception 24 hour front desk"] * 5
    labels = ["Entire home/apt", "Private/Shared room", "Hotel room"] * 10
    labels = (["Entire home/apt", "Private/Shared room", "Hotel room",
               "Entire home/apt", "Private/Shared room", "Hotel room"] * 5)
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                     ("lr", LogisticRegression(max_iter=500, random_state=42))])
    pipe.fit(texts, labels)
    return {"clf": pipe, "threshold": 0.4, "classes": list(pipe.classes_),
            "to_ml": {"Entire home/apt": "Entire home/apt", "Hotel room": "Hotel room",
                      "Private/Shared room": "Private room"}}


GOOD = {"neighbourhood": "Beyoglu", "accommodates": 2, "bedrooms": 1, "baths": 1.0,
        "shared_bath": False, "superhost": False, "review_score": None,
        "n_amenities": 30, "amenities": ["amenity 1"]}


def test_mask_contacts():
    t = pl.mask_contacts("Call +90 532 123 45 67 or mail me a@b.com, see https://x.com/y and @host_name")
    assert "[PHONE]" in t and "[EMAIL]" in t and "[URL]" in t and "[HANDLE]" in t
    assert "532" not in t and "a@b.com" not in t


def test_parse_baths():
    assert pl.parse_baths("1.5 baths") == 1.5
    assert pl.parse_baths("Half-bath") == 0.5
    assert np.isnan(pl.parse_baths(None))


@pytest.mark.parametrize("key,value", [("accommodates", -5), ("accommodates", 0), ("bedrooms", -1),
                                       ("baths", 99), ("review_score", 7), ("latitude", 10.0)])
def test_validation_rejects_impossible_values(key, value):
    art = make_price_art()
    bad = {**GOOD, key: value}
    assert pl.validate_inputs(bad, art)
    with pytest.raises(ValueError):
        pl.predict_price(bad, None, art)


def test_validation_unknown_district_and_missing():
    art = make_price_art()
    assert pl.validate_inputs({**GOOD, "neighbourhood": "Nowhere"}, art)
    assert pl.validate_inputs({**GOOD, "bedrooms": None}, art)


def test_predict_price_range_ordering():
    art = make_price_art()
    res = pl.predict_price(GOOD, "Entire home/apt", art)
    assert res["low"] < res["price"] < res["high"]
    assert res["baseline"] == 4500.0


def test_predict_price_with_missing_room_type():
    art = make_price_art()
    res = pl.predict_price(GOOD, None, art)
    assert res["price"] > 0


def test_features_have_training_columns():
    art = make_price_art()
    X = pl.build_features(GOOD, "Hotel room", art)
    assert list(X.columns) == art["cat"] + art["num"]
    assert X.loc[0, "no_rating"] == 1 and X.loc[0, "am_1"] == 1


def test_classify_short_text_is_uncertain():
    r = pl.classify_room_type("hi", make_nlp_art())
    assert r["uncertain"] and r["label"] is None and r["reason"]


def test_classify_unknown_language_is_uncertain():
    r = pl.classify_room_type("Просторная квартира в центре города рядом с метро и парком", make_nlp_art())
    assert r["uncertain"] and r["label"] is None


def test_classify_normal_text_returns_label():
    r = pl.classify_room_type("entire apartment with kitchen and balcony near metro", make_nlp_art())
    assert r["label"] in {"Entire home/apt", "Private/Shared room", "Hotel room"}
    assert 0.0 <= r["confidence"] <= 1.0


def test_classify_masks_contacts():
    r = pl.classify_room_type("entire apartment kitchen balcony call +90 532 123 45 67 now", make_nlp_art())
    assert "532" not in r["text_used"]


def test_load_artifacts_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        pl.load_artifacts(tmp_path)


def test_explain_price_sorted_and_skips_invalid():
    art = make_price_art()
    rows = pl.explain_price({**GOOD, "accommodates": 16, "bedrooms": 7}, "Entire home/apt", art)
    assert all(r["label"] != "+1 гость" for r in rows)  # 17 гостей вне допустимых границ
    deltas = [abs(r["delta"]) for r in rows]
    assert deltas == sorted(deltas, reverse=True) and rows


def test_explain_price_rejects_bad_input():
    with pytest.raises(ValueError):
        pl.explain_price({**GOOD, "accommodates": -5}, None, make_price_art())


@pytest.mark.parametrize("patch", [
    {"bedrooms": 0, "accommodates": 10},           # студия на 10 человек
    {"bedrooms": 1, "accommodates": 9},            # 1 спальня на 9 человек
    {"bedrooms": 3, "accommodates": 2},            # спален больше, чем гостей
    {"bedrooms": 1, "baths": 6},                   # 6 ванных на одну спальню
    {"bedrooms": 0, "baths": 2},                   # 2 ванные в студии
    {"accommodates": 2.5},                         # дробное число гостей
    {"n_amenities": 0, "amenities": ["amenity 1", "amenity 2"]},
])
def test_validation_rejects_inconsistent_combinations(patch):
    art = make_price_art()
    assert pl.validate_inputs({**GOOD, **patch}, art)


@pytest.mark.parametrize("patch", [
    {"bedrooms": 0, "accommodates": 2, "baths": 1},
    {"bedrooms": 0, "accommodates": 4, "baths": 1},
    {"bedrooms": 2, "accommodates": 6, "baths": 3},
    {"bedrooms": 7, "accommodates": 16, "baths": 2},
])
def test_validation_accepts_plausible_combinations(patch):
    assert pl.validate_inputs({**GOOD, **patch}, make_price_art()) == []


def test_limits_helpers():
    assert pl.max_guests(0) == 4 and pl.max_guests(1) == 4 and pl.max_guests(3) == 8
    assert pl.max_guests(10) == 16
    assert pl.max_baths(0) == 1 and pl.max_baths(2) == 3


def test_price_by_district_sorted_and_marks_user():
    rows = pl.price_by_district(GOOD, "Entire home/apt", make_price_art())
    assert [r["district"] for r in rows if r["is_user"]] == ["Beyoglu"]
    prices = [r["price"] for r in rows]
    assert prices == sorted(prices) and len(rows) == 2


def test_price_curve_guests_within_limits_and_user_point_matches():
    art = make_price_art()
    pts = pl.price_curve({**GOOD, "bedrooms": 1, "accommodates": 2}, None, art, "accommodates")
    assert [p["x"] for p in pts] == [1, 2, 3, 4]  # 1 спальня: до 4 гостей
    own = next(p for p in pts if p["is_user"])
    assert own["x"] == 2 and own["price"] == pl.predict_price(GOOD, None, art)["price"]


def test_price_curve_bedrooms_starts_from_studio():
    pts = pl.price_curve(GOOD, None, make_price_art(), "bedrooms")
    assert pts[0]["x"] == 0 and [p["x"] for p in pts if p["is_user"]] == [1]


def test_price_curve_rejects_bad_input_and_param():
    art = make_price_art()
    with pytest.raises(ValueError):
        pl.price_curve({**GOOD, "accommodates": -1}, None, art, "accommodates")
    with pytest.raises(ValueError):
        pl.price_curve(GOOD, None, art, "baths")
