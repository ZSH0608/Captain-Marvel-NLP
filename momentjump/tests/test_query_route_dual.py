from src.ingest.dual_channel import normalize_score_query_to_english, score_to_english_forms, split_dual_channel
from src.retrieve.query_route import route_match_query
from src.segment import TimedText


def test_route_score():
    assert route_match_query("比分变成四比十一的地方") == "score"
    assert route_match_query("19:19 那个时刻") == "score"


def test_route_highlight():
    assert route_match_query("黄雅琼精彩吊球") == "highlight"
    assert route_match_query("网前封网的地方") == "highlight"


def test_english_score_forms():
    s = score_to_english_forms(19, 17)
    assert "19-17" in s
    assert "nineteen" in s


def test_normalize_query():
    q = normalize_score_query_to_english("比分来到五比十三")
    assert "5-13" in q or "five" in q


def test_split_dual():
    items = [
        TimedText(0, 1, "黄雅琼发球"),
        TimedText(1, 2, "目前是 11比7"),
        TimedText(2, 3, "这个吊球打得很漂亮"),
    ]
    dual = split_dual_channel(items, "v1")
    assert len(dual["referee_score"]) == 1
    assert "eleven" in dual["referee_score"][0].text.lower() or "11-7" in dual["referee_score"][0].text
    assert len(dual["commentary_highlight"]) == 2
