from app.graph import route_after_router, route_after_grade
from app.tools import get_order_status


def test_router_sends_faq_to_retrieve():
    assert route_after_router({"route": "faq"}) == "retrieve"


def test_router_sends_order_to_agent():
    assert route_after_router({"route": "order"}) == "agent"


def test_router_sends_other_to_refuse():
    assert route_after_router({"route": "other"}) == "refuse"


def test_order_status_known():
    assert get_order_status.invoke({"order_id": "123"}) == "shipped"


def test_order_status_unknown():
    assert get_order_status.invoke({"order_id": "999"}) == "not found"


from app.graph import MAX_RETRIES


def test_grade_good_docs_go_to_generate():
    state = {"docs": ["Returns: 30 days"], "rewrites": 0}
    assert route_after_grade(state) == "generate"


def test_grade_no_docs_first_time_rewrites():
    state = {"docs": [], "rewrites": 0}
    assert route_after_grade(state) == "rewrite"


def test_grade_no_docs_one_rewrite_left():
    state = {"docs": [], "rewrites": MAX_RETRIES - 1}
    assert route_after_grade(state) == "rewrite"


def test_grade_no_docs_cap_reached_goes_to_fallback():
    state = {"docs": [], "rewrites": MAX_RETRIES}
    assert route_after_grade(state) == "fallback"


def test_grade_good_docs_win_even_at_cap():
    state = {"docs": ["Returns: 30 days"], "rewrites": MAX_RETRIES}
    assert route_after_grade(state) == "generate"


from app.graph import pick_docs


def test_pick_docs_keeps_chosen_numbers():
    assert pick_docs(["a", "b", "c"], [1, 3]) == ["a", "c"]


def test_pick_docs_ignores_bad_numbers():
    assert pick_docs(["a", "b"], [7, 0]) == []


def test_pick_docs_empty():
    assert pick_docs(["a", "b"], []) == []