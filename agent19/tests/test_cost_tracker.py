
from agent.cost_tracker import CostTracker


class MockResponse:

    usage_metadata = {
        "input_tokens": 100,
        "output_tokens": 50
    }


def test_token_tracking():

    tracker = CostTracker()

    usage = tracker.record(MockResponse())

    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50

    report = tracker.report()

    assert report["total_tokens"] == 150
    assert report["requests"] == 1


def test_cumulative_tracking():

    tracker = CostTracker()

    tracker.record(MockResponse())
    tracker.record(MockResponse())

    report = tracker.report()

    assert report["input_tokens"] == 200
    assert report["output_tokens"] == 100
    assert report["total_tokens"] == 300
    assert report["requests"] == 2
