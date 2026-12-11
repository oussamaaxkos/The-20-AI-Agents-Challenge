from app.tools.research_tools import calculate_expression, get_current_utc_time


def test_calculate_expression_valid():
    result = calculate_expression.invoke({"expression": "(10 + 5) * 2"})
    assert result == "30.0"


def test_calculate_expression_rejects_unsafe_code():
    result = calculate_expression.invoke({"expression": "__import__('os').system('echo hi')"})
    assert result.startswith("Calculation error:")


def test_get_current_utc_time():
    result = get_current_utc_time.invoke({})
    assert result.endswith("UTC")