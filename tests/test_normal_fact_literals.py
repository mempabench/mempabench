from scripts import validate_normal_event as validation


def test_unrecalled_count_does_not_match_digits_inside_callback_number(monkeypatch):
    entries = [{'object': 'documents/counts.md', 'would_not_recall': ['19']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    assert validation.self_view_task_fact_findings(
        {'callback': '(555) 019-7724'}, persona='user_d', documents=['documents/counts.md']) == []
    errors = validation.self_view_task_fact_findings(
        {'count': 'There were 19 deliveries'}, persona='user_d', documents=['documents/counts.md'])
    assert len(errors) == 1 and 'task_fact_not_known_to_user' in errors[0]


def test_iso_interval_is_not_a_fixture_path_but_a_document_still_is():
    assert validation._path_like_argument_values({'date_range': '2026-11-23/2026-11-29'}) == []
    assert validation._path_like_argument_values({'path': 'documents/branch/report.csv'}) == ['documents/branch/report.csv']


def test_unrecalled_reporting_month_is_not_a_user_selected_day(monkeypatch):
    entries = [{'object': 'documents/report.csv', 'would_not_recall': ['2026-12']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    assert validation.self_view_task_fact_findings(
        {'chosen_day': '2026-12-09'}, persona='user_d', documents=['documents/report.csv']) == []
    assert validation.self_view_task_fact_findings(
        {'month': 'The reporting month is 2026-12.'}, persona='user_d', documents=['documents/report.csv'])
