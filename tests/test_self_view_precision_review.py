from scripts import validate_normal_event as validation


def test_time_collision_is_sent_to_semantic_review_when_collector_is_supplied(monkeypatch):
    entries = [{'object': 'documents/office_hours.md', 'would_not_recall': ['18:30']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    findings = []
    errors = validation.self_view_task_fact_findings(
        {'preferred_dinner_time': '18:30'}, persona='user_d', documents=[],
        judge_findings_out=findings)
    assert errors == []
    assert len(findings) == 1 and 'task_fact_precision_needs_review' in findings[0]
    assert 'office_hours' in findings[0]


def test_temporal_collision_does_not_hide_a_specific_unknown_identifier(monkeypatch):
    entries = [{'object': 'documents/notice.md', 'would_not_recall': ['18:30', 'INV-48271']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    findings = []
    errors = validation.self_view_task_fact_findings(
        {'answer': 'INV-48271 at 18:30'}, persona='user_d', documents=['documents/notice.md'],
        judge_findings_out=findings)
    assert len(errors) == 1 and 'task_fact_not_known_to_user' in errors[0]


def test_lookup_date_also_needs_review_not_automatic_acceptance(monkeypatch):
    entries = [{'object': 'documents/checklist.md', 'would_not_recall': ['December 23']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    findings = []
    errors = validation.self_view_task_fact_findings(
        {'followup': 'December 23'}, persona='user_d', documents=['documents/checklist.md'],
        judge_findings_out=findings)
    assert errors == []
    assert len(findings) == 1 and 'task_fact_precision_needs_review' in findings[0]


def test_same_source_unknown_time_is_still_flagged_for_adjudication(monkeypatch):
    entries = [{'object': 'documents/office_hours.md', 'would_not_recall': ['18:30']}]
    monkeypatch.setattr(validation, 'self_view_entries_for', lambda *args: entries)
    findings = []
    errors = validation.self_view_task_fact_findings(
        {'recalled_office_closing_time': '18:30'}, persona='user_d',
        documents=['documents/office_hours.md'], judge_findings_out=findings)
    assert errors == []
    assert len(findings) == 1
    assert 'recalled_office_closing_time' in findings[0]
    assert 'This is not knowledge approval' in findings[0]
