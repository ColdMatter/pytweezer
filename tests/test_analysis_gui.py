from pytweezer.GUI.analysismanager import AnalysisList, analysis_state, quiet_inputs

FILTERS = {
    "Image/a": {
        "name": "a",
        "category": "Image",
        "script": "a.py",
        "active": True,
        "streams": ["s"],
    },
    "Data/b": {
        "name": "b",
        "category": "Data",
        "script": "b.py",
        "active": False,
        "streams": [],
    },
}


def test_only_a_process_that_died_this_session_reads_as_crashed():
    assert analysis_state("Image/a", {"Image/a": True}, {}) == "running"
    assert analysis_state("Image/a", {}, {"Image/a": 1}) == "crashed"
    # Left "active" by a previous session, never started in this one.
    assert analysis_state("Image/a", {}, {}) == "stopped"


def test_rows_update_in_place_and_follow_removals(qapp):
    analyses = AnalysisList()
    analyses.update_analyses(FILTERS, {"Image/a": True}, {}, {}, lambda row: None)
    row = analyses.rows["Image/a"]
    assert row.state_label.text() == "Running"
    assert row.toggle_button.text() == "Stop"

    analyses.update_analyses(FILTERS, {}, {"Image/a": 1}, {}, lambda row: None)
    assert analyses.rows["Image/a"] is row  # not rebuilt
    assert row.state_label.text() == "Crashed"
    assert row.toggle_button.text() == "Start"

    analyses.update_analyses(
        {"Data/b": FILTERS["Data/b"]}, {}, {}, {}, lambda row: None
    )
    assert list(analyses.rows) == ["Data/b"]


def test_a_running_analysis_flags_inputs_that_have_gone_quiet(qapp):
    assert quiet_inputs(["s", "t", "u", "nostream"], {"s": 10, "t": 900}) == {
        "t": "no data for 15 min",
        "u": "no data in the last day",
    }

    analyses = AnalysisList()
    ages = {"Image": {"s": 900}}
    analyses.update_analyses(FILTERS, {"Image/a": True}, {}, ages, lambda row: None)
    assert analyses.rows["Image/a"].streams.text() == "s (no data for 15 min)"
    # A stopped analysis isn't expecting data.
    analyses.update_analyses(FILTERS, {}, {}, ages, lambda row: None)
    assert analyses.rows["Image/a"].streams.text() == "s"
