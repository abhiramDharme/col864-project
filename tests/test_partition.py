from col864_eval.data import stratified_subset
from col864_eval.partition import count_reflection_markers, label_problem


def test_regimes_follow_the_proposal():
    # 8/64 = 0.125 is inside [0.10, 0.40]; also shared.
    labels = label_problem(8, 20, 64)
    assert labels == {"shared": True, "edge": True, "frontier": False}
    # 6/64 = 0.09375 is below the edge band.
    assert label_problem(6, 20, 64)["edge"] is False
    assert label_problem(0, 3, 64)["frontier"] is True
    assert label_problem(0, 0, 64)["frontier"] is False


def test_reflection_markers_are_case_insensitive():
    counts = count_reflection_markers("Wait, let's check. Alternatively, wait.")
    assert counts["Wait"] == 2
    assert counts["Let's check"] == 1
    assert counts["Alternatively"] == 1
    assert counts["any"] == 1


def test_stratified_subset_covers_every_level():
    rows = []
    for level, count in [(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)]:
        for i in range(count):
            rows.append(
                {
                    "unique_id": f"{level}-{i}",
                    "problem": "p",
                    "answer": "1",
                    "subject": "Algebra",
                    "level": level,
                    "solution": "",
                }
            )
    chosen = stratified_subset(rows, 20, seed=0)
    assert len(chosen) == 20
    assert {row["level"] for row in chosen} == {1, 2, 3, 4, 5}
    # Proportional: level 5 should contribute more than level 1.
    counts = {}
    for row in chosen:
        counts[row["level"]] = counts.get(row["level"], 0) + 1
    assert counts[5] > counts[1]
