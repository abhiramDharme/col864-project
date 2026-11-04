from col864_eval.report import curve_for, partition_table


def _row(uid, tag, n_correct, text):
    return {
        "unique_id": uid,
        "level": 3,
        "n_samples": 4,
        "n_correct": n_correct,
        "model_tag": tag,
        "samples": [{"text": text, "pred": "1", "correct": n_correct > 0}] * 4,
    }


def test_partition_and_curve():
    base = [_row("a", "base", 0, "no"), _row("b", "base", 2, "Wait")]
    rl = [_row("a", "rl", 1, "Let's check"), _row("b", "rl", 4, "ok")]
    table = partition_table(list(zip(base, rl)))
    assert table["counts"]["frontier"] == 1
    assert table["counts"]["shared"] == 1
    assert table["reflection_completions"]["base"]["Wait"] == 4
    curve = curve_for(base, ks=[1, 4])
    assert curve[4] > curve[1]
