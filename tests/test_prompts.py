from col864_eval.prompts import render_prompt


def test_boxed_braces_survive_format():
    prompt = render_prompt("What is 1+1?", "qwen-boxed")
    assert r"\boxed{}" in prompt
    assert "What is 1+1?" in prompt
    cot = render_prompt("What is 1+1?", "qwen25-math-cot")
    assert r"\boxed{}" in cot
