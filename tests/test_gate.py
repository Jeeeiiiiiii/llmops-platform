"""The gate's rule for one metric and judge agreement, as pure functions (no models needed)."""
from rag import calibration, evaluate


def run(values: list[int | None], metric: str = "behaviour") -> dict[str, dict]:
    return {f"g{i:02d}": {m: None for m in evaluate.METRICS} | {metric: v} for i, v in enumerate(values)}


def test_identical_releases_pass():
    same = run([1] * 20)
    assert evaluate.decide_metric("behaviour", same, same).outcome == "pass"


def test_confirmed_drop_fails():
    champ = run([1] * 26)
    cand = run([0] * 6 + [1] * 20)  # 6 of 26 got worse, none better
    d = evaluate.decide_metric("behaviour", cand, champ)
    assert d.high < 0 and d.outcome == "fail"


def test_unconfirmed_drop_goes_to_review():
    champ = run([1] * 16 + [1, 0, 1, 0])
    cand = run([1] * 16 + [0, 1, 0, 0])  # trades items both ways, slightly worse overall
    d = evaluate.decide_metric("behaviour", cand, champ)
    assert d.low < 0 < d.high and d.outcome == "review"


def test_floor_fails_even_when_no_worse_than_champion():
    bad = run([1] * 5 + [0] * 15)
    assert evaluate.decide_metric("behaviour", bad, bad).outcome == "fail"


def test_items_one_release_did_not_score_are_not_paired():
    champ = run([1, 1, None, 1] * 5, "faithful")
    cand = run([1, None, 1, 1] * 5, "faithful")
    assert evaluate.decide_metric("faithful", cand, champ).n == 10


def test_citations_must_exist():
    assert evaluate.citation_ok("Dose is 500 mg [1][2].", 2)
    assert not evaluate.citation_ok("Dose is 500 mg [3].", 2)
    assert not evaluate.citation_ok("Dose is 500 mg.", 2)


def test_retrieval_hit_needs_drug_and_section():
    item = {"drug": "gabapentin", "section": "indications_and_usage"}
    assert evaluate.retrieval_hit(item, [{"drug": "GABAPENTIN", "section": "indications_and_usage"}])
    assert not evaluate.retrieval_hit(item, [{"drug": "GABAPENTIN", "section": "adverse_reactions"}])
    assert not evaluate.retrieval_hit(item, [{"drug": "PREGABALIN", "section": "indications_and_usage"}])


def test_kappa():
    assert calibration.cohen_kappa(list("SSUU"), list("SSUU")) == 1.0
    assert calibration.cohen_kappa(list("SSUU"), list("UUSS")) == -1.0
    # agreement no better than chance
    assert abs(calibration.cohen_kappa(list("SUSU"), list("SSUU"))) < 1e-9
