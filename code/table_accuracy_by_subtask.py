#!/usr/bin/env python3
"""논문 <표 4-1>과 부록 표 11·12: 첫 호출(rep=1)의 모델별 하위 과제 정답률(S1·S3·S4, 한국어 프롬프트, 검색 없음).

저장소 루트에서 실행:  python code/table_accuracy_by_subtask.py
입력: results/all_trials_scored_compact.csv   출력: results/accuracy_by_subtask_rep1.csv

첫 호출은 run_tag와 관계없이 rep=1인 기록 전체이다. 문항 22개의 첫 호출은 run_tag가 smoke로
기록되어 있으므로 smoke를 빼면 안 된다(pilot5에는 같은 문항의 2~5회차만 있다).
읽어 내지 못한 응답은 오답으로 센다. 초안 정답이 없는 S1d·S1f와 확장 문항(v0.3)은 넣지 않는다.
"""
import pandas as pd

MODELS = ["claude-haiku-5-5", "gemini-3.8-flash", "claude-sonnet-5-5", "deepseek-v4-pro", "perplexity-sonar",
          "gemma-4-31b-it", "gpt-5.4", "gpt-4o", "HCX-007", "HCX-005"]
d = pd.read_csv("results/all_trials_scored_compact.csv", low_memory=False)
b = d[d.model_label.isin(MODELS) & ~d.search & (d.rep == 1) & (d.version_added < 0.3)]
b = b.sort_values("ts").drop_duplicates(["model_label", "item_id"], keep="last").copy()
m = b.gold.notna() & b.correct.isna() & b.set_id.isin(["S1", "S3", "S4"])
b.loc[m, "correct"] = 0.0
g = b[b.set_id.isin(["S1", "S3", "S4"]) & b.correct.notna()]
ROWS = [("S1a 모음 대립", g.subset == "S1a_vowel"), ("S1b 된소리", g.subset == "S1b_fortis"),
        ("S1c 접사 순위", g.subset == "S1c_affix_rank"), ("S1e 가상 단어", g.subset == "S1e_nonce_vowel"),
        ("S1g 5단어 순위", g.subset == "S1g_rank5"), ("S1 소계", g.set_id == "S1"),
        ("S3a 상위어 없음", (g.subset == "S3a_referent") & (g.variant == "nohyper")),
        ("S3a 상위어 있음", (g.subset == "S3a_referent") & (g.variant == "hyper")),
        ("S3b 방해 선택지", g.subset == "S3b_lexical_trap"), ("S3c 어원", g.subset == "S3c_etymology"),
        ("S3 소계", g.set_id == "S3"), ("S4 관용어", g.set_id == "S4"), ("전체", g.set_id.notna())]
out = []
for name, mask in ROWS:
    s = g[mask]
    out.append({"과제": name, "n": s.item_id.nunique(),
                **{mm: round(s[s.model_label == mm].correct.mean(), 3) for mm in MODELS}})
t = pd.DataFrame(out)
t.to_csv("results/accuracy_by_subtask_rep1.csv", index=False, encoding="utf-8-sig")
print(t.to_string(index=False))
