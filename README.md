# korean-color-llm

거대언어모델의 한국어 색채 어휘 의미 지식과 맥락 민감성에 관한 연구 — 석사학위논문(동의대학교 대학원 인공지능학과, 김찬호)의 실험 코드와 자료.

Code and data for the master's thesis "A Study on Large Language Models’ Semantic Knowledge of Korean Color Terms and Context Sensitivity": how LLMs handle Korean color terms and how their judgments shift with context (answer options, external documents).

논문의 표·그림·절 번호는 2026년 12월 최종본(장별 번호, 예: <표 4-1>, 제4장 제2절) 기준입니다.

## 구성
- `items/` 문항 풀. `item_pool_v0.2.json`(본 실험 436문항, S0~S9), `item_pool_v0.3.json`(S3a 확장 32문항을 더한 468문항), 코드북과 변경 기록, 설문 문항 요지(`survey_item_gist.csv`).
- `code/` 실험 실행(`run_experiment.py`), 설문 생성·병합(`build_survey.py`, `merge_survey.py`), 문항 생성·분석 스크립트.
- `surveys/` 모어 화자 설문(단일 HTML)과 설문용 문항 JSON.
- `results/` 모델 응답 채점 결과, 모어 화자 응답의 문항별 집계, 사전 점검 결과, 그림.
  - `all_trials_scored_compact.csv`: 본 실험과 2026년 11월 보충 실험의 채점 결과(전체 10개 모델과 검색 조건, 31,144회 응답, 프롬프트·응답 원문 제외).
  - `temp0_scored_compact.csv`(온도 0 점검), `search_log_summary.csv`(검색 질의·출처 요약), `s3a_option_position.csv`(S3a 상위어 있음 문항에서 상위어와 정답이 놓인 선택지 위치).
  - `s3a_scored_reps.csv`(S3a 6회 반복), `s3a2_scored.csv`(S3a 확장 16쌍): 이 두 파일에는 프롬프트와 응답 원문이 들어 있습니다. 단, HCX-005와 HCX-007은 응답 원문(`response_text`, `reasoning_text`)을 비우고 채점 결과(`parsed`, `answer`, `correct` 등)만 두었습니다.
  - `accuracy_by_subtask_rep1.csv`: 첫 호출의 모델별 하위 과제 정답률(<표 4-1>, <그림 4-1>, 부록 표 11·12).
  - `human_item_summary.csv`(모어 화자 52문항의 문항별 집계와 문항 요지, 부록 표 7), `human_s3a2_items.csv`(확장 16문항, <표 4-3>), `gold_audit.csv`(초안 정답과 모어 화자 응답이 다른 문항).
  - `dictionary_check_79.csv`: 정답의 사전 점검 79문항(부록 표 9·10).
  - `supplement_result.txt`: `code/analyze_supplement.py`의 출력. <표 4-2>(32쌍 열), <표 4-7>, <표 4-8>, <표 4-9>, <표 4-10>과 제4장 제4·9·10·13절, 제5장 제4절의 보충 수치.
  - `figures/`의 그림과 논문 그림 번호: `fig1_heatmap_accuracy`(<그림 4-1>), `fig3_s3a_hypernym`(<그림 4-2>), `fig4_s8_doc_conditions`(<그림 4-3>), `fig5_search_accuracy`(<그림 4-4>), `fig6_s8_search`(<그림 4-5>). `make_figures.py`와 `fig5.py`가 만드는 나머지 그림(10월판)은 논문에 쓰지 않아 저장소에서 뺐습니다.

## 모델 이름 대응
자료의 `model_label`과 논문(<표 3-2>)의 모델 이름은 다음과 같습니다.

| `model_label` | 논문 모델명 | API 모델 식별자 |
|---|---|---|
| `deepseek-v4-pro` | DeepSeek V4 Pro | deepseek-v4-pro |
| `gemma-4-31b-it` | Gemma 4 31B | gemma-4-31b-it |
| `claude-sonnet-5-5` | Claude Sonnet 5.5 | claude-sonnet-5-5 |
| `claude-haiku-5-5` | Claude Haiku 5.5 | claude-haiku-5-5 |
| `gemini-3.8-flash` | Gemini 3.8 Flash | gemini-3.8-flash |
| `gpt-5.4` | GPT-5.4 | gpt-5.4-2026-03-05 |
| `HCX-007` | HCX-007 | HCX-007 |
| `HCX-005` | HCX-005 | HCX-005 |
| `perplexity-sonar` | Perplexity Agent | Agent API(fast 프리셋), openai/gpt-6-luna |
| `gpt-4o` | GPT-4o | gpt-4o-2024-08-06 |

`+websearch`가 붙은 라벨은 검색 조건(제4장 제9절)입니다. `gpt-4o+search`와 `claude-sonnet-5-5+search`는 검색이 실제로 일어나지 않은 초기 설정(`searched` 0)이어서 논문 수치에 쓰지 않았습니다. Gemini 3.8 Flash의 검색 조건은 논문에서 참고 결과로만 보고했고(154회 중 33회 검색), 그 값은 `gemini-3.8-flash+websearch`입니다. 나머지 `gemini-3.8-flash+…` 라벨(`+search`, `+websearch_noforce`, `+websearch_weak`)은 검색 설정을 점검한 호출로 논문에 쓰지 않았습니다.

## 첫 호출과 반복 호출
- 논문의 '첫 호출'은 `run_tag`와 관계없이 `rep == 1`인 기록입니다. 문항 22개의 첫 호출은 `run_tag`가 `smoke`로, 같은 문항의 2~5회차는 `pilot5`로 기록되어 있으므로 `smoke`를 빼면 <표 4-1>의 값이 나오지 않습니다. 계산 방법은 `code/table_accuracy_by_subtask.py`를 보십시오.
- 6회 반복 자료는 `rep` 1~6입니다(검색 기록용 7회차는 `rep == 7`).

## 실행
1. 필요한 패키지: Python 3.10+, `requests`, `pandas`, `scipy`, `matplotlib`.
2. API 키는 코드에 넣지 말고 환경변수로 설정합니다 (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `PERPLEXITY_API_KEY`, `CLOVA_API_KEY`).
3. 저장소 루트에서 `python code/run_experiment.py --help`로 옵션을 확인합니다(`--pool --all --core --ext --items --reps --tag --models --out`). 문항 풀은 `items/item_pool_v0.3.json`을 자동으로 찾습니다. 이미 호출한 `model|temp|item|rep`는 건너뛰고 이어서 실행합니다.
   - 본 실험 436문항(문항당 1회): `python code/run_experiment.py --all --core --reps 1`
   - S3a 확장 32문항(6회): `python code/run_experiment.py --all --ext --reps 6`
   - S3a 전체 반복 호출 등 일부만: `--items S3-027,S3-028 --reps 6`
4. 채점 결과만으로 재현되는 분석: `python code/table_accuracy_by_subtask.py`, `python code/analyze_supplement.py`, `python code/make_figures_supplement.py`.
5. 분석 스크립트는 저장소 루트에서 실행하도록 상대 경로로 썼습니다. 전체 원 응답(`trials.jsonl`)과 응답자 개별 파일(`survey_in/`)이 필요한 스크립트(`analyze_final.py`, `analyze_human_*`, `make_figures.py`, `fig5.py`)는 해당 파일을 따로 두어야 실행됩니다.

## 주의
- 정답은 연구자가 정한 초안이며, 모어 화자 12명의 점검 방법은 논문 제3장 제5절, 결과는 제4장 제5절과 제7절에 있습니다.
- 전체 원 응답 파일(`trials.jsonl`, 프롬프트·응답 원문 포함)과 응답자 개별 응답 파일은 용량과 개인정보 때문에 포함하지 않았습니다. S3a 반복·확장 실험의 응답 원문만 위 두 CSV에 들어 있습니다(HCX 두 모델 제외).
- 이 저장소의 모델 응답과 채점 결과는 논문의 재현과 검증을 위한 것입니다. 언어모델의 학습이나 개발에 사용하지 마십시오. 각 응답의 이용 조건은 해당 제공사의 약관을 따릅니다.
- 모델 버전과 서비스는 2026년 10~11월 기준입니다.
