# 🌏 글로벌 채용 인사이트 & AI 이력서 최적화

미국·일본·싱가포르 3개국의 채용/급여 데이터를 탐색하고, AI로 이력서를 각 국가의 채용 문화·언어·포맷에 맞게 현지화해주는 Streamlit 대시보드입니다.

## 주요 기능

- **데이터 탐색 (EDA)**: 국가별/직무 카테고리별 연봉 분포, 생계비 보정 실질 급여 지수 등을 시각화
- **AI 이력서 최적화**: 원본 이력서를 입력하면 목표 국가(미국/일본/싱가포르)의 이력서 포맷·언어에 맞게 변환
  - 이메일/전화번호/LinkedIn을 별도로 입력해 연락처 플레이스홀더 노출을 방지
  - 첨삭 코멘트(변경 사유)를 목표 언어로 제공
  - 시장 데이터 기반 연봉/트렌드 코멘트 제공
  - 목표 국가 채용담당자 관점의 AI 적합성 평가(AI-judge)

## 요구 사항

- Python 3.12+
- OpenAI API 키

## 설치

```bash
pip install -r requirements.txt
```

## 환경 변수 설정

프로젝트 루트에 `.env` 파일을 만들고 OpenAI API 키를 설정하세요 (사이드바에서 직접 입력해도 됩니다).

```
OPENAI_API_KEY=sk-...
```

## 실행

```bash
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 로 접속하면 대시보드가 열립니다.

## 데이터

- `global_jobs_salaries_2024.csv`: 국가/직무/카테고리별 급여 데이터 (컬럼: `Country`, `Job Title`, `Category`, `Salary`, `Currency`, `Exchange Rate`, `Salary (USD)`)
- 생계비 지수(Cost of Living Index 등)는 Numbeo에서 실시간 조회하며, 조회 실패 시 내장된 fallback 값을 사용합니다.

## 프로젝트 구조

```
.
├── app.py                  # Streamlit 앱 메인 파일
├── requirements.txt        # Python 의존성 목록
├── global_jobs_salaries_2024.csv  # 급여 데이터
└── .env                    # OpenAI API 키 (직접 생성, git에 커밋 금지)
```

## 참고

- LLM 모델: 이력서 변환은 `gpt-4.1-nano`, AI-judge 평가는 `gpt-4.1-mini`를 사용합니다.
- 입력한 API 키는 세션 내에서만 사용되며 별도로 저장되지 않습니다.
