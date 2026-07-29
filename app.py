"""
글로벌 채용 데이터 탐색 & AI 이력서 최적화 대시보드 (Streamlit)

실행 방법:
    streamlit run app.py
"""

import json
import re
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import io
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

# ============================================================
# 기본 설정 & 디자인 시스템
# ============================================================
st.set_page_config(
    page_title="글로벌 채용 인사이트 & AI 이력서 최적화",
    page_icon="🌏",
    layout="wide",
)

TARGET_COUNTRIES = ["United States", "Japan", "Singapore"]
RANDOM_STATE = 42

PALETTE = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#4a3aa7", "red": "#e34948",
}
COUNTRY_COLORS = {"United States": PALETTE["blue"], "Japan": PALETTE["orange"], "Singapore": PALETTE["aqua"]}
COUNTRY_BADGE_COLOR = {"United States": "blue", "Japan": "orange", "Singapore": "green"}
COUNTRY_FLAG = {"United States": "🇺🇸", "Japan": "🇯🇵", "Singapore": "🇸🇬"}
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE = "#fcfcfb"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    font=dict(color=INK_SECONDARY, family="system-ui, -apple-system, Segoe UI, sans-serif"),
    margin=dict(t=50, l=10, r=10, b=10),
)

CUSTOM_CSS = """
<style>
.app-header {
    padding: 0.4rem 0 1.2rem;
    border-bottom: 1px solid #e1e0d9;
    margin-bottom: 1.6rem;
}
.app-header h1 {
    margin: 0; font-size: 1.9rem; font-weight: 800; color: #0b0b0b; line-height: 1.3;
}
.app-header p {
    margin: 0.4rem 0 0; color: #52514e; font-size: 1.02rem;
}

.section-title {
    font-size: 1.15rem; font-weight: 700; color: #0b0b0b;
    margin: 0.2rem 0 0.8rem; padding-bottom: 0.4rem;
    border-bottom: 2px solid #e1e0d9;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1e0d9;
    border-radius: 14px;
    padding: 0.9rem 1.1rem 0.7rem;
    box-shadow: 0 1px 3px rgba(11,11,11,0.04);
}
div[data-testid="stMetricLabel"] { font-weight: 600; color: #52514e; }

div.stButton > button, button[kind="primary"] {
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1.2rem;
}

div[data-testid="stTabs"] button[data-baseweb="tab"] {
    font-weight: 600; font-size: 0.98rem;
}

.chip-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem; }

section[data-testid="stSidebar"] {
    background-color: #f9f9f7;
    border-right: 1px solid #e1e0d9;
}

.result-card {
    border: 1px solid #e1e0d9; border-radius: 14px; padding: 1.2rem 1.4rem;
    background: #ffffff; margin-bottom: 1rem;
}
</style>
"""

SENIORITY_PATTERNS = [
    (6, r"\b(chief|ceo|cfo|cto|coo|president)\b"),
    (5, r"\b(vp|vice president|head|director)\b"),
    (4, r"\b(manager|supervisor|coordinator|controller)\b"),
    (3, r"\b(senior|sr\.?|lead|principal|specialist)\b"),
    (1, r"\b(junior|jr\.?|entry|assistant|associate|trainee|intern|apprentice)\b"),
]
SENIORITY_LABELS = {
    0: "Mid (미분류)", 1: "Junior", 2: "Mid", 3: "Senior/Lead",
    4: "Manager", 5: "Director/Head", 6: "Executive/C-level",
}


def assign_seniority(title: str) -> int:
    t = title.lower()
    for level, pattern in SENIORITY_PATTERNS:
        if re.search(pattern, t):
            return level
    return 2


def escape_md(text: str) -> str:
    """LLM이 생성한 자유 텍스트를 st.markdown으로 안전하게 표시하기 위한 이스케이프.
    텍스트에 포함된 '$' 등을 Streamlit이 마크다운/수식 구분자로 해석해 내용이
    깨져 보이는 것을 막기 위해 특수문자를 이스케이프한다."""
    if not isinstance(text, str):
        text = str(text)
    for ch in ["\\", "$", "*", "_", "`", "#"]:
        text = text.replace(ch, "\\" + ch)
    return text


def normalize_llm_resume_response(parsed: dict) -> dict:
    """LLM은 JSON 스키마를 강제해도 필드 타입을 다르게 반환할 수 있어(예: feedback_points가
    배열이 아닌 단일 문자열), 항상 예상 타입으로 방어적으로 정규화한다."""
    fb = parsed.get("feedback_points")
    if isinstance(fb, list):
        items = [str(p) for p in fb]
    elif isinstance(fb, str):
        parts = [p.strip(" .") for p in re.split(r"\s*(?:•|·|- )\s*", fb)]
        parts = [p for p in parts if p]
        items = parts if len(parts) > 1 else ([fb] if fb else [])
    else:
        items = []
    parsed["feedback_points"] = items

    for key in ("optimized_resume", "detected_language", "market_note"):
        val = parsed.get(key)
        if not isinstance(val, str):
            parsed[key] = json.dumps(val, ensure_ascii=False) if val is not None else ""

    # changes: 객체 배열로 방어적 정규화 (LLM이 형식을 흐트러뜨려도 안전)
    raw_changes = parsed.get("changes")
    norm_changes = []
    if isinstance(raw_changes, list):
        for c in raw_changes:
            if isinstance(c, dict):
                norm_changes.append({
                    "part": str(c.get("part", "")),
                    "action": str(c.get("action", "재작성")),
                    "content_ko": str(c.get("content_ko", c.get("content", ""))),
                    "why": str(c.get("why", c.get("reason", ""))),
                })
    parsed["changes"] = norm_changes
    return parsed


def _esc_html(text) -> str:
    """HTML 카드 안전 표시용 이스케이프."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


CHANGE_STYLE = {
    "추가": ("#1baf7a", "➕"), "삭제": ("#e34948", "➖"), "재작성": ("#2a78d6", "✏️"),
    "번역": ("#4a3aa7", "🌐"), "재배치": ("#eb6834", "🔀"),
}


def render_change_cards(changes):
    """원본 대비 변경 사항을 색상 배지 카드로 (한국어 해설)."""
    for ch in changes:
        color, icon = CHANGE_STYLE.get(ch.get("action", ""), ("#52514e", "•"))
        html = (
            f'<div style="background:#fff;border:1px solid #e1e0d9;border-left:4px solid {color};'
            f'border-radius:12px;padding:11px 16px;margin-bottom:9px;">'
            f'<div><span style="background:{color};color:#fff;font-size:.72rem;font-weight:700;'
            f'padding:2px 10px;border-radius:999px;">{icon} {_esc_html(ch.get("action",""))}</span>'
            f'<span style="font-weight:700;color:#0b0b0b;margin-left:9px;">{_esc_html(ch.get("part",""))}</span></div>'
            f'<div style="color:#2a2a2a;font-size:.92rem;margin:6px 0 3px;">{_esc_html(ch.get("content_ko",""))}</div>'
            f'<div style="color:#898781;font-size:.82rem;">↳ {_esc_html(ch.get("why",""))}</div></div>'
        )
        st.markdown(html, unsafe_allow_html=True)


def extract_key_facts(text: str) -> set:
    """연도(4자리)와 퍼센트만 추출한다. 날짜 구분자·단위는 언어마다 달라 현지화 시 문자열이
    바뀌지만, 연도·퍼센트는 표기가 보존되므로 '형식 변경'과 '실제 정보 손실'을 구분하는
    신뢰도 높은 저비용 지표가 된다."""
    years = set(re.findall(r"(?:19|20)\d{2}", str(text)))
    percentages = set(re.findall(r"\d+(?:\.\d+)?%", str(text)))
    return years | percentages


def check_fact_consistency(original: str, optimized: str) -> dict:
    orig = extract_key_facts(original)
    opt = extract_key_facts(optimized)
    preserved = orig & opt
    return {
        "original_count": len(orig),
        "preserved_count": len(preserved),
        "missing": sorted(orig - opt),
        "rate": (len(preserved) / len(orig)) if orig else 1.0,
    }


COUNTRY_RESUME_SPEC = {
    "United States": {
        "language": "English",
        "format_guide": (
            "1-page reverse-chronological resume. No photo, no age, no marital status, no "
            "nationality. Strong action-verb + quantified-achievement bullet points "
            "(e.g., 'Increased X by Y% via Z'). ATS(Applicant Tracking System) keyword "
            "optimization. Concise, results-oriented tone. Always start with a contact header "
            "line (Email, Phone, LinkedIn) - if the original resume does not provide these, use "
            "bracketed placeholders such as '[email]' rather than omitting the line."
        ),
    },
    "Japan": {
        "language": "Japanese",
        "format_guide": (
            "履歴書(정형 이력서: 사진, 생년월일, 학력·경력 연대순 기재)와 職務経歴書(상세 경력기술서: "
            "담당 업무 및 팀 내 역할·기여를 겸손하고 격식 있는 어조로 서술)의 관례를 함께 반영. "
            "개인의 성과 과시보다 팀/조직에 대한 기여를 강조하는 문화적 뉘앙스를 살릴 것. 상단에 "
            "간단한 志望動機(지원 동기, 2~3문장)를 반드시 포함하고, 원본에 있는 성과 수치는 빠짐없이 "
            "구체적으로 기재할 것. 연락처(이메일/전화)도 원본에 없으면 '[メールアドレス]'와 같은 "
            "플레이스홀더로 명시할 것. 이름과 학교명은 일본어 문서 관례에 맞게 가타카나/한자 표기를 "
            "병기하고(예: '홍길동' → '洪吉童（ホン・ギルドン）'), 학력의 소재 국가(대한민국)를 함께 "
            "표기할 것."
        ),
    },
    "Singapore": {
        "language": "English",
        "format_guide": (
            "1-2 page Commonwealth-style CV. Always include a contact header line (Email, Phone) "
            "and an explicit 'Nationality / Work Pass Status' line near the top - if the original "
            "resume does not specify these, use bracketed placeholders (e.g., '[email]', "
            "'[Nationality / Work Pass Status: please specify]') rather than omitting them. "
            "Skills-based summary at top, multicultural/regional(ASEAN) work experience emphasized."
        ),
    },
}

RESUME_SYSTEM_PROMPT = (
    "You are an expert bilingual career coach and professional resume writer who specializes in "
    "localizing resumes for international job applications. You deeply understand recruiting "
    "culture, resume formatting conventions, and language norms of the United States, Japan, and "
    "Singapore. You always ground salary/skill claims strictly in the market data provided to you, "
    "and never invent numbers that are not given. If the user separately provides contact details "
    "(email, phone, LinkedIn) in the '지원자 연락처 정보' section of the prompt, you MUST use those "
    "exact values verbatim in the contact header - never replace a provided value with a bracketed "
    "placeholder. You NEVER fabricate personal contact details that are not present in the original "
    "resume AND were not separately provided - only for a field that is truly missing from both "
    "sources should you insert an explicit placeholder like '[email address]' instead of inventing "
    "one. You NEVER change factual details already stated in the original resume - company names, "
    "work locations, dates, titles, and metrics must stay exactly as given; you may only reformat, "
    "reword, translate, and restructure them."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, experienced local recruiter/HR reviewer in the target country. You evaluate "
    "whether a resume is well-adapted to your country's hiring norms, language quality, and format "
    "conventions. Score conservatively and do not give high scores by default. IMPORTANT SCOPE NOTE: "
    "the candidate's real email/phone/address were intentionally withheld and replaced with bracketed "
    "placeholders (e.g., '[email]') by the tool to avoid fabricating personal data - do NOT penalize "
    "the resume for using such placeholders. Focus your score strictly on cultural fit, language "
    "quality, structure/format correctness, and content substance."
)

LLM_MODEL = "gpt-4.1-nano"
JUDGE_MODEL = "gpt-4.1-mini"

SAMPLE_RESUME_KO = """홍길동
데이터 분석가 지원

[학력]
2019.03 - 2023.02  한국대학교 통계학과 졸업

[경력]
2023.03 - 현재  (주)테크컴퍼니 데이터분석팀 사원
- 사내 매출 데이터 대시보드 구축 및 운영 (Tableau, SQL)
- 고객 이탈 예측 모델 개발 (Python, scikit-learn) -> 이탈률 12% 감소에 기여
- 주간 KPI 리포트 자동화 스크립트 작성으로 리포트 작성 시간을 주 5시간에서 1시간으로 단축

[스킬]
Python, SQL, Tableau, scikit-learn, Excel

[자격증]
ADsP(데이터분석 준전문가), SQLD

생년월일: 1998.05.12
"""


# ============================================================
# 데이터 로딩 & 전처리
# ============================================================
@st.cache_data(show_spinner="데이터를 불러오는 중입니다...")
def load_data():
    raw = pd.read_csv("global_jobs_salaries_2024.csv")
    df = raw[raw["Country"].isin(TARGET_COUNTRIES)].copy().reset_index(drop=True)

    fallback = pd.DataFrame({
        "Country": ["United States", "Japan", "Singapore"],
        "Cost of Living Index": [69.7, 47.6, 90.8],
        "Rent Index": [37.1, 13.6, 68.3],
        "Local Purchasing Power Index": [144.5, 107.3, 91.3],
    })
    try:
        url = "https://www.numbeo.com/cost-of-living/rankings_by_country.jsp"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        col_table = next(t for t in tables if "Country" in t.columns and "Cost of Living Index" in t.columns)
        keep = ["Country", "Cost of Living Index", "Rent Index", "Local Purchasing Power Index"]
        col_df = col_table[col_table["Country"].isin(TARGET_COUNTRIES)][keep].reset_index(drop=True)
        if len(col_df) < 3:
            raise ValueError("3개국 데이터 누락")
    except Exception:
        col_df = fallback

    df = df.merge(col_df, on="Country", how="left")
    df["Seniority_Level"] = df["Job Title"].apply(assign_seniority)
    df["Seniority_Label"] = df["Seniority_Level"].map(SENIORITY_LABELS)
    df["Title_Length"] = df["Job Title"].str.len()
    df["Real_Salary_Index"] = df["Salary (USD)"] / df["Cost of Living Index"] * 100
    return df, col_df


# ============================================================
# ML 모델 학습 - 세션 중 1회만 학습 후 캐시 (직무 카테고리 예측용, 화면에는 노출하지 않음)
# ============================================================
@st.cache_resource(show_spinner="모델을 준비하는 중입니다...")
def train_models(df: pd.DataFrame):
    X, y = df["Job Title"], df["Category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    tfidf_clf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000)
    X_train_tfidf = tfidf_clf.fit_transform(X_train)
    X_test_tfidf = tfidf_clf.transform(X_test)

    clf = LinearSVC(C=1.0, max_iter=5000, class_weight="balanced")
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    # (분류기는 시장 맥락용 카테고리 예측에만 사용. 연봉 회귀 모델은 UI에서 쓰지 않아 제거함)
    return {"tfidf_clf": tfidf_clf, "clf": clf, "f1_macro": f1_macro}


def predict_category(job_title_query: str, models: dict) -> str:
    vec = models["tfidf_clf"].transform([job_title_query])
    return models["clf"].predict(vec)[0]


def get_market_context(df: pd.DataFrame, col_df: pd.DataFrame, category: str, country: str, top_n: int = 5) -> dict:
    sub = df[(df["Category"] == category) & (df["Country"] == country)]
    top_titles = sub.sort_values("Salary (USD)", ascending=False)["Job Title"].head(top_n).tolist()
    col_row = col_df.loc[col_df["Country"] == country].iloc[0]
    return {
        "category": category, "country": country,
        "avg_salary_usd": round(float(sub["Salary (USD)"].mean()), -2) if len(sub) else None,
        "median_salary_usd": round(float(sub["Salary (USD)"].median()), -2) if len(sub) else None,
        "sample_size": int(len(sub)),
        "representative_titles": top_titles,
        "cost_of_living_index": float(col_row["Cost of Living Index"]),
    }


# ============================================================
# API 키 관리
# ============================================================
def load_dotenv_key(key: str = "OPENAI_API_KEY") -> str:
    """.env 파일에 저장된 기본 API 키를 읽어온다 (없으면 빈 문자열)."""
    try:
        with open(".env", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{key}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return ""


def get_openai_client(api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key)


# ============================================================
# LLM 파이프라인
# ============================================================
def build_contact_info_block(contact: dict | None) -> str:
    contact = contact or {}
    labels = {"email": "이메일", "phone": "전화번호", "linkedin": "LinkedIn"}
    lines = []
    for key, label in labels.items():
        value = (contact.get(key) or "").strip()
        lines.append(f"- {label}: {value if value else '(제공되지 않음)'}")
    return "\n".join(lines)


def build_resume_user_prompt(
    resume_text: str, target_country: str, spec: dict, market: dict | None, contact: dict | None = None
) -> str:
    market_json = json.dumps(market, ensure_ascii=False, indent=2) if market else "N/A"
    contact_block = build_contact_info_block(contact)
    return f"""다음은 구직자가 제출한 원본 이력서입니다:
---
{resume_text}
---

[지원자 연락처 정보 - 이력서 입력 화면에서 별도로 입력받은 값입니다]:
{contact_block}
(주의: 위 항목 중 실제 값이 있는 것은 반드시 그 값 그대로 연락처 줄에 사용할 것. 원본 이력서 본문에 다른
연락처가 있더라도 위에서 실제 값이 제공된 항목은 위 값을 우선한다. "(제공되지 않음)"으로 표시된 항목만,
그리고 원본 이력서에도 해당 정보가 전혀 없을 때만 대괄호 플레이스홀더를 사용할 것.)

[목표 국가]: {target_country}
[목표 언어]: {spec['language']}
[목표 국가 이력서 포맷 가이드]: {spec['format_guide']}
[해당 직무 카테고리의 시장 데이터 - 근거 자료이며, 여기 없는 숫자를 임의로 만들지 말 것]:
{market_json}

다음 작업을 수행하고 반드시 JSON 형식으로만 답하세요. 키는 정확히 아래 5개만 사용합니다.
1. detected_language (문자열): 원본 이력서가 작성된 언어를 감지
2. optimized_resume (문자열 하나! 중첩 JSON 객체 금지): 원본 이력서 내용을 목표 국가의 포맷·언어 기준에 맞게
   재작성한 이력서 "전체 텍스트"를 줄바꿈(\\n)이 포함된 하나의 문자열로 작성 (목표 언어로 작성).
   위에서 실제 값이 제공된 연락처 항목은 반드시 그 값을 그대로 사용하고, 원본과 위 연락처 정보 어디에도
   없는 항목만 "[이메일 주소]"와 같은 플레이스홀더를 사용할 것.
3. feedback_points (문자열 배열): 원본 대비 무엇을 왜 수정했는지 설명하는 첨삭 코멘트 (한국어, 4~6개 항목).
4. market_note (문자열): 제공된 시장 데이터를 근거로 한 연봉/트렌드 코멘트 1~2문장 (한국어)
5. changes (객체 배열, 5~8개): 원본 대비 '무엇이 어떻게 바뀌었는지'를 항목별로 정리. 최적화본은 목표 언어라
   구직자가 못 읽을 수 있으니 반드시 한국어로 풀어서 설명. 각 객체는 정확히 이 4개 키만:
   - "part": 섹션/항목 이름 (한국어. 예: "지원동기", "생년월일", "경력 성과 표현", "이름 표기")
   - "action": 다음 중 하나 — "추가" | "삭제" | "재작성" | "번역" | "재배치"
   - "content_ko": 최적화본에서 이 부분이 담고 있는 내용/문구를 한국어로 풀어 설명
     (예: 일본어 志望動機를 "데이터 분석으로 기업 의사결정에 기여하고 싶다는 지원동기를 추가"처럼)
   - "why": 왜 이렇게 했는지 한국어 1문장 (그 나라 관례/문화 근거)
"""


def llm_optimize_resume(
    resume_text: str, target_country: str, target_job_title: str, df, col_df, models, api_key: str,
    contact: dict | None = None,
) -> dict:
    client = get_openai_client(api_key)
    spec = COUNTRY_RESUME_SPEC[target_country]
    category = predict_category(target_job_title, models) if target_job_title else None
    market = get_market_context(df, col_df, category, target_country) if category else None

    start = time.time()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": RESUME_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_resume_user_prompt(resume_text, target_country, spec, market, contact),
            },
        ],
        temperature=0.4,
        response_format={"type": "json_object"},
    )
    elapsed = time.time() - start
    parsed = json.loads(resp.choices[0].message.content)
    parsed = normalize_llm_resume_response(parsed)
    parsed["elapsed_sec"] = round(elapsed, 2)
    parsed["predicted_category"] = category
    parsed["market_context"] = market
    parsed["target_country"] = target_country
    parsed["contact"] = contact or {}
    parsed["original_resume"] = resume_text
    return parsed


def llm_judge_fit(optimized_resume: str, target_country: str, api_key: str) -> dict:
    client = get_openai_client(api_key)
    prompt = f"""다음은 {target_country} 채용 시장에 맞게 변환된 이력서입니다. 이 이력서가 {target_country}의
채용 문화, 언어, 포맷 기준에 얼마나 적합한지 1~10점(정수)으로 평가하고, 반드시 JSON으로만 답하세요
(키: score, reason). reason은 한국어로 1문장. 연락처가 [placeholder] 형태인 것은 의도된 것이므로 감점하지 말 것.

--- 이력서 ---
{optimized_resume}
"""
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    if not isinstance(data.get("score"), (int, float)):
        data["score"] = None
    if not isinstance(data.get("reason"), str):
        data["reason"] = str(data.get("reason", ""))
    return data


# ============================================================
# 데이터 / 모델 로드 + CSS 주입
# ============================================================
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
df, col_df = load_data()
models = train_models(df)

# ============================================================
# 사이드바 - API 키 입력
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ API 설정")
    default_key = load_dotenv_key()
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=default_key,
        type="password",
        placeholder="sk-...",
        help="입력한 키는 이 세션에서만 사용되며 별도로 저장되지 않습니다.",
    )
    api_key = api_key_input.strip()

    if api_key:
        st.success("API 키가 등록되었습니다.", icon="✅")
    else:
        st.warning("AI 이력서 최적화 기능을 사용하려면 API 키를 입력하세요.", icon="⚠️")

    st.markdown("---")
    chip_html = "".join(
        f'<span style="background:{COUNTRY_COLORS[c]}22;color:{COUNTRY_COLORS[c]};'
        f'padding:3px 10px;border-radius:999px;font-size:0.85rem;font-weight:600;margin-right:6px;">'
        f'{COUNTRY_FLAG[c]} {c}</span>'
        for c in TARGET_COUNTRIES
    )
    st.caption("대상 국가")
    st.markdown(f'<div class="chip-row">{chip_html}</div>', unsafe_allow_html=True)

# ============================================================
# 헤더 (타이틀 + 부제만)
# ============================================================
st.markdown(
    """
<div class="app-header">
  <h1>🌏 글로벌 채용 인사이트 & AI 이력서 최적화</h1>
  <p>미국·일본·싱가포르 채용 데이터를 탐색하고, AI로 이력서를 현지화해보세요.</p>
</div>
""",
    unsafe_allow_html=True,
)

tab_eda, tab_llm = st.tabs(["📊 데이터 탐색 (EDA)", "✍️ AI 이력서 최적화 체험"])

# ============================================================
# 탭 1: 데이터 탐색 (EDA)
# ============================================================
with tab_eda:
    categories = sorted(df["Category"].unique())
    default_idx = categories.index("Information Technology") if "Information Technology" in categories else 0

    st.markdown('<div class="section-title">국가별 연봉(USD) 분포</div>', unsafe_allow_html=True)
    with st.container(border=True):
        fig = px.box(df, x="Country", y="Salary (USD)", color="Country", color_discrete_map=COUNTRY_COLORS,
                     category_orders={"Country": TARGET_COUNTRIES}, log_y=True)
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("명목 USD 연봉 중앙값은 미국이 가장 높고 일본이 가장 낮다 (생계비 미보정 기준).")

    st.markdown('<div class="section-title">세부 직무(Job Title) 단위 심층 분석</div>', unsafe_allow_html=True)
    selected_category = st.selectbox("분석 대상 카테고리", categories, index=default_idx)

    cat_df = df[df["Category"] == selected_category]
    pivot = (
        cat_df.pivot_table(index="Job Title", columns="Country", values="Salary (USD)", aggfunc="mean")
        .reindex(columns=TARGET_COUNTRIES).dropna()
    )
    pivot["avg_salary"] = pivot[TARGET_COUNTRIES].mean(axis=1)
    pivot["gap_ratio"] = pivot[TARGET_COUNTRIES].max(axis=1) / pivot[TARGET_COUNTRIES].min(axis=1)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        st.markdown(f"**`{selected_category}` 세부 직무 Top 10 (평균연봉 기준)**")
        top10 = pivot.sort_values("avg_salary", ascending=False).head(10).sort_values("avg_salary")
        fig = go.Figure()
        for c in TARGET_COUNTRIES:
            fig.add_trace(go.Bar(y=top10.index, x=top10[c], name=c, orientation="h", marker_color=COUNTRY_COLORS[c]))
        fig.update_layout(**PLOTLY_LAYOUT, barmode="group", height=460)
        st.plotly_chart(fig, use_container_width=True)

    with col2, st.container(border=True):
        st.markdown("**국가 간 연봉 배율(최고국/최저국) 분포**")
        fig = px.histogram(pivot, x="gap_ratio", nbins=25, color_discrete_sequence=[PALETTE["blue"]])
        fig.add_vline(x=pivot["gap_ratio"].mean(), line_dash="dash", line_color=INK_MUTED)
        fig.update_layout(**PLOTLY_LAYOUT, height=460, showlegend=False,
                           title=dict(text=f"평균 {pivot['gap_ratio'].mean():.2f}배 (표준편차 {pivot['gap_ratio'].std():.2f})", font=dict(size=13)))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">생계비 보정 실질 급여 지수</div>', unsafe_allow_html=True)
    with st.container(border=True):
        col1, col2 = st.columns([1, 1.4])
        with col1:
            real_summary = df.groupby("Country")[["Salary (USD)", "Real_Salary_Index", "Cost of Living Index"]].median().round(1).reindex(TARGET_COUNTRIES)
            st.dataframe(real_summary, use_container_width=True)
        with col2:
            fig = px.box(df, x="Country", y="Real_Salary_Index", color="Country", color_discrete_map=COUNTRY_COLORS,
                         category_orders={"Country": TARGET_COUNTRIES})
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=320)
            st.plotly_chart(fig, use_container_width=True)
        st.caption("생계비를 보정하면 명목 급여 순위와 실질 구매력 순위가 달라질 수 있다.")

# ============================================================
# 탭 2: AI 이력서 최적화 체험
# ============================================================
with tab_llm:
    st.markdown('<div class="section-title">이력서 입력 및 목표 설정</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1.6, 1])
    with col1, st.container(border=True):
        resume_text = st.text_area("원본 이력서", value=SAMPLE_RESUME_KO, height=340, label_visibility="collapsed")
        st.caption("📇 연락처 정보 (선택 입력 — 비워두면 결과에 \"[이메일 주소]\" 같은 플레이스홀더로 표시됩니다)")
        cc1, cc2, cc3 = st.columns(3)
        contact_email = cc1.text_input("이메일", placeholder="you@example.com")
        contact_phone = cc2.text_input("전화번호", placeholder="010-1234-5678")
        contact_linkedin = cc3.text_input("LinkedIn", placeholder="linkedin.com/in/yourname")
    with col2, st.container(border=True):
        target_country = st.selectbox(
            "목표 국가", TARGET_COUNTRIES,
            format_func=lambda c: f"{COUNTRY_FLAG[c]} {c}",
        )
        target_job_title = st.text_input("목표 직무명 (영문)", "Data Analyst")
        st.badge(COUNTRY_RESUME_SPEC[target_country]["language"], icon="🌐", color=COUNTRY_BADGE_COLOR[target_country])
        st.write("")
        run_btn = st.button(
            "🚀 이력서 변환하기", type="primary", use_container_width=True, disabled=not bool(api_key)
        )
        if not api_key:
            st.caption("사이드바에 API 키를 입력하면 버튼이 활성화됩니다.")

    if run_btn:
        if not api_key:
            st.error("API 키가 입력되지 않았습니다. 사이드바에서 OpenAI API 키를 입력해주세요.")
        elif not resume_text.strip():
            st.warning("이력서 내용을 입력해주세요.")
        else:
            with st.spinner(f"AI가 {target_country} 포맷으로 이력서를 변환하는 중입니다..."):
                try:
                    contact = {
                        "email": contact_email,
                        "phone": contact_phone,
                        "linkedin": contact_linkedin,
                    }
                    result = llm_optimize_resume(
                        resume_text, target_country, target_job_title, df, col_df, models, api_key,
                        contact=contact,
                    )
                    st.session_state["last_result"] = result
                except Exception as e:
                    st.error(f"오류 발생: {e}")

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        st.markdown('<div class="section-title">변환 결과</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("목표 국가", f"{COUNTRY_FLAG[result['target_country']]} {result['target_country']}")
        m2.metric("처리 시간", f"{result['elapsed_sec']}초")
        m3.metric("예측 카테고리", result.get("predicted_category") or "-")
        m4.metric("감지된 원본 언어", result.get("detected_language") or "-")

        contact_used = result.get("contact", {})
        optimized_text = result.get("optimized_resume", "")
        missing_contacts = [
            {"email": "이메일", "phone": "전화번호", "linkedin": "LinkedIn"}[k]
            for k, v in contact_used.items()
            if v.strip() and v.strip() not in optimized_text
        ]
        if missing_contacts:
            st.warning(
                "입력하신 연락처 정보(" + ", ".join(missing_contacts) + ")가 변환된 이력서에 그대로 "
                "반영되지 않은 것 같습니다. 아래 '원본 이력서' 입력 내용을 확인/수정한 뒤 "
                "'🚀 이력서 변환하기' 버튼을 다시 눌러 재확인해주세요.",
                icon="⚠️",
            )

        result_tab1, result_tabc, result_tab2, result_tab3 = st.tabs(
            ["📄 최적화된 이력서", "🔍 변경 사항 (한국어)", "💬 첨삭 코멘트", "📈 시장 데이터"]
        )

        with result_tab1:
            with st.container(border=True):
                st.text_area("결과", value=result["optimized_resume"], height=380, label_visibility="collapsed")
                st.download_button(
                    "⬇️ .txt로 다운로드",
                    data=result["optimized_resume"],
                    file_name=f"resume_{result['target_country'].replace(' ', '_')}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

        with result_tabc:
            with st.container(border=True):
                st.caption(
                    "최적화본은 현지어라 읽기 어렵죠. **원본 대비 무엇이 어떻게 바뀌었는지**를 한국어로 풀어드립니다 "
                    "— 단순 번역이 아니라 섹션 추가/삭제·재구성·톤 변경이 왜 일어났는지 확인하세요."
                )
                changes = result.get("changes", [])
                if changes:
                    render_change_cards(changes)
                else:
                    st.caption("변경 내역이 반환되지 않았습니다. (사이드바 변환 모델을 gpt-4o-mini 등으로 바꾸면 더 안정적입니다.)")

        with result_tab2:
            with st.container(border=True):
                feedback_points = result.get("feedback_points", [])
                if feedback_points:
                    for i, point in enumerate(feedback_points, 1):
                        st.markdown(f"**{i}.** {escape_md(point)}")
                else:
                    st.caption("첨삭 코멘트가 없습니다.")

        with result_tab3:
            with st.container(border=True):
                st.markdown(f"💡 {escape_md(result.get('market_note', '-'))}")
                if result.get("market_context"):
                    st.json(result["market_context"])

        with st.expander("🔎 사실 일치성 검증 (원본 수치 보존율)"):
            chk = check_fact_consistency(result.get("original_resume", ""), result.get("optimized_resume", ""))
            fc1, fc2 = st.columns([1, 2])
            fc1.metric("연도·퍼센트 보존율", f"{chk['rate']:.0%}",
                       f"{chk['preserved_count']}/{chk['original_count']} 보존")
            with fc2:
                if chk["missing"]:
                    st.caption("변환본에서 사라진 토큰: " + ", ".join(chk["missing"]))
                else:
                    st.caption("원본의 핵심 수치(연도·퍼센트)가 모두 보존되었습니다.")
            st.caption(
                "ℹ️ 날짜 구분자·단위는 언어마다 달라 현지화 시 표기가 바뀌므로, 연도·퍼센트처럼 보존되는 "
                "값만 비교하는 저비용 점검입니다. 회사 소재지 등 숫자 아닌 사실의 왜곡은 잡지 못하는 한계가 있습니다."
            )

        with st.expander("🧑‍⚖️ 목표 국가 채용담당자 관점 적합성 평가 (AI-judge)"):
            if st.button("평가 요청하기", disabled=not bool(api_key)):
                with st.spinner("AI가 채용담당자 관점에서 평가하는 중입니다..."):
                    try:
                        judge = llm_judge_fit(result["optimized_resume"], result["target_country"], api_key)
                        if judge.get("score") is not None:
                            st.metric("문맥 적합성 점수", f"{judge['score']}/10")
                        st.caption(escape_md(judge.get("reason", "")))
                    except Exception as e:
                        st.error(f"오류 발생: {e}")
