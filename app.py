"""
고양이고양이(강태윤) — 날씨로 장화 인기 예측하기 (Streamlit 웹앱)
삼일공업고등학교 | 강태윤 · 전태준 · 이슬옹 · 박시훈
연결 단원: PART III 3. 냉장고가 아이스크림을 자동으로 주문해 준다면 (선형회귀)

실행:  streamlit run app.py
"""
import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

# ─────────────────────────────────────────────
# STEP 0 기본 설정 (노트북의 설정 영역)
# ─────────────────────────────────────────────
TEAM_NAME = "고양이고양이"
TEAM_MEMBERS = "데이터: 강태윤  \n코드: 전태준  \n해석: 이슬옹  \n발표: 박시훈"
DEFAULT_ITEM = "장화"
DEFAULT_X = "평균기온"
DEFAULT_Y = "검색량"
DEFAULT_PREDICT_X = 30.0
DATA_NOTE = "기상자료개방포털 일별 기온(서울, 지점 108) · 네이버 데이터랩 검색어트렌드 '장화'(일간 상대값 0～100)"

st.set_page_config(page_title=f"{TEAM_NAME} | 날씨로 {DEFAULT_ITEM} 인기 예측", page_icon="👢", layout="wide")

BASE_DIR = Path(__file__).parent
DEFAULT_FILE = BASE_DIR / "my_data.csv"
SEASON_OF_MONTH = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                   6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}
SEASON_COLORS = {"봄": "#2ca02c", "여름": "#d62728", "가을": "#ff7f0e", "겨울": "#1f77b4"}
UNIT = {"평균기온": "℃", "최저기온": "℃", "최고기온": "℃", "일교차": "℃", "기온변화량": "℃"}


# ─────────────────────────────────────────────
# 데이터 불러오기 — 위쪽 설명 줄이 있어도 '날짜' 줄을 찾아 읽는다
# ─────────────────────────────────────────────
def _read_raw(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        for enc in ["utf-8-sig", "cp949", "utf-8"]:
            try:
                rows = list(csv.reader(io.StringIO(data.decode(enc))))
                width = max(len(r) for r in rows)
                return pd.DataFrame([r + [""] * (width - len(r)) for r in rows])
            except UnicodeDecodeError:
                continue
        raise ValueError("csv 인코딩을 읽을 수 없습니다.")
    return pd.read_excel(io.BytesIO(data), header=None, dtype=str)


def _read_table(name: str, data: bytes) -> pd.DataFrame:
    raw = _read_raw(name, data)
    for i in range(min(len(raw), 30)):
        cells = [str(c).strip() for c in raw.iloc[i]]
        if any(c in ("날짜", "일시", "일자") for c in cells):
            df = raw.iloc[i + 1:].copy()
            df.columns = cells
            return df.reset_index(drop=True)
    raise ValueError("'날짜' 제목 줄을 찾지 못했습니다.")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, [c for c in df.columns if str(c).strip() != ""]].copy()
    date_c = next(c for c in df.columns if c in ("날짜", "일시", "일자"))
    df = df.rename(columns={date_c: "날짜"})
    df["날짜"] = pd.to_datetime(df["날짜"].astype(str).str.strip(), errors="coerce")
    for c in df.columns:
        if c != "날짜":
            df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
    return df.dropna(subset=["날짜"]).sort_values("날짜").reset_index(drop=True)


@st.cache_data
def load_default() -> pd.DataFrame:
    return _clean(_read_table(DEFAULT_FILE.name, DEFAULT_FILE.read_bytes()))


@st.cache_data
def load_upload(name: str, data: bytes) -> pd.DataFrame:
    return _clean(_read_table(name, data))


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["월"] = df["날짜"].dt.month
    df["계절"] = df["월"].map(SEASON_OF_MONTH)
    df["상반기"] = (df["월"] <= 6).astype(int)
    if "기온변화량" not in df.columns and "평균기온" in df.columns:
        df["기온변화량"] = df["평균기온"].diff().fillna(0)  # 전날 대비 평균기온 변화
    return df


def judge_r(r: float) -> str:
    if r >= 0.7:
        return "강한 양의 상관관계"
    if r >= 0.3:
        return "약한 양의 상관관계"
    if r > -0.3:
        return "상관관계가 거의 없음"
    if r > -0.7:
        return "약한 음의 상관관계"
    return "강한 음의 상관관계"


def least_squares(x: np.ndarray, y: np.ndarray):
    """교과서 공식: b1 = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)²,  b0 = ȳ - b1·x̄"""
    xm, ym = x.mean(), y.mean()
    b1 = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    return b1, ym - b1 * xm


def metrics(y_true, y_pred) -> dict:
    return {"RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R²": r2_score(y_true, y_pred)}


def label(col: str) -> str:
    return f"{col}({UNIT[col]})" if col in UNIT else col


# ─────────────────────────────────────────────
# 사이드바 — STEP 0 설정
# ─────────────────────────────────────────────
st.sidebar.title("👢 STEP 0 설정")
source = st.sidebar.radio("데이터", ["우리 팀 데이터 (2025-11 ～ 2026-11 서울)", "다른 파일 올리기"])
try:
    if source.startswith("우리"):
        df = load_default()
    else:
        up = st.sidebar.file_uploader("csv 또는 xlsx (첫 열 '날짜')", type=["csv", "xlsx"])
        st.sidebar.caption("기상청·데이터랩 원본처럼 위쪽에 설명 줄이 있어도 '날짜' 줄을 찾아 읽습니다.")
        if up is None:
            st.info("왼쪽에서 파일을 올리면 분석이 시작됩니다. 지금은 우리 팀 데이터를 보여 줍니다.")
            df = load_default()
        else:
            df = load_upload(up.name, up.getvalue())
except Exception as e:  # noqa: BLE001
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

num_cols = [c for c in df.columns if c != "날짜" and df[c].notna().sum() > 0]
if len(num_cols) < 2:
    st.error("숫자 열이 2개 이상 필요합니다. (예: 날짜, 평균기온, 검색량)")
    st.stop()

y_default = num_cols.index(DEFAULT_Y) if DEFAULT_Y in num_cols else len(num_cols) - 1
Y_COL = st.sidebar.selectbox("출력 변수 Y (예측할 값)", num_cols, index=y_default)
x_options = [c for c in num_cols if c != Y_COL]
X_COL = st.sidebar.selectbox("입력 변수 X (원인 후보)", x_options,
                             index=x_options.index(DEFAULT_X) if DEFAULT_X in x_options else 0)
ITEM_NAME = st.sidebar.text_input("품목 이름", DEFAULT_ITEM)
X_NAME, Y_NAME = label(X_COL), Y_COL
st.sidebar.divider()
st.sidebar.markdown(f"**{TEAM_NAME}**  \n{TEAM_MEMBERS}\n\n데이터: {DATA_NOTE}")

df = add_calendar(df.dropna(subset=[X_COL, Y_COL]))
x = df[X_COL].to_numpy(float)
y = df[Y_COL].to_numpy(float)

b1, b0 = least_squares(x, y)
r = np.corrcoef(x, y)[0, 1]
y_hat = b1 * x + b0
rmse = np.sqrt(np.mean((y - y_hat) ** 2))

# ─────────────────────────────────────────────
# 머리말
# ─────────────────────────────────────────────
st.title(f"👢 날씨로 {ITEM_NAME} 인기 예측하기")
st.caption(f"{TEAM_NAME} · PART III 3. 냉장고가 아이스크림을 자동으로 주문해 준다면 (선형회귀)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("데이터", f"{len(df)}일", f"{df['날짜'].min():%Y-%m-%d} ～ {df['날짜'].max():%Y-%m-%d}", delta_color="off")
k2.metric("상관계수 r", f"{r:.3f}", judge_r(r), delta_color="off")
k3.metric("회귀직선", f"y={b1:.2f}x{b0:+.1f}")
k4.metric("RMSE", f"{rmse:.2f}", "작을수록 좋음", delta_color="off")

tabs = st.tabs(["① 데이터", "② 통계·산점도·상관", "③ 회귀직선·예측", "④ 특이한 날",
                "⑤ 모델 비교", "⑥ 도전 과제", "⑦ 결론"])

# ① 데이터 ────────────────────────────────────
with tabs[0]:
    st.subheader("STEP 1. 데이터 불러오기")
    st.write(f"기온 파일과 데이터랩 파일을 **날짜 기준으로 합친** 데이터 {len(df)}일치입니다. "
             "(제목 줄 1줄은 데이터가 아니므로 '건너뛴 줄'에 세지 않습니다.)")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["날짜"], y=df[X_COL], name=X_NAME, line=dict(color="#d62728", width=1.5)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df["날짜"], y=df[Y_COL], name=Y_NAME, line=dict(color="#1f77b4", width=1.5)),
                  secondary_y=True)
    fig.update_layout(title=f"날짜별 {X_NAME}와 {ITEM_NAME} {Y_NAME}", height=420, hovermode="x unified",
                      legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title_text=X_NAME, secondary_y=False)
    fig.update_yaxes(title_text=Y_NAME, secondary_y=True)
    st.plotly_chart(fig, width="stretch")
    st.caption("검색량은 대부분 5～12 사이에서 움직이고, 4～7월에 갑자기 튀는 날이 있다. 가장 더운 8월은 오히려 낮다.")
    with st.expander("ℹ️ 원본 파일·코드 점검 결과"):
        st.markdown(
            "- rkdxodbs.csv(366일, 2025-11-30 ～ 2026-11-30)와 Colab 코드는 **계산이 맞다.** "
            "활동지의 r = 0.279, y = 0.2463x + 7.1868, RMSE 9.1, 30℃ → 14.57은 이 데이터로 다시 계산해도 같다.\n"
            "- 다만 기온은 **전국이 아니라 서울(지점 108)** 값이다. (2025-12-03 서울 -5.9℃, 전국 -2.5℃)\n"
            "- 맨 아래 빈 줄(,,) 1줄은 데이터가 아니므로 '최종 데이터 줄 수'는 367이 아니라 **366**이다.\n"
            "- r = 0.279는 활동지 기준(0.3 미만)으로 **'상관관계가 거의 없음'**이다. 판정이 빠져 있었다."
        )
    with st.expander("표로 보기 / 내려받기"):
        show = df[["날짜"] + num_cols].copy()
        show["날짜"] = show["날짜"].dt.strftime("%Y-%m-%d")
        st.dataframe(show, width="stretch", height=300)
        st.download_button("my_data.csv 내려받기", show.to_csv(index=False).encode("utf-8-sig"),
                           "my_data.csv", "text/csv")

# ② 통계·산점도·상관 ──────────────────────────
with tabs[1]:
    st.subheader("STEP 2. 기본 통계")
    stats = pd.DataFrame({
        X_NAME: [x.min(), x.max(), x.mean(), np.median(x)],
        Y_NAME: [y.min(), y.max(), y.mean(), np.median(y)],
    }, index=["최솟값", "최댓값", "평균", "중앙값"]).round(2)
    st.dataframe(stats, width="stretch")
    st.caption(f"{Y_NAME} 평균({y.mean():.2f})이 중앙값({np.median(y):.2f})보다 크다 → "
               "대부분의 날은 낮고, 몇몇 날이 크게 튀어 평균을 끌어올린다.")

    st.subheader("STEP 3. 산점도")
    color_by_season = st.toggle("계절별로 색 나누기", value=True)
    fig = px.scatter(df, x=X_COL, y=Y_COL, color="계절" if color_by_season else None,
                     color_discrete_map=SEASON_COLORS, hover_data={"날짜": "|%Y-%m-%d"},
                     labels={X_COL: X_NAME, Y_COL: Y_NAME},
                     title=f"[{ITEM_NAME}] {X_NAME}과 {Y_NAME} 산점도", opacity=0.7)
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch")
    st.info("점들은 아주 약하게 ↗ 방향이지만 **대부분 흩어져 있다.** 기온과 상관없이 5～12 사이 바닥에 모여 있고, "
            "봄·여름의 몇몇 날만 위로 튄다. 가장 더운 날(30℃ 이상)은 오히려 낮다.")

    st.subheader("STEP 4. 상관계수")
    c1, c2 = st.columns([1, 2])
    c1.metric("상관계수 r", f"{r:.3f}")
    c1.write(f"→ **{judge_r(r)}**")
    c1.caption("+1: 같이 커짐 / -1: 한쪽이 커지면 다른 쪽은 작아짐 / 0: 직선 관계 거의 없음")
    heat = pd.DataFrame({X_NAME: x, Y_NAME: y}).corr().round(3)
    hfig = px.imshow(heat, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title="상관관계 히트맵")
    hfig.update_layout(height=340)
    c2.plotly_chart(hfig, width="stretch")

# ③ 회귀직선·예측 ─────────────────────────────
with tabs[2]:
    st.subheader("STEP 5. 최소제곱법으로 회귀직선 구하기")
    st.latex(r"b_1=\frac{\sum (x-\bar x)(y-\bar y)}{\sum (x-\bar x)^2},\qquad b_0=\bar y-b_1\bar x")
    st.success(f"**y = {b1:.4f}x {'+' if b0 >= 0 else '−'} {abs(b0):.4f}**  \n"
               f"→ {X_NAME}이(가) 1 오르면 {Y_NAME}이(가) 평균적으로 약 **{abs(b1):.2f} "
               f"{'줄어든다' if b1 < 0 else '늘어난다'}**.")
    line_x = np.linspace(x.min(), x.max(), 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="실제 데이터",
                             marker=dict(size=6, opacity=0.55, color="dodgerblue")))
    fig.add_trace(go.Scatter(x=line_x, y=b1 * line_x + b0, mode="lines", name="회귀직선",
                             line=dict(color="crimson", width=3)))
    fig.update_layout(title=f"[{ITEM_NAME}] {X_NAME}에 따른 {Y_NAME} 회귀직선",
                      xaxis_title=X_NAME, yaxis_title=Y_NAME, height=440)
    st.plotly_chart(fig, width="stretch")

    st.subheader("STEP 6. RMSE — 예측이 평균적으로 얼마나 틀리는가?")
    st.latex(r"\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum (y-\hat y)^2}")
    st.write(f"RMSE = **{rmse:.4f}** → 예측이 평균적으로 약 **{rmse:.1f}** 정도 틀린다. "
             f"{Y_NAME} 평균({y.mean():.1f})과 비슷할 만큼 커서 **날짜별 정확한 숫자 예측은 어렵고, "
             "추세(방향)만 참고**할 수 있다.")

    st.subheader("STEP 7. 예측하기")
    px_val = st.slider(f"예측해 볼 {X_NAME}", float(np.floor(x.min()) - 10), float(np.ceil(x.max()) + 10),
                       float(DEFAULT_PREDICT_X) if X_COL == DEFAULT_X else float(round(x.mean())), 0.5)
    pred = b1 * px_val + b0
    st.metric(f"{X_NAME} = {px_val:g} 일 때 예상 {Y_NAME}", f"{pred:.2f}")
    if px_val < x.min() or px_val > x.max():
        st.warning(f"이 값은 우리 데이터의 범위({x.min():.1f} ～ {x.max():.1f}) 밖이라 예측을 믿기 어렵습니다.")
    if pred < 0 or pred > 100:
        st.warning("검색량(상대값)은 0～100 사이인데 범위를 벗어났습니다. "
                   "직선은 끝없이 이어지기 때문에 생기는 **직선 모델의 한계**입니다.")
    if b1 != 0:
        zero_x = -b0 / b1
        st.caption(f"이 직선은 {X_NAME}가 약 {zero_x:.1f}보다 {'높으면' if b1 < 0 else '낮으면'} 음수를 예측한다.")

# ④ 특이한 날 ─────────────────────────────────
with tabs[3]:
    st.subheader("회귀직선에서 멀리 떨어진 날 (잔차 = 실제 − 예측)")
    tmp = df[["날짜", X_COL, Y_COL]].copy()
    tmp["예측"] = y_hat
    tmp["잔차"] = y - y_hat
    n_top = st.slider("몇 개를 볼까?", 3, 15, 8)
    top = tmp.reindex(tmp["잔차"].abs().sort_values(ascending=False).index).head(n_top)
    top_show = top.copy()
    top_show["날짜"] = top_show["날짜"].dt.strftime("%Y-%m-%d")
    st.dataframe(top_show.round(2), width="stretch", hide_index=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="실제 데이터",
                             marker=dict(size=6, opacity=0.35, color="gray")))
    fig.add_trace(go.Scatter(x=line_x, y=b1 * line_x + b0, mode="lines", name="회귀직선",
                             line=dict(color="crimson", width=2)))
    fig.add_trace(go.Scatter(x=top[X_COL], y=top[Y_COL], mode="markers+text", name="특이한 날",
                             text=top["날짜"].dt.strftime("%m-%d"), textposition="top center",
                             marker=dict(size=12, color="orange", line=dict(color="black", width=1))))
    fig.update_layout(xaxis_title=X_NAME, yaxis_title=Y_NAME, height=440)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- 검색량 최고점(100)은 **2026-05-20**(16.9℃)이다. 전날보다 기온이 **5.2℃ 떨어진** 날이다. "
        "6-20(21.3℃, 34.5)도 전날보다 5.1℃ 떨어졌다.\n"
        "- 7월 1～9일(장마철)에는 40～80까지 오른 날이 이어진다. 반면 가장 더운 8월(평균 28.1℃)은 7.1로 낮다.\n"
        "- 갑자기 기온이 떨어지는 날은 **비가 온 날**인 경우가 많다. 장화 검색은 기온보다 **비**와 관계가 있을 가능성이 크다. "
        "(기상자료개방포털에서 강수량을 받아 확인해 볼 수 있다)"
    )

# ⑤ 모델 비교 ─────────────────────────────────
with tabs[4]:
    st.subheader("3가지 모델 비교 — 공정하게 시험 보기")
    st.markdown(
        "데이터를 **학습용 75% / 시험용 25%**로 나누고, 모델이 처음 보는 시험용 데이터로 비교한다. "
        "학습한 데이터로 채점하면 점수가 부풀려지기 때문이다(**과적합**)."
    )
    seed = st.number_input("무작위 나누기 번호(random_state)", 0, 999, 42)
    X = x.reshape(-1, 1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=int(seed))

    poly = PolynomialFeatures(degree=2, include_bias=False)
    lin_m = LinearRegression().fit(Xtr, ytr)
    poly_m = LinearRegression().fit(poly.fit_transform(Xtr), ytr)
    rf_m = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(Xtr, ytr)
    models = {
        "단순 선형 회귀": (lin_m.predict(Xtr), lin_m.predict(Xte), lambda v: lin_m.predict(v)),
        "2차 다항 회귀": (poly_m.predict(poly.transform(Xtr)), poly_m.predict(poly.transform(Xte)),
                     lambda v: poly_m.predict(poly.transform(v))),
        "랜덤 포레스트": (rf_m.predict(Xtr), rf_m.predict(Xte), lambda v: rf_m.predict(v)),
    }
    rows = []
    for name, (ptr, pte, _) in models.items():
        mtr, mte = metrics(ytr, ptr), metrics(yte, pte)
        rows.append({"모델": name, "학습용 RMSE": mtr["RMSE"], "시험용 RMSE": mte["RMSE"],
                     "시험용 MAE": mte["MAE"], "시험용 R²": mte["R²"],
                     "차이(시험−학습)": mte["RMSE"] - mtr["RMSE"]})
    cmp_df = pd.DataFrame(rows).set_index("모델")
    st.dataframe(cmp_df.style.format("{:.3f}").highlight_min(subset=["시험용 RMSE"], color="#c6efce"),
                 width="stretch")
    best = cmp_df["시험용 RMSE"].idxmin()
    st.info(f"시험용 RMSE 기준 가장 좋은 모델: **{best}**. 세 모델의 차이는 작다. "
            "랜덤 포레스트도 기온 하나만 넣으면 직선과 비슷하다. 세 모델 모두 R²가 0.2 아래로, 기온만으로는 장화 검색량을 거의 설명하지 못한다. "

            "→ **기온 하나만으로는 어떤 모델을 써도 한계**가 있다.")

    st.caption("학습용보다 시험용 RMSE가 작게 나오기도 한다. 검색량 100처럼 튀는 날이 학습용에 들어가면 그렇다. "
               "나누기 번호를 바꿔 보면 점수가 달라지는 것을 확인할 수 있다 — 데이터가 1년치뿐이라는 한계다.")
    line_x2 = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Xtr[:, 0], y=ytr, mode="markers", name="학습용",
                             marker=dict(size=5, color="lightgray")))
    fig.add_trace(go.Scatter(x=Xte[:, 0], y=yte, mode="markers", name="시험용",
                             marker=dict(size=7, color="black", symbol="x")))
    for (name, (_, _, f)), col in zip(models.items(), ["crimson", "blue", "green"]):
        fig.add_trace(go.Scatter(x=line_x2[:, 0], y=f(line_x2), mode="lines", name=name,
                                 line=dict(color=col, width=2.5)))
    fig.update_layout(title=f"{ITEM_NAME} 예측 모델별 비교", xaxis_title=X_NAME, yaxis_title=Y_NAME, height=460)
    st.plotly_chart(fig, width="stretch")

    st.subheader("🔮 3대 모델 예측기")
    t = st.slider(f"{X_NAME}", float(np.floor(x.min()) - 5), float(np.ceil(x.max()) + 5),
                  float(round(np.median(x))), 0.5, key="cmp_slider")
    cols = st.columns(3)
    for c, (name, (_, _, f)) in zip(cols, models.items()):
        val = float(np.clip(f(np.array([[t]]))[0], 0, 100))
        c.metric(name, f"{val:.2f}")
    st.caption("예측값은 0～100 범위로 잘라서 보여 준다.")

# ⑥ 도전 과제 ─────────────────────────────────
with tabs[5]:
    st.subheader("도전 1. 다른 입력 변수와 비교하기")
    cand = [c for c in num_cols if c != Y_COL]
    var_rows = []
    for c in cand:
        sub_c = df[[c, Y_COL]].dropna()
        if sub_c[c].std() > 0:
            cb1, cb0 = least_squares(sub_c[c].to_numpy(float), sub_c[Y_COL].to_numpy(float))
            cr = np.corrcoef(sub_c[c], sub_c[Y_COL])[0, 1]
            var_rows.append({"입력 변수": label(c), "상관계수 r": cr, "판정": judge_r(cr), "기울기 b1": cb1,
                             "R² (= r²)": cr ** 2})
    var_df = pd.DataFrame(var_rows).sort_values("상관계수 r", key=lambda s: -s.abs())
    st.dataframe(var_df.style.format({"상관계수 r": "{:.3f}", "기울기 b1": "{:.3f}", "R² (= r²)": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.markdown(
        "우리 데이터에는 평균기온만 있다. 활동지에 적은 도전 변수(**강수량, 최고기온**)는 기상자료개방포털에서 더 받아 "
        "열을 추가한 뒤 '다른 파일 올리기'로 올리면 이 표에 함께 나온다. 장화라면 **강수량**을 먼저 추천한다."
    )

    st.subheader("도전 2. 기간 나눠 보기")
    period = st.multiselect("분석할 달", list(range(1, 13)), default=[6, 7, 8],
                            format_func=lambda m: f"{m}월")
    sub = df[df["월"].isin(period)]
    if len(sub) >= 3 and sub[X_COL].std() > 0:
        sb1, sb0 = least_squares(sub[X_COL].to_numpy(float), sub[Y_COL].to_numpy(float))
        sr = np.corrcoef(sub[X_COL], sub[Y_COL])[0, 1]
        comp = pd.DataFrame({
            "구분": ["전체 기간", "선택한 달"],
            "데이터 수": [len(df), len(sub)],
            "상관계수 r": [r, sr],
            "판정": [judge_r(r), judge_r(sr)],
            "기울기 b1": [b1, sb1],
            "절편 b0": [b0, sb0],
        })
        st.dataframe(comp.round(3), width="stretch", hide_index=True)
        fig = px.scatter(sub, x=X_COL, y=Y_COL, color="계절", color_discrete_map=SEASON_COLORS,
                         hover_data={"날짜": "|%Y-%m-%d"}, labels={X_COL: X_NAME, Y_COL: Y_NAME})
        sx = np.linspace(sub[X_COL].min(), sub[X_COL].max(), 50)
        fig.add_trace(go.Scatter(x=sx, y=sb1 * sx + sb0, mode="lines", name="선택한 달 회귀직선",
                                 line=dict(color="black", width=2, dash="dash")))
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption("여름(6～8월)만 보면 상관계수가 약 -0.32로 방향이 바뀐다. 장마철인 7월 초에 검색이 몰리고 더 더운 8월에는 줄기 때문이다. "
                   "반대로 겨울(12～2월)만 보면 약 +0.39다. 계절마다 관계가 달라 직선 하나로 설명하기 어렵다.")
    else:
        st.warning("달을 더 골라 주세요.")

    st.subheader("도전 3. 기온 말고 다른 정보를 더하면?")
    monthly = df.groupby("월")[[X_COL, Y_COL]].mean().round(2).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=monthly["월"], y=monthly[Y_COL], name=f"월평균 {Y_NAME}",
                         marker_color="#1f77b4"), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly["월"], y=monthly[X_COL], name=f"월평균 {X_NAME}",
                             line=dict(color="#d62728", width=3)), secondary_y=True)
    fig.update_layout(height=380, xaxis=dict(tickmode="linear", dtick=1, title="월"),
                      legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(title_text=Y_NAME, secondary_y=False)
    fig.update_yaxes(title_text=X_NAME, secondary_y=True)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "월평균으로 보면 7월(26.9℃)이 22.8로 가장 높고, 더 더운 8월(28.1℃)은 7.1로 낮다. 기온만으로는 설명되지 않는다. "
        "**상반기 여부**(1～6월=1)와 **전날 대비 평균기온 변화**를 더해 본다. 기온이 갑자기 떨어진 날은 비가 온 날일 수 있기 때문이다."
    )
    can_multi = "기온변화량" in df.columns and X_COL != "기온변화량"
    if can_multi:
        F = df[[X_COL, "기온변화량", "상반기"]].fillna(0).to_numpy(float)
        Ftr, Fte, ftr_y, fte_y = train_test_split(F, y, test_size=0.25, random_state=int(seed))
        m1 = LinearRegression().fit(Ftr[:, :1], ftr_y)
        m3 = LinearRegression().fit(Ftr, ftr_y)
        rf3 = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42).fit(Ftr, ftr_y)
        res = pd.DataFrame([
            {"모델": f"선형 회귀 ({X_COL}만)", **metrics(fte_y, m1.predict(Fte[:, :1]))},
            {"모델": f"다중 선형 회귀 ({X_COL} + 기온변화량 + 상반기)", **metrics(fte_y, m3.predict(Fte))},
            {"모델": f"랜덤 포레스트 ({X_COL} + 기온변화량 + 상반기)", **metrics(fte_y, rf3.predict(Fte))},
        ]).set_index("모델")
        st.dataframe(res.style.format("{:.3f}").highlight_max(subset=["R²"], color="#c6efce"), width="stretch")
        st.success(
            f"다중 선형 회귀 식: {Y_NAME} = {m3.coef_[0]:.2f}×{X_COL} {m3.coef_[1]:+.2f}×기온변화량 "
            f"{m3.coef_[2]:+.2f}×상반기 {m3.intercept_:+.2f}  \n"
            f"→ 같은 기온이라도 상반기에는 검색량이 약 **{m3.coef_[2]:.1f}** 더 높다. "
            f"시험용 R²: {X_COL}만 {res.iloc[0]['R²']:.2f} / 다중 선형 {res.iloc[1]['R²']:.2f} / "
            f"랜덤 포레스트 {res.iloc[2]['R²']:.2f}"
        )
        st.caption("정보를 더해도 처음 보는 데이터에서의 R²는 0.2 정도에 머문다. 장화 검색량은 기온·시기보다 "
                   "**비(강수량)**와 더 관계가 있을 것으로 보인다. 강수량 열을 추가해 다시 분석하는 것이 다음 과제다.")
    else:
        st.info("기온변화량 열이 있는 데이터에서 볼 수 있습니다.")

# ⑦ 결론 ──────────────────────────────────────
with tabs[6]:
    st.subheader("결과 해석 (활동지 4단계)")
    p_default = b1 * DEFAULT_PREDICT_X + b0
    zero_x = -b0 / b1 if b1 != 0 else float("nan")
    st.markdown(f"""
| 질문 | 우리 팀의 답 |
|---|---|
| 가설은 맞았나? | **틀렸다.** 활동지에서는 '음의 상관'을 예상했지만 r = {r:.4f}({judge_r(r)})로 아주 약한 양(+)의 값이다. 보고서의 가설('관련이 없을 것 같다')이 오히려 결과와 맞는다. |
| 기울기 b1의 뜻 | {X_NAME}가 1 오르면 검색량이 평균적으로 약 **{abs(b1):.2f}** {'줄어든다' if b1 < 0 else '늘어난다'}. |
| RMSE로 본 믿음도 | RMSE {rmse:.2f}가 평균 검색량 {y.mean():.2f}과 비슷할 만큼 크다. 기온이 설명하는 부분은 r² = {r*r:.3f}(약 {r*r*100:.0f}%)뿐이라 예측을 믿기 어렵다. |
| {DEFAULT_PREDICT_X:g}℃일 때 예측 | 약 **{p_default:.2f}** |
| 예측값이 0보다 작거나 100을 넘을까? | 우리 데이터 범위({x.min():.1f}～{x.max():.1f}℃)에서는 {b1*x.min()+b0:.2f}～{b1*x.max()+b0:.2f}라 범위를 벗어나지 않는다. 기울기가 작아서다. 하지만 약 {zero_x:.1f}℃처럼 아주 추운 값을 넣으면 음수가 나온다. 직선은 0～100 범위를 모르기 때문이다. |
| 특이한 날 | 2026-05-20(16.9℃, 검색량 100)은 전날보다 기온이 5.2℃ 떨어진 날이다. 7월 초 장마철에도 40～80으로 튀었다. **비 오는 날**일 가능성이 크다. |
""")
    st.subheader("더 해 본 것에서 알게 된 점")
    st.markdown("""
1. **장화 검색량은 기온과 거의 관계가 없다.** r = 0.279(r² ≈ 0.08)로, 기온이 검색량 변화의 약 8%만 설명한다.
2. **"장화는 여름에 많이 검색한다"는 반만 맞다.** 7월(장마철)은 높지만 가장 더운 8월은 1월과 비슷하게 낮다. 더위가 아니라 **장마·비**가 원인일 가능성이 크다.
3. **최고 검색일은 기온이 갑자기 떨어진 날이다.** 5-20(−5.2℃), 6-20(−5.1℃)처럼 비가 와서 기온이 내려간 날일 수 있다. 강수량 데이터로 확인해 볼 만하다.
4. **모델을 바꿔도 크게 좋아지지 않는다.** 곡선·랜덤 포레스트·시기 정보를 더해도 처음 보는 데이터에서 R²가 0.2 정도다. 모델보다 **알맞은 입력 변수(강수량)**가 더 중요하다.
5. **상관관계 ≠ 인과관계.** 장마 예보, 할인 행사, 유행(레인부츠 패션)도 검색량에 영향을 준다. 또 검색량과 실제 판매량은 다를 수 있다.
""")
