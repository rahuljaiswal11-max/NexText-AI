
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

SRC_DIR = BASE_DIR / "src"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "data" / "nextext.db"

MODEL_PATH = MODEL_DIR / "spam_model_multilingual.pkl"
VECTORIZER_PATH = MODEL_DIR / "spam_vectorizer_multilingual.pkl"

sys.path.insert(0, str(SRC_DIR))

from database import (
    create_table,
    get_prediction_history,
    get_prediction_statistics,
    save_prediction,
    save_feedback,
    get_feedback_history
)

from prediction_engine import load_model, predict_sms


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NexText-AI Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. PROFESSIONAL LIGHT THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F8FAFC;
    color: #172554;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1, h2, h3, h4, h5 {
    color: #172554 !important;
    font-weight: 750 !important;
}

.stMarkdown p,
.stCaption,
label {
    color: #334155 !important;
}

.stCaption {
    color: #64748B !important;
}

.metric-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    min-height: 135px;
}

.metric-label {
    color: #475569 !important;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-description {
    color: #64748B !important;
    font-size: 13px;
    margin-top: 8px;
}

.section-heading {
    color: #172554 !important;
    font-size: 23px;
    font-weight: 750;
    margin-bottom: 15px;
}

.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: #172554 !important;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    border-radius: 9px !important;
    font-weight: 650 !important;
}

.stFormSubmitButton button[kind="primary"] {
    background: linear-gradient(
        90deg,
        #2563EB,
        #7C3AED
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px;
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #172554 !important;
}

hr {
    border-color: #E2E8F0 !important;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

.stProgress > div > div > div {
    background-color: #2563EB;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MULTILINGUAL MODEL
# ==========================================

@st.cache_resource
def load_ml_model():

    return load_model()


if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():

    st.error(
        "Multilingual model or vectorizer not found. "
        "Check your models folder."
    )

    st.stop()


try:

    model, vectorizer = load_ml_model()

except Exception as error:

    st.error(f"Model loading error: {error}")
    st.stop()


# ==========================================
# 5. DATABASE INITIALIZATION
# ==========================================

try:

    create_table()

except Exception as error:

    st.error(f"Database connection failed: {error}")
    st.stop()


# ==========================================
# 6. CHART THEME
# ==========================================

def apply_chart_theme(fig, height=370):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#172554",
            size=13
        ),
        margin=dict(
            t=55,
            b=45,
            l=40,
            r=30
        ),
        height=height
    )

    fig.update_xaxes(
        color="#334155",
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1"
    )

    fig.update_yaxes(
        color="#334155",
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1"
    )

    return fig


# ==========================================
# 7. HEADER
# ==========================================

header_col1, header_col2 = st.columns([5, 1])

with header_col1:

    st.title("🛡️ NexText-AI")

    st.markdown(
        "### Intelligent Multilingual SMS Spam Detection"
    )

    st.caption(
        "AI-powered SMS classification and prediction analytics."
    )

with header_col2:

    st.write("")

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()

st.divider()


# ==========================================
# 8. LIVE MULTILINGUAL SMS DETECTOR
# ==========================================

st.markdown(
    '<div class="section-heading">'
    '🤖 Live Multilingual SMS Detector</div>',
    unsafe_allow_html=True
)

st.write(
    "Analyze English, Hindi and Hinglish SMS messages."
)

with st.form("sms_prediction_form"):

    message = st.text_area(
        "Enter SMS Message",
        placeholder="Enter English, Hindi or Hinglish SMS...",
        height=130
    )

    analyze_button = st.form_submit_button(
        "🔍 Analyze SMS",
        type="primary",
        use_container_width=True
    )


if analyze_button:

    if not message.strip():

        st.warning("Please enter a valid SMS message.")

    else:

        try:

            # Use shared prediction engine
            prediction_result = predict_sms(
                message,
                model,
                vectorizer
            )

            prediction = prediction_result["prediction"]

            ham_probability = prediction_result["ham_probability"]

            spam_probability = prediction_result["spam_probability"]

            # Prediction engine returns confidence as percentage
            confidence = prediction_result["confidence"] / 100

            # Save prediction to database
            prediction_id = save_prediction(
                message,
                prediction,
                ham_probability,
                spam_probability
            )

            # Store latest prediction
            st.session_state["latest_prediction"] = {
                "id": prediction_id,
                "message": message,
                "prediction": prediction,
                "ham_probability": ham_probability,
                "spam_probability": spam_probability,
                "confidence": confidence
            }

            st.session_state.pop("feedback_mode_id", None)

            st.rerun()

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# 9. LATEST PREDICTION RESULT
# ==========================================

if "latest_prediction" in st.session_state:

    result = st.session_state["latest_prediction"]

    st.markdown("#### Latest Prediction Result")

    if result["prediction"] == "spam":

        st.error("🚨 SPAM MESSAGE DETECTED")

    else:

        st.success("✅ HAM — GENUINE MESSAGE")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            "Ham Probability",
            f"{result['ham_probability'] * 100:.2f}%"
        )

        st.progress(result["ham_probability"])

    with result_col2:

        st.metric(
            "Spam Probability",
            f"{result['spam_probability'] * 100:.2f}%"
        )

        st.progress(result["spam_probability"])

    confidence_percent = result["confidence"] * 100

    if confidence_percent >= 90:

        st.success("HIGH CONFIDENCE")

    elif confidence_percent >= 70:

        st.warning("NEEDS REVIEW")

    else:

        st.error("LOW CONFIDENCE")

    st.caption(f"Prediction ID: {result['id']}")
    st.caption(f"Analyzed SMS: {result['message']}")

    st.caption(
        "Confidence is a model probability, not a guarantee of correctness."
    )

    # --------------------------------------
    # USER FEEDBACK
    # --------------------------------------

    st.divider()

    st.markdown("#### 📝 Was this prediction correct?")

    # Check whether feedback already exists
    current_feedback = get_feedback_history()

    feedback_for_prediction = [
        record for record in current_feedback
        if record["prediction_id"] == result["id"]
    ]

    if feedback_for_prediction:

        actual_label = feedback_for_prediction[0]["actual_label"]

        st.success(
            f"Feedback already submitted. Actual label: "
            f"{actual_label.upper()}"
        )

    else:

        st.write(
            "Help improve NexText-AI by checking its prediction."
        )

        feedback_col1, feedback_col2 = st.columns(2)

        with feedback_col1:

            if st.button(
                "✅ Correct Prediction",
                use_container_width=True,
                key=f"correct_{result['id']}"
            ):

                try:

                    save_feedback(
                        result["id"],
                        result["prediction"]
                    )

                    st.session_state["feedback_notice"] = (
                        "Your feedback was saved successfully!"
                    )

                    st.session_state.pop("feedback_mode_id", None)

                    st.rerun()

                except Exception as error:

                    st.error(f"Feedback error: {error}")

        with feedback_col2:

            if st.button(
                "❌ Incorrect Prediction",
                use_container_width=True,
                key=f"incorrect_{result['id']}"
            ):

                st.session_state["feedback_mode_id"] = result["id"]
                st.rerun()

        # Show actual label selector after Incorrect is clicked
        if st.session_state.get("feedback_mode_id") == result["id"]:

            st.warning(
                "Please select the correct SMS category."
            )

            with st.form(f"correct_label_form_{result['id']}"):

                actual_label = st.selectbox(
                    "Actual SMS Category",
                    ["ham", "spam"],
                    format_func=lambda value: value.upper()
                )

                submit_feedback = st.form_submit_button(
                    "Submit Correct Label",
                    type="primary",
                    use_container_width=True
                )

                if submit_feedback:

                    try:

                        save_feedback(
                            result["id"],
                            actual_label
                        )

                        st.session_state["feedback_notice"] = (
                            "Incorrect prediction has been corrected and saved!"
                        )

                        st.session_state.pop("feedback_mode_id", None)

                        st.rerun()

                    except Exception as error:

                        st.error(f"Feedback error: {error}")

    if "feedback_notice" in st.session_state:

        st.success(st.session_state.pop("feedback_notice"))


# ==========================================
# 10. DATABASE ANALYTICS
# ==========================================

total, spam, ham = get_prediction_statistics()

spam_rate = spam / total * 100 if total else 0
ham_rate = ham / total * 100 if total else 0

records = get_prediction_history()

feedback_records = get_feedback_history()

feedback_total = len(feedback_records)

correct_feedback = sum(
    1 for record in feedback_records
    if record["prediction"] == record["actual_label"]
)

incorrect_feedback = feedback_total - correct_feedback


# ==========================================
# 11. DASHBOARD KPI CARDS
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

kpi_cards = [

    (col1, "Total Predictions", total, "#2563EB",
     "📩 All SMS records"),

    (col2, "Spam Messages", spam, "#DC2626",
     f"🚨 {spam_rate:.1f}% of predictions"),

    (col3, "Ham Messages", ham, "#16A34A",
     f"✅ {ham_rate:.1f}% of predictions"),

    (col4, "Spam Prediction Share", f"{spam_rate:.1f}%",
     "#9333EA", "📈 Spam prediction percentage")

]

for column, label, value, color, description in kpi_cards:

    with column:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{color};">
                    {value}
                </div>
                <div class="metric-description">{description}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 12. SMS ANALYTICS
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">📈 SMS Analytics</div>',
    unsafe_allow_html=True
)

chart_data = pd.DataFrame({
    "Category": ["Spam", "Ham"],
    "Count": [spam, ham]
})

chart_col1, chart_col2 = st.columns(2)


with chart_col1:

    st.markdown("#### Spam vs Ham Distribution")

    if total > 0:

        donut_fig = px.pie(
            chart_data,
            names="Category",
            values="Count",
            hole=0.65,
            color="Category",
            color_discrete_map={
                "Spam": "#DC2626",
                "Ham": "#16A34A"
            }
        )

        donut_fig.update_traces(
            textinfo="label+percent",
            textposition="outside"
        )

        donut_fig = apply_chart_theme(donut_fig)

        st.plotly_chart(
            donut_fig,
            use_container_width=True,
            theme=None
        )

    else:

        st.info("No prediction data available yet.")


with chart_col2:

    st.markdown("#### Prediction Comparison")

    bar_fig = px.bar(
        chart_data,
        x="Category",
        y="Count",
        color="Category",
        text="Count",
        color_discrete_map={
            "Spam": "#DC2626",
            "Ham": "#16A34A"
        }
    )

    bar_fig.update_traces(textposition="outside")

    bar_fig = apply_chart_theme(bar_fig)

    bar_fig.update_layout(
        showlegend=False,
        yaxis_title="Number of SMS",
        xaxis_title="Message Category",
        yaxis=dict(rangemode="tozero")
    )

    st.plotly_chart(
        bar_fig,
        use_container_width=True,
        theme=None
    )


# ==========================================
# 13. FEEDBACK ANALYTICS
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">📝 User Feedback Analytics</div>',
    unsafe_allow_html=True
)

fb_col1, fb_col2, fb_col3 = st.columns(3)

with fb_col1:

    st.metric("Total Feedback", feedback_total)

with fb_col2:

    st.metric("Correct Predictions", correct_feedback)

with fb_col3:

    st.metric("Incorrect Predictions", incorrect_feedback)

if feedback_total > 0:

    feedback_chart_data = pd.DataFrame({
        "Feedback": ["Correct", "Incorrect"],
        "Count": [correct_feedback, incorrect_feedback]
    })

    feedback_fig = px.pie(
        feedback_chart_data,
        names="Feedback",
        values="Count",
        hole=0.60,
        color="Feedback",
        color_discrete_map={
            "Correct": "#16A34A",
            "Incorrect": "#DC2626"
        }
    )

    feedback_fig.update_traces(
        textinfo="label+percent"
    )

    feedback_fig = apply_chart_theme(feedback_fig)

    st.plotly_chart(
        feedback_fig,
        use_container_width=True,
        theme=None
    )

else:

    st.info(
        "No user feedback submitted yet. "
        "Submit feedback using the buttons above."
    )


# ==========================================
# 14. PREDICTION HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">📋 SMS Prediction History</div>',
    unsafe_allow_html=True
)

history_columns = [
    "id",
    "message",
    "prediction",
    "ham_probability",
    "spam_probability",
    "created_at"
]

history_df = pd.DataFrame(
    [tuple(record) for record in records],
    columns=history_columns
)

if not history_df.empty:

    history_df["id"] = pd.to_numeric(
        history_df["id"],
        errors="coerce"
    )

    history_df = history_df.sort_values(
        by="id",
        ascending=True
    ).reset_index(drop=True)


    # ======================================
    # 14.1 CONFIDENCE ANALYSIS
    # ======================================

    st.subheader("🎯 Prediction Confidence Analysis")

    confidence_df = history_df.copy()

    confidence_df["confidence"] = confidence_df[
        ["ham_probability", "spam_probability"]
    ].max(axis=1)

    avg_confidence = confidence_df["confidence"].mean() * 100

    high_confidence = (
        confidence_df["confidence"] >= 0.90
    ).sum()

    medium_confidence = (
        (confidence_df["confidence"] >= 0.70) &
        (confidence_df["confidence"] < 0.90)
    ).sum()

    low_confidence = (
        confidence_df["confidence"] < 0.70
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Average Confidence", f"{avg_confidence:.2f}%")
    c2.metric("High Confidence", int(high_confidence))
    c3.metric("Medium Confidence", int(medium_confidence))
    c4.metric("Low Confidence", int(low_confidence))

    confidence_chart = pd.DataFrame({
        "Confidence Level": [
            "High (90%+)",
            "Medium (70–89%)",
            "Low (Below 70%)"
        ],
        "Total Predictions": [
            high_confidence,
            medium_confidence,
            low_confidence
        ]
    })

    confidence_fig = px.bar(
        confidence_chart,
        x="Confidence Level",
        y="Total Predictions",
        color="Confidence Level",
        text="Total Predictions",
        color_discrete_map={
            "High (90%+)": "#16A34A",
            "Medium (70–89%)": "#F59E0B",
            "Low (Below 70%)": "#DC2626"
        }
    )

    confidence_fig = apply_chart_theme(
        confidence_fig,
        height=380
    )

    confidence_fig.update_layout(showlegend=False)

    st.plotly_chart(
        confidence_fig,
        use_container_width=True,
        theme=None
    )

    st.caption(
        "Confidence is a model probability, not guaranteed correctness."
    )


    # ======================================
    # 14.2 PREDICTION TRENDS
    # ======================================

    st.subheader("📅 Prediction Trends Over Time")

    trend_df = history_df.copy()

    trend_df["created_at"] = pd.to_datetime(
        trend_df["created_at"],
        errors="coerce"
    )

    trend_df = trend_df.dropna(subset=["created_at"])

    if not trend_df.empty:

        trend_df["Date"] = trend_df["created_at"].dt.normalize()

        trend_summary = (
            trend_df.groupby(["Date", "prediction"])
            .size()
            .reset_index(name="Total Messages")
        )

        trend_fig = px.line(
            trend_summary,
            x="Date",
            y="Total Messages",
            color="prediction",
            markers=True,
            color_discrete_map={
                "spam": "#DC2626",
                "ham": "#16A34A"
            }
        )

        trend_fig = apply_chart_theme(
            trend_fig,
            height=400
        )

        st.plotly_chart(
            trend_fig,
            use_container_width=True,
            theme=None
        )

    else:

        st.info("No valid prediction dates available.")


    # ======================================
    # 14.3 SEARCH AND FILTER
    # ======================================

    st.subheader("🔍 Search and Filter Predictions")

    search_col, filter_col = st.columns([3, 1])

    with search_col:

        search_text = st.text_input(
            "Search SMS",
            placeholder="Enter keywords to search..."
        )

    with filter_col:

        selected_filter = st.selectbox(
            "Filter by Prediction",
            ["All", "Spam", "Ham"]
        )

    filtered_df = history_df.copy()

    filtered_df = filtered_df[
        filtered_df["message"].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
    ]

    if selected_filter != "All":

        filtered_df = filtered_df[
            filtered_df["prediction"].str.lower()
            == selected_filter.lower()
        ]

    display_df = filtered_df.copy()

    display_df["ham_probability"] = (
        display_df["ham_probability"] * 100
    ).map(lambda value: f"{value:.2f}%")

    display_df["spam_probability"] = (
        display_df["spam_probability"] * 100
    ).map(lambda value: f"{value:.2f}%")

    display_df = display_df.rename(
        columns={
            "id": "ID",
            "message": "SMS Message",
            "prediction": "Prediction",
            "ham_probability": "Ham Probability",
            "spam_probability": "Spam Probability",
            "created_at": "Date & Time"
        }
    )

    display_columns = [
        "ID",
        "SMS Message",
        "Prediction",
        "Ham Probability",
        "Spam Probability",
        "Date & Time"
    ]

    st.caption(
        f"Showing {len(display_df)} of {len(history_df)} records"
    )

    st.dataframe(
        display_df[display_columns],
        use_container_width=True,
        hide_index=True,
        height=350
    )

    # CSV EXPORT
    st.markdown("#### 📥 Export Prediction History")

    csv_data = display_df[
        display_columns
    ].to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️ Download CSV",
        data=csv_data,
        file_name="nextext_prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info("No SMS prediction history available yet.")


# ==========================================
# 15. USER FEEDBACK HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">📚 User Feedback History</div>',
    unsafe_allow_html=True
)

if feedback_records:

    feedback_df = pd.DataFrame(
        [dict(record) for record in feedback_records]
    )

    feedback_df = feedback_df.rename(
        columns={
            "feedback_id": "Feedback ID",
            "prediction_id": "Prediction ID",
            "message": "SMS Message",
            "prediction": "AI Prediction",
            "actual_label": "Actual Label",
            "submitted_at": "Submitted At"
        }
    )

    st.dataframe(
        feedback_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No feedback history available yet.")


# ==========================================
# 16. DATABASE STATUS
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">🗄️ Database Status</div>',
    unsafe_allow_html=True
)

st.success("Database connected successfully!")

st.caption(f"Database Location: {DB_PATH}")

st.caption(
    "NexText-AI | Multilingual SMS Spam Detection & Analytics"
)
