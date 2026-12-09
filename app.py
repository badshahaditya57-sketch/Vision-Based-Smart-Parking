import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from train_cnn import ParkingCNN

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "outputs" / "cnn_final" / "final_model.pth"
OUTPUT_DIR = ROOT / "outputs" / "fair_model_comparison"
BOOTSTRAP_DIR = ROOT / "outputs" / "bootstrap_analysis"
ROBUSTNESS_DIR = ROOT / "outputs" / "robustness_experiment"
GRADCAM_DIR = ROOT / "outputs" / "gradcam_hard_cases"
CLASS_NAMES = ["empty", "occupied"]
DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="Vision-Based Smart Parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --border: rgba(148,163,184,.16); }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background: radial-gradient(ellipse at 82% 0%, rgba(14,116,144,.16), transparent 34%),
                    linear-gradient(145deg,#080e1b 0%,#0b1424 55%,#0a1220 100%);
        color: #e5edf7;
    }
    [data-testid="stHeader"] { background: rgba(8,14,27,.78); }
    /* Right-side navigation rail */
    div[data-testid="stAppViewContainer"] {
        display: flex;
        flex-direction: row;
        align-items: stretch;
    }
    div[data-testid="stMain"] {
        order: 1;
        min-width: 0;
    }
    section[data-testid="stSidebar"] {
        order: 2;
        left: auto !important;
        right: 0 !important;
        background: linear-gradient(180deg,#0d1b30 0%,#091321 100%);
        border-left: 1px solid rgba(56,189,248,.22);
        border-right: 0;
        box-shadow: -12px 0 34px rgba(0,0,0,.18);
        min-width: 280px;
    }
    section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        color: #eaf6ff !important;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] { gap: .42rem; }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(20,38,61,.58);
        border: 1px solid rgba(148,163,184,.12);
        border-radius: 11px;
        padding: 10px 12px;
        margin: 0;
        transition: background .18s ease,border-color .18s ease,transform .18s ease;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(14,116,144,.22);
        border-color: rgba(56,189,248,.38);
        transform: translateX(-2px);
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(100deg,rgba(8,145,178,.28),rgba(14,116,144,.12));
        border-color: rgba(56,189,248,.62);
        box-shadow: inset 3px 0 0 #38bdf8;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label p {
        color: #dceafa !important;
        font-weight: 600;
    }
    @media (max-width: 900px) {
        section[data-testid="stSidebar"] { min-width: 0; }
    }
    .block-container { max-width: 1500px; padding-top: 2rem; padding-bottom: 3.5rem; }
    h1,h2,h3 { font-family: 'Space Grotesk',sans-serif !important; letter-spacing: -.025em; color: #edf6ff !important; }
    h1 { font-size: clamp(2rem,4vw,2.8rem) !important; }
    p,li,label { color: #bdcadd; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg,rgba(21,36,58,.96),rgba(15,27,45,.96));
        border: 1px solid var(--border); border-radius: 15px; padding: 16px 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,.12);
    }
    [data-testid="stMetricLabel"] { color: #9fb2c9 !important; }
    [data-testid="stMetricValue"] { color: #f3f8ff !important; font-family: 'Space Grotesk',sans-serif; }
    div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"],div[data-testid="stFileUploader"] {
        border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
        background: rgba(17,28,46,.55);
    }
    .eyebrow,.section-kicker { color: #5cccf7; text-transform: uppercase; font-size: .72rem; font-weight: 700; letter-spacing: .16em; }
    .hero {
        background: linear-gradient(120deg,rgba(17,37,61,.96),rgba(14,49,67,.74));
        border: 1px solid rgba(56,189,248,.22); border-radius: 20px;
        padding: 25px 28px; margin: 8px 0 22px 0;
    }
    .hero p { color: #b9cadd; margin-bottom: 0; max-width: 850px; }
    .hero-title { font-family: 'Space Grotesk',sans-serif; font-size: 1.8rem; font-weight: 700; color: #f3f8ff; margin-bottom: .4rem; }
    .note {
        background: rgba(18,42,64,.78); border: 1px solid rgba(56,189,248,.2);
        border-left: 4px solid #38bdf8; padding: 13px 16px; border-radius: 10px;
        color: #c8d8e9; margin: 10px 0 18px 0;
    }
    .status-line {
        display: inline-block; background: rgba(52,211,153,.1); color: #6ee7b7;
        border: 1px solid rgba(52,211,153,.25); border-radius: 999px;
        padding: 5px 10px; font-size: .75rem; font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_csv(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None

@st.cache_data
def load_json(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = ParkingCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, checkpoint

def preprocess_image(image_bytes, width, height):
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Invalid image. Upload a valid JPG or PNG.")
    original_height, original_width = image.shape
    if original_height < 8 or original_width < 8:
        raise ValueError("Image dimensions are too small.")
    if original_height > 10000 or original_width > 10000:
        raise ValueError("Image dimensions are too large.")
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized[np.newaxis, np.newaxis, :, :]).float()
    return image, resized, tensor

def predict_image(model, tensor):
    with torch.inference_mode():
        logits = model(tensor.to(DEVICE))
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(torch.argmax(probabilities).item())
    return predicted_index, probabilities.cpu().numpy()

def style_plotly(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c5d3e4", family="DM Sans"),
        margin=dict(l=18,r=18,t=42,b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)",orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),
        xaxis=dict(gridcolor="rgba(148,163,184,.12)",zerolinecolor="rgba(148,163,184,.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.12)",zerolinecolor="rgba(148,163,184,.12)"),
    )
    return fig

def page_header(kicker, title, description):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(description)

summary = load_csv("outputs/fair_model_comparison/summary_metrics.csv")
pooled = load_csv("outputs/fair_model_comparison/pooled_metrics.csv")
per_class = load_csv("outputs/fair_model_comparison/per_class_metrics.csv")
confusion = load_csv("outputs/fair_model_comparison/confusion_matrices.csv")
bootstrap = load_csv("outputs/bootstrap_analysis/bootstrap_summary.csv")
paired = load_csv("outputs/bootstrap_analysis/paired_comparisons.csv")
robustness = load_csv("outputs/robustness_experiment/robustness_summary.csv")
experiment_config = load_json("outputs/fair_model_comparison/experiment_config.json")

try:
    model, checkpoint = load_model()
    model_error = None
except Exception as error:
    model, checkpoint = None, None
    model_error = str(error)

with st.sidebar:
    st.markdown("## 🅿️ Vision Engine")
    st.caption("COMPUTER VISION · RESEARCH CONSOLE")
    st.markdown("---")
    pages = ["City Overview","Parking Analytics","AI Monitoring","Performance Center","Robustness Lab","Explainability","System Information"]
    active_page = st.radio("NAVIGATION", pages, index=0, label_visibility="collapsed")
    st.markdown("---")
    if model is not None:
        st.markdown('<span class="status-line">● CNN MODEL READY</span>', unsafe_allow_html=True)
        st.caption("Lightweight ParkingCNN · CPU inference")
        st.caption(f"{checkpoint.get('training_samples',3991):,} training samples · {checkpoint.get('unique_dates',98)} acquisition dates")
    else:
        st.error("CNN model unavailable")
        st.caption(model_error)
    st.markdown("---")
    st.caption("Research prototype — not connected to live parking cameras.")

if active_page == "City Overview":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">SMART CITY · PARKING INTELLIGENCE</div>
            <div class="hero-title">Vision-Based Smart Parking</div>
            <p>Computer vision research console for classifying individual parking-space crops,
            reviewing model performance, and examining robustness under image degradation.</p>
        </div>
        """, unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="note"><b>Scope note:</b> This is a research dashboard over a labelled image dataset. '
        'It does not show live city occupancy, connected parking sensors, or real-time CCTV feeds. '
        'The model classifies one isolated parking-space crop at a time.</div>', unsafe_allow_html=True,
    )
    cnn_row = None
    if pooled is not None and "model" in pooled:
        rows = pooled[pooled["model"] == "Lightweight CNN"]
        if not rows.empty:
            cnn_row = rows.iloc[0]
    total_samples = int(cnn_row["n_samples"]) if cnn_row is not None else 3991
    accuracy = float(cnn_row["accuracy"]) if cnn_row is not None else np.nan
    macro_f1 = float(cnn_row["macro_f1"]) if cnn_row is not None else np.nan
    errors = int(cnn_row["errors"]) if cnn_row is not None else 160
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Evaluation samples",f"{total_samples:,}","Date-grouped OOF")
    k2.metric("CNN accuracy",f"{accuracy*100:.2f}%" if np.isfinite(accuracy) else "N/A")
    k3.metric("Macro F1",f"{macro_f1*100:.2f}%" if np.isfinite(macro_f1) else "N/A")
    k4.metric("CV errors",f"{errors:,}")
    st.markdown("### Research snapshot")
    left,right = st.columns([1.15,1],gap="large")
    with left:
        st.markdown("#### Model benchmark")
        if summary is not None:
            chart = summary.copy().sort_values("accuracy_mean",ascending=True)
            chart["Accuracy"] = chart["accuracy_mean"]*100
            fig = px.bar(chart,x="Accuracy",y="model",orientation="h",
                text=chart["Accuracy"].map(lambda value:f"{value:.2f}%"),
                color="Accuracy",color_continuous_scale=["#164e63","#38bdf8"])
            fig.update_coloraxes(showscale=False)
            fig.update_layout(xaxis_title="Mean date-grouped CV accuracy (%)",yaxis_title="")
            st.plotly_chart(style_plotly(fig,350),width="stretch")
        else:
            st.info("Model comparison artifact is not available in this checkout.")
    with right:
        st.markdown("#### Dataset composition")
        class_counts = pd.DataFrame({"Class":["Empty","Occupied"],"Images":[1999,1992]})
        fig = px.pie(class_counts,names="Class",values="Images",hole=.72,color="Class",
            color_discrete_map={"Empty":"#34d399","Occupied":"#fb7185"})
        fig.update_traces(textinfo="label+percent",textposition="outside")
        st.plotly_chart(style_plotly(fig,350),width="stretch")
    st.markdown("### Platform coverage")
    cards=st.columns(3)
    cards[0].metric("Acquisition dates","98","Date-grouped evaluation")
    cards[1].metric("Image input","64 × 128","Grayscale")
    cards[2].metric("Model family","Lightweight CNN","Binary classifier")

elif active_page == "Parking Analytics":
    page_header("DATASET INTELLIGENCE","Parking Analytics",
        "Explore the labelled crop distribution and class-level model behaviour. These charts describe the research dataset, not live parking availability.")
    class_counts=pd.DataFrame({"Parking-space label":["Empty","Occupied"],"Images":[1999,1992]})
    a,b,c=st.columns(3)
    a.metric("Total labelled crops","3,991")
    b.metric("Empty examples","1,999","50.1% of dataset")
    c.metric("Occupied examples","1,992","49.9% of dataset")
    left,right=st.columns(2,gap="large")
    with left:
        st.markdown("#### Label distribution")
        fig=px.bar(class_counts,x="Parking-space label",y="Images",color="Parking-space label",text="Images",
            color_discrete_map={"Empty":"#34d399","Occupied":"#fb7185"})
        fig.update_layout(showlegend=False,yaxis_title="Number of image crops")
        st.plotly_chart(style_plotly(fig,330),width="stretch")
    with right:
        st.markdown("#### Dataset balance")
        fig=px.pie(class_counts,names="Parking-space label",values="Images",hole=.68,
            color="Parking-space label",color_discrete_map={"Empty":"#34d399","Occupied":"#fb7185"})
        fig.update_traces(textinfo="label+percent")
        st.plotly_chart(style_plotly(fig,330),width="stretch")
    st.markdown("#### Per-class CNN performance")
    if per_class is not None:
        cnn_classes=per_class[per_class["model"]=="Lightweight CNN"].copy()
        if not cnn_classes.empty:
            metric_choice=st.selectbox("Metric",["precision","recall","f1"],format_func=lambda value:value.replace("_"," ").title())
            cnn_classes["Score (%)"]=cnn_classes[metric_choice]*100
            cnn_classes["Class"]=cnn_classes["class"].str.title()
            fig=px.bar(cnn_classes,x="Class",y="Score (%)",color="Class",
                text=cnn_classes["Score (%)"].map(lambda value:f"{value:.2f}%"),
                color_discrete_map={"Empty":"#34d399","Occupied":"#fb7185"},range_y=[0,105])
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig,320),width="stretch")
    st.markdown('<div class="note">The repository exposes aggregate date-grouped metrics, not a complete date-by-date occupancy timeline. No synthetic daily trend is plotted.</div>',unsafe_allow_html=True)

elif active_page == "AI Monitoring":
    page_header("MODEL INFERENCE","AI Monitoring",
        "Upload a single isolated parking-space crop to run the trained CNN. The image is converted to grayscale, resized, and normalized before inference.")
    if model is None:
        st.error(f"Cannot run inference: {model_error}")
    else:
        st.markdown('<div class="note">Input contract: one parking-space crop · grayscale · 64 px wide × 128 px high · pixel values normalized to [0, 1].</div>',unsafe_allow_html=True)
        uploaded_file=st.file_uploader("Choose a parking-space image",type=["jpg","jpeg","png"],
            help="Upload one crop, not a full CCTV scene or a multi-space image.")
        if uploaded_file is not None:
            try:
                image_bytes=uploaded_file.getvalue()
                if len(image_bytes)>10*1024*1024:
                    raise ValueError("Maximum upload size is 10 MB.")
                original,processed,tensor=preprocess_image(image_bytes,int(checkpoint.get("image_width",64)),int(checkpoint.get("image_height",128)))
                prediction,probabilities=predict_image(model,tensor)
                predicted_class=CLASS_NAMES[prediction]
                st.markdown("---")
                image_col,result_col=st.columns([1.1,1],gap="large")
                with image_col:
                    st.markdown("#### Uploaded crop")
                    st.image(original,caption="Decoded grayscale input",width="stretch")
                    st.markdown("#### Model-ready input")
                    st.image(processed,caption="Resized to 64 × 128",width="stretch")
                with result_col:
                    st.markdown("#### Classification result")
                    if predicted_class=="occupied":
                        st.error("PARKING SPACE OCCUPIED")
                    else:
                        st.success("PARKING SPACE EMPTY")
                    st.metric("Predicted class",predicted_class.upper())
                    st.metric("Top softmax score",f"{probabilities[prediction]*100:.2f}%")
                    st.caption("Softmax scores are model outputs and have not been independently verified as calibrated probabilities.")
                    probability_df=pd.DataFrame({"Class":["Empty","Occupied"],"Softmax score (%)":probabilities*100})
                    fig=px.bar(probability_df,x="Softmax score (%)",y="Class",orientation="h",color="Class",
                        text=probability_df["Softmax score (%)"].map(lambda value:f"{value:.2f}%"),
                        color_discrete_map={"Empty":"#34d399","Occupied":"#fb7185"},range_x=[0,100])
                    fig.update_layout(showlegend=False,yaxis_title="")
                    st.plotly_chart(style_plotly(fig,260),width="stretch")
            except Exception as error:
                st.error(f"Unable to process this image: {error}")

elif active_page == "Performance Center":
    page_header("MODEL EVALUATION","Performance Center",
        "Compare the lightweight CNN with HOG-based baselines using identical outer date-grouped test folds and inspect pooled out-of-fold performance.")
    if summary is None or pooled is None:
        st.warning("Model comparison artifacts are missing. Run fair_model_comparison.py.")
    else:
        chart_df=summary.copy()
        chart_df["Accuracy (%)"]=chart_df["accuracy_mean"]*100
        chart_df["Macro F1 (%)"]=chart_df["macro_f1_mean"]*100
        top=pooled[pooled["model"]=="Lightweight CNN"]
        if not top.empty:
            row=top.iloc[0]
            m1,m2,m3,m4=st.columns(4)
            m1.metric("CNN accuracy",f"{row['accuracy']*100:.2f}%")
            m2.metric("CNN macro F1",f"{row['macro_f1']*100:.2f}%")
            m3.metric("Correct OOF predictions",f"{int(row['n_samples']-row['errors']):,}")
            m4.metric("Evaluation errors",f"{int(row['errors']):,}")
        left,right=st.columns(2,gap="large")
        with left:
            st.markdown("#### Mean date-grouped CV accuracy")
            chart=chart_df.sort_values("Accuracy (%)",ascending=True)
            fig=px.bar(chart,x="Accuracy (%)",y="model",orientation="h",
                text=chart["Accuracy (%)"].map(lambda value:f"{value:.2f}%"),
                color="Accuracy (%)",color_continuous_scale=["#164e63","#38bdf8"])
            fig.update_coloraxes(showscale=False)
            fig.update_layout(yaxis_title="",xaxis_range=[0,105])
            st.plotly_chart(style_plotly(fig,360),width="stretch")
        with right:
            st.markdown("#### Mean macro F1")
            chart=chart_df.sort_values("Macro F1 (%)",ascending=True)
            fig=px.bar(chart,x="Macro F1 (%)",y="model",orientation="h",
                text=chart["Macro F1 (%)"].map(lambda value:f"{value:.2f}%"),
                color="Macro F1 (%)",color_continuous_scale=["#164e63","#2dd4bf"])
            fig.update_coloraxes(showscale=False)
            fig.update_layout(yaxis_title="",xaxis_range=[0,105])
            st.plotly_chart(style_plotly(fig,360),width="stretch")
        st.markdown("#### Pooled out-of-fold metrics")
        display_df=pooled.copy()
        percentage_columns=["accuracy","macro_precision","macro_recall","macro_f1","empty_precision","empty_recall","empty_f1","occupied_precision","occupied_recall","occupied_f1"]
        for column in percentage_columns:
            if column in display_df:
                display_df[column]=(display_df[column]*100).round(2)
        st.dataframe(display_df,width="stretch",hide_index=True)
        st.markdown("#### Confusion matrix")
        if confusion is not None:
            models=confusion["model"].dropna().unique().tolist()
            default_index=models.index("Lightweight CNN") if "Lightweight CNN" in models else 0
            selected_model=st.selectbox("Model",models,index=default_index)
            selected=confusion[confusion["model"]==selected_model]
            matrix=np.zeros((2,2),dtype=int)
            for _,record in selected.iterrows():
                actual=CLASS_NAMES.index(record["true_class"])
                predicted=CLASS_NAMES.index(record["predicted_class"])
                matrix[actual,predicted]=int(record["count"])
            fig=go.Figure(data=go.Heatmap(z=matrix,x=["Predicted empty","Predicted occupied"],
                y=["Actual empty","Actual occupied"],text=matrix,texttemplate="%{text}",
                colorscale=[[0,"#10243a"],[.5,"#0e7490"],[1,"#38bdf8"]],showscale=False))
            fig.update_layout(xaxis_title="",yaxis_title="")
            st.plotly_chart(style_plotly(fig,340),width="stretch")
        st.markdown("#### Date-cluster bootstrap intervals")
        if bootstrap is not None:
            interval_df=bootstrap.copy()
            for column in ["observed_value","ci_lower","ci_upper"]:
                interval_df[column]=interval_df[column]*100
            st.dataframe(interval_df.round(2),width="stretch",hide_index=True)
            st.caption("95% percentile intervals from 5,000 date-cluster bootstrap repetitions.")
        if paired is not None:
            st.markdown("#### Paired CNN vs Random Forest comparison")
            paired_df=paired.copy()
            for column in ["observed_difference","ci_lower","ci_upper"]:
                paired_df[column]=paired_df[column]*100
            st.dataframe(paired_df.round(3),width="stretch",hide_index=True)
            st.caption("Intervals are conditional on fixed out-of-fold predictions; they do not establish performance on an independent external dataset.")

elif active_page == "Robustness Lab":
    page_header("STRESS TESTING","Robustness Lab",
        "Review how controlled image transformations affect CNN classification. These experiments use the saved final checkpoint and are diagnostic, not a new independent test.")
    if robustness is None:
        st.info("Robustness summary is not present in this repository version.")
    else:
        robust_df=robustness.copy()
        robust_df["Accuracy (%)"]=robust_df["accuracy"]*100
        robust_df["Macro F1 (%)"]=robust_df["macro_f1"]*100
        robust_df["Accuracy change (pp)"]=robust_df["accuracy_change_pp"]
        robust_df["Condition"]=robust_df["condition"].str.replace("_"," ").str.title()
        baseline=robust_df[robust_df["condition"]=="original"]
        if not baseline.empty:
            row=baseline.iloc[0]
            a,b,c=st.columns(3)
            a.metric("Baseline accuracy",f"{row['Accuracy (%)']:.2f}%")
            b.metric("Baseline macro F1",f"{row['Macro F1 (%)']:.2f}%")
            c.metric("Samples per condition",f"{int(row['samples']):,}")
        st.markdown("#### Accuracy under image transformations")
        chart=robust_df.sort_values("Accuracy (%)",ascending=True)
        fig=px.bar(chart,x="Accuracy (%)",y="Condition",orientation="h",
            color="Accuracy (%)",color_continuous_scale=["#fb7185","#38bdf8"],
            text=chart["Accuracy (%)"].map(lambda value:f"{value:.2f}%"))
        fig.update_coloraxes(showscale=False)
        fig.update_layout(xaxis_range=[0,100],yaxis_title="")
        st.plotly_chart(style_plotly(fig,390),width="stretch")
        st.markdown("#### Change relative to original input")
        delta_chart=robust_df[robust_df["condition"]!="original"].sort_values("Accuracy change (pp)")
        fig=px.bar(delta_chart,x="Accuracy change (pp)",y="Condition",orientation="h",
            color="Accuracy change (pp)",color_continuous_scale=["#fb7185","#fbbf24","#34d399"],
            text=delta_chart["Accuracy change (pp)"].map(lambda value:f"{value:+.2f} pp"))
        fig.update_coloraxes(showscale=False)
        fig.update_layout(yaxis_title="")
        st.plotly_chart(style_plotly(fig,350),width="stretch")
        st.dataframe(robust_df[["Condition","samples","Accuracy (%)","Macro F1 (%)","Accuracy change (pp)"]].round(3),width="stretch",hide_index=True)
        st.markdown('<div class="note">The largest observed degradation is under reduced contrast. This suggests contrast sensitivity in this experiment; it should not be generalized to all cameras, lots, or deployment environments.</div>',unsafe_allow_html=True)

elif active_page == "Explainability":
    page_header("MODEL INTERPRETABILITY","Explainability",
        "Grad-CAM visualizations can help inspect image regions influencing a CNN prediction. They are qualitative diagnostics, not causal explanations.")
    report_path=GRADCAM_DIR/"gradcam_report.csv"
    if report_path.is_file():
        report=load_csv("outputs/gradcam_hard_cases/gradcam_report.csv")
        if report is not None and not report.empty:
            st.markdown("#### Available Grad-CAM cases")
            st.dataframe(report,width="stretch",hide_index=True)
            image_paths=report["gradcam_path"].dropna().astype(str).tolist()
            available=[path for path in image_paths if (ROOT/path).is_file()]
            if available:
                selected_path=st.selectbox("Visualization",available)
                st.image(str(ROOT/selected_path),caption=selected_path,width="stretch")
            else:
                st.info("The report exists, but the referenced visualization images are not packaged.")
        else:
            st.info("Grad-CAM report is empty or could not be read.")
    else:
        st.info("Grad-CAM scripts are part of the research workflow, but the generated report and visualization images are not included in the current GitHub artifact set. Run gradcam.py locally after preparing the dataset and model outputs to generate them.")
    st.markdown("#### Interpretation safeguards")
    st.markdown("- A heatmap indicates relative gradient-weighted activation for a selected class.\n- It does not prove highlighted pixels are causal evidence.\n- The current analysis uses a final checkpoint; it is not a fold-averaged explanation.\n- Interpret heatmaps alongside error analysis and external validation.")

elif active_page == "System Information":
    page_header("TECHNICAL REFERENCE","System Information",
        "Model architecture, data specification, evaluation design, and known research limitations.")
    a,b,c=st.columns(3)
    a.metric("Dataset crops","3,991")
    b.metric("Acquisition dates","98")
    c.metric("Evaluation folds","5")
    st.markdown("#### Deployment model")
    st.markdown("- **Architecture:** Lightweight ParkingCNN\n- **Input:** one-channel grayscale image, 128 × 64 (height × width)\n- **Feature extractor:** convolutional blocks with batch normalization and ReLU\n- **Channel progression:** 1 → 16 → 32 → 64 → 128\n- **Pooling:** adaptive average pooling\n- **Classifier:** 128 → 64 → 2\n- **Runtime:** PyTorch CPU inference")
    st.markdown("#### Training and evaluation protocol")
    if experiment_config:
        config_columns=["python","scikit_learn","pytorch","samples","unique_dates","outer_folds","seed","grouping","training_protocol"]
        config_rows=[{"Parameter":key.replace("_"," ").title(),"Value":experiment_config.get(key,"N/A")} for key in config_columns if key in experiment_config]
        st.dataframe(pd.DataFrame(config_rows),width="stretch",hide_index=True)
    else:
        st.markdown("- Five-fold StratifiedGroupKFold\n- Grouping variable: acquisition date\n- Inner date-grouped validation for CNN early stopping\n- Out-of-fold predictions for pooled metrics\n- Date-cluster bootstrap for confidence intervals")
    st.markdown("#### Research limitations")
    st.warning("1. The model classifies individual cropped parking spaces, not full CCTV scenes.\n2. The dataset contains 3,991 crops from 98 acquisition dates.\n3. Cross-lot and cross-weather generalization has not been established.\n4. Three dates account for a substantial share of CNN errors in the current analysis.\n5. The final deployment checkpoint is trained on the full dataset; its independent test performance has not been measured.\n6. Softmax scores have not been independently calibrated.\n7. Robustness transformations are controlled diagnostics, not real-world camera trials.")
    st.markdown("#### Project boundaries")
    st.markdown("The application does not currently provide parking-space boundary detection, multi-space scene parsing, vehicle tracking, sensor integration, live camera ingestion, or city-wide occupancy aggregation.")

st.markdown("---")
st.caption("Vision-Based Smart Parking · Computer Vision Research Prototype · Lightweight CNN + HOG Baselines")
