import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


st.set_page_config(
    page_title="안면부 피부질환 AI 예측",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_resnet18_skin_disease.pth"
UPLOAD_DIR_NAME = "skin_ai_uploads"
UPLOAD_RETENTION_DAYS = 30
CLASS_NAMES = ["건선", "아토피", "여드름", "정상", "주사", "지루"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

st.markdown(
    """
    <style>
    :root {
        --ink: #18202f;
        --muted: #657083;
        --line: #dce2ea;
        --panel: #ffffff;
        --soft: #f6f8fb;
        --blue: #2457a7;
        --teal: #1e8a8a;
        --coral: #d7654d;
        --green: #39845f;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.2rem;
        padding-bottom: 2.8rem;
    }

    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: 0;
    }

    .app-title {
        border-bottom: 1px solid var(--line);
        padding-bottom: 0.9rem;
        margin-bottom: 1rem;
    }

    .app-title h1 {
        margin: 0;
        font-size: 2rem;
        line-height: 1.25;
    }

    .app-title p {
        margin: 0.35rem 0 0 0;
        color: var(--muted);
        line-height: 1.55;
    }

    .notice {
        border: 1px solid #efd392;
        background: #fff8e8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #564018;
        line-height: 1.6;
        margin: 1rem 0 1.1rem 0;
    }

    .panel {
        border: 1px solid var(--line);
        background: var(--panel);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .panel-muted {
        border: 1px solid var(--line);
        background: var(--soft);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .section-label {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }

    .big-value {
        color: var(--ink);
        font-size: 1.45rem;
        font-weight: 850;
        line-height: 1.25;
    }

    .small-note {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.55;
    }

    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.7rem;
        margin: 0.6rem 0 1rem 0;
    }

    .metric-box {
        border: 1px solid var(--line);
        border-left: 4px solid var(--teal);
        background: #fff;
        border-radius: 8px;
        padding: 0.85rem 0.9rem;
    }

    .metric-box:nth-child(2) { border-left-color: var(--blue); }
    .metric-box:nth-child(3) { border-left-color: var(--coral); }
    .metric-box:nth-child(4) { border-left-color: var(--green); }

    .class-grid {
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 0.55rem;
        margin: 0.5rem 0 1rem 0;
    }

    .class-chip {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: 0.75rem 0.5rem;
        text-align: center;
        font-weight: 850;
        color: var(--ink);
    }

    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 800;
        min-height: 2.8rem;
    }

    [data-testid="stCameraInput"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
        background: #fbfcfe;
    }

    [data-testid="stCameraInput"] svg {
        width: 58px !important;
        height: 58px !important;
    }

    [data-testid="stCameraInput"] button {
        font-size: 0 !important;
        min-height: 3rem !important;
        padding: 0.75rem 1.25rem !important;
        border-radius: 8px !important;
    }

    [data-testid="stCameraInput"] button::after {
        content: "이미지 촬영";
        font-size: 1.05rem;
        font-weight: 850;
    }

    @media (max-width: 760px) {
        .metric-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .class-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .app-title h1 {
            font-size: 1.55rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


image_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def ensure_state() -> None:
    if "page" not in st.session_state:
        st.session_state.page = "camera"
    if "captured_image" not in st.session_state:
        st.session_state.captured_image = None
    if "prediction" not in st.session_state:
        st.session_state.prediction = None


def go_to(page: str) -> None:
    st.session_state.page = page


def reset_capture() -> None:
    st.session_state.captured_image = None
    st.session_state.prediction = None


def safe_filename(filename: str) -> str:
    name = Path(filename).name
    return re.sub(r"[^0-9A-Za-z가-힣._ -]+", "_", name).strip(" .") or "uploaded_file"


def get_upload_dir() -> Path:
    candidates = [
        BASE_DIR / "uploads",
        Path.home() / "OneDrive" / "문서" / "피부프로젝트" / "uploads",
        Path.home() / UPLOAD_DIR_NAME,
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test_file = candidate / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    raise PermissionError("업로드 파일을 저장할 수 있는 폴더를 찾지 못했습니다.")


def cleanup_expired_uploads() -> tuple[int, Path]:
    upload_dir = get_upload_dir()
    cutoff = datetime.now() - timedelta(days=UPLOAD_RETENTION_DAYS)
    removed = 0
    for path in upload_dir.iterdir():
        if not path.is_file():
            continue
        modified = datetime.fromtimestamp(path.stat().st_mtime)
        if modified < cutoff:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed, upload_dir


def save_uploaded_file(uploaded_file) -> Path:
    upload_dir = get_upload_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = upload_dir / f"{timestamp}_{safe_filename(uploaded_file.name)}"
    file_path.write_bytes(uploaded_file.getbuffer())
    return file_path


def list_downloadable_files() -> list[Path]:
    _, upload_dir = cleanup_expired_uploads()
    return sorted(
        [path for path in upload_dir.iterdir() if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        return None, None, f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, device, None
    except Exception as exc:
        return None, None, f"모델 로드 중 오류가 발생했습니다: {exc}"


def predict_image(image: Image.Image, model, device):
    rgb_image = image.convert("RGB")
    input_tensor = image_transform(rgb_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    pred_idx = int(torch.argmax(probabilities).item())
    top_probs, top_indices = torch.topk(probabilities, k=3)
    top3 = [
        (CLASS_NAMES[int(idx.item())], float(prob.item()))
        for prob, idx in zip(top_probs, top_indices)
    ]
    return CLASS_NAMES[pred_idx], float(probabilities[pred_idx].item()), top3


def confidence_label(probability: float) -> str:
    if probability < 0.5:
        return "낮음"
    if probability < 0.75:
        return "중간"
    return "높음"


def confidence_text(probability: float) -> str:
    if probability < 0.5:
        return "예측 확률이 50% 미만입니다. 특정 피부 상태로 단정하기 어렵습니다."
    if probability < 0.75:
        return "일부 후보와 혼동 가능성이 있습니다. TOP 3 후보를 함께 확인하세요."
    return "모델이 비교적 강하게 예측했습니다. 그래도 실제 진단은 전문의 상담이 필요합니다."


def result_interpretation(label: str, probability: float) -> str:
    if probability < 0.5:
        return "입력 이미지의 특징이 여러 클래스와 섞여 있어 AI 예측이 불확실합니다."
    return f"학습된 ResNet18 모델 기준으로 '{label}' 가능성이 가장 높게 예측되었습니다."


def read_csv_table(filename: str, fallback: pd.DataFrame) -> pd.DataFrame:
    path = BASE_DIR / filename
    if not path.exists():
        return fallback
    try:
        return pd.read_csv(path)
    except Exception:
        return fallback


def model_comparison_df() -> pd.DataFrame:
    fallback = pd.DataFrame(
        [
            ["MobileNetV3 Small", 0.8867, 0.8856, 0.9900, 0.7300, 0.7745],
            ["ResNet18", 0.9025, 0.9023, 1.0000, 0.8200, 0.8325],
        ],
        columns=["model", "accuracy", "macro_f1", "normal_recall", "jiru_recall", "jiru_f1"],
    )
    df = read_csv_table("model_comparison.csv", fallback)
    expected = ["model", "accuracy", "macro_f1", "normal_recall", "jiru_recall", "jiru_f1"]
    return df[expected] if set(expected).issubset(df.columns) else fallback


def resnet18_report_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "클래스": CLASS_NAMES,
            "Precision": [0.8318, 0.9154, 0.9081, 0.9756, 0.9436, 0.8454],
            "Recall": [0.9150, 0.9200, 0.8400, 1.0000, 0.9200, 0.8200],
            "F1-score": [0.8714, 0.9177, 0.8727, 0.9877, 0.9316, 0.8325],
            "Support": [200, 200, 200, 200, 200, 200],
        }
    )


def confusion_matrix_df() -> pd.DataFrame:
    fallback = pd.DataFrame(
        [
            [183, 7, 2, 0, 1, 7],
            [5, 184, 5, 1, 2, 3],
            [17, 4, 168, 3, 1, 7],
            [0, 0, 0, 200, 0, 0],
            [2, 0, 1, 0, 184, 13],
            [13, 6, 9, 1, 7, 164],
        ],
        index=[f"실제_{name}" for name in CLASS_NAMES],
        columns=[f"예측_{name}" for name in CLASS_NAMES],
    )
    path = BASE_DIR / "confusion_matrix_resnet18.csv"
    if not path.exists():
        return fallback
    try:
        return pd.read_csv(path, index_col=0)
    except Exception:
        return fallback


def make_bar_chart(labels, values, title, ylabel, color="#2457a7", scale=1.0):
    values = [float(value) for value in values]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=values,
                marker_color=color,
                text=[f"{value:.4f}" for value in values],
                textposition="outside",
                textfont={"size": int(14 * scale), "color": "#18202f"},
                hovertemplate="%{x}<br>%{y:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center", "font": {"size": int(22 * scale)}},
        height=int(420 * scale),
        margin={"l": 55, "r": 25, "t": 80, "b": 70},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        yaxis_title=ylabel,
        font={"family": "Arial, sans-serif", "size": int(14 * scale), "color": "#18202f"},
        showlegend=False,
    )
    fig.update_yaxes(range=[0, max(values) * 1.18], gridcolor="#e8edf3")
    return fig


def make_confusion_matrix_chart(cm: pd.DataFrame, scale=1.0):
    matrix = cm.to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=list(cm.columns),
            y=list(cm.index),
            colorscale="YlGnBu",
            text=matrix,
            texttemplate="%{text}",
            textfont={"size": int(14 * scale), "color": "#18202f"},
            hovertemplate="실제: %{y}<br>예측: %{x}<br>개수: %{z}<extra></extra>",
            colorbar={"title": "개수"},
        )
    )
    fig.update_layout(
        title={"text": "ResNet18 Confusion Matrix (혼동 행렬)", "x": 0.5, "xanchor": "center", "font": {"size": int(22 * scale)}},
        height=int(520 * scale),
        margin={"l": 95, "r": 35, "t": 85, "b": 95},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font={"family": "Arial, sans-serif", "size": int(13 * scale), "color": "#18202f"},
    )
    fig.update_xaxes(tickangle=-35)
    return fig


def find_saved_images() -> list[Path]:
    candidates = [BASE_DIR]
    candidates.extend(BASE_DIR / name for name in ["visualizations", "figures", "plots", "results"])

    found = []
    for folder in candidates:
        if folder.exists() and folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(path)
    return sorted(set(found), key=lambda p: (p.parent.name, p.name))


def render_html_panel(title: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="section-label">{title}</div>
            <div class="big-value">{value}</div>
            <div class="small-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_class_catalog() -> None:
    chips = "".join(f'<div class="class-chip">{name}</div>' for name in CLASS_NAMES)
    st.markdown("#### 모델이 구분하는 클래스")
    st.markdown(f'<div class="class-grid">{chips}</div>', unsafe_allow_html=True)


def render_probability_bars(top3: list[tuple[str, float]]) -> None:
    st.markdown("#### TOP 3 예측 확률")
    for rank, (label, probability) in enumerate(top3, start=1):
        left, right = st.columns([0.22, 0.78])
        with left:
            st.write(f"{rank}. {label}")
        with right:
            st.progress(float(probability), text=f"{probability * 100:.2f}%")


def render_header() -> None:
    st.markdown(
        """
        <div class="app-title">
            <h1>안면부 피부질환 AI 예측</h1>
            <p>카메라로 촬영한 이미지를 학습된 ResNet18 모델로 분석하고, 학습 결과를 함께 확인하는 프로젝트 웹앱입니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="notice">
        본 시스템은 학습용 AI 프로젝트이며 실제 의학적 진단을 대체하지 않습니다.
        피부질환이 의심될 경우 반드시 전문의와 상담하세요.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    with col1:
        st.button("카메라 분석", on_click=go_to, args=("camera",), type="primary" if st.session_state.page == "camera" else "secondary")
    with col2:
        st.button("시각화", on_click=go_to, args=("visualization",), type="primary" if st.session_state.page == "visualization" else "secondary")
    with col3:
        st.button("용어 정리", on_click=go_to, args=("glossary",), type="primary" if st.session_state.page == "glossary" else "secondary")
    with col4:
        st.button("파일 관리", on_click=go_to, args=("files",), type="primary" if st.session_state.page == "files" else "secondary")


def render_model_status() -> None:
    _, device, error_message = load_model()
    if error_message:
        status = "로드 실패"
        note = "모델 파일 또는 state_dict 확인 필요"
    else:
        status = "준비 완료"
        note = f"실행 장치: {device}"

    st.markdown('<div class="panel-muted">', unsafe_allow_html=True)
    st.markdown("#### 모델 상태")
    st.write(f"ResNet18 · 6개 클래스 · {status}")
    st.caption(note)
    st.markdown("**구분 클래스**")
    st.write("건선, 아토피, 여드름, 정상, 주사, 지루")
    st.markdown("</div>", unsafe_allow_html=True)


def render_camera_page() -> None:
    st.header("카메라 분석")

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        if st.session_state.captured_image is None:
            st.subheader("이미지 촬영")
            st.caption("촬영 버튼은 아래에 '이미지 촬영'으로 표시됩니다.")
            camera_file = st.camera_input("카메라로 피부 이미지를 촬영하세요", key="camera_input")
            if camera_file is not None:
                try:
                    st.session_state.captured_image = Image.open(camera_file).convert("RGB")
                    st.session_state.prediction = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"촬영 이미지를 여는 중 오류가 발생했습니다: {exc}")
        else:
            st.subheader("촬영된 이미지")
            st.image(st.session_state.captured_image, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        render_model_status()
        st.markdown('<div class="panel-muted">', unsafe_allow_html=True)
        st.markdown("#### 분석 절차")
        st.write("1. 이미지 촬영")
        st.write("2. 촬영 이미지 확인")
        st.write("3. 분석하기 선택")
        st.write("4. AI 예측 결과와 TOP 3 후보 확인")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.captured_image is None:
        return

    action_col1, action_col2 = st.columns([1, 1])
    with action_col1:
        model, device, error_message = load_model()
        if st.button("분석하기", type="primary"):
            if error_message:
                st.error(error_message)
            else:
                try:
                    with st.spinner("AI가 피부 상태를 예측하는 중입니다."):
                        st.session_state.prediction = predict_image(st.session_state.captured_image, model, device)
                except Exception as exc:
                    st.error(f"예측 중 오류가 발생했습니다: {exc}")
    with action_col2:
        st.button("다시 촬영하기", on_click=reset_capture)

    if st.session_state.prediction is None:
        return

    pred_label, pred_prob, top3 = st.session_state.prediction
    st.divider()
    st.subheader("AI 예측 결과")
    st.markdown('<div class="metric-strip">', unsafe_allow_html=True)
    render_html_panel("예측 피부 상태", pred_label, "가장 높은 확률의 후보")
    render_html_panel("예측 확률", f"{pred_prob * 100:.2f}%", "ResNet18 softmax 기준")
    render_html_panel("신뢰도", confidence_label(pred_prob), "확률 구간 기준")
    render_html_panel("모델", "ResNet18", "현재 최종 후보")
    st.markdown("</div>", unsafe_allow_html=True)

    st.info(result_interpretation(pred_label, pred_prob))
    st.warning(confidence_text(pred_prob))

    render_probability_bars(top3)

    top3_df = pd.DataFrame(
        {
            "순위": [1, 2, 3],
            "예측 후보": [label for label, _ in top3],
            "확률": [f"{prob * 100:.2f}%" for _, prob in top3],
        }
    )
    st.table(top3_df)


def render_saved_images() -> None:
    saved_images = find_saved_images()
    if not saved_images:
        st.info("프로젝트 폴더, visualizations, figures, plots, results 폴더에서 png/jpg/jpeg 이미지를 찾지 못했습니다.")
        return

    st.caption(f"자동 탐색된 이미지 {len(saved_images)}개")
    for row_start in range(0, len(saved_images), 2):
        cols = st.columns(2)
        for col, image_path in zip(cols, saved_images[row_start : row_start + 2]):
            with col:
                st.image(str(image_path), width="stretch")
                st.caption(image_path.name)


def render_visualization_page() -> None:
    st.header("시각화")
    comparison = model_comparison_df()
    report = resnet18_report_df()
    cm = confusion_matrix_df()
    control_col1, control_col2 = st.columns(2)
    with control_col1:
        chart_scale = st.slider("그래프 크기", 1.0, 1.8, 1.25, 0.05)
    with control_col2:
        text_size = st.slider("표/설명 글자 크기", 14, 22, 17, 1)
    st.markdown(
        f"""
        <style>
        .stTable table {{ font-size: {text_size}px; }}
        .stCaption, [data-testid="stCaptionContainer"] {{ font-size: {max(text_size - 1, 13)}px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="metric-strip">', unsafe_allow_html=True)
    render_html_panel("최종 후보", "ResNet18", "현재 최고 성능")
    render_html_panel("정확도", "90.25%", "Validation Accuracy (검증 정확도)")
    render_html_panel("Macro F1", "0.9023", "Macro F1 (클래스 평균 F1)")
    render_html_panel("지루 Recall", "0.8200", "Recall (재현율) 개선")
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("저장된 시각화 이미지")
    render_saved_images()

    st.subheader("데이터 구성 및 전처리")
    data_col1, data_col2 = st.columns(2)
    with data_col1:
        st.table(
            pd.DataFrame(
                [
                    ["이미지 파일", "10,800개"],
                    ["JSON 라벨 파일", "10,800개"],
                    ["이미지-JSON 매칭", "10,800개 전부 성공"],
                    ["Train (학습) / Validation (검증)", "9,600개 / 1,200개"],
                    ["클래스", "건선, 아토피, 여드름, 정상, 주사, 지루"],
                ],
                columns=["항목", "내용"],
            )
        )
    with data_col2:
        st.table(
            pd.DataFrame(
                [
                    ["이미지 크기", "1024x1024 5,400개 / 512x512 5,400개"],
                    ["이미지 모드", "RGBA → RGB 변환"],
                    ["학습 이미지", "Resize, Flip, Rotation, Normalize"],
                    ["검증 이미지", "Resize, Normalize"],
                    ["학습 방식", "마스크 파일이 없어 classification 진행"],
                ],
                columns=["항목", "내용"],
            )
        )

    st.subheader("모델 구분")
    st.table(
        pd.DataFrame(
            [
                ["MobileNetV3 Small", "CNN 기반 전이학습 모델", "가볍고 빠름"],
                ["ResNet18", "CNN 기반 전이학습 모델", "현재 최고 성능"],
                ["EfficientNet-B0", "CNN 기반 전이학습 모델", "다음 성능 후보"],
                ["직접 만든 CNN", "기본 CNN baseline", "성능 비교용"],
            ],
            columns=["모델", "구분", "특징"],
        )
    )

    st.subheader("모델 성능 비교")
    display_comparison = comparison.copy()
    for col in ["accuracy", "macro_f1", "normal_recall", "jiru_recall", "jiru_f1"]:
        display_comparison[col] = display_comparison[col].map(lambda value: f"{value:.4f}")
    display_comparison = display_comparison.rename(
        columns={
            "model": "모델",
            "accuracy": "Accuracy (정확도)",
            "macro_f1": "Macro F1 (클래스 평균 F1)",
            "normal_recall": "정상 Recall (재현율)",
            "jiru_recall": "지루 Recall (재현율)",
            "jiru_f1": "지루 F1 (F1 점수)",
        }
    )
    st.table(display_comparison)

    st.plotly_chart(make_bar_chart(comparison["model"], comparison["accuracy"], "모델 정확도 비교", "Accuracy (정확도)", "#2457a7", chart_scale), use_container_width=True)
    st.caption("검증 데이터 1,200개에서 전체 예측 중 정답 비율을 비교합니다. ResNet18이 MobileNetV3 Small보다 1.58%p 높습니다.")
    st.plotly_chart(make_bar_chart(comparison["model"], comparison["jiru_recall"], "지루 Recall 개선 비교", "Recall (재현율)", "#d7654d", chart_scale), use_container_width=True)
    st.caption("실제 지루 이미지 200개 중 모델이 지루로 맞힌 비율입니다. ResNet18은 지루 클래스를 더 잘 찾아냅니다.")

    st.subheader("ResNet18 클래스별 성능")
    display_report = report.rename(
        columns={
            "Precision": "Precision (정밀도)",
            "Recall": "Recall (재현율)",
            "F1-score": "F1-score (F1 점수)",
            "Support": "Support (개수)",
        }
    )
    st.table(display_report)
    st.plotly_chart(make_bar_chart(report["클래스"], report["F1-score"], "ResNet18 클래스별 F1-score", "F1-score (F1 점수)", "#39845f", chart_scale), use_container_width=True)
    st.caption("F1-score는 precision과 recall을 함께 반영한 점수입니다. 정상, 주사, 아토피는 높고 지루는 상대적으로 개선 여지가 있습니다.")

    st.subheader("Confusion Matrix")
    cm_col1, cm_col2 = st.columns([1.1, 0.9])
    with cm_col1:
        st.plotly_chart(make_confusion_matrix_chart(cm, chart_scale), use_container_width=True)
        st.caption("대각선 값은 정답 개수입니다. 대각선 밖 숫자는 실제 클래스와 다르게 예측한 오분류입니다.")
    with cm_col2:
        st.table(cm)

    st.subheader("CPU/GPU 학습 처리 흐름")
    st.table(
        pd.DataFrame(
            [
                [1, "CPU가 이미지 파일을 디스크에서 읽음"],
                [2, "CPU가 PNG 이미지를 열고 RGBA → RGB 변환"],
                [3, "CPU가 Resize, RandomRotation, RandomHorizontalFlip 전처리"],
                [4, "CPU가 Tensor로 변환"],
                [5, "CPU가 배치를 만들어 GPU로 보냄"],
                [6, "GPU가 ResNet18 forward / loss / backward 연산"],
                [7, "GPU가 가중치 업데이트에 필요한 연산 처리"],
            ],
            columns=["단계", "처리 내용"],
        )
    )
    st.info("데이터 로딩과 전처리는 CPU가 담당하고, 모델 계산은 GPU가 담당합니다. 학습 중 CPU 사용률이 높게 나타나는 것은 정상입니다.")

    st.subheader("최종 정리")
    st.table(
        pd.DataFrame(
            [
                ["최종 후보 모델", "ResNet18"],
                ["Validation Accuracy", "90.25%"],
                ["Macro F1", "0.9023"],
                ["MobileNetV3 대비 개선", "정확도 1.58%p 향상"],
                ["지루 Recall 개선", "0.7300 → 0.8200"],
                ["주의사항", "본 결과는 학습용 AI 예측이며 실제 의학적 진단이 아닙니다."],
            ],
            columns=["구분", "내용"],
        )
    )


def render_file_page() -> None:
    st.header("파일 관리")
    try:
        removed_count, upload_dir = cleanup_expired_uploads()
    except PermissionError as exc:
        st.error(str(exc))
        st.info("폴더 권한 때문에 파일 업로드 기능을 사용할 수 없습니다. 프로젝트 폴더가 OneDrive 보호 폴더에 있으면 쓰기가 막힐 수 있습니다.")
        return

    st.warning("1달 뒤에 업로드된 파일은 다운로드가 불가능 합니다.")
    st.caption(f"업로드된 파일은 `{upload_dir}` 폴더에 보관되며, 30일이 지난 파일은 앱 접속 시 자동 파기됩니다.")
    if removed_count:
        st.info(f"보관 기간이 지난 파일 {removed_count}개를 자동 파기했습니다.")

    st.subheader("파일 업로드")
    uploaded_files = st.file_uploader(
        "공유하거나 보관할 파일을 선택하세요",
        accept_multiple_files=True,
        key="managed_uploads",
    )
    if uploaded_files:
        if st.button("선택한 파일 저장", type="primary"):
            saved_paths = []
            for uploaded_file in uploaded_files:
                saved_paths.append(save_uploaded_file(uploaded_file))
            st.success(f"{len(saved_paths)}개 파일을 저장했습니다. 저장 후 30일 동안 다운로드할 수 있습니다.")

    st.subheader("다운로드 가능한 파일")
    files = list_downloadable_files()
    if not files:
        st.info("현재 다운로드 가능한 파일이 없습니다.")
        return

    for path in files:
        modified = datetime.fromtimestamp(path.stat().st_mtime)
        expires_at = modified + timedelta(days=UPLOAD_RETENTION_DAYS)
        remaining_days = max((expires_at - datetime.now()).days, 0)
        file_col, info_col, download_col, delete_col = st.columns([1.7, 1.2, 0.85, 0.75])
        with file_col:
            st.write(path.name)
        with info_col:
            st.caption(f"만료 예정: {expires_at.strftime('%Y-%m-%d')} · 남은 기간: 약 {remaining_days}일")
        with download_col:
            st.download_button(
                "다운로드",
                data=path.read_bytes(),
                file_name=path.name,
                key=f"download_{path.name}",
            )
        with delete_col:
            if st.button("삭제", key=f"delete_{path.name}"):
                try:
                    path.unlink()
                    st.success(f"{path.name} 파일을 삭제했습니다.")
                    st.rerun()
                except OSError as exc:
                    st.error(f"파일 삭제 중 오류가 발생했습니다: {exc}")


def render_glossary_page() -> None:
    st.header("용어 정리")
    st.caption("웹앱, 모델 학습, 시각화 페이지에 나온 주요 용어를 쉬운 설명으로 정리했습니다.")

    st.subheader("AI 예측 관련 용어")
    st.table(
        pd.DataFrame(
            [
                ["AI 예측 결과", "모델이 이미지를 보고 가장 가능성이 높다고 판단한 피부 상태입니다. 실제 의학적 진단은 아닙니다."],
                ["예측 확률", "모델이 특정 클래스를 얼마나 강하게 선택했는지 나타내는 값입니다. 100%에 가까울수록 모델이 더 확신한 것입니다."],
                ["TOP 3 예측 후보", "모델이 가장 가능성이 높다고 본 1~3순위 피부 상태입니다."],
                ["신뢰도", "예측 확률을 낮음, 중간, 높음으로 나누어 보여주는 안내입니다."],
                ["클래스", "모델이 구분할 수 있는 정답 종류입니다. 이 프로젝트에서는 건선, 아토피, 여드름, 정상, 주사, 지루 6개입니다."],
                ["Softmax", "모델 출력값을 각 클래스의 확률처럼 해석할 수 있게 바꾸는 계산입니다."],
            ],
            columns=["용어", "설명"],
        )
    )

    st.subheader("모델 및 학습 용어")
    st.table(
        pd.DataFrame(
            [
                ["ResNet18", "이미지 분류에 많이 쓰이는 CNN 기반 딥러닝 모델입니다. 이 프로젝트의 현재 최종 후보 모델입니다."],
                ["MobileNetV3 Small", "가볍고 빠른 CNN 기반 모델입니다. 성능 비교용 1차 모델로 사용했습니다."],
                ["CNN", "이미지의 선, 색, 질감, 형태 같은 특징을 단계적으로 찾아내는 딥러닝 구조입니다."],
                ["전이학습", "이미지 특징을 이미 배운 모델 구조를 가져와 현재 데이터에 맞게 다시 학습하는 방식입니다."],
                ["Epoch", "학습 데이터 전체를 모델이 한 번 학습한 횟수입니다."],
                ["Batch size", "한 번에 묶어서 모델에 넣는 이미지 개수입니다. 이 프로젝트에서는 16입니다."],
                ["Early Stopping", "검증 성능이 더 좋아지지 않으면 학습을 일찍 멈춰 과적합을 줄이는 방법입니다."],
                ["Validation", "학습에 직접 쓰지 않고 모델 성능 확인에 사용하는 검증 데이터입니다."],
            ],
            columns=["용어", "설명"],
        )
    )

    st.subheader("Train과 Validation 관계")
    st.table(
        pd.DataFrame(
            [
                ["Train (학습 데이터)", "모델이 정답을 보면서 패턴을 배우는 데이터입니다. 이 프로젝트에서는 9,600개 이미지를 사용했습니다."],
                ["Validation (검증 데이터)", "학습에 직접 쓰지 않고, 학습된 모델이 처음 보는 데이터에서도 잘 맞히는지 확인하는 데이터입니다. 이 프로젝트에서는 1,200개 이미지를 사용했습니다."],
                ["둘의 관계", "Train 성능은 모델이 배운 정도를 보여주고, Validation 성능은 실제 새 이미지에 대한 일반화 능력을 보여줍니다."],
                ["좋은 학습 흐름", "Train 성능과 Validation 성능이 함께 좋아지고, 두 값의 차이가 너무 크지 않은 상태입니다."],
                ["과적합", "Train 성능은 계속 좋아지는데 Validation 성능이 떨어지거나 멈추면, 모델이 학습 데이터만 외우는 상태일 수 있습니다."],
                ["과소적합", "Train 성능과 Validation 성능이 둘 다 낮으면, 모델이 데이터의 특징을 충분히 배우지 못한 상태일 수 있습니다."],
                ["주의할 그래프 흐름", "Train loss는 낮아지는데 Validation loss가 올라가면 과적합 신호입니다. Validation accuracy가 낮거나 흔들리면 모델 개선이 필요합니다."],
                ["Early Stopping의 역할", "Validation loss가 더 이상 좋아지지 않을 때 학습을 멈춰 과적합을 줄이는 장치입니다."],
            ],
            columns=["용어", "설명"],
        )
    )

    st.subheader("평가 지표 용어")
    st.table(
        pd.DataFrame(
            [
                ["Accuracy", "전체 이미지 중 모델이 정답을 맞힌 비율입니다."],
                ["Precision", "모델이 어떤 클래스로 예측한 것들 중 실제로 맞은 비율입니다."],
                ["Recall", "실제 어떤 클래스인 이미지들 중 모델이 그 클래스로 찾아낸 비율입니다."],
                ["F1-score", "Precision과 Recall을 함께 고려한 균형 점수입니다."],
                ["Macro F1", "각 클래스의 F1-score를 같은 비중으로 평균낸 값입니다."],
                ["Support", "평가에 사용된 각 클래스의 실제 이미지 개수입니다."],
                ["Confusion Matrix", "실제 클래스와 예측 클래스를 표로 비교해 어떤 오분류가 있었는지 보여주는 표입니다."],
            ],
            columns=["용어", "설명"],
        )
    )

    st.subheader("전처리 및 하드웨어 용어")
    st.table(
        pd.DataFrame(
            [
                ["RGBA → RGB", "이미지의 투명도 채널을 제거하고 일반적인 3채널 컬러 이미지로 바꾸는 과정입니다."],
                ["Resize", "모델 입력 크기에 맞게 이미지를 224x224로 바꾸는 과정입니다."],
                ["RandomHorizontalFlip", "학습 이미지를 좌우 반전해 데이터 다양성을 늘리는 방법입니다."],
                ["RandomRotation", "이미지를 조금 회전시켜 다양한 촬영 조건에 적응하게 하는 방법입니다."],
                ["Normalize", "이미지 픽셀 값을 모델이 학습하기 좋은 범위로 맞추는 과정입니다."],
                ["CPU", "이미지 파일 읽기, 변환, 전처리, 배치 준비를 주로 담당합니다."],
                ["GPU", "ResNet18의 forward, loss, backward 같은 딥러닝 계산을 빠르게 처리합니다."],
            ],
            columns=["용어", "설명"],
        )
    )


def main() -> None:
    ensure_state()
    render_header()

    if st.session_state.page == "visualization":
        render_visualization_page()
    elif st.session_state.page == "glossary":
        render_glossary_page()
    elif st.session_state.page == "files":
        render_file_page()
    else:
        render_camera_page()


if __name__ == "__main__":
    main()
