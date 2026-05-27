# Skin Disease AI Webapp

Streamlit 기반 안면부 피부질환 이미지 분류 웹앱입니다.

학습된 ResNet18 모델을 사용해 피부 이미지를 6개 클래스로 예측합니다.

- 건선
- 아토피
- 여드름
- 정상
- 주사
- 지루

## 주요 기능

- 카메라 촬영 기반 AI 예측
- 예측 확률 및 TOP 3 후보 표시
- 시각화 페이지에서 모델 성능 확인
- 용어 정리 페이지 제공
- 파일 업로드/다운로드 관리
- 업로드 파일 30일 후 자동 파기

## 주의사항

본 시스템은 학습용 AI 프로젝트이며 실제 의학적 진단을 대체하지 않습니다.
피부질환이 의심될 경우 반드시 전문의와 상담하세요.

파일 관리 페이지에서 업로드한 파일은 30일 후 다운로드할 수 없습니다.

## 실행 방법

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 배포 파일 구성

```text
app.py
best_resnet18_skin_disease.pth
classification_report_resnet18.txt
confusion_matrix_resnet18.csv
model_comparison.csv
requirements.txt
runtime.txt
.streamlit/config.toml
```

## 배포 메모

원본 데이터셋, 가상환경, 업로드 파일, 학습용 노트북은 저장소에 포함하지 않습니다.

Streamlit Community Cloud로 배포할 경우:

1. GitHub 저장소를 선택합니다.
2. Branch는 `main`을 선택합니다.
3. Main file path는 `app.py`로 설정합니다.
4. Deploy를 실행합니다.
