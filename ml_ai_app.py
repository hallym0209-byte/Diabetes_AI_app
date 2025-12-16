
import streamlit as st
import numpy as np
import joblib
import pandas as pd

st.set_page_config(
    page_title="Dr. AI- 당뇨병 예측",
    page_icon="🩺",
    layout="wide"
)

st.title("Dr. AI 당뇨병 조기 진단 솔루션")
st.markdown("""
### 환자의 임상 데이터를 입력해주세요.
인공지능 Random Forest 모델이 당뇨병 발병 위험을 예측해 드립니다.
---
""")

with st.sidebar:
    st.header("환자 기본 정보")
    name= st.text_input("환자이름", value="홍길동")
    age= st.number_input("나이(Age)", min_value= 0, max_value= 120, value= 30)

    st.markdown("---")
    st.write("Developed by Researcher Lee")

    col1, col2 = st.columns(2)

with col1:
    st.subheader("혈액 검사 수치")
    glucose= st.number_input("혈당(glucose)", min_value=0, value=100)
    bp= st.number_input("혈압(Blood Pressure)", min_value=0, value=70)
    insulin= st.number_input("인슐린 수치(Insulin)", min_value=0, value=0)
    dpf= st.number_input("당뇨 가족력 가중치 (DPF)", min_value=0, value=0)

with col2:
    st.subheader("신체 계측 정보")
    pregnancies= st.number_input("임신 횟수(pregnancies)", min_value=0, value=0)
    skin= st.number_input("피부 두깨 (skin thickness)", min_value=0, value=20)
    bmi= st.number_input("체질량지수(BMI)", min_value=0.0, value=25.0, step=0.1)

st.markdown("---")

if st.button("진단 실행(Run Diagnosis)", type="primary"):
    input_data= [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]]

    model= joblib.load('doctor_ai_final.pkl')

    prediction= model.predict(input_data)
    prob= model.predict_proba(input_data)[:,1]
    risk_score= prob[0]*100

    st.markdown("진단 결과(Diagnosis Result)")

    if prediction[0]==1:
        st.error(f"붕석결과: 당뇨병 위험군(High risk)으로 예측됩니다.")
        st.write(f"당뇨 발병 확률: {risk_score:.1f}%")
        st.warning("제안: 현재상태를 유지하시도;, 주기적인 운동과 식단 관리를 권장합니다.")

    else:
        st.success(f"분석결과: 정상(low rosk)으로 예측됩니다.")
        st.write(f"당뇨 발병 확률: {risk_score:.1f}%")
        st.info("관리: 현재상태를 유지하시되, 주기적인 운동과 식단 관리를 권장합니다.")

    with st.expander("상세 분석 데이터 보기"):
        st.write("AI가 분석한 환자의 입력 데이터:")
        feature_names = ['임신', '혈당', '혈압', '피부두께', '인슐린', 'BMI', '가족력', '나이']        
        input_df = pd.DataFrame(input_data, columns=feature_names)
        st.write(input_df)