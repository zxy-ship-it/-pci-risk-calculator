import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==========================================
# 1. 页面配置
# ==========================================
st.set_page_config(page_title="HF Risk Calculator", layout="centered")

st.title("❤️ Heart Failure (HF) Risk Prediction")
st.markdown("""
**Based on Random Forest Model**
This tool predicts the risk of Heart Failure in PCI patients using clinical parameters.
*(For Research Use Only)*
""")

# ==========================================
# 2. 加载模型
# ==========================================
@st.cache_resource
def load_model():
    try:
        # 加载刚才保存的文件
        model = joblib.load('rf_model.pkl')
        return model
    except FileNotFoundError:
        st.error("⚠️ 错误：找不到 'rf_model.pkl' 文件。请确保它和 app.py 在同一目录下。")
        return None

model = load_model()

# ==========================================
# 3. 用户输入表单 (12 个特征)
# ==========================================
st.sidebar.header("Input Patient Data")

# 使用表单让界面更紧凑
with st.form("patient_data_form"):
    st.subheader("Clinical Characteristics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 1. Age
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=65)
        # 2. Number_of_criminal_vessel
        criminal_vessel = st.selectbox("Number of criminal vessel", options=[1, 2, 3, 4], index=0)
        # 3. Heart_rate
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=75)
        # 4. AST/ALT
        ast_alt = st.number_input("AST/ALT Ratio", min_value=0.0, value=1.0, format="%.2f")
        # 5. DBIL
        dbil = st.number_input("DBIL (μmol/L)", min_value=0.0, value=10.0, format="%.1f")
        # 6. CysC
        cysc = st.number_input("CysC (mg/L)", min_value=0.0, value=0.9, format="%.2f")

    with col2:
        # 7. LDH
        ldh = st.number_input("LDH (U/L)", min_value=0.0, value=180.0)
        # 8. MONO#
        mono = st.number_input("MONO# (10^9/L)", min_value=0.0, value=0.5, format="%.2f")
        # 9. PLT
        plt_val = st.number_input("PLT (10^9/L)", min_value=0.0, value=200.0)
        # 10. MPV
        mpv = st.number_input("MPV (fL)", min_value=0.0, value=10.0, format="%.1f")
        # 11. MYO
        myo = st.number_input("MYO (ng/mL)", min_value=0.0, value=50.0)
        # 12. Triple_vessel_lesion (0 or 1)
        triple_vessel_input = st.selectbox("Triple Vessel Lesion", options=["No", "Yes"])
        triple_vessel = 1 if triple_vessel_input == "Yes" else 0

    # 提交按钮
    submitted = st.form_submit_button("🚀 Predict Risk")

# ==========================================
# 4. 预测逻辑
# ==========================================
if submitted:
    if model is not None:
        # 构造输入 DataFrame，列名必须与训练时完全一致
        features = [
            'Age', 'Number_of_criminal_vessel', 'Heart_rate', 'AST/ALT', 
            'DBIL', 'CysC', 'LDH', 'MONO#', 'PLT', 'MPV', 'MYO', 'Triple_vessel_lesion'
        ]
        
        input_data = pd.DataFrame([[
            age, criminal_vessel, heart_rate, ast_alt, 
            dbil, cysc, ldh, mono, plt_val, mpv, myo, triple_vessel
        ]], columns=features)
        
        try:
            # 获取预测概率 (Class 1: HF)
            prob = model.predict_proba(input_data)[0][1]
            prob_percentage = prob * 100
            
            st.markdown("---")
            st.subheader("Prediction Results")
            
            # 动态颜色进度条
            if prob > 0.5:
                color = "red"
                risk_level = "HIGH RISK"
            else:
                color = "green"
                risk_level = "LOW RISK"

            st.markdown(f"### Probability of Heart Failure: <span style='color:{color}'>{prob_percentage:.2f}%</span>", unsafe_allow_html=True)
            st.progress(int(prob_percentage))
            st.caption(f"Risk Classification: **{risk_level}** (Threshold: 50%)")

            # 调试信息 (点击展开查看原始数据)
            with st.expander("View Input Parameters"):
                st.dataframe(input_data)

        except Exception as e:
            st.error(f"Prediction Error: {e}")
    else:
        st.error("Model not loaded.")