import streamlit as st
import pandas as pd
import numpy as np
import joblib

saved = joblib.load("loan_model.joblib")
model, threshold = saved["model"], saved["threshold"]

st.title("Loan Default Risk Predictor")

income = st.number_input("Annual income", min_value=1.0, value=150000.0)
credit = st.number_input("Loan amount", min_value=1.0, value=500000.0)
annuity = st.number_input("Loan annuity (repayment amount)", min_value=1.0, value=25000.0)
goods = st.number_input("Price of goods", min_value=1.0, value=450000.0)
age = st.slider("Age", 18, 70, 35)
not_emp = st.checkbox("Pensioner or not employed")
years = np.nan if not_emp else st.slider("Years in current job", 0, 50, 5)
children = st.number_input("Number of children", 0, 20, 0)

gender = st.selectbox("Gender", ["F", "M"],
                      format_func={"F": "Female", "M": "Male"}.get)
car = st.selectbox("Owns a car?", ["N", "Y"],
                   format_func={"N": "No", "Y": "Yes"}.get)
contract = st.selectbox("Loan type", ["Cash loans", "Revolving loans"])
education = st.selectbox("Education", ["Secondary / secondary special", "Higher education",
                                       "Incomplete higher", "Lower secondary", "Academic degree"])
income_type = st.selectbox("Income type", ["Working", "Commercial associate", "Pensioner",
                                           "State servant", "Unemployed", "Student",
                                           "Businessman", "Maternity leave"])

ext1 = st.slider("External score 1", 0.0, 1.0, 0.5)
ext2 = st.slider("External score 2", 0.0, 1.0, 0.5)
ext3 = st.slider("External score 3", 0.0, 1.0, 0.5)

if st.button("Predict"):
    row = pd.DataFrame([{
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": goods,
        "CNT_CHILDREN": children, "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
        "CODE_GENDER": gender, "FLAG_OWN_CAR": car,
        "NAME_CONTRACT_TYPE": contract, "NAME_EDUCATION_TYPE": education,
        "NAME_INCOME_TYPE": income_type, "NOT_EMPLOYED": int(not_emp),
        "Age_year": age, "Employed_year": years,
        "CREDIT_INCOME": credit / income, "ANNUITY_INCOME": annuity / income,
        "CREDIT_TERM": credit / annuity, "GOODS_CREDIT": goods / credit,
    }])

    score = model.predict_proba(row)[0, 1]
    st.metric("Risk score (0 to 1)", f"{score:.2f}")
    if score >= threshold:
        st.error("High risk")
    else:
        st.success("Low risk")
