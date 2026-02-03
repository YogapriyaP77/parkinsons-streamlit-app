import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("parkinsons_model.sav", "rb"))

st.title("Parkinson's Disease Prediction App")
st.write("Enter the voice measurement values below:")

# Input fields (13 features)
fo = st.number_input("MDVP:Fo(Hz)")
fhi = st.number_input("MDVP:Fhi(Hz)")
flo = st.number_input("MDVP:Flo(Hz)")
jitter = st.number_input("MDVP:Jitter(%)")
jitter_abs = st.number_input("MDVP:Jitter(Abs)")
rap = st.number_input("MDVP:RAP")
ppq = st.number_input("MDVP:PPQ")
ddp = st.number_input("Jitter:DDP")
shimmer = st.number_input("MDVP:Shimmer")
shimmer_db = st.number_input("MDVP:Shimmer(dB)")
apq3 = st.number_input("Shimmer:APQ3")
apq5 = st.number_input("Shimmer:APQ5")
apq = st.number_input("MDVP:APQ")

# Prediction
if st.button("Predict"):
    input_data = np.array([
        fo, fhi, flo, jitter, jitter_abs, rap, ppq, ddp,
        shimmer, shimmer_db, apq3, apq5, apq
    ]).reshape(1, -1)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ The person HAS Parkinson’s Disease")
    else:
        st.success("✅ The person does NOT have Parkinson’s Disease")

