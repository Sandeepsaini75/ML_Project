import streamlit as st
import joblib
import re
import pandas as pd
import numpy as np

def mycleaning(doc):
    return re.sub("[^a-zA-Z ]","",doc).lower()
    
model=joblib.load("sentiment_model.pkl")

st.set_page_config(layout='wide')

st.markdown("""
    <style>
    .main-title {
        font-size: 50px;
        font-weight: bold;
        text-align: center;
        color: white;
        padding: 20px;
        border-radius: 12px;
        background: linear-gradient(90deg, #ff7e5f, #feb47b);
        box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🍽️ Food Sentiment Analysis</div>', unsafe_allow_html=True)

st.sidebar.image("food_image1.avif")

st.sidebar.title("About project")
st.sidebar.write("Prediction of Sentiment Neg or Pos for a food review")

st.sidebar.write("Contect us 📞")
st.sidebar.write("7583929838")

st.sidebar.write("ℹ️ About us")
st.sidebar.write("I am a student of AI Engineers at AKTU")

st.write("\n")
st.write("### Enter Review")
sample=st.text_input("")
if st.button("Predict"):
    pred=model.predict([sample])
    prob=model.predict_proba([sample])
    if pred[0]==0:
        st.write('Neg 👎')
        st.write(f"Confidence Score : {prob[0][0]:.2f}")
    else:
        st.write('Pos 👍')
        st.write(f"Confidence Score : {prob[0][1]:.2f}")
        st.balloons()

st.write("### Bulk Prediction")
file=st.file_uploader("Select file", type=["csv","txt"])
if file:
    df=pd.read_csv(file,names=["Review"])
    placeholder=st.empty()
    placeholder.dataframe(df)
    if st.button("Predict",key="b2"):
        corpus=df.Review
        pred=model.predict(corpus)
        prob=np.max(model.predict_proba(corpus),axis=1)
        df['Sentiment']=pred
        df['Confidance']=prob
        df['Sentiment']=df['Sentiment'].map({0:'Neg 👎',1:'Pos 👍'})
        placeholder.dataframe(df)