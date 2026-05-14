import streamlit as st
import requests

st.title("🤖 AI面试问答系统")
question = st.text_input("请输入你的面试问题：")
if st.button("提问") and question:
    response = requests.post("http://localhost:8000/ask", json={"question": question})
    data = response.json()
    st.markdown("### 🧠 回答")
    st.write(data['answer'])
    with st.expander("📚 参考题目"):
        for src in data['sources']:
            st.write(src)