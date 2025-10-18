from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt 

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

st.header('Research Tool')

# Selectbox for research paper names
paper_options = [
    "Attention Is All You Need",
    "BERT: Pre-training of Deep Bidirectional Transformers",
    "Generative Adversarial Networks",
    "Deep Residual Learning (ResNet)",
    "AlphaGo Zero",
    "GPT-3: Language Models are Few-Shot Learners"
]
selected_paper = st.selectbox("Select a Paper", paper_options)

# Selectbox for style
style_options = [
    "Beginner Friendly",
    "Technical",
    "Code Oriented",
    "Mathematical"
]
selected_style = st.selectbox("Select a Style", style_options)

# Selectbox for length
length_options = [
    "Short (1-2 para)",
    "Medium (3-5 para)",
    "Long (detailed)"
]
selected_length = st.selectbox("Select a Length", length_options)

st.write("Paper:", selected_paper)
st.write("Style:", selected_style)
st.write("Length:", selected_length)


template=load_prompt('template.json')
prompt_text = template.invoke({
    'selected_paper': selected_paper,
    'selected_style': selected_style,
    'selected_length': selected_length
})

if st.button("Summarize"):
    st.write(model.invoke(prompt_text).content)