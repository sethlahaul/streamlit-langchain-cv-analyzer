import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(page_title="CV Analyzer Lite", page_icon="📝", layout="wide")

# Custom CSS for a clean, modern look
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #ffffff; }
    .main-header { font-size: 2.5rem; font-weight: 700; background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .card { background: #1e293b; padding: 20px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    if "cv_text" not in st.session_state: st.session_state.cv_text = ""
    if "chat_history" not in st.session_state: st.session_state.chat_history = []
    if "analysis" not in st.session_state: st.session_state.analysis = ""

def extract_text(uploaded_files):
    combined_text = ""
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        try:
            loader = PyPDFLoader(tmp_path) if uploaded_file.name.endswith(".pdf") else Docx2txtLoader(tmp_path)
            docs = loader.load()
            combined_text += f"\n--- Start of {uploaded_file.name} ---\n"
            combined_text += "\n".join([doc.page_content for doc in docs])
            combined_text += f"\n--- End of {uploaded_file.name} ---\n"
        finally:
            os.remove(tmp_path)
    return combined_text

def main():
    initialize_session_state()
    
    st.markdown('<h1 class="main-header">CV Intelligence Lite</h1>', unsafe_allow_html=True)
    st.caption("Simplified CV analysis powered by Gemini")

    with st.sidebar:
        st.title("Settings")
        api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
        if api_key: os.environ["GOOGLE_API_KEY"] = api_key
        st.divider()
        st.info("No complicated vector stores. Just upload and chat.")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📁 Upload & Analyze")
        files = st.file_uploader("Upload CVs (PDF/DOCX)", type=["pdf", "docx"], accept_multiple_files=True)
        job_desc = st.text_area("Job Description", height=150, placeholder="Paste job requirements here...")
        
        if st.button("🚀 Process CVs") and files:
            if not os.getenv("GOOGLE_API_KEY"):
                st.error("Please provide an API key in the sidebar.")
                return
            
            with st.spinner("Extracting text and analyzing..."):
                st.session_state.cv_text = extract_text(files)
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                
                prompt = f"""
                Analyze these CVs against the following Job Description:
                
                JOB DESCRIPTION:
                {job_desc}
                
                CV DATA:
                {st.session_state.cv_text}
                
                Provide a brief summary for each candidate, their match score (0-100), and a final recommendation.
                """
                response = llm.invoke(prompt)
                st.session_state.analysis = response.content

        if st.session_state.analysis:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### Match Analysis")
            st.markdown(st.session_state.analysis)
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.subheader("💬 Chat with CVs")
        if st.session_state.cv_text:
            chat_box = st.container(height=500)
            for msg in st.session_state.chat_history:
                with chat_box.chat_message(msg["role"]): st.markdown(msg["content"])

            if prompt := st.chat_input("Ask about the candidates..."):
                with chat_box.chat_message("user"): st.markdown(prompt)
                st.session_state.chat_history.append({"role": "user", "content": prompt})

                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
                
                messages = [
                    SystemMessage(content=f"You are an HR assistant. Use the following CV data as context:\n{st.session_state.cv_text}"),
                ]
                # Keep history manageable
                for msg in st.session_state.chat_history[-6:]:
                    if msg["role"] == "user": messages.append(HumanMessage(content=msg["content"]))
                    else: messages.append(AIMessage(content=msg["content"]))

                with st.spinner("Thinking..."):
                    response = llm.invoke(messages)
                    st.session_state.chat_history.append({"role": "assistant", "content": response.content})
                    with chat_box.chat_message("assistant"): st.markdown(response.content)
        else:
            st.info("Upload CVs to start chatting.")

if __name__ == "__main__":
    main()
