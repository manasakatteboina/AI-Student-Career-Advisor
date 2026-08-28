
import os
import streamlit as st

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain.tools import tool
from langchain.agents import create_agent


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Student Career Advisor",
    page_icon="🎓"
)

st.title("🎓 AI Student Career Advisor")
st.write(
    "Tell me your skills and interests, and I will suggest "
    "suitable AI career paths."
)


# ============================================================
# API KEY
# ============================================================

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY is not configured.")
    st.stop()


# ============================================================
# CAREER DATA
# ============================================================

career_data = [
    {
        "career": "Machine Learning Engineer",
        "skills": "Python, Machine Learning, Deep Learning, Scikit-learn, PyTorch, TensorFlow, SQL",
        "description": "Build, train, evaluate, and deploy machine learning models.",
        "roadmap": "Python → Mathematics → Machine Learning → Deep Learning → Projects → Deployment"
    },
    {
        "career": "Data Scientist",
        "skills": "Python, SQL, Statistics, Pandas, NumPy, Data Visualization, Machine Learning",
        "description": "Analyze data and build predictive models to solve business problems.",
        "roadmap": "Python → Statistics → SQL → Data Analysis → Machine Learning → Projects"
    },
    {
        "career": "MLOps Engineer",
        "skills": "Python, Docker, Kubernetes, Git, Cloud, CI/CD, MLflow",
        "description": "Deploy, monitor, and maintain machine learning systems in production.",
        "roadmap": "Python → Linux → Git → Docker → Cloud → Kubernetes → ML Deployment"
    },
    {
        "career": "Generative AI Engineer",
        "skills": "Python, LLMs, RAG, LangChain, LangGraph, Vector Databases, Prompt Engineering",
        "description": "Build applications using large language models and generative AI.",
        "roadmap": "Python → LLMs → Prompt Engineering → Embeddings → RAG → Agents → Deployment"
    },
    {
        "career": "AI Researcher",
        "skills": "Python, Mathematics, Linear Algebra, Probability, Deep Learning, Research",
        "description": "Develop new AI and machine learning algorithms and techniques.",
        "roadmap": "Mathematics → Machine Learning → Deep Learning → Research Papers → Research Projects"
    }
]


# ============================================================
# CREATE DOCUMENTS
# ============================================================

documents = []

for item in career_data:

    text = f"""
Career: {item['career']}

Skills:
{item['skills']}

Description:
{item['description']}

Roadmap:
{item['roadmap']}
"""

    documents.append(
        Document(
            page_content=text,
            metadata={"career": item["career"]}
        )
    )


# ============================================================
# EMBEDDINGS
# ============================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)


# ============================================================
# VECTOR DATABASE
# ============================================================

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="career_advisor_app"
)


# ============================================================
# GEMMA MODEL
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)


# ============================================================
# RAG TOOL
# ============================================================

@tool
def search_careers(query: str) -> str:
    """
    Search the career knowledge base for relevant
    career information.
    """

    results = vector_store.similarity_search(
        query,
        k=3
    )

    if not results:
        return "No relevant career information found."

    return "\n\n".join(
        doc.page_content
        for doc in results
    )


# ============================================================
# AGENT
# ============================================================

system_prompt = """
You are an AI Student Career Advisor.

Help BTech students choose suitable AI and technology
careers.

You have access to a career knowledge base through
the search_careers tool.

IMPORTANT:

- Always use search_careers for career questions.
- Base your answer on retrieved career information.
- Do not invent career information.
- Compare the student's current skills with required skills.
- Identify missing skills.
- Suggest what to learn first.
- Give a simple learning roadmap.
- Keep answers clear and practical.
"""

career_agent = create_agent(
    llm,
    [search_careers],
    system_prompt=system_prompt
)


# ============================================================
# CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ============================================================
# USER INPUT
# ============================================================

user_query = st.chat_input(
    "Example: I know Python and SQL. Which AI career is best for me?"
)


if user_query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)


    with st.chat_message("assistant"):

        with st.spinner("Analyzing your career..."):

            try:

                response = career_agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": user_query
                            }
                        ]
                    }
                )

                answer = response["messages"][-1].content

                if isinstance(answer, list):

                    text_parts = []

                    for item in answer:

                        if isinstance(item, dict):

                            if item.get("type") == "text":
                                text_parts.append(
                                    item.get("text", "")
                                )

                        elif isinstance(item, str):

                            text_parts.append(item)

                    answer = "\n".join(text_parts)

                st.markdown(answer)

            except Exception as e:

                answer = f"Sorry, an error occurred: {str(e)}"

                st.error(answer)


    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
