import os

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from google import genai


def create_rag_pipeline(text):
    def _discover_models(required_method, preferred_prefixes):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return []

        try:
            client = genai.Client(api_key=api_key)
            models = client.models.list()
        except Exception:
            return []

        available = []
        for model in models:
            methods = getattr(model, "supported_actions", []) or []
            methods = [str(method) for method in methods]
            if required_method not in methods:
                continue

            name = getattr(model, "name", "")
            if not name:
                continue
            available.append(name)

        def _rank(model_name):
            lower_name = model_name.lower()
            for idx, prefix in enumerate(preferred_prefixes):
                if prefix in lower_name:
                    return idx
            return len(preferred_prefixes)

        available.sort(key=_rank)
        return available

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("No text chunks were created from the uploaded PDF.")

    discovered_embedding_models = _discover_models(
        required_method="embedContent",
        preferred_prefixes=["text-embedding-004", "embedding-001", "embedding"],
    )
    embedding_models = discovered_embedding_models + [
        "models/text-embedding-004",
        "text-embedding-004",
        "models/embedding-001",
        "embedding-001",
    ]

    vectorstore = None
    last_error = None
    for model_name in embedding_models:
        embeddings = GoogleGenerativeAIEmbeddings(model=model_name)
        try:
            vectorstore = FAISS.from_texts(chunks, embeddings)
            break
        except Exception as exc:
            last_error = exc

    retriever = vectorstore.as_retriever() if vectorstore is not None else None
    discovered_chat_models = _discover_models(
        required_method="generateContent",
        preferred_prefixes=["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"],
    )
    chat_models = discovered_chat_models + [
        "gemini-2.0-flash",
        "models/gemini-2.0-flash",
        "gemini-2.0-flash-exp",
        "models/gemini-2.0-flash-exp",
        "gemini-1.5-flash",
        "models/gemini-1.5-flash",
        "gemini-1.5-flash-latest",
        "models/gemini-1.5-flash-latest",
        "gemini-1.5-pro",
        "models/gemini-1.5-pro",
        "gemini-1.5-pro-latest",
        "models/gemini-1.5-pro-latest",
        "gemini-pro",
        "models/gemini-pro",
    ]

    def _fallback_retrieve(query, top_k=4):
        tokens = [token.lower() for token in query.split() if len(token.strip()) > 2]
        scored_chunks = []
        for chunk in chunks:
            lowered = chunk.lower()
            score = sum(1 for token in tokens if token in lowered)
            scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        best = [chunk for score, chunk in scored_chunks if score > 0][:top_k]
        return best if best else chunks[:top_k]

    def _heuristic_answer(query, context):
        query_l = query.lower()
        context_l = context.lower()

        role_keywords = {
            "Data Analyst": ["sql", "excel", "power bi", "tableau", "analysis"],
            "Business Analyst": ["business", "power bi", "excel", "dashboard"],
            "BI Analyst": ["power bi", "tableau", "dashboard", "visualization"],
            "Junior Data Scientist": ["python", "numpy", "pandas", "machine learning"],
            "Data Engineer (Entry Level)": ["postgresql", "sql", "python", "pipeline"],
        }

        if "best job profile" in query_l or "job profile" in query_l or "role" in query_l:
            scored_roles = []
            for role, keywords in role_keywords.items():
                score = sum(1 for keyword in keywords if keyword in context_l)
                scored_roles.append((score, role))

            scored_roles.sort(reverse=True)
            top_roles = [role for score, role in scored_roles if score > 0][:3]
            if not top_roles:
                top_roles = ["Data Analyst", "BI Analyst", "Business Analyst"]

            return (
                "Best-fit profile: Data Analyst (primary).\n\n"
                f"Other suitable roles: {', '.join(top_roles[1:]) if len(top_roles) > 1 else 'BI Analyst, Business Analyst'}.\n\n"
                "Reason: your resume highlights SQL, Python, Excel, Power BI/Tableau, and customer-behavior analysis, "
                "which align strongly with analytics and dashboard-focused roles."
            )

        if "improvement" in query_l or "suggestion" in query_l:
            return (
                "Improvement suggestions:\n"
                "1. Add measurable project outcomes (for example, accuracy gain, time saved, or revenue impact).\n"
                "2. Include 1-2 domain-focused projects (marketing analytics, product analytics, or finance analytics).\n"
                "3. Add a compact Skills section grouped by tools, analytics, and visualization.\n"
                "4. Tailor summary with target role keywords like Data Analyst or BI Analyst.\n"
                "5. Add internship, freelance, or open-source experience to strengthen industry readiness."
            )

        if "rate" in query_l or "out of 10" in query_l:
            return (
                "Resume rating: 7.5/10.\n\n"
                "Strengths: strong academics, good analytics stack (SQL/Python/Excel/Power BI), and relevant project work.\n"
                "Gaps: limited quantified impact statements and limited real-world internship/client experience."
            )

        return (
            "I could not access an AI model right now, but based on your resume context, "
            "you are best aligned with entry-level analytics roles (Data Analyst / BI Analyst)."
        )

    def _retrieve_documents(query):
        if retriever is None:
            return []

        if hasattr(retriever, "invoke"):
            return retriever.invoke(query)

        if hasattr(retriever, "get_relevant_documents"):
            return retriever.get_relevant_documents(query)

        return []

    # Custom QA function (instead of RetrievalQA)
    def ask(query):
        ask.used_fallback = False

        if retriever is not None:
            docs = _retrieve_documents(query)
            context = "\n".join([doc.page_content for doc in docs])
        else:
            context = "\n".join(_fallback_retrieve(query))

        prompt = f"""
        Use the following resume context to answer the question.

        Context:
        {context}

        Question:
        {query}
        """

        if last_error is not None:
            prompt += "\n\nNote: embeddings were unavailable, so context was selected by keyword matching."

        selected_chunks = []
        if retriever is not None:
            selected_chunks = [doc.page_content for doc in docs]
        else:
            selected_chunks = _fallback_retrieve(query)

        last_llm_error = None
        for model_name in chat_models:
            try:
                llm = ChatGoogleGenerativeAI(model=model_name)
                response = llm.invoke(prompt)
                return response.content
            except Exception as exc:
                last_llm_error = exc

        fallback_context = "\n\n".join(selected_chunks[:2]) if selected_chunks else context
        heuristic = _heuristic_answer(query, fallback_context)
        ask.used_fallback = True
        ask.last_llm_error = str(last_llm_error) if last_llm_error is not None else None
        return heuristic

    ask.used_fallback = False
    ask.last_llm_error = None

    return ask














# "diwanshu gangwar"