from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

def load_and_split(file):
    loader = TextLoader(file)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
    return text_splitter.split_documents(loader.load())

LN_docs = load_and_split('LN.txt')
MN_docs = load_and_split('MN.txt')
RN_docs = load_and_split('R2N.txt')
TN_docs = load_and_split('PN.txt')

dbs = {
    "Lifestyle": LN_docs,
    "Medical History": MN_docs,
    "Residence": RN_docs,
    "Test Parameters": TN_docs,
}

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_dbs = {domain: FAISS.from_documents(docs, embeddings) for domain, docs in dbs.items()}

bm25_models = {}
for domain, docs in dbs.items():
    corpus = [doc.page_content for doc in docs]
    tokenized_corpus = [doc.split(" ") for doc in corpus]
    bm25_models[domain] = BM25Okapi(tokenized_corpus)
from langchain.prompts import PromptTemplate

prompts = {
    "Lifestyle": PromptTemplate(
        template="""
Analyze the impact of lifestyle factors such as exercise, diet, BMI, medication use, stress levels, sleep, obesity, alcohol consumption, and smoking on heart health. Provide a detailed explanation based on the given context.

Context:
{context}

Question:
{query}

Answer:
""",
        input_variables=["context", "query"],
    ),
    "Medical History": PromptTemplate(
        template="""
Evaluate how medical history influences heart health, considering factors like diabetes, previous heart conditions, family history, age, and sex. Use the provided context for a comprehensive explanation.

Context:
{context}

Question:
{query}

Answer:
""",
        input_variables=["context", "query"],
    ),
    "Residence": PromptTemplate(
        template="""
Explain how geographical and environmental factors, such as country, continent, and hemisphere, impact heart health. Consider influences like climate, pollution, and living conditions in your analysis.

Context:
{context}

Question:
{query}

Answer:
""",
        input_variables=["context", "query"],
    ),
    "Test Parameters": PromptTemplate(
        template="""
Interpret how clinical test parameters, including blood pressure, cholesterol, heart rate, and triglycerides, contribute to heart health risks. Use the given context to support your response.

Context:
{context}

Question:
{query}

Answer:
""",
        input_variables=["context", "query"],
    ),
}


def hybrid_retriever(query, domain):
    k = 5
    vector_db = vector_dbs[domain]
    bm25 = bm25_models[domain]
    
    dense_results = vector_db.similarity_search_with_score(query, k)
    bm25_scores = bm25.get_scores(query.split(" "))
    
    combined_scores = {}
    for i, (doc, dense_score) in enumerate(dense_results):
        bm25_score = bm25_scores[i] if i < len(bm25_scores) else 0
        combined_score = 0.6 * dense_score + 0.4 * bm25_score
        combined_scores[doc.page_content] = combined_score
    
    sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    return [Document(page_content=doc) for doc, _ in sorted_docs[:5]]

def score_query(query):
    scores = {}
    for domain, bm25 in bm25_models.items():
        score = sum(bm25.get_scores(query.split(" "))[:5]) 
        scores[domain] = score
    return scores

from langchain_core.output_parsers import StrOutputParser

def get_response(query, model):
    domain_scores = score_query(query)
    best_domain = max(domain_scores, key=domain_scores.get)
    retrieved_docs = hybrid_retriever(query, best_domain)

    prompt = prompts[best_domain].format(
        context="\n".join([d.page_content for d in retrieved_docs]), 
        query=query
    )
    
    response = model.invoke(prompt)
    parser = StrOutputParser()
    
    return parser.invoke(response)

