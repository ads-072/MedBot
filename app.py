import pinecone  # the client
from langchain_community.vectorstores import Pinecone  # Updated import
from flask import Flask, render_template, request
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings  # Correct import
from langchain_community.llms import CTransformers  # Updated import

app = Flask(__name__)


PINECONE_API_KEY = "pcsk_4aE3gt_TkbNU9cu9HWzj1ogFYpQVN5Gh4sRRMhZbmUCa9jimV3T3qyEmPHm2H7ojC1txsy"
PINECONE_API_ENV = "gcp-starter"
# Pinecone initialization
# Pinecone initialization

from pinecone import Pinecone
index_name = "medbot1"

pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medbot1"
index = pc.Index(index_name)


# LangChain Embedding and Vectorstore
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")  # Correct embedding class
vectorstore = Pinecone(index, embedding_model.embed_query, "text")  # Pass embed_query, not the class itself

# Local LLM setup
llm = CTransformers(
    model="E:/llama_model/llama-2-7b-chat.ggmlv3.q4_0.bin", 
    model_type="llama",
    config={
        "max_new_tokens": 512,
        "temperature": 0.8
    }
)

# LangChain QA chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
    return_source_documents=False
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def get_bot_response():
    user_input = request.form["msg"]
    response = qa.run(user_input)
    return response

if __name__ == "__main__":
    app.run(debug=True)
