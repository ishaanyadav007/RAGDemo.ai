# RAGDemo.ai
Retrieval-Augmented Generation (RAG) is an AI framework that improves Large Language Model (LLM) accuracy by retrieving data from external, trusted knowledge bases before generating a response.


## Required packages:
streamlit
python-dotenv
PyPDF2
google-generativeai

langchain           # core framework
langchain-huggingface       # connect higging face models to perform embedding
faiss-cpu               # fast vector datbase to store embedded data
langchain-community     # extra integration
langchain-text-splitters # to spit lreg texts into smaller chunks
sentence-transformers # pre-trained embedding models to convert text into vectors
langchain-core  #dcoument,chains etc..

## In simple words:
Text -> split texts -> convert vector -> store in databases -> search similar content -> send to LLM -> Get answers for questions

'all-MiniLM-L6-v2' -> Simple hugging face embedding model which splits the text and converts the text into vectors

