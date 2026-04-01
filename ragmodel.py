import streamlit as st
import os 
from dotenv import load_dotenv
load_dotenv(override=True)
from PyPDF2 import PdfReader
import google.generativeai as genai

from langchain_huggingface import HuggingFaceEmbeddings # to get embedding model
from langchain_core.documents import Document            # to store text and metadata
from langchain_text_splitters import CharacterTextSplitter # to split the large text into smal text
from langchain_community.vectorstores import FAISS # to store the embeddings fro similarity search

key = os.getenv('GOOGLE_API_KEY')
genai.configure(api_key=key)
model = genai.GenerativeModel('gemini-2.5-flash')

def load_embedding():
    return HuggingFaceEmbeddings(model='all-MiniLM-L6-v2')

st.set_page_config('RAG Assistant')

st.title('RAG assistant :blue[Using embedding and LLM]')
st.subheader(':green[Your intelligent document assistant]')

with st.spinner('Loading the embedding model...'):
    embedding_model = load_embedding()
    
    
file = st.file_uploader('upload the document in pdf format:',type=['pdf'])

if file:
    pdf = PdfReader(file)
    
    raw_text=''
    for page in pdf.pages:
        raw_text += page.extract_text()
        
    if raw_text.strip():                    # if checks if raw text is not empty and strip removes the spaces
        doc = Document(page_content=raw_text)           # wraps the raw text into structured fomrat of a document
        # Chunk 1: [--------1000 chars--------]
                # Chunk 2:        [--------1000 chars--------]
                    #                 ↑ 200 overlap
        splitter =CharacterTextSplitter(chunk_size=1000, chunk_overlap = 200)   # splitter is just a function to do split which can split text/docs into chunks of specified size (1000 here) and with specified overlap to maitian context for LLM to understand the chunks (here overlap is 200)
        chunked_text = splitter.split_documents([doc])                      # makes a list of chunked docs
        # like this:
            # [
            # Document(page_content="first 1000 chars"),
            # Document(page_content="next 1000 chars with overlap of 200"),
            # Document(page_content="next chunk..."),
            # ]
        text = [ i.page_content for i in chunked_text]      # converts chunked docs into list of texts   
        
        vector_db = FAISS.from_texts(text,embedding_model)
# emebedding model converst text into vector lists which is stored in Fast AI Similairt serahc DB which is a DB usd for quick similarilty search of vectors
        retrive = vector_db.as_retriever()          # creates a search tool to fid relevant chunkcs
# as_retriever() retrives all the relevant vectors from the vector_db matching with the prompt. Retrieval = the act of getting relevant chunks from your database
        st.success('Document processed and saved successfully.')
        
        query = st.text_input('Enter your query here:')
        if query:
            st.write(query)
            with st.chat_message('human'):
                
                with st.spinner('Analysing the document...'):
                    relevant_data = retrive.invoke(query) # find most similar text using FAISS
                    # here relevant_data is in the form list of document chunks, we convert it into text
                    context = ''.join([i.page_content for i in relevant_data])
                    # [] gives lists of documnet chunks which is joined together as a single string
                    # " ".join([...]) Combines all chunks into one single string
                    
                    
                    prompt = f'''
                    You are an AI expert. User the context generated to answer the query
                    asked by the user. If you are unsure, you should say: "I am unsure about the query"
                    context : {context}
                    query : {query}
                    result :'''
                    
                    response = model.generate_content(prompt)
                    st.markdown('### :green[result]')
                    st.write(response.text)
                
else:
    st.warning('drop the file in pdf foprmat.')





















