import os
from decouple import config


os.environ["HUGGINGFACE_API_KEY"] = config("HUGGINGFACE_API_KEY")


from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings



if __name__ =="__main__":
    ##############################################################
    loader = PyPDFLoader("/app/rag/dados/robotica.pdf")
    documento = loader.load()
    ##############################################################



    ##############################################################
    splitter_text = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20
    )
    chunks = splitter_text.split_documents(documents=documento)
   ##############################################################
   
    ###################################
    embeddings = HuggingFaceEmbeddings()
    ###################################

    ###################################
    vector_store = Chroma(
       embedding_function=embeddings,
       persist_directory='/app/chroma_data')
    
    vector_store.add_documents(documents=chunks)
    ###################################



