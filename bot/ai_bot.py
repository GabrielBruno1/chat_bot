import os
from decouple import config

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq


from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import HuggingFaceEmbeddings

os.environ["GROQ_API_KEY"] = config("GROQ_API_KEY")



class AIBot:
    def __init__(self):
      self.__chat = ChatGroq(model="llama-3.3-70b-versatile")
      self.__retriever = self.__build_retriever()



    def __build_retriever(self):
       
       embedding = HuggingFaceEmbeddings()
       vector_db = Chroma(embedding_function=embedding,
       persist_directory='/app/chroma_data')
       

       ####
       return vector_db.as_retriever(search_kwargs={"k":30})
    

    def __build_messages(self, historico_de_mensagens, question):
       mensagens = []
       for message in historico_de_mensagens:
          message_class = HumanMessage if message.get('fromMe') else AIMessage
          mensagens.append(message_class(content=message.get('body')))

       mensagens.append(HumanMessage(content=question))
       return mensagens
       

    def invoke(self, question, historico_de_mensagens):
       SYSTEM_TEMPLATE = """
            Responda as perguntas do usuário com base no texto abaixo.
            Você é um assistente especialiozado em tirar dúvidas sobre robótica.
            responda de maneira natural agradável e respeitosa.

            <context>
              {context}
            </context>
       """

       docs = self.__retriever.invoke(question)   #invoke que nesse caso é um módulo da instancia do chroma criada, a instancia é o _retriever, o invoke é como se fosse um query do chroma
       question_answered_prompting = ChatPromptTemplate.from_messages(
          [(
             'system',
             SYSTEM_TEMPLATE
          ), MessagesPlaceholder(variable_name='messages')]
       )
       
       document_chain = create_stuff_documents_chain(self.__chat, question_answered_prompting)


       response =  document_chain.invoke({
          'context': docs,
          'messages': self.__build_messages(historico_de_mensagens, question)
       })
       return response