from flask import Flask, request, jsonify

from services.waha import Waha

from bot.ai_bot import AIBot 

import random
import time
app = Flask(__name__)



@app.route('/chatbot/webhook/', methods=["POST"])
def webhook():
   dados = request.json
   print(f"Evento Recebido: {dados}")

   ######################
   is_group = '@g.us' in dados["payload"]["from"]
   is_status = 'sattus@broadcast' in dados["payload"]["from"]
   if is_group or is_status:
     return jsonify({"status":"success", "message": "mensagem de grupo/status ignorada"})
   ######################
   #
   ai_bot = AIBot()


   waha = Waha()

   #
   waha.start_typing(chat_id=dados['payload']['from'])
   historico_de_mensagens = waha.get_history_messages(chat_id= dados["payload"]["from"], limit=10) # pega o histórico de mensagens com o numero chatId


   resposta_llm = ai_bot.invoke(question=dados['payload']['body'], historico_de_mensagens=historico_de_mensagens)
   waha.stop_typing(chat_id=dados['payload']['from'])


   #
   waha.send_message(chat_id=dados['payload']['from'], mensagem=resposta_llm)
   return jsonify({"Status":"Sucess"}), 200




if __name__=="__main__":
 app.run(host='0.0.0.0', port=5000, debug=True)
   