from src.chatbot import get_response

print("Tourism Chatbot is Ready! Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit':
        print("Goodbye!")
        break
    answer = get_response(user_input)
    print("Bot:", answer)



