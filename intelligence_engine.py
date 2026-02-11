from .chatbot_pipeline.chatbot_pipeline import chatbot_pipeline


def run_chatbot():
    print("SmartBiz AI Chatbot Started (type 'exit' to quit)")

    while True:
        user_input = input("User: ")
        if user_input.lower() == "exit":
            break

        response = chatbot_pipeline(
            user_input,
            {"customer_id": "C001"}
        )

        print("Bot:", response)


if __name__ == "__main__":
    run_chatbot()
