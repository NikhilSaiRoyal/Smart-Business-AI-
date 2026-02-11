from .pipeline import process_input


def chatbot_pipeline(user_input, context):
    return process_input(user_input, context)
