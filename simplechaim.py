from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
load_dotenv()

prompt = PromptTemplate(
    template="Generate 5 interesting fact about {topic}. Format them in a numbered list.",
    input_variables=["topic"]
)

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    temperature=0.01,
    max_new_tokens=512
)
chat_model = ChatHuggingFace(llm=llm)

chain = prompt | chat_model

print("Langchain Graph:")
chain.get_graph().print_ascii()
print("\n" + "="*50)

while True:
    user_input = input("Whats you want to know? (exit to quit): ")
    if user_input.lower() == "exit":
        break
    response = chain.invoke({"topic": user_input})
    print("\nফলাফল:\n")
    print(response.content)
    print("=" * 50)
