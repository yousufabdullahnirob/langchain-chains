import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables from .env file
load_dotenv()

# Check for API token
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not token:
    print("Error: HUGGINGFACEHUB_API_TOKEN not found.")
    print("Please add your token to the .env file.")
    exit(1)

# Initialize the LLM with a model supported by the Hugging Face Router
# Llama 3.1 8B is highly reliable and supported by almost all providers
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=token,
    max_new_tokens=1024
)

model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful and detailed research assistant."),
    ("human", "Write a detailed report on {topic}")
])

# 2nd prompt -> summary
prompt_template2 = ChatPromptTemplate.from_messages([
    ("human", "Write a 5 line summary on the following text.\n\n{text}")
])

print("Generating detailed report using Llama 3.1...")
prompt1 = prompt_template1.format_messages(topic='black hole')
result = model.invoke(prompt1)

print("\nDetailed Report Generated. Generating summary...")
prompt2 = prompt_template2.format_messages(text=result.content)
result1 = model.invoke(prompt2)

print("\n--- Summary ---")
print(result1.content)