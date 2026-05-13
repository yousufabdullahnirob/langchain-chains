import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Initialize LLM
llm_endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=token,
    max_new_tokens=1024
)
llm = ChatHuggingFace(llm=llm_endpoint)

# 1st prompt -> detailed report
prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful and detailed research assistant."),
    ("human", "Write a detailed report on {topic}")
])

# 2nd prompt -> summary
prompt_template2 = ChatPromptTemplate.from_messages([
    ("human", "Write a 5 line summary on the following text.\n\n{text}")
])

parser = StrOutputParser()

# Define chains
chain = prompt_template1 | llm | parser
chain1 = prompt_template2 | llm | parser 

print("Generating detailed report...")
report = chain.invoke({"topic": "black hole"})
print("\n--- Detailed Report ---")
print(report)

print("\nGenerating summary...")
summary = chain1.invoke({"text": report})
print("\n--- Summary ---")
print(summary)