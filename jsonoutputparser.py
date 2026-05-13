import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Load environment variables from .env file
load_dotenv()

# Check for API token
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not token:
    print("Error: HUGGINGFACEHUB_API_TOKEN not found.")
    print("Please add your token to the .env file.")
    exit(1)

# Initialize the LLM
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=token,
    max_new_tokens=1024
)

# Initialize ChatHuggingFace
model = ChatHuggingFace(llm=llm)

# Initialize JSON Output Parser
parser = JsonOutputParser()

# Define the Prompt Template
template = PromptTemplate(
    template='Give me the name, age, and city of a fictional person.\n{format_instructions}\n{input}',
    input_variables=["input"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

# Create the chain
chain = template | model | parser
# Execute the chain
try:
    result = chain.invoke({"input": "Tell me about one interesting person."})
    print("\nResult:")
    print(result)
except Exception as e:
    print(f"An error occurred: {e}")


