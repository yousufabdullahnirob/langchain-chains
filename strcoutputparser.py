import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import ResponseSchema, StructuredOutputParser

# Load environment variables from .env file
load_dotenv()

# Check for API token
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not token:
    print("Error: HUGGINGFACEHUB_API_TOKEN not found.")
    exit(1)

# Initialize the LLM
llm_endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=token,
    max_new_tokens=1024
)
llm = ChatHuggingFace(llm=llm_endpoint)

# Define the schema
response_schemas = [
    ResponseSchema(name='title', description='The title of the item being reviewed'),
    ResponseSchema(name='rating', description='The rating out of 10'),
    ResponseSchema(name='review', description='A brief review'),
]

output_parser = StructuredOutputParser.from_response_schemas(response_schemas)

# Define the Prompt Template
prompt = PromptTemplate(
    template="Answer the question: {question}\n{format_instructions}",
    input_variables=["question"],
    partial_variables={"format_instructions": output_parser.get_format_instructions()}
)

# Create the chain
chain = prompt | llm | output_parser

# Execute the chain
print("Invoking chain...")
try:
    result = chain.invoke({"question": "Provide a review for the movie 'Inception'."})
    print("\nResult:")
    print(result)
except Exception as e:
    print(f"An error occurred: {e}")
