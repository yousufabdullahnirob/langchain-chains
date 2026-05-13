import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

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

# Define the Pydantic Model
class Person(BaseModel):
    name: str = Field(description="The name of the fictional person")
    age: int = Field(description="The age of the person")
    city: str = Field(description="The city where the person lives")
    hobbies: list[str] = Field(description="A list of 3 hobbies")

# Initialize the Pydantic Output Parser
parser = PydanticOutputParser(pydantic_object=Person)

# Define the Prompt Template
prompt = PromptTemplate(
    template="Create a fictional person's profile.\n{format_instructions}\n{input}",
    input_variables=["input"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

# Create the chain
chain = prompt | llm | parser

# Execute the chain
print("Generating person profile using PydanticOutputParser...")
try:
    result = chain.invoke({"input": "Generate an interesting character profile."})
    print("\nResult:")
    print(result)
except Exception as e:
    print(f"An error occurred: {e}")
