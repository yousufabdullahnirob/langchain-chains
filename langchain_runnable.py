import os
import asyncio
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

# Load environment variables
load_dotenv()

# Verify token is present
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not token:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in environment or .env file.")

# 1. Initialize Standard Components
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    temperature=0.1,
    max_new_tokens=512,
    huggingfacehub_api_token=token
)
model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()

# 2. Custom Functions wrapped as standard Runnables
def format_title(text: str) -> str:
    return f"*** {text.strip().upper()} ***"

title_formatter = RunnableLambda(format_title)

# 3. Define the Chains
prompt_generator = PromptTemplate.from_template("Generate a catchy tagline for: {topic}")
tagline_chain = prompt_generator | model | parser | title_formatter

# 4. Standard Executions Demonstration
async def run_demos():
    print("--- 1. Standard INVOKE ---")
    single_res = tagline_chain.invoke({"topic": "Eco-Friendly Water Bottles"})
    print(f"Result:\n{single_res}\n")

    print("--- 2. Standard BATCH (Parallel Processing) ---")
    topics = [{"topic": "Electric Cars"}, {"topic": "Solar Powered Homes"}]
    batch_res = tagline_chain.batch(topics)
    for topic, tagline in zip(topics, batch_res):
        print(f"Topic: {topic['topic']}\nTagline: {tagline}\n")

    print("--- 3. Standard STREAM ---")
    print("Streaming tagline for 'Self-driving Bicycles': ", end="")
    for chunk in tagline_chain.stream({"topic": "Self-driving Bicycles"}):
        print(chunk, end="", flush=True)
    print("\n\n")

    print("--- 4. Schema Inspection ---")
    # All standard runnables let you inspect their expected schemas
    print("Input Schema Keys:", tagline_chain.input_schema.schema().get("properties"))
    print("Output Schema Type:", tagline_chain.output_schema.schema().get("type"))

if __name__ == "__main__":
    asyncio.run(run_demos())
