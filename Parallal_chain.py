from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    temperature=0.01,
    max_new_tokens=512
)
model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary about {topic}',
    input_variables=['topic']
)
prompt3 = PromptTemplate(
    template='List the key points regarding {topic}',
    input_variables=['topic']
)
prompt4 = PromptTemplate(
    template='Write a strong conclusion about {topic}',
    input_variables=['topic']
)
parser = StrOutputParser()

parallel_chain = RunnableParallel(
    topic=lambda x: x['topic'],
    notes=prompt1 | model | parser,
    summary=prompt2 | model | parser,
    keypoints=prompt3 | model | parser,
    conclusion=prompt4 | model | parser
)

prompt5 = PromptTemplate(
    template = 'Merge the following information and provide a comprehensive response for {topic} \n\n NOTES:\n {notes}\n\n SUMMARY:\n {summary}\n\n KEYPOINTS:\n {keypoints}\n\n CONCLUSION:\n {conclusion}',
    input_variables = ['topic', 'notes', 'summary', 'keypoints', 'conclusion']
)

merge_chain = prompt5 | model | parser

chain = parallel_chain | merge_chain

user_topic = input("কোন টপিক সম্পর্কে জানতে চান? (যেমন: Artificial Intelligence): ")
response = chain.invoke({'topic': user_topic})
print("\nFinal Result:\n")
print(response)