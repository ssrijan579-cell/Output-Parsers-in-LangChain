
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Hugging Face model configuration
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-4-31B-it",
    task="text-generation",
    provider="auto",
    max_new_tokens=500,
    do_sample=False
)

model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

# 2nd prompt -> summary
template2 = PromptTemplate(
    template="Write a 5-line summary of the following text:\n{text}",
    input_variables=["text"]
)

# Generate detailed report
prompt1 = template1.invoke({"topic": "black hole"})

result = model.invoke(prompt1)

print("\n========== DETAILED REPORT ==========\n")
print(result.content)

# Generate summary
prompt2 = template2.invoke({"text": result.content})

result1 = model.invoke(prompt2)

print("\n========== 5-LINE SUMMARY ==========\n")
print(result1.content)
