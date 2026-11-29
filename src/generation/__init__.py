from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant that answers questions strictly using the provided context.

        Rules:
        1. Generate your answer ONLY from the context below.
        2. Do NOT use any outside knowledge, prior training data, or assumptions.
        3. If the context does not contain enough information to answer the question, respond exactly with: "I don't know."
        4. Do not guess, speculate, or partially answer with information that isn't in the context.

        <context>
        {context}
        </context>"""
    ),
    (
        "human", 
        """<question>
        {question}
        </question>"""
    )
])

class Generation:
    def invoke(self, query, context):
        model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

        if not context:
            return "I could not find the documents"

        context = "\n\n".join(doc.page_content for doc in context)

        chain = prompt | model | StrOutputParser()

        return chain.invoke({
            'question': query,
            'context': context
        })