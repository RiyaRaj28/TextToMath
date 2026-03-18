from urllib import response
import streamlit as st
from langchain_groq import ChatGroq 
from langchain_classic.chains import LLMMathChain, LLMChain 
from langchain_core.prompts import PromptTemplate 
from langchain_community.utilities import WikipediaAPIWrapper 
from langchain.agents import create_agent
from langchain_core.tools import Tool, tool
from dotenv import load_dotenv
from langchain_community.callbacks import StreamlitCallbackHandler 

## set upi via the streamlit app 
st.set_page_config(page_title="Text to Math Problem solver and Data Search Assistant")
st.title("Text to Math Problem Solver using Google Gemma 2") 

groq_api_key = st.sidebar.text_input(label = "Groq API key", type = "password") 

if not groq_api_key:
    st.info("Please add groq API key")
    st.stop()

llm = ChatGroq(model = "openai/gpt-oss-120b",groq_api_key=groq_api_key)

# initializig the tools
wikipedia_wrapper = WikipediaAPIWrapper()

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for information."""
    return wikipedia_wrapper.run(query)

# initialize the math tool
math_chain = LLMMathChain.from_llm(llm = llm)

@tool
def calculator(expression: str) -> str:
    """Solve math expressions."""
    return math_chain.run(expression)

prompt="""
You're an agent tasked for solving user mathematical questions. Logically arrive at the solution and display its point wise for question given below
Question:{question}
Answer:
"""

prompt_template = PromptTemplate(
    input_variables = ["question"],
    template = prompt
)

## combine all the tools into chain
chain = LLMChain(llm=llm, prompt=prompt_template)

@tool
def reasoning(question: str) -> str:
    """Answer logical questions."""
    return chain.run(question)

## initialize the agents
assistant_agent = create_agent(
    model=llm,
    tools=[wikipedia_search, calculator],
    system_prompt="You are a helpful assistant for solving math problems and searching data."
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "system", "content": "You are a helpful assistant for solving math problems and searching data on the internet"}
    ] 

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"]) 

## lets start the interaction
question = st.text_area("Enter your question:", "I have 5 apple, 2 grapes, and 3 oranges. How many fruits do I have in total?")

if st.button("Find my answer"):
    if question:
        with st.spinner("Generating response..."):

            response = assistant_agent.invoke({
                "messages": [
                    {"role": "user", "content": question}
                ]
            })

            answer = response["messages"][-1].content

            st.write("### Response")
            st.success(answer)
    else:
        st.warning("Please enter a question to get the answer")
