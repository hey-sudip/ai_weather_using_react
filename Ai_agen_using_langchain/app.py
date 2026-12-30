
import os
import certifi
import requests
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_tavily import TavilySearch
from langchain_classic.agents import create_react_agent, AgentExecutor
from langsmith import Client


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Nexus AI | Research Assistant",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()


# =====================================================
# CUSTOM CSS - PERPLEXITY INSPIRED
# =====================================================

st.markdown("""
<style>

/* Main app */
.stApp {
    background: #101216;
    color: #E8EAED;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #17191F;
    border-right: 1px solid #292D35;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

.brand {
    font-size: 24px;
    font-weight: 750;
    letter-spacing: -1px;
    color: #F4F5F7;
    margin-bottom: 5px;
}

.brand span {
    color: #69A7FF;
}

.sidebar-caption {
    color: #858B98;
    font-size: 12px;
    margin-bottom: 25px;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton button {
    border: 1px solid #30343D;
    background: #20232B;
    color: #E8EAED;
    border-radius: 10px;
    text-align: left;
}

section[data-testid="stSidebar"] .stButton button:hover {
    border-color: #6B9FE8;
    color: white;
}

/* Main heading */
.hero {
    text-align: center;
    padding-top: 65px;
    padding-bottom: 25px;
}

.hero-icon {
    font-size: 38px;
    margin-bottom: 12px;
}

.hero h1 {
    color: #F4F5F7;
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -1.5px;
    margin-bottom: 12px;
}

.hero p {
    color: #9AA1AE;
    font-size: 15px;
}

/* Search cards */
div[data-testid="stHorizontalBlock"] {
    gap: 12px;
}

div[data-testid="stButton"] button {
    border-radius: 12px;
    min-height: 48px;
    transition: all 0.2s ease;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 15px 5px;
}

/* Chat input */
div[data-testid="stChatInput"] {
    border: 1px solid #343A45;
    border-radius: 17px;
    background: #1B1E25;
}

div[data-testid="stChatInput"] textarea {
    color: #F4F5F7;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #858B98;
}

/* Status and expanders */
div[data-testid="stStatusWidget"] {
    border: 1px solid #303640;
    border-radius: 12px;
    background: #191C23;
}

.streamlit-expanderHeader {
    color: #B8C0CE;
}

/* Footer */
.footer {
    text-align: center;
    color: #707784;
    font-size: 11px;
    margin-top: 28px;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# API KEY VALIDATION
# =====================================================

def validate_api_keys():

    required = [
        "GROQ_API_KEY",
        "TAVILY_API_KEY",
        "WEATHERSTACK_API_KEY"
    ]

    missing = [
        key for key in required
        if not os.getenv(key)
    ]

    if missing:
        raise ValueError(
            "Missing API keys: " + ", ".join(missing)
        )


# =====================================================
# WEATHER TOOL
# =====================================================

@tool
def get_weather_data(city: str) -> str:
    """Get current weather information for a city."""

    url = "https://api.weatherstack.com/current"

    params = {
        "access_key": os.getenv("WEATHERSTACK_API_KEY"),
        "query": city
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if "current" not in data:
            return (
                "Weather API error: "
                + data.get("error", {}).get(
                    "info", "Unknown error"
                )
            )

        current = data["current"]

        return (
            f"City: {city}\n"
            f"Temperature: {current['temperature']}°C\n"
            f"Condition: {current['weather_descriptions'][0]}\n"
            f"Humidity: {current['humidity']}%\n"
            f"Wind Speed: {current['wind_speed']} km/h"
        )

    except requests.RequestException as error:
        return f"Weather request failed: {error}"


# =====================================================
# CREATE AGENT
# =====================================================

@st.cache_resource(show_spinner=False)
def get_agent_executor():

    validate_api_keys()

    # Tavily search
    search_tool = TavilySearch(
        max_results=5
    )

    tools = [
        search_tool,
        get_weather_data
    ]

    # Groq LLM
    model = ChatGroq(
        model=os.getenv(
            "GROQ_MODEL",
            "qwen/qwen3.8-27b"
        ),
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Load trusted ReAct prompt from LangSmith.
    # If unavailable, use a local ReAct prompt.
    try:
        client = Client()

        prompt = client.pull_prompt(
            "hwchase17/react",
            dangerously_pull_public_prompt=True
        )

    except Exception:
        template = """
Answer the following question using the available tools.

You have access to these tools:

{tools}

Use this format:

Question: the question to answer
Thought: think about the next step
Action: one of [{tool_names}]
Action Input: input for the tool
Observation: result of the tool
... (repeat if needed)
Thought: I now know the final answer
Final Answer: your final answer

Question: {input}
Thought: {agent_scratchpad}
"""

        prompt = PromptTemplate.from_template(template)

    # Create ReAct agent
    agent = create_react_agent(
        llm=model,
        tools=tools,
        prompt=prompt
    )

    # Agent executor
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )

    return executor


# =====================================================
# SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">✳️ Nexus<span> AI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">YOUR AI RESEARCH WORKSPACE</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "＋  New research",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("---")

    st.markdown("##### YOUR TOOLS")

    st.markdown("🔎  Web search · Tavily")
    st.markdown("🌤️  Live weather · Weatherstack")
    st.markdown("🧠  AI reasoning · Groq")

    st.markdown("---")

    st.markdown("##### RECENT CONVERSATION")

    user_questions = [
        msg["content"]
        for msg in st.session_state.messages
        if msg["role"] == "user"
    ]

    if user_questions:
        for index, question in enumerate(
            reversed(user_questions[-5:])
        ):
            st.caption(
                f"↳ {question[:45]}"
                + ("..." if len(question) > 45 else "")
            )
    else:
        st.caption("Your conversations will appear here.")

    st.markdown("---")

    st.caption("Nexus AI · Powered by LangChain")


# =====================================================
# MAIN HERO
# =====================================================

if not st.session_state.messages:

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">✳️</div>
        <h1>Where knowledge begins.</h1>
        <p>
            Ask anything. Explore the web.
            Get real-time information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Explore what you can do")

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🔎  Research the latest AI trends",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Find the latest developments in artificial intelligence."
            )
            st.rerun()

        if st.button(
            "📚  Explain a technical concept",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Explain transformer architecture from first principles."
            )
            st.rerun()

    with col2:
        if st.button(
            "🌤️  Check current weather",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Find the current weather in Kolkata."
            )
            st.rerun()

        if st.button(
            "🌍  Explore a topic",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Research the latest developments in generative AI."
            )
            st.rerun()


# =====================================================
# DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"],
        avatar="✳️" if message["role"] == "assistant" else "👤"
    ):

        st.markdown(message["content"])

        # Show tool activity for assistant messages
        if (
            message["role"] == "assistant"
            and message.get("steps")
        ):

            with st.expander("View research activity"):

                for index, step in enumerate(
                    message["steps"], start=1
                ):

                    st.markdown(
                        f"**Step {index}: {step['tool']}**"
                    )

                    st.write(step["input"])

                    st.caption("Tool result")

                    st.write(step["output"])


# =====================================================
# CHAT INPUT
# =====================================================

user_input = st.chat_input(
    "Ask a question or explore a topic..."
)

if st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


# =====================================================
# PROCESS USER QUERY
# =====================================================

if user_input:

    # Save and display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="✳️"):

        try:

            with st.spinner(
                "Researching your question..."
            ):

                agent_executor = get_agent_executor()

                # Supply recent conversation as context
                previous_messages = (
                    st.session_state.messages[:-1][-6:]
                )

                conversation_context = "\n".join(
                    f"{'Human' if msg['role'] == 'user' else 'Assistant'}: "
                    f"{msg['content']}"
                    for msg in previous_messages
                )

                contextual_input = user_input

                if conversation_context:
                    contextual_input = (
                        "Previous conversation:\n"
                        + conversation_context
                        + "\n\nCurrent question:\n"
                        + user_input
                    )

                response = agent_executor.invoke({
                    "input": contextual_input
                })

                answer = response["output"]

                # Collect tool execution details
                steps = []

                for action, observation in response.get(
                    "intermediate_steps", []
                ):

                    steps.append({
                        "tool": action.tool,
                        "input": str(action.tool_input),
                        "output": str(observation)
                    })

            st.markdown(answer)

            if steps:
                with st.expander("View research activity"):
                    for index, step in enumerate(
                        steps, start=1
                    ):
                        st.markdown(
                            f"**Step {index}: {step['tool']}**"
                        )
                        st.write(step["input"])
                        st.caption("Tool result")
                        st.write(step["output"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "steps": steps
            })

        except Exception as error:

            error_message = (
                f"Sorry, something went wrong.\n\n"
                f"**Error:** {str(error)}"
            )

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    Nexus AI can make mistakes. Verify important information.
</div>
""", unsafe_allow_html=True)
