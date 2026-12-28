import streamlit as st
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

# Load API key
load_dotenv(override=True)

# Page configuration
st.set_page_config(
    page_title="RestaurantIQ | Feasibility Studio",
    page_icon="🍽️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp { background: #fff8f3; color: #3d2923; }
[data-testid="stSidebar"] { background: #f6e7df; }
.main-title { font-size: 38px; font-weight: 800; color: #57382e; }
.subtitle { color: #896b60; font-size: 15px; }
h1,h2,h3 { color: #57382e !important; }
.stButton > button, .stDownloadButton > button {
    background: #fffdf9 !important; color: #57382e !important;
    border: 1px solid #c9a994 !important; border-radius: 12px !important;
    min-height: 45px; font-weight: 700 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #f3dfd2 !important; color: #40271f !important;
    border-color: #9d705c !important;
}
.stButton > button:disabled { background: #eee5df !important; color: #8c817b !important; }
div[data-testid="stMetric"] { background: #fffdf9; border: 1px solid #ead8ce; padding: 14px; border-radius: 14px; }
.output-card { background: #fffdf9; border: 1px solid #ead8ce; border-radius: 15px; padding: 18px 20px; }
.agent-step { background: #fffdf9; border: 1px solid #e5cfc2; border-radius: 12px; padding: 12px; text-align: center; color: #57382e; font-weight: 650; }
div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea { background: #fffdf9; }
</style>
""", unsafe_allow_html=True)

# Initialize LLM
if os.getenv("OPENAI_API_KEY"):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
else:
    llm = None

# State
class RestaurantState(TypedDict, total=False):
    concept: str
    location: str
    cuisine: str
    budget: str
    price: str
    market: str
    competitors: str
    customers: str
    finance: str
    final_report: str

# Common AI call
def ask_agent(prompt):
    if llm is None:
        return "OPENAI_API_KEY not found. Add your key to the .env file and restart the app."
    response = llm.invoke(prompt)
    return response.content

# Agent 1: Coordinator
def Coordinator(state):
    prompt = f"""
You are the Coordinator Agent for RestaurantIQ, a restaurant feasibility study.
Restaurant concept: {state['concept']}
Location: {state['location']}
Cuisine/type: {state['cuisine']}
Available investment: {state['budget']}
Expected average customer spend: {state['price']}

Create a short research brief for four specialist agents: Market Demand, Competitor Analysis,
Customer Analysis and Financial Analysis. Give each a distinct focus. Mention the location and
restaurant concept throughout. Do not invent facts. Clearly tell agents to label estimates and
assumptions. Use concise bullet points only.
"""
    return {"task": ask_agent(prompt)}

# Agent 2: Market Demand
def MarketDemand(state):
    prompt = f"""
You are the Market Demand Agent for a restaurant feasibility study.
Concept: {state['concept']} | Location: {state['location']} | Cuisine: {state['cuisine']}
Budget: {state['budget']} | Average spend: {state['price']}
Coordinator brief: {state.get('task', 'Assess local demand for this restaurant concept.')}

Return a concise, decision-focused report using these headings:
- Demand outlook: High / Medium / Low (explain briefly)
- Likely customer segments (3-4 bullets)
- Local demand drivers (3 bullets)
- Opportunities (3 bullets)
- Demand risks (3 bullets)
- Overall market verdict (2 sentences maximum)
Do not claim to have live local statistics. If exact data is unavailable, state that and mark
all estimates as assumptions. Avoid generic advice and long paragraphs.
"""
    return {"market": ask_agent(prompt)}

# Agent 3: Competitor Analysis
def CompetitorAnalysis(state):
    prompt = f"""
You are the Competitor Analysis Agent.
Restaurant concept: {state['concept']} | Location: {state['location']} | Cuisine: {state['cuisine']}
Coordinator brief: {state.get('task', '')}

Assess the competitive landscape. Do not invent real restaurant names, ratings, menu prices or
market shares. If you cannot verify named competitors, provide competitor categories and say
that local verification is required.
Use concise headings and bullets:
- Direct competitor types
- Indirect competitors
- Typical positioning and likely price segment (label estimates)
- Competitor strengths
- Gaps this restaurant could target
- Differentiation ideas (3 practical points)
- Competitive risk: Low / Medium / High with one-line reason
Keep it specific to the concept and location. No long paragraphs.
"""
    return {"competitors": ask_agent(prompt)}

# Agent 4: Customer Analysis
def CustomerAnalysis(state):
    prompt = f"""
You are the Customer Analysis Agent.
Restaurant concept: {state['concept']} | Location: {state['location']} | Cuisine: {state['cuisine']}
Expected average spend: {state['price']}
Coordinator brief: {state.get('task', '')}

Create a concise customer profile:
- Primary target customers (up to 3 segments)
- Customer needs and expectations
- Likely visit occasions
- Factors influencing restaurant choice
- Price sensitivity: Low / Medium / High (explain briefly)
- Menu/service features customers may value
- Customer acquisition ideas (3 practical bullets)
- Customer demand risk: Low / Medium / High
Use reasoned assumptions, not fabricated survey results. Use short bullets, not paragraphs.
"""
    return {"customers": ask_agent(prompt)}

# Agent 5: Financial Analysis
def FinancialAnalysis(state):
    prompt = f"""
You are the Financial Analysis Agent for a restaurant feasibility study.
Concept: {state['concept']} | Location: {state['location']} | Cuisine: {state['cuisine']}
Available investment: {state['budget']} | Average customer spend: {state['price']}
Coordinator brief: {state.get('task', '')}

Prepare a preliminary financial model in INR. Do not pretend to know exact local rents or costs.
Use realistic illustrative ranges and clearly label every number as an ESTIMATE that must be
validated locally. Include:
1. Setup cost table: rent deposit/interiors/equipment/licenses/initial inventory/marketing/working capital.
2. Monthly operating cost table: rent/staff/ingredients/utilities/marketing/other.
3. Revenue assumptions: average spend, customers per day, operating days, estimated monthly revenue.
4. Approximate monthly operating surplus or loss, with assumptions shown.
5. Break-even explanation and the main variables that affect it.
6. Financial risk: Low / Medium / High.
Keep tables compact and explain that this is an early planning estimate, not a guarantee.
If the budget is insufficient for the proposed concept, say so and suggest a smaller launch model.
"""
    return {"finance": ask_agent(prompt)}

# Agent 6: Synthesizer
def Synthesizer(state):
    prompt = f"""
You are the RestaurantIQ Final Report Synthesizer.
Prepare a clear feasibility decision for:
{state['concept']} in {state['location']} ({state['cuisine']}).
Investment: {state['budget']} | Average spend: {state['price']}

MARKET DEMAND:
{state['market']}

COMPETITOR ANALYSIS:
{state['competitors']}

CUSTOMER ANALYSIS:
{state['customers']}

FINANCIAL ANALYSIS:
{state['finance']}

Create a concise report with:
- Overall verdict: GO / GO WITH CHANGES / NOT RECOMMENDED
- Feasibility score out of 10 (explain it is an AI assessment, not a measured statistic)
- Top 5 reasons behind the verdict
- Market and customer highlights
- Competitive positioning
- Financial snapshot and key assumptions
- Top risks and mitigation steps
- 30-day action plan
- Final recommendation
Use short bullets and compact tables. Do not repeat entire agent outputs. Clearly separate known information
from assumptions and remind the reader to validate local rent, permits, costs and demand before investing.
"""
    return {"final_report": ask_agent(prompt)}

# Create LangGraph
def create_graph():
    graph = StateGraph(RestaurantState)
    graph.add_node("Coordinator", Coordinator)
    graph.add_node("Market Demand", MarketDemand)
    graph.add_node("Competitors", CompetitorAnalysis)
    graph.add_node("Customers", CustomerAnalysis)
    graph.add_node("Financial", FinancialAnalysis)
    graph.add_node("Synthesizer", Synthesizer)
    graph.add_edge(START, "Coordinator")
    graph.add_edge("Coordinator", "Market Demand")
    graph.add_edge("Coordinator", "Competitors")
    graph.add_edge("Coordinator", "Customers")
    graph.add_edge("Coordinator", "Financial")
    graph.add_edge("Market Demand", "Synthesizer")
    graph.add_edge("Competitors", "Synthesizer")
    graph.add_edge("Customers", "Synthesizer")
    graph.add_edge("Financial", "Synthesizer")
    graph.add_edge("Synthesizer", END)
    return graph.compile()

app = create_graph()

# Workflow visualization (no Graphviz installation required)
def display_graph():
    st.markdown("""
    <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap;align-items:center;">
      <div class="agent-step">START</div><div>→</div><div class="agent-step">📋 Coordinator</div>
    </div>
    <div style="text-align:center;color:#a77d69;font-size:22px;">↓</div>
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:9px;">
      <div class="agent-step">📊 Market Demand</div>
      <div class="agent-step">🏢 Competitors</div>
      <div class="agent-step">👥 Customers</div>
      <div class="agent-step">💰 Financial</div>
    </div>
    <div style="text-align:center;color:#a77d69;font-size:22px;">↓</div>
    <div style="display:flex;justify-content:center;gap:8px;align-items:center;">
      <div class="agent-step">🧠 Synthesizer</div><div>→</div><div class="agent-step">END</div>
    </div>
    """, unsafe_allow_html=True)

# Initialize Session State
for key, default in {
    "concept": "", "location": "", "cuisine": "", "budget": "", "price": "",
    "task": "", "market": "", "competitors": "", "customers": "", "finance": "",
    "final_report": "", "active_output": "", "analysis_started": False
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Header
st.markdown('<div class="main-title">🍽️ RestaurantIQ</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered restaurant feasibility and business planning studio</div>', unsafe_allow_html=True)
st.divider()

# Sidebar
with st.sidebar:
    st.title("⚙️ Project Overview")
    st.write("Six specialized AI agents evaluate a restaurant idea from market demand to financial feasibility.")
    st.markdown("### AI Agents")
    st.write("📋 Coordinator")
    st.write("📊 Market Demand")
    st.write("🏢 Competitor Analysis")
    st.write("👥 Customer Analysis")
    st.write("💰 Financial Analysis")
    st.write("🧠 Final Synthesizer")
    st.divider()
    if llm:
        st.success("OpenAI connection detected")
    else:
        st.warning("Add OPENAI_API_KEY to .env")

# Restaurant details
st.subheader("📝 Restaurant Idea")
col1, col2 = st.columns(2)
with col1:
    concept = st.text_input("Restaurant concept", placeholder="Example: Casual family-friendly cafe")
    location = st.text_input("Target location", placeholder="Example: Satellite, Ahmedabad")
    cuisine = st.text_input("Cuisine / restaurant type", placeholder="Example: North Indian and cafe snacks")
with col2:
    budget = st.text_input("Available investment budget", placeholder="Example: ₹25 lakh")
    price = st.text_input("Expected average spend per customer", placeholder="Example: ₹350")
    st.caption("Use approximate values if exact figures are not available.")

if st.button("🚀 Start Feasibility Study", type="primary", use_container_width=True):
    if not all([concept.strip(), location.strip(), cuisine.strip(), budget.strip(), price.strip()]):
        st.warning("Please fill in all five restaurant details.")
    elif llm is None:
        st.error("OPENAI_API_KEY not found. Add it to your .env file and restart Streamlit.")
    else:
        st.session_state.concept = concept.strip()
        st.session_state.location = location.strip()
        st.session_state.cuisine = cuisine.strip()
        st.session_state.budget = budget.strip()
        st.session_state.price = price.strip()
        for key in ["task", "market", "competitors", "customers", "finance", "final_report"]:
            st.session_state[key] = ""
        st.session_state.active_output = ""
        st.session_state.analysis_started = True
        st.rerun()

# Agent buttons
if st.session_state.analysis_started:
    st.divider()
    st.subheader("🤖 Run Individual Agents")
    st.caption("Run the Coordinator first. Each button displays only the selected agent's result.")

    state = {
        "concept": st.session_state.concept,
        "location": st.session_state.location,
        "cuisine": st.session_state.cuisine,
        "budget": st.session_state.budget,
        "price": st.session_state.price,
        "task": st.session_state.task,
        "market": st.session_state.market,
        "competitors": st.session_state.competitors,
        "customers": st.session_state.customers,
        "finance": st.session_state.finance
    }

    st.markdown("### 1. 📋 Coordinator Agent")
    if st.button("Run Coordinator", use_container_width=True):
        with st.spinner("Coordinator is preparing the research plan..."):
            result = Coordinator(state)
            st.session_state.task = result["task"]
            for key in ["market", "competitors", "customers", "finance", "final_report"]:
                st.session_state[key] = ""
            st.session_state.active_output = "Coordinator"
        st.rerun()

    st.markdown("### 2. Specialist Agents")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📊 Run Market Demand Agent", use_container_width=True, disabled=not bool(st.session_state.task)):
            with st.spinner("Evaluating market demand..."):
                st.session_state.market = MarketDemand(state)["market"]
                st.session_state.final_report = ""
                st.session_state.active_output = "Market Demand"
            st.rerun()
        if st.button("👥 Run Customer Analysis Agent", use_container_width=True, disabled=not bool(st.session_state.task)):
            with st.spinner("Understanding target customers..."):
                st.session_state.customers = CustomerAnalysis(state)["customers"]
                st.session_state.final_report = ""
                st.session_state.active_output = "Customer Analysis"
            st.rerun()
    with c2:
        if st.button("🏢 Run Competitor Analysis Agent", use_container_width=True, disabled=not bool(st.session_state.task)):
            with st.spinner("Assessing the competitive landscape..."):
                st.session_state.competitors = CompetitorAnalysis(state)["competitors"]
                st.session_state.final_report = ""
                st.session_state.active_output = "Competitor Analysis"
            st.rerun()
        if st.button("💰 Run Financial Analysis Agent", use_container_width=True, disabled=not bool(st.session_state.task)):
            with st.spinner("Preparing preliminary financial estimates..."):
                st.session_state.finance = FinancialAnalysis(state)["finance"]
                st.session_state.final_report = ""
                st.session_state.active_output = "Financial Analysis"
            st.rerun()

    st.divider()
    st.markdown("### 3. 🧠 Final Synthesizer")
    all_completed = all(bool(st.session_state[k]) for k in ["market", "competitors", "customers", "finance"])
    if st.button("📑 Generate Final Feasibility Report", type="primary", use_container_width=True, disabled=not all_completed):
        state.update({k: st.session_state[k] for k in ["market", "competitors", "customers", "finance"]})
        with st.spinner("Combining all agent findings..."):
            st.session_state.final_report = Synthesizer(state)["final_report"]
            st.session_state.active_output = "Final Report"
        st.rerun()

    # Display selected output only
    st.divider()
    st.subheader("📄 Selected Agent Report")
    active = st.session_state.active_output
    output_map = {
        "Coordinator": ("📋 Coordinator Research Brief", "task"),
        "Market Demand": ("📊 Market Demand Findings", "market"),
        "Competitor Analysis": ("🏢 Competitor Findings", "competitors"),
        "Customer Analysis": ("👥 Customer Findings", "customers"),
        "Financial Analysis": ("💰 Financial Findings", "finance"),
        "Final Report": ("📑 Restaurant Feasibility Report", "final_report")
    }
    if active in output_map:
        heading, key = output_map[active]
        st.markdown(f"### {heading}")
        st.markdown('<div class="output-card">', unsafe_allow_html=True)
        st.markdown(st.session_state[key])
        st.markdown('</div>', unsafe_allow_html=True)
        st.download_button(
            "⬇️ Download this report",
            data=st.session_state[key],
            file_name=f"RestaurantIQ_{key}.md",
            mime="text/markdown",
            use_container_width=True
        )
    else:
        st.info("Choose an agent button to display its report here. Other agent outputs will stay hidden.")

# Workflow Graph
st.divider()
st.subheader("🔄 Multi-Agent Workflow")
st.caption("Coordinator → four specialist agents → Synthesizer")
display_graph()
