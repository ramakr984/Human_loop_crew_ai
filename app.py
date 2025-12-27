"""
Human-in-the-Loop Agent - FAST Streamlit Version
==================================================
Simplified direct LLM calls with instant human approval workflow.
No CrewAI overhead - much faster response times.
"""

import streamlit as st
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ============================================
# Page Config
# ============================================
st.set_page_config(page_title="RK_huma_loopagent", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); }
    .main-header { 
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.5rem; font-weight: 800; text-align: center; 
    }
    .chat-user { background: rgba(56, 239, 125, 0.2); border-left: 4px solid #38ef7d; padding: 1rem; border-radius: 0 12px 12px 0; margin: 0.5rem 0; }
    .chat-agent { background: rgba(102, 126, 234, 0.2); border-left: 4px solid #667eea; padding: 1rem; border-radius: 0 12px 12px 0; margin: 0.5rem 0; }
    .approval-box { background: rgba(240, 147, 251, 0.15); border: 2px solid #f093fb; border-radius: 16px; padding: 1.5rem; margin: 1rem 0; }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ============================================
# Session State
# ============================================
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'stage' not in st.session_state:
    st.session_state.stage = 'input'  # input -> thinking -> approval -> executing -> done
if 'proposed_plan' not in st.session_state:
    st.session_state.proposed_plan = None
if 'user_query' not in st.session_state:
    st.session_state.user_query = None

# ============================================
# LLM Functions
# ============================================
def get_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_google_api_key_here":
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.0-flash")

def analyze_and_propose(query: str) -> str:
    """Quick analysis and proposal."""
    model = get_model()
    if not model:
        return "❌ Error: No API key configured"
    
    prompt = f"""You are a helpful AI assistant. The user wants help with:

"{query}"

Create a brief action plan (3-5 bullet points) for how you would help them.
Be concise. Format as bullet points starting with •"""
    
    response = model.generate_content(prompt)
    return response.text

def execute_plan(query: str, plan: str, feedback: str = "") -> str:
    """Execute the approved plan."""
    model = get_model()
    if not model:
        return "❌ Error: No API key configured"
    
    prompt = f"""You are executing an approved plan.

Original request: "{query}"
Approved plan: {plan}
Human feedback: {feedback if feedback else "No additional feedback"}

Now execute this plan. Provide the actual helpful response/solution.
Be thorough but concise."""
    
    response = model.generate_content(prompt)
    return response.text

# ============================================
# Main UI
# ============================================
def main():
    st.markdown('<h1 class="main-header">🤖 Human-in-the-Loop Agent</h1>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#888;'>Fast AI with Human Oversight</p>", unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Status")
        stages = {'input': '🟢 Ready', 'thinking': '🔄 Analyzing...', 'approval': '⏳ Awaiting Approval', 'executing': '⚡ Executing...', 'done': '✅ Complete'}
        st.info(stages.get(st.session_state.stage, 'Unknown'))
        
        st.markdown("---")
        if st.button("🗑️ Clear & Reset"):
            st.session_state.messages = []
            st.session_state.stage = 'input'
            st.session_state.proposed_plan = None
            st.session_state.user_query = None
            st.rerun()
        
        st.markdown("---")
        st.markdown("### How it works")
        st.markdown("""
        1. You ask a question
        2. AI proposes a plan
        3. **You approve/reject**
        4. AI executes if approved
        """)
    
    # Main area
    col1, col2, col3 = st.columns([1, 4, 1])
    
    with col2:
        # Display chat history
        for msg in st.session_state.messages:
            css_class = "chat-user" if msg['role'] == 'user' else "chat-agent"
            icon = "👤" if msg['role'] == 'user' else "🤖"
            st.markdown(f'<div class="{css_class}"><strong>{icon}</strong> {msg["content"]}</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # STAGE: Input
        if st.session_state.stage == 'input':
            query = st.text_input("💬 What would you like help with?", key="query_input")
            if st.button("🚀 Submit", type="primary") and query:
                st.session_state.user_query = query
                st.session_state.messages.append({'role': 'user', 'content': query})
                st.session_state.stage = 'thinking'
                st.rerun()
        
        # STAGE: Thinking
        elif st.session_state.stage == 'thinking':
            with st.spinner("🔄 Analyzing your request..."):
                plan = analyze_and_propose(st.session_state.user_query)
                st.session_state.proposed_plan = plan
                st.session_state.messages.append({'role': 'agent', 'content': f"**Proposed Plan:**\n{plan}"})
                st.session_state.stage = 'approval'
                st.rerun()
        
        # STAGE: Approval
        elif st.session_state.stage == 'approval':
            st.markdown("""
            <div class="approval-box">
                <h3>🔔 Approval Required</h3>
                <p>Review the proposed plan above. Do you want to proceed?</p>
            </div>
            """, unsafe_allow_html=True)
            
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("✅ APPROVE & Execute", type="primary", use_container_width=True):
                    st.session_state.messages.append({'role': 'user', 'content': '✅ Approved'})
                    st.session_state.stage = 'executing'
                    st.rerun()
            with col_b:
                if st.button("❌ REJECT", use_container_width=True):
                    st.session_state.messages.append({'role': 'user', 'content': '❌ Rejected'})
                    st.session_state.messages.append({'role': 'agent', 'content': 'Okay, I won\'t proceed. Feel free to ask something else!'})
                    st.session_state.stage = 'input'
                    st.session_state.proposed_plan = None
                    st.session_state.user_query = None
                    st.rerun()
            
            feedback = st.text_input("💬 Or provide feedback to refine the plan:", key="feedback")
            if st.button("📝 Revise Plan") and feedback:
                st.session_state.messages.append({'role': 'user', 'content': f'Feedback: {feedback}'})
                # Regenerate plan with feedback
                st.session_state.user_query = f"{st.session_state.user_query}\n\nUser feedback: {feedback}"
                st.session_state.stage = 'thinking'
                st.rerun()
        
        # STAGE: Executing
        elif st.session_state.stage == 'executing':
            with st.spinner("⚡ Executing approved plan..."):
                result = execute_plan(st.session_state.user_query, st.session_state.proposed_plan)
                st.session_state.messages.append({'role': 'agent', 'content': f"**Result:**\n{result}"})
                st.session_state.stage = 'done'
                st.rerun()
        
        # STAGE: Done
        elif st.session_state.stage == 'done':
            st.success("✅ Task completed!")
            if st.button("🔄 Start New Task", type="primary"):
                st.session_state.stage = 'input'
                st.session_state.proposed_plan = None
                st.session_state.user_query = None
                st.rerun()

if __name__ == "__main__":
    main()
