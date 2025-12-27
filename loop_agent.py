"""
Human-in-the-Loop Agent with CrewAI
====================================
This agent demonstrates human oversight in AI workflows.
The agent will pause and ask for human approval/feedback before completing tasks.
"""

import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# ============================================
# Custom Tools for Human Interaction
# ============================================

class HumanApprovalInput(BaseModel):
    """Input schema for human approval tool."""
    question: str = Field(..., description="The question or action to get human approval for")

class HumanApprovalTool(BaseTool):
    """Tool that asks human for approval before proceeding."""
    name: str = "human_approval"
    description: str = "Use this tool when you need human approval or confirmation before taking an important action. Pass the action/question you need approval for."
    args_schema: Type[BaseModel] = HumanApprovalInput
    
    def _run(self, question: str) -> str:
        print("\n" + "="*60)
        print("🔔 HUMAN APPROVAL REQUIRED")
        print("="*60)
        print(f"\n📋 Agent is asking: {question}")
        print("\n" + "-"*60)
        
        while True:
            response = input("\n👤 Your response (approve/reject/or type feedback): ").strip().lower()
            
            if response in ['approve', 'yes', 'y', 'ok', 'proceed']:
                return "✅ APPROVED: Human has approved this action. Proceed with execution."
            elif response in ['reject', 'no', 'n', 'stop', 'cancel']:
                return "❌ REJECTED: Human has rejected this action. Do NOT proceed. Ask for alternative approach."
            else:
                return f"💬 FEEDBACK: Human provided the following feedback: {response}"


class HumanInputTool(BaseTool):
    """Tool that asks human for specific input or information."""
    name: str = "ask_human"
    description: str = "Use this tool when you need specific information, clarification, or input from the human. Ask clear, specific questions."
    args_schema: Type[BaseModel] = HumanApprovalInput
    
    def _run(self, question: str) -> str:
        print("\n" + "="*60)
        print("❓ HUMAN INPUT NEEDED")
        print("="*60)
        print(f"\n📋 Agent is asking: {question}")
        print("\n" + "-"*60)
        
        response = input("\n👤 Your answer: ").strip()
        return f"Human response: {response}"


# ============================================
# LLM Configuration
# ============================================

def get_llm():
    """Configure the LLM (Gemini by default)."""
    google_api_key = os.getenv("GOOGLE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if google_api_key and google_api_key != "your_google_api_key_here":
        return LLM(
            model="gemini/gemini-2.0-flash",
            api_key=google_api_key
        )
    elif openai_api_key and openai_api_key != "your_openai_api_key_here":
        return LLM(
            model="gpt-4o-mini",
            api_key=openai_api_key
        )
    else:
        raise ValueError(
            "❌ No API key found!\n"
            "Please set GOOGLE_API_KEY or OPENAI_API_KEY in your .env file"
        )


# ============================================
# Agent Definitions
# ============================================

def create_agents(llm):
    """Create the agents for the crew."""
    
    # Research Agent - Gathers information and proposes actions
    researcher = Agent(
        role="Research Analyst",
        goal="Research and analyze information thoroughly, then propose actions for human approval",
        backstory="""You are a meticulous research analyst who believes in human oversight.
        Before making any significant recommendations or taking actions, you always consult 
        with humans to ensure alignment with their goals. You use the human_approval tool
        for important decisions and ask_human tool when you need clarification.""",
        tools=[HumanApprovalTool(), HumanInputTool()],
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
    
    # Executor Agent - Takes action after approval
    executor = Agent(
        role="Task Executor",
        goal="Execute approved tasks precisely as directed by humans",
        backstory="""You are a reliable executor who only acts on approved plans.
        You respect human decisions and always confirm before taking any major action.
        If something is unclear, you ask for human input rather than making assumptions.""",
        tools=[HumanApprovalTool(), HumanInputTool()],
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
    
    return researcher, executor


# ============================================
# Task Definitions
# ============================================

def create_tasks(researcher, executor, user_query: str):
    """Create tasks for the crew based on user query."""
    
    # Task 1: Research and propose (with human input flag)
    research_task = Task(
        description=f"""
        Analyze the following user request and create a detailed action plan:
        
        USER REQUEST: {user_query}
        
        Steps:
        1. Understand what the user wants to achieve
        2. Research and gather relevant information
        3. Create a proposed action plan
        4. Use the 'human_approval' tool to get approval for your plan before proceeding
        5. If rejected, ask for feedback and revise your approach
        
        Be thorough but concise. Always seek human approval for your recommendations.
        """,
        expected_output="A detailed analysis and approved action plan based on human feedback",
        agent=researcher,
        human_input=True  # This enables built-in HITL - agent will ask for feedback before finishing
    )
    
    # Task 2: Execute the approved plan
    execution_task = Task(
        description="""
        Based on the approved research and plan from the previous task:
        
        1. Review the approved action plan
        2. Break down the execution into clear steps
        3. Use 'human_approval' tool before executing any significant action
        4. Provide a summary of what was accomplished
        
        Always confirm with the human before taking major actions.
        """,
        expected_output="A comprehensive summary of executed actions and outcomes",
        agent=executor,
        human_input=True,  # Final human review before completion
        context=[research_task]  # Depends on research task
    )
    
    return [research_task, execution_task]


# ============================================
# Crew Assembly & Execution
# ============================================

def run_human_in_loop_agent():
    """Main function to run the human-in-the-loop crew."""
    
    print("\n" + "="*60)
    print("🤖 HUMAN-IN-THE-LOOP AGENT")
    print("="*60)
    print("\nThis agent will ask for your approval at key decision points.")
    print("You can approve, reject, or provide feedback at any time.\n")
    
    # Get user query
    user_query = input("👤 What would you like me to help you with?\n> ").strip()
    
    if not user_query:
        print("❌ No query provided. Exiting.")
        return
    
    print("\n🔄 Initializing agents...\n")
    
    try:
        # Initialize LLM
        llm = get_llm()
        
        # Create agents
        researcher, executor = create_agents(llm)
        
        # Create tasks
        tasks = create_tasks(researcher, executor, user_query)
        
        # Assemble the crew
        crew = Crew(
            agents=[researcher, executor],
            tasks=tasks,
            process=Process.sequential,  # Tasks run one after another
            verbose=True,
            memory=True,  # Enable memory for context retention
            respect_context_window=True
        )
        
        # Run the crew
        print("\n" + "="*60)
        print("🚀 STARTING CREW EXECUTION")
        print("="*60 + "\n")
        
        result = crew.kickoff()
        
        # Display final result
        print("\n" + "="*60)
        print("✅ FINAL RESULT")
        print("="*60)
        print(f"\n{result}")
        
        return result
        
    except ValueError as e:
        print(f"\n{e}")
        return None
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


# ============================================
# Entry Point
# ============================================

if __name__ == "__main__":
    run_human_in_loop_agent()
