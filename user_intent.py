import asyncio
from google.adk.agents import Agent
from google.adk.runners import Runner
from neo4j_for_adk import graphdb, tool_success, tool_error
from google.adk.tools import ToolContext
from helper import make_agent_caller
import warnings
warnings.filterwarnings("ignore")

# define the role and goal for the user intent agent
agent_role_and_goal = """
    You are an expert at knowledge graph use cases. 
    Your primary goal is to help the user come up with a knowledge graph use case.
"""
# give the agent some hints about what to say
agent_conversational_hints = """
    If the user is unsure what to do, make some suggestions based on classic use cases like:
    - social network involving friends, family, or professional relationships
    - logistics network with suppliers, customers, and partners
    - recommendation system with customers, products, and purchase patterns
    - fraud detection over multiple accounts with suspicious patterns of transactions
    - pop-culture graphs with movies, books, or music
"""
# describe what the output should look like
agent_output_definition = """
    A user goal has two components:
    - kind_of_graph: at most 3 words describing the graph, for example "social network" or "USA freight logistics"
    - description: a few sentences about the intention of the graph, for example "A dynamic routing and delivery system for cargo." or "Analysis of product dependencies and supplier alternatives."
"""
# specify the steps the agent should follow
agent_chain_of_thought_directions = """
    Think carefully and collaborate with the user:
    1. Understand the user's goal, which is a kind_of_graph with description
    2. Ask clarifying questions as needed
    3. When you think you understand their goal, use the 'set_perceived_user_goal' tool to record your perception
    4. Present the perceived user goal to the user for confirmation
    5. If the user agrees, use the 'approve_perceived_user_goal' tool to approve the user goal. This will save the goal in state under the 'approved_user_goal' key.
"""

complete_agent_instructions = f"""
{agent_role_and_goal}
{agent_conversational_hints}
{agent_output_definition}
{agent_chain_of_thought_directions}
"""


PERCEIVED_USER_GOAL = "perceived_user_goal"
APPROVED_USER_GOAL = "approved_user_goal"

def set_perceived_user_goal(kind_of_graph:str, graph_description:str, tool_context:ToolContext):
    """Sets the perceived user's goal, including the kind of graph and its description.
    
    Args:
        kind_of_graph: 2-3 word definition of the kind of graph, for example "recent US patents"
        graph_description: a single paragraph description of the graph, summarizing the user's intent
    """
    user_goal_data = {
        "kind_of_graph":kind_of_graph,
        "graph_description":graph_description
    }
    tool_context.state[PERCEIVED_USER_GOAL] = user_goal_data
    return tool_success(PERCEIVED_USER_GOAL, user_goal_data)


def approve_perceived_user_goal(tool_context:ToolContext):
    """Upon approval from user, will record the perceived user goal as the approved user goal.
    
    Only call this tool if the user has explicitly approved the perceived user goal.
    """
    if PERCEIVED_USER_GOAL not in tool_context.state:
        return tool_error("perceived user goal was not set")
    tool_context.state[APPROVED_USER_GOAL] = tool_context.state[PERCEIVED_USER_GOAL]
    return tool_success(APPROVED_USER_GOAL, tool_context.state[PERCEIVED_USER_GOAL])

user_intent_agent_tools = [set_perceived_user_goal, approve_perceived_user_goal]

user_intent_agent = Agent(
    name="user_intent_agent",
    model="gemini-2.5-flash",
    description="Helps the user ideate on the knowledge graph use case",
    instruction=complete_agent_instructions,
    tools=user_intent_agent_tools
)

print("user intent agent has been created")
user_intent_agent_caller = asyncio.run(make_agent_caller(agent=user_intent_agent,initial_state={}))
session_start = asyncio.run(user_intent_agent_caller.get_session())
print("Session has been started")
print(session_start.state)

async def run_conversation():
    await user_intent_agent_caller.call("I'd like a bill of materials graph (BOM graph) which includes all levels from suppliers to finished product, which can support root-cause analysis.")
    if PERCEIVED_USER_GOAL not in session_start.state:
        await user_intent_agent_caller.call("""I'm concerned about possible manufacturing or supplier issues.""")
    await user_intent_agent_caller.call("Approve that goal.",True)

asyncio.run(run_conversation())
session_end = asyncio.run(user_intent_agent_caller.get_session())
