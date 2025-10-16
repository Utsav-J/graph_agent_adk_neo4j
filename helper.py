from google.adk.agents import Agent
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session
from dotenv import load_dotenv, find_dotenv
import os

from typing import Optional, Dict, Any

def load_env():
    _ = load_dotenv(find_dotenv())

def get_api_key():
    load_env()
    API_KEY = os.getenv("GOOGLE_API_KEY")
    return API_KEY


def get_neo4j_import_dir():
    """Gets the neo4j import directory from an environment variable
    """
    load_env()
    neo4j_import_dir = os.getenv("NEO4J_IMPORT_DIR")
    return neo4j_import_dir

class AgentCaller:
    def __init__(self, agent:Agent, runner:Runner, user_id:str, session_id:str) -> None:
        self.agent = agent
        self.runner = runner
        self.user_id = user_id
        self.session_id = session_id
            
    async def get_session(self)->Session:
        sess = await self.runner.session_service.get_session(
            app_name=self.runner.app_name,
            user_id=self.user_id,
            session_id=self.session_id
        )
        if not sess:
            raise ValueError("Session failed creation")
        return sess
    
    async def call(self,query:str, verbose:bool=False):
        content = types.Content(role="user",parts=[types.Part(text=query)])
        final_response_text = "There was some error"

        async for event in self.runner.run_async(new_message=content, session_id=self.session_id, user_id=self.user_id,):
            if verbose:
                print(f"  [Event] Author: {event.author}, Type: {type(event).__name__}, Final: {event.is_final_response()}, Content: {event.content}")

            if event.is_final_response():
                if event.content and event.content.parts:
                    final_response_text = event.content.parts[0].text
                if event.actions and event.actions.escalate:
                    final_response_text = f"Agent escalated the task. {event.error_message or 'No specific message.'}"
                if event.author == self.agent.name:
                    break
            
            self.session  = self.runner.session_service.get_session(
                app_name=self.runner.app_name,
                user_id = self.user_id,
                session_id = self.session_id
            )
            print(f"<<< Agent Response: {final_response_text}")
        return final_response_text

async def make_agent_caller(agent:Agent, initial_state:Optional[Dict[str, Any]])->AgentCaller:
    session_service = InMemorySessionService()
    app_name = agent.name + "_app"
    user_id = agent.name + "_user"
    session_id = agent.name + "_session_01"

    await session_service.create_session(
        user_id=user_id,
        app_name=app_name,
        state=initial_state,
        session_id=session_id
    )

    runner = Runner(
        agent=agent,
        app_name=app_name,
        session_service=session_service
    )

    return AgentCaller(agent=agent, runner=runner, session_id=session_id, user_id=user_id)