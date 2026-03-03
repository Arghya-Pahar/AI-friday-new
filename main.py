# main.py

from ingestion import IngestionPipeline
from ingestion import GetModel
from tools import create_search_tool,create_report_tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


def main():

    pipeline = IngestionPipeline("historylogs.json")
    modelobj=GetModel()
    rawdocs = pipeline.load_documents()
    vector_store = pipeline.build_vector_store()
    model = modelobj.load_model()
    checkpointer = InMemorySaver()
    agent = create_agent(
    model,
    tools=[],
    checkpointer=checkpointer
    )

# Step 2: graph reference
    graph = agent
    search_tool = create_search_tool(vector_store, model, rawdocs)
    report_tool = create_report_tool(model,graph)
    tools = [search_tool,report_tool]
    agent = create_agent(
        model,
        tools=tools,
        checkpointer=checkpointer,
    )
    
    config = {"configurable": {"thread_id": "1"}}

    # -----------------------------
    # EXECUTION LOOP
    # -----------------------------
    i = 2
    while i:
        # user_query = "provide me the the log of GEN-02 machine"
        user_query=input("Enter :")

        messages = {
            "messages": [
                {
                    "role": "user",
                    "content": user_query,
                }
            ]
        }

        final_response = agent.invoke(messages, config)
        # print(final_response.content)

        i -= 1


if __name__ == "__main__":
    main()