# tools.py
from typing import Optional, List
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain.tools import tool




class UserQuery(BaseModel):
    query: str = Field(
        description="The full user query exactly same given by human to search the maintenance logs"
    )

class Filters(BaseModel):
    machine_id: Optional[str] = Field(
        default=None, description="Optional machine ID filter"
    )
    parts_used: Optional[List[str]] = Field(
        default=None, description="Optional parts used filter"
    )


def create_search_tool(vector_store, model, rawdocs):

    @tool
    def search_logs(ques: UserQuery) -> list[Document]:
        """
        Searches the maintenance logs for relevant information based on the query.
        """
        original_query = ques.query
        structured_model = model.with_structured_output(Filters)

        messages = [
            (
                "system",
                "Given a query, if machine_id or parts used are mentioned, "
                "For example machine id format is (Name - serial). "
                "Reference Ex: CNC-001. Extract them and provide as structured output. "
                "If not mentioned, return null for those fields."
            ),
            ("human", original_query),
        ]

        filters = structured_model.invoke(messages)

        mid = filters.machine_id
        parts_used = filters.parts_used

        meta = {}
        if mid:
            meta["machine_id"] = mid
        if parts_used:
            meta["parts_used"] = parts_used
        if mid is None and parts_used is None:
            meta = None

        retriever = vector_store.as_retriever(
            search_kwargs={"k": 3, "filter": meta}
        )

        retrieved_docs = retriever.invoke(original_query)

        parentlist = []
        for docs in retrieved_docs:
            parent_id = docs.metadata.get("parent_id", None)
            if parent_id:
                parentlist.append(parent_id.upper())

        full_retrieved_docs = []
        for orgdocs in rawdocs:
            pid = orgdocs.metadata.get("parent_id", "")
            if pid and pid.upper() in parentlist:
                full_retrieved_docs.append(orgdocs)

        return full_retrieved_docs

    return search_logs


def create_report_tool(llm_report,graph):

    @tool
    def generate_report() -> str:
        """
        Generate structured maintenance report from latest LangGraph state.
        """

        # 1️⃣ Get latest snapshot from graph
        config = {"configurable": {"thread_id": "1"}}
        state = graph.get_state(config)

        if not state or "messages" not in state.values:
            return "No conversation state found. please ask the user give proper context on what he/she wants to create report on"

        messages = state.values["messages"]

        # 2️⃣ Convert full conversation into text
        conversation_text = ""
        for msg in messages:
            role = msg.__class__.__name__
            content = getattr(msg, "content", "")
            conversation_text += f"\n[{role}] {content}"

        # 3️⃣ Let LLM structure report
        prompt = f"""
        You are a professional technical maintenance report generator.

        Below is the complete conversation of a machine failure discussion.

        Conversation:
        {conversation_text}

        Generate a structured report in this format:

        Report Name:

        Issue:
        Problem:
        Action Taken:
        Mitigation Result:

        Rules:
        explain the all sections elaboraetly in you own language
        """

        response = llm_report.invoke(prompt)
        print(response.content)
        return response.content

    return generate_report

