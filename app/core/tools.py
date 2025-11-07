# app/core/tools.py

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from app.core.llm import get_vectorstore,llm
class AnswerOutput(BaseModel):
    answer: str = Field(..., description="Final concise answer to the user query")
    context_used: str = Field(..., description="Portion of document used for generating the answer")
    source_count: int = Field(..., description="Number of document chunks referenced")

def rag_tool_fn(query: str, k: int = 4):
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)

    if not docs:
        return {"answer": "No relevant content found.", "context_used": "", "source_count": 0}

    context = "\n\n".join([
        f"[Page {d.metadata.get('page_number', '?')}] {d.page_content}"
        for d in docs])

    parser = PydanticOutputParser(pydantic_object=AnswerOutput)

    prompt = PromptTemplate(
        template=(
            "Use only the context below to answer the question.\n"
            "Respond in the format provided.\n\n"
            "Context:\n{context}\n\n"
            "Question:\n{query}\n\n"
            "{format_instructions}"
        ),
        input_variables=["context", "query"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    formatted_prompt = prompt.format(context=context, query=query)
    response = llm.invoke(formatted_prompt)
    return parser.parse(response.content).model_dump()


class SummaryOutput(BaseModel):
    summary: str = Field(..., description="Generated summary text")
    summary_type: str = Field(..., description="Concise, detailed, or custom type")
    key_points: list[str] = Field(default_factory=list, description="Bullet list of important insights")

def summarizer_tool_fn(summary_type: str = "concise"):
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": 8})
    docs = retriever.get_relevant_documents(" ")
    combined_text = "\n\n".join([
    f"[Page {d.metadata.get('page_number', '?')}] {d.page_content}"
    for d in docs])
    parser = PydanticOutputParser(pydantic_object=SummaryOutput)

    prompt = PromptTemplate(
        template=(
            "Summarize the following text in a {summary_type} way.\n"
            "Return the summary and 3-5 key points in structured JSON.\n\n"
            "{format_instructions}\n\n"
            "Text:\n{text}"
        ),
        input_variables=["text", "summary_type"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    formatted_prompt = prompt.format(text=combined_text, summary_type=summary_type)
    response = llm.invoke(formatted_prompt)
    return parser.parse(response.content).model_dump()

class ExtractionOutput(BaseModel):
    names: list[str] = Field(default_factory=list, description="Names or organizations found")
    dates: list[str] = Field(default_factory=list, description="Dates found in text")
    amounts: list[str] = Field(default_factory=list, description="Amounts, totals, or figures")

def extractor_tool_fn(extraction_spec: str = "names, dates, and amounts"):
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": 12})
    docs = retriever.get_relevant_documents(" ")
    combined_text = "\n\n".join([
        f"[Page {d.metadata.get('page_number', '?')}] {d.page_content}"
        for d in docs])
    parser = PydanticOutputParser(pydantic_object=ExtractionOutput)
    prompt = PromptTemplate(
        template=(
            "Extract {extraction_spec} from the following text and output valid JSON.\n\n"
            "{format_instructions}\n\n"
            "Text:\n{text}"
        ),
        input_variables=["text", "extraction_spec"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    formatted_prompt = prompt.format(text=combined_text, extraction_spec=extraction_spec)
    response = llm.invoke(formatted_prompt)
    return parser.parse(response.content).model_dump()
