import logging
from pathlib import Path
from langchain_core.runnables import Runnable
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from pydantic import BaseModel,Field

log_path = Path(__file__).parent / "hyde_logs.log"

handler = logging.FileHandler(log_path)
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter(
    fmt="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))

logger = logging.getLogger("hyde_logger")
logger.setLevel(logging.INFO)
logger.addHandler(handler)

class HYDEResponse(BaseModel):
    document : str = Field(...,description="A hypothetical document with extremely dense information which is relevant to query")

class CustomHYDE:

    def __init__(self,llm_chain : Runnable,retriever : BaseRetriever ):
        self.llm_chain = llm_chain
        self.retriever = retriever

    @classmethod
    def from_llm(cls,llm : Runnable , retriever : BaseRetriever):

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", (
                    "You are an expert document writer. Given a user query, your task is to generate a hypothetical document "
                    "that would directly and thoroughly answer the query. "
                    "The document should be written as if it were a real, authoritative passage retrieved from a knowledge base — "
                    "not a response to the user, but a self-contained piece of text that contains the answer. "
                    "Write in a factual, informative tone. Do not include phrases like 'Based on your query' or 'Here is a document'. "
                    "Output only the hypothetical document text, nothing else."
                )),
                ("human", "query: {query}")
            ]
        )

        structured_llm = llm.with_structured_output(HYDEResponse)

        llm_chain = prompt | structured_llm

        return cls(llm_chain = llm_chain , retriever = retriever)

    def _generate_hypothetical_document(self,query : str) -> HYDEResponse:

        hypo_doc = self.llm_chain.invoke(query)

        logger.info(f"Hypothetical document generated:\n{hypo_doc.document}")

        return hypo_doc.document

    def _get_relevant_documents(self,hypo_doc : HYDEResponse) -> list[Document]:

        doc_result = self.retriever.invoke(hypo_doc)

        return doc_result

    def invoke(self,query : str) -> list[Document]:

        hypo_doc = self._generate_hypothetical_document(query=query)

        retrieved_docs = self._get_relevant_documents(hypo_doc=hypo_doc)

        return retrieved_docs