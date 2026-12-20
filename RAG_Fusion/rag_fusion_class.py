import logging
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel,Field
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever

log_path = Path(__file__).parent / "rag_fusion.log"

logger = logging.getLogger("rag_fusion_logger")
logger.setLevel(logging.INFO)

if not logger.handlers:
    _file_handler = logging.FileHandler(log_path)
    _file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(_file_handler)

class RephrasedQuerySchema(BaseModel):
    rephrased_queries : list[str] = Field(...,description="List of rephrased-queries to be generated from the main query.")

class RAGFusion:
    """
    RAG Fusion is a retrieval-augmented generation (RAG) system that combines
    multiple-retrievers or Sub-Queries to enhance the retrieval process. It uses an ensemble of
    retrievers or Sub-Queries to retrieve relevant documents and then fuses the results to generate
    a final response.
    """
    def __init__(self,retriever:BaseRetriever,
                llm_chain : Runnable | None = None,
                num_rephrased_queries : int = 3,
                k : int = 5 ):
        self.retriever = retriever
        self.llm_chain = llm_chain
        self.num_rephrased_queries = num_rephrased_queries
        self.k = k

    @classmethod
    def _from_llm(cls,llm : Runnable,retriever:BaseRetriever,num_rephrased_queries : int = 3 , k : int = 5):

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that generates sub-queries from a main query to enhance retrieval."),
            ("human", "Given the main query: '{main_query}', generate {num_rephrased_queries} sub-queries that can be used to retrieve relevant documents.")
        ])

        structured_llm = llm.with_structured_output(RephrasedQuerySchema)

        llm_chain = prompt | structured_llm

        return cls(retriever=retriever,llm_chain=llm_chain,num_rephrased_queries=num_rephrased_queries,k=k)

    @classmethod
    def _from_retriever(cls,base_retrievers : list[BaseRetriever] , weights : list[float] , k : int = 5) :
        if not base_retrievers:
            raise ValueError("At least one retriever must be provided.")

        if not isinstance(base_retrievers, list):
            raise ValueError("base_retrievers must be a list of retriever instances.")
        ensemble = EnsembleRetriever(retrievers=base_retrievers,weights=weights)

        return cls(retriever = ensemble , k = k)

    def _generate_rephrased_queries(self,query:str) -> RephrasedQuerySchema:
        """
        Internal method to generate sub-queries using the llm_chain.
        """
        if not self.llm_chain:
            raise ValueError("LLM chain is not provided for generating sub-queries.")
        
        logger.info(f"Generating {self.num_rephrased_queries} rephrased-queries for main query: '{query}'")

        queries = self.llm_chain.invoke({'main_query' : query , 'num_rephrased_queries':self.num_rephrased_queries})

        logger.info(f"Generated sub-queries: {queries.rephrased_queries}")
        return queries.rephrased_queries

    def _get_retrieved_docs(self,queries : RephrasedQuerySchema) -> list[list[Document]]:

        retrieved_docs = []
        for query in queries :
            retrieved_docs.append(self.retriever.invoke(query))

        return retrieved_docs

    def _get_ensemble_retrieved_docs(self,query:str) -> list[Document]:

        return self.retriever.invoke(query)

    def _rerank_docs(self,all_docs : list[list[Document]]) -> list[Document]:
        """
        Internal method to perform Reciprocal Rank Fusion (RRF) on the retrieved documents.
        This is a simple implementation that ranks documents based on their relevance scores.
        """

        doc_scores : dict[str,tuple[float,Document]] = {} # {page_content : (reranked score , document object)}

        for retrieved_doc in all_docs :
            for rank,doc in enumerate(retrieved_doc,start=1):

                rrf_score = 1 / (60 + rank)
                key = doc.page_content

                if key in doc_scores.keys():
                    # document already present
                    prev_rank , dc = doc_scores[key]
                    doc_scores[key] = (prev_rank + rrf_score , dc)
                else :
                    doc_scores[key] = (rrf_score,doc)

           # Sort by accumulated score descending and return the documents
        docs_with_scores = doc_scores.values()
        # log the sorted results
        logger.info(f"RRF Scores with documents: {docs_with_scores}")
        sorted_docs = sorted(docs_with_scores, key=lambda x: x[0], reverse=True)

        return [doc for _,doc in sorted_docs]
                    

    def invoke(self,query : str) -> list[Document]:

        if self.llm_chain:
            # jab yeh rag fusion multi query retriever ke liye use ho raha ho tabhi
            rephrased_queries = self._generate_rephrased_queries(query)

            all_retrieved_docs = self._get_retrieved_docs(rephrased_queries)
            logger.info(f"Retrieved documents per sub-query: {[[doc.page_content[0:50] for doc in docs] for docs in all_retrieved_docs]}")

            fused_docs = self._rerank_docs(all_retrieved_docs)

            return fused_docs[:self.k]
        else :
            retrieved_docs = self._get_ensemble_retrieved_docs(query=query)

            return retrieved_docs[:self.k]

