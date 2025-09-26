from pinecone import Pinecone
from config import PINECONE_API_KEY, PINECONE_ENVIRONMENT, PINECONE_INDEX_NAME
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv 
import os
from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

load_dotenv()

# Load Hugging Face token from environment variable
hf_token = os.getenv("HUGGINGFACE_TOKEN")
if not hf_token:
    raise ValueError("HUGGINGFACE_TOKEN environment variable is not set.")


class PineconeManager:
    def __init__(self):
        pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
        #if PINECONE_INDEX_NAME not in pc.list_indexes():
        #    pc.create_index(PINECONE_INDEX_NAME, dimension=1024, metric="cosine")
        self.index = pc.Index(PINECONE_INDEX_NAME)
        self.embedding_model = SentenceTransformer('BAAI/bge-large-en-v1.5', use_auth_token=hf_token)
        self.batch_size = 50  # Adjust this number based on your average vector size
        self.response_cache = {}

    def store_embeddings(self, text_chunks, metadata=None):
        vectors = []
        
        for i, chunk in enumerate(text_chunks):
            embedding = self.embedding_model.encode(chunk, normalize_embeddings=True)
            embedding = embedding.tolist()  # Convert numpy array to list
            
            vector = {
                'id': f'chunk_{i}',
                'values': embedding,
                'metadata': {'text': chunk, **(metadata or {})}
            }
            vectors.append(vector)
            
            # Upload in batches to avoid size limit
            if len(vectors) >= self.batch_size:
                self._upsert_batch(vectors)
                vectors = []  # Clear the batch
        
        # Upload any remaining vectors
        if vectors:
            self._upsert_batch(vectors)

    def _upsert_batch(self, vectors):
        try:
            self.index.upsert(vectors=vectors)
        except Exception as e:
            print(f"Error upserting batch: {str(e)}")
            # If batch is still too large, reduce batch size and retry
            if len(vectors) > 1:
                mid = len(vectors) // 2
                self._upsert_batch(vectors[:mid])
                self._upsert_batch(vectors[mid:])

    def similarity_search(self, query, top_k=3):
        query_embedding = self.embedding_model.encode(query, normalize_embeddings=True)
        query_embedding = query_embedding.tolist()  # Convert numpy array to list
        
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        return [match.metadata['text'] for match in results.matches]

    def cache_augmented_generation(self, query):
        """
        Implements Cache-Augmented Generation (CAG) by checking the response cache
        before generating a new response.
        
        :param query: The input query
        :return: Cached response if available, otherwise a generated response
        """
        if query in self.response_cache:
            return self.response_cache[query]
        
        # If not cached, perform RAG and cache the result
        rag_response = self.retrieval_augmented_generation(query)
        self.response_cache[query] = rag_response
        return rag_response

    def retrieval_augmented_generation(self, query):
        """
        Implements Retrieval-Augmented Generation (RAG) by performing similarity search
        and generating a response based on retrieved documents.
        
        :param query: The input query
        :return: Generated response
        """
        retrieved_docs = self.similarity_search(query)
        # Combine retrieved documents and query for generation
        combined_input = f"Query: {query}\nContext: {' '.join(retrieved_docs)}"
        return genai.generate_text(combined_input)

    def compare_metrics(self, query, reference_text):
        """
        Compares the performance of CAG, RAG, and their combination using various metrics.
        
        :param query: The input query
        :param reference_text: The reference text for comparison
        :return: Dictionary containing scores for CAG, RAG, and both
        """
        cag_response = self.cache_augmented_generation(query)
        rag_response = self.retrieval_augmented_generation(query)
        
        # Initialize ROUGE scorer
        rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

        # Calculate metrics for CAG
        cag_em = int(cag_response == reference_text)  # Exact Match
        cag_bleu = sentence_bleu([reference_text.split()], cag_response.split())
        cag_meteor = meteor_score([reference_text], cag_response)
        cag_rouge = rouge.score(reference_text, cag_response)

        # Calculate metrics for RAG
        rag_em = int(rag_response == reference_text)  # Exact Match
        rag_bleu = sentence_bleu([reference_text.split()], rag_response.split())
        rag_meteor = meteor_score([reference_text], rag_response)
        rag_rouge = rouge.score(reference_text, rag_response)

        return {
            "CAG Metrics": {
                "Exact Match": cag_em,
                "BLEU": cag_bleu,
                "METEOR": cag_meteor,
                "ROUGE-1": cag_rouge['rouge1'].fmeasure,
                "ROUGE-2": cag_rouge['rouge2'].fmeasure,
                "ROUGE-L": cag_rouge['rougeL'].fmeasure
            },
            "RAG Metrics": {
                "Exact Match": rag_em,
                "BLEU": rag_bleu,
                "METEOR": rag_meteor,
                "ROUGE-1": rag_rouge['rouge1'].fmeasure,
                "ROUGE-2": rag_rouge['rouge2'].fmeasure,
                "ROUGE-L": rag_rouge['rougeL'].fmeasure
            }
        }
