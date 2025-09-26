import streamlit as st
from llm.gemini_operations import GeminiChat
from database.pinecone_operations import PineconeManager
from utils.pdf_processor import PDFProcessor
from utils.chat_memory import ChatMemory

def initialize_session_state():
    if "chat_memory" not in st.session_state:
        st.session_state.chat_memory = ChatMemory()  # Ensure correct instantiation

    if "gemini_chat" not in st.session_state:
        st.session_state.gemini_chat = GeminiChat()

    if "pinecone_manager" not in st.session_state:
        st.session_state.pinecone_manager = PineconeManager()

    if "pdf_text" not in st.session_state:
        st.session_state.pdf_text = None


def main():
    st.title("Chatbot with PDF Knowledge")
    initialize_session_state()

    # Tabs for Chat and Metrics
    tab1, tab2 = st.tabs(["Chat", "Metrics"])

    with tab1:
        # PDF Upload Section
        st.sidebar.header("Upload PDF")
        pdf_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")
        
        if pdf_file and st.sidebar.button("Process PDF"):
            with st.spinner("Processing PDF..."):
                # Extract and process PDF
                pdf_processor = PDFProcessor()
                text = pdf_processor.extract_text(pdf_file)
                st.session_state.pdf_text = text  # Store extracted text in session state
                
                chunks = pdf_processor.create_chunks(text)
                st.session_state.pinecone_manager.store_embeddings(
                    chunks, metadata={"source": pdf_file.name}
                )
                st.success("PDF processed successfully!")

        # Chat Interface
        st.write("Chat History:")
        for message in st.session_state.chat_memory.get_history():
            with st.chat_message(message["role"]):
                st.write(message["content"])

        user_input = st.chat_input("Type your message here...")
        
        if user_input:
            # Display user message
            with st.chat_message("user"):
                st.write(user_input)
            st.session_state.chat_memory.add_message("user", user_input)

            # Search for relevant context in Pinecone
            relevant_chunks = st.session_state.pinecone_manager.similarity_search(user_input)
            context = "\n".join(relevant_chunks) if relevant_chunks else None

            # Get response from Gemini
            response = st.session_state.gemini_chat.get_response(user_input, context)

            # Display assistant response
            with st.chat_message("assistant"):
                st.write(response)
            st.session_state.chat_memory.add_message("assistant", response)

    with tab2:
        st.subheader("Metrics Comparison")
        if st.session_state.pdf_text:
            reference_text = st.session_state.pdf_text
            query = st.text_input("Enter your query for metrics comparison:")
            metric_option = st.selectbox("Select Metrics to Display:", ["CAG", "RAG", "Both"])

            if query:
                metrics = st.session_state.pinecone_manager.compare_metrics(query, reference_text)
                
                if metric_option == "CAG":
                    st.write("CAG Metrics:")
                    st.write(f"Exact Match: {metrics['CAG Metrics']['Exact Match']}")
                    st.write(f"BLEU: {metrics['CAG Metrics']['BLEU']:.4f}")
                    st.write(f"METEOR: {metrics['CAG Metrics']['METEOR']:.4f}")
                    st.write(f"ROUGE-L: {metrics['CAG Metrics']['ROUGE-L']:.4f}")
                elif metric_option == "RAG":
                    st.write("RAG Metrics:")
                    st.write(f"Exact Match: {metrics['RAG Metrics']['Exact Match']}")
                    st.write(f"BLEU: {metrics['RAG Metrics']['BLEU']:.4f}")
                    st.write(f"METEOR: {metrics['RAG Metrics']['METEOR']:.4f}")
                    st.write(f"ROUGE-L: {metrics['RAG Metrics']['ROUGE-L']:.4f}")
                elif metric_option == "Both":
                    st.write("Combined Metrics:")
                    combined_score = {
                        "Exact Match": (metrics['CAG Metrics']['Exact Match'] + metrics['RAG Metrics']['Exact Match']) / 2,
                        "BLEU": (metrics['CAG Metrics']['BLEU'] + metrics['RAG Metrics']['BLEU']) / 2,
                        "METEOR": (metrics['CAG Metrics']['METEOR'] + metrics['RAG Metrics']['METEOR']) / 2,
                        "ROUGE-L": (metrics['CAG Metrics']['ROUGE-L'] + metrics['RAG Metrics']['ROUGE-L']) / 2
                    }
                    st.write(f"Exact Match: {combined_score['Exact Match']}")
                    st.write(f"BLEU: {combined_score['BLEU']:.4f}")
                    st.write(f"METEOR: {combined_score['METEOR']:.4f}")
                    st.write(f"ROUGE-L: {combined_score['ROUGE-L']:.4f}")
        else:
            st.warning("Please upload and process a PDF to enable metrics comparison.")

if __name__ == "__main__":
    main()
