import os
import time 
from datetime import datetime
from typing import Any, Dict, List, Tuple 

import gradio as gr

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
RunnablePassthrough, RunnableParallel, RunnableLambda)

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma, FAISS 

import gradio_css
import gradio_html

from dotenv import load_dotenv

# Load Environment Variables 
load_dotenv() 


class AdvanceGradioRAG:
    def __init__(self) -> None:
        self.vector_store = {}
        self.rag_chains = {} 
        self.embeddings = {}
        self.llm_models = {}
        self.performance_metrics = []
        self.processed_files = []
        self.current_vs_type = "chroma"

        try:
            self.OPENAI_API_KEY = os.environ["OPENAI_API_KEY_GRADIO"]
        except KeyError:
            raise KeyError("OPENAI_API_KEY not found in environment variables.")
        
        try:
            self.GROQ_API_KEY = os.environ["GROQ_API_KEY_GRADIO"]
        except KeyError:
            raise KeyError("GROQ_API_KEY not found in environment variables.")


        self.setup_components() 

    def setup_components(self):
        try:
            # Intialize Embeddings 
            self.embeddings = {
                "standard": OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=self.OPENAI_API_KEY
                ),
                "large": OpenAIEmbeddings(
                    model="text-embedding-3-large",
                    api_key=self.OPENAI_API_KEY
                ),
                "ada": OpenAIEmbeddings(
                    model="text-embedding-ada-002",
                    api_key=self.OPENAI_API_KEY
                )
            }

            # Initialize multiple Groq Models 
            self.llm_models = {
                "OpenAI": ChatGroq(
                    api_key=self.GROQ_API_KEY ,
                    model="openai/gpt-oss-120b", 
                    temperature=0.3,
                    max_tokens=1024,
                    streaming=True
                ),
                "Qwen": ChatGroq(
                   api_key=self.GROQ_API_KEY ,
                    model="qwen/qwen3-32b", 
                    temperature=0.3,
                    max_tokens=1024,
                    streaming=True 
                ),
                "Llama": ChatGroq(
                   api_key=self.GROQ_API_KEY ,
                    model="llama-3.3-70b-versatile", 
                    temperature=0.3,
                    max_tokens=1024,
                    streaming=True 
                ),
            }

            # Intialize vector stores 
            self.setup_vectorstores()
            return True

        except Exception as e:
            print(f"Error initializing components: {str(e)}")
            return False 
        
    def setup_vectorstores(self):
        # Use OpenAI embeddings (1536 dimensions for text-embedding-3-small)
        embedding_func = self.embeddings["standard"]

        # ChromaDB
        self.vector_store["chroma"] = Chroma(
            persist_directory="./chroma_gradio",
            embedding_function=embedding_func
        )

        # FAISS (Error Handling)
        try:
            if os.path.exists("./faiss_gradio"):
                self.vector_store["faiss"] = FAISS.load_local(
                    folder_path="./faiss_gradio",
                    embeddings=embedding_func,
                    allow_dangerous_deserialization=True
                )
            else:
                # Create empty FAISS Index
                sample_text = ["Gradio-based RAG Application using Chroma + FAISS"]
                sample_embeddings = embedding_func.embed_documents(sample_text)
                self.vector_store["faiss"] = FAISS.from_embeddings(
                    [(sample_text[0], sample_embeddings[0])],
                    embedding_func
                )
        except Exception as e:
            print(f"FAISS initialization warning: {str(e)}")

    def format_docs(self, docs:List[Document])->str:
        formatted = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            content = doc.page_content 
            formatted.append(f"[Source: {source}]\n{content}")

        return "\n\n---\n\n".join(formatted)
    
    def create_advanced_prompt(self, style: str = "standard") -> ChatPromptTemplate:
        """Create optimized prompts for blazing fast responses"""
        prompts = {
            "standard": """You are an expert AI assistant analyzing documents. Provide  accurate, comprehensive answers.

            Context:
            {context}

            Question: {question}

            Answer:""",
            
            "detailed": """You are a thorough research assistant. Analyze the context deeply and provide comprehensive answers.

            Context:
            {context}

            Question: {question}

            Provide a detailed answer with:
            1. Direct response to the question
            2. Supporting evidence from context
            3. Key insights and implications

            Detailed Answer:""",
            
            "concise": """You are a precise AI assistant. Provide brief, direct answers.
            Context: {context}
            Question: {question}

            Concise Answer:"""
        }
        
        return ChatPromptTemplate.from_template(prompts.get(style, prompts["standard"]))

    
    def setup_lcel_chain(self, model_name:str="OpenAI", vector_store_type:str="chroma", 
    prompt_style:str="standard", use_mmr:bool=True)->None:
        vector_store = self.vector_store[vector_store_type]

        # Check if vectorstore has documents 
        try:
            if vector_store_type == "chroma":
                has_docs = hasattr(vector_store, "_collection") and vector_store._collection.count() > 0 
            elif vector_store_type == "faiss":
                has_docs = hasattr(vector_store, "docstore") and len(vector_store.docstore._dict) > 1 
            else:
                has_docs = False
        except Exception:
            has_docs = False
        
        if not has_docs:
            return 
        
        
        # Create FAST retriver with MMR
        retriever_kwargs = {
            "k": 6, # Top 6 chunks
            "fetch_k": 20, # Fetch 20 chunks for MMR
            "lambda_mult": 0.7 # Balance relevance.diversity
        }

        if use_mmr:
            retriever = vector_store.as_retriever(
                search_type="mmr", 
                search_kwargs=retriever_kwargs
            )
        else:
            retriever = vector_store.as_retriever(
                search_kwargs={"k":retriever_kwargs["k"]}
            )

        # Get LLM and prompt 
        llm = self.llm_models.get(model_name)
        if not llm:
            return
        
        prompt = self.create_advanced_prompt(prompt_style)

        # LCEL 
        chain_key = f"{model_name}_{vector_store_type}_{prompt_style}"

        basic_chain = (
            RunnableParallel({
            "context": retriever | RunnableLambda(self.format_docs),
            "question": RunnablePassthrough()
            }) | prompt | llm | StrOutputParser()
        )

        # Chain with sources for detailed responses 
        chain_with_sources = RunnableParallel({
            "answer": basic_chain,
            "source_documents": retriever,
            "question": RunnablePassthrough()
        })

        # Store both versions 
        self.rag_chains[chain_key] = {
            "basic": basic_chain,
            "with_sources": chain_with_sources,
            "streaming": basic_chain
        }

    def process_documents(self, files, chunk_strategy:str="standard", embedding_model:str = "standard"):
        if not files:
            return "No files uploaded", "", self.get_status_dict()
        
        try:
            # Optimized chunk strategies 
            chunk_strategies = {
                "standard": {"chunk_size": 1000, "overlap": 250},
                "small": {"chunk_size": 500, "overlap": 125},
                "large": {"chunk_size": 1500, "overlap": 425},
                "semantic": {"chunk_size":1000, "overlap":200, 
                "separators": ["\n\n", "\n", ". ", " "]},
            }

            strategy_config = chunk_strategies.get(chunk_strategy, chunk_strategies["standard"])

            all_documents = []
            file_info = []
            start_time = time.time()

            # Process files in parallel for speed
            for file_path in files:
                filename = os.path.basename(file_path)

                try:
                    if filename.endswith(".pdf"):
                        loader = PyPDFLoader(file_path)
                    elif filename.endswith(".txt"):
                        loader = TextLoader(file_path, encoding="utf-8")
                    else:
                        continue 

                    documents = loader.load()

                    # Add rich metadata
                    for index, doc in enumerate(documents):
                        doc.metadata.update({
                            "source": filename,
                            "upload_time": datetime.now().isoformat(),
                            "chunk_strategy": chunk_strategy,
                            "embedding_model": embedding_model
                        })

                    all_documents.extend(documents)
                    file_info.append(f"✅ {filename}: {len(documents)} pages.")
                except Exception as e:
                    file_info.append(f"❌ {filename}: {str(e)}")

            if not all_documents:
                return (
                    "No valid documents", 
                    "\n".join(file_info), 
                    self.get_status_dict()
                )
            # Split documents with optimized splitter 
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=strategy_config["chunk_size"],
                chunk_overlap=strategy_config["overlap"],
                length_function=len,
                separators=strategy_config.get("separators", ["\n\n", "\n", " ", ""])
            )

            split_documents = text_splitter.split_documents(all_documents)

            # Add to BOTH vector stores
            for vs_name, vs in self.vector_store.items():
                try:
                    if vs_name == "chroma":
                        vs.add_documents(split_documents)
                        vs.persist()
                    elif vs_name == "faiss":
                        vs.add_documents(split_documents)
                        vs.save_local("./faiss_gradio")
                except Exception as e:
                    print(f"Error adding to {vs_name}: {str(e)}")

            # Update processed files 
            self.processed_files.extend([os.path.basename(f) for f in files])

            # Setup LCEL chains for all model combinations 
            for model_name in self.llm_models.keys():
                for vs_type in ["chroma", "faiss"]:
                    for prompt_style in ["standard", "detailed", "concise"]:
                        self.setup_lcel_chain(model_name, vs_type, prompt_style)


            processing_time = time.time() - start_time 

            status = f"Processed {len(files)} files -> {len(split_documents)} chunks in {processing_time:.2f} seconds."
            status += f"\nUsing OpenAI Embeddings: {embedding_model}" 
            details = "\n".join(file_info)

            return status, details, self.get_status_dict()
              
        except Exception as e:
            return f"Error: {str(e)}", "", self.get_status_dict()
        

    def ask_question(self, question:str, history:List, 
    model_name:str="GROQ", vector_store_type:str="chroma", 
    prompt_style:str="standard", streaming:bool=False):
        if not question.strip():
            return history, ""

        self.current_vs_type = vector_store_type
        chain_key = f"{model_name}_{vector_store_type}_{prompt_style}"

        # Setup chain if not exists 
        if chain_key not in self.rag_chains:
            self.setup_lcel_chain(model_name, vector_store_type, prompt_style)

        chains = self.rag_chains.get(chain_key)
        if not chains:
            response = "📂 Please upload and process documents first."
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": response})
            return history, ""
        
        try:
            if streaming:
                response = f"🎬**Streaming Response** (Model: {model_name})\n\n"

                start_time = time.time()
                for chunk in chains["streaming"].stream(question):
                    response += chunk
                response_time = time.time() - start_time 

                response += f"\n\n **Streamed In** {response_time:.2f} seconds"
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": response})
                return history, ""
            
            else:
                start_time = time.time()
                result = chains["with_sources"].invoke(question)
                response_time = time.time() - start_time

                answer = result["answer"]
                sources = result.get("source_documents", [])

                # Track performance metrics 
                metric = {
                    "timestamp": datetime.now().isoformat(),
                    "question": question,
                    "model": model_name,
                    "vector_store": vector_store_type,
                    "prompt_style": prompt_style,
                    "response_time": response_time,
                    "answer_length": len(answer),
                    "num_sources": len(sources),
                    "using_lcel": True,
                    "embedding_type": "OpenAI"
                }
                self.performance_metrics.append(metric)

                # Format response
                response = f"{answer}\n\n"
                response += f"**Response Time:** {response_time:.2f} seconds | "
                response += f"Model: {model_name} | Store: {vector_store_type} | Style: {prompt_style}\n"

                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": response})
                return history, ""

        except Exception as e:
            error_response = f"❌ Error: {str(e)}"
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": error_response})
            return history, ""
        

    def get_status_dict(self)->Dict[str,Any]:
        status = {}

        for vs_name, vs in self.vector_store.items():
            try:
                if vs_name == "chroma":
                    count = vs._collection.count() if hasattr(vs, "_collection") else 0
                elif vs_name == "faiss":
                    count = max(0, len(vs.docstore._dict)-1) if hasattr(vs, "docstore") else 0
                else:
                    count = 0
                status[vs_name] = count
            except Exception:
                status[vs_name] = 0

        return status

    def clear_database(self)->Tuple:
        try:
            for vs_name, vs in self.vector_store.items():
                if vs_name == "chroma" and hasattr(vs, "_collection"):
                    vs._collection.delete()
                elif vs_name == "faiss" and hasattr(vs, "docstore"):
                    vs.docstore._dict.clear()

            self.setup_vectorstores()
            self.rag_chains.clear()
            self.processed_files = []
            self.performance_metrics = []

            return ("✅ All databases cleared successfully", {"status": "success", "action":"cleared"})
        except Exception as e:
            return (f"❌ Error: {str(e)}", {"status": "error", "action":"failed"})
        
# Intialize the RAG system 
blazing_rag = AdvanceGradioRAG()

def ui():
    with gr.Blocks(
        title="⚡BLAZING FAST RAG⚡",
        theme=gr.themes.Soft(primary_hue="purple", secondary_hue="indigo"),
        css= gradio_css.css_prop
    ) as demo:
        # Header 
        gr.Markdown(gradio_html.header)

        # Main interface tabs 
        with gr.Tabs():
            # Chat Interface 
            with gr.TabItem("💬 Chat Interface"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                        label="⚡Blazing Fast Responses",
                        height=500,
                        elem_id="chatbot",
                        type="messages"
                        )

                        with gr.Row():
                            question_input = gr.Textbox(
                                label="Ask your question",
                                placeholder="Type your question here... (Press Enter to send)",
                                lines=2,
                                scale=4
                            )
                            ask_btn = gr.Button(
                                "⚡ Ask",
                                variant="primary",
                                scale=1
                            )

                    with gr.Column(scale=1):
                        gr.HTML("<h3>🔧Configuration</h3>")

                        model_dropdown = gr.Dropdown(
                            choices=list(blazing_rag.llm_models.keys()),
                            value=list(blazing_rag.llm_models.keys())[0], 
                            label="🤖 Select Model",
                            interactive=True
                        )

                        vector_store_dropdown = gr.Dropdown(
                            choices=["chroma", "faiss"],
                            value="chroma", 
                            label="💾 Vector Store", 
                            interactive=True
                        )

                        prompt_style = gr.Radio(
                            choices=["standard", "detailed", "concise"],
                            value="standard", 
                            label="😎 Prompt Style", 
                            interactive=True
                        )

                        streaming_checkbox = gr.Checkbox(
                            value=False,
                            label="⚡ Enable streaming", 
                            info="Stream responses for faster perceived speed"
                        )

                        gr.HTML("<h3>🔥 Quick Question</h3>")
                        quick_btns = [
                            gr.Button("🧙‍♂️ Summary", size="sm"),
                            gr.Button("🔎 Methods", size="sm"),
                            gr.Button("💡 Insights", size="sm"),
                            gr.Button("📊 Data", size="sm")
                        ]

            # Document Manager 
            with gr.TabItem("📁 Document Manager"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML("<h3>⬆️ Upload Documents</h3>")

                        file_upload = gr.File(
                            label="Select Files", 
                            file_count="multiple", 
                            file_types=[".pdf", ".txt"]
                        )

                        chunk_strategy = gr.Dropdown(
                            choices=["standard", "small", "large", "semantic"],
                            value="standard",
                            label="📄 Chunk Strategy", 
                            interactive=True
                        )

                        process_btn = gr.Button(
                            "⚡Process @ Blazing Speed⚡",
                            variant="primary",
                            size="lg"
                        )

                        clear_btn = gr.Button(
                            "🗑️ Clear Database", 
                            variant="secondary"
                        )

                    with gr.Column(scale=2):
                        gr.HTML("<h3>📄 Results</h3>")

                        process_status = gr.Textbox(
                            label="Status", 
                            lines=2,
                            interactive=False
                        )

                        process_details = gr.Textbox(
                            label="Details", 
                            lines=8,
                            interactive=False
                        )

                        clear_status = gr.Textbox(
                            label="Clear Status", 
                            lines=1,
                            interactive=False
                        )

        # Quick Questions 
        quick_questions = [
            "Provide a comprehensive summary of all key poinys and main findings.",
            "What methodologies, approches, or frameworks are discueed?",
            "What are the most significant insights, conclusions or recommendations?",
            "Extract and summarize all quantitative data, statistics or metrics."
        ]

        # Event Handlers
        def chat_handler(question, history, model_name, vector_store_type, prompt_style, streaming):
            return blazing_rag.ask_question(
                question=question,
                history=history,
                model_name=model_name,
                vector_store_type=vector_store_type,
                prompt_style=prompt_style,
                streaming=streaming
            )
        
        def process_handler(files, strategy):
            status, details, status_dict = blazing_rag.process_documents(
                files=files,
                chunk_strategy=strategy
            )
            return status, details, status_dict
        
        def clear_handler():
            clear_msg, status_dict = blazing_rag.clear_database()
            return clear_msg, status_dict, []
        
        # Connect Events
        ask_btn.click(chat_handler, 
        inputs=[question_input, chatbot, model_dropdown, vector_store_dropdown, prompt_style, streaming_checkbox], 
        outputs=[chatbot, question_input]
        )

        question_input.submit(
            chat_handler,
            inputs=[question_input, chatbot, model_dropdown, vector_store_dropdown, prompt_style, streaming_checkbox], 
            outputs=[chatbot, question_input]
        )

        # Note: process_handler returns 3 values but we only use 2 in the UI
        process_btn.click(
            lambda files, strategy: blazing_rag.process_documents(files, strategy)[:2],
            inputs=[file_upload, chunk_strategy],
            outputs=[process_status, process_details]
        )

        clear_btn.click(
            clear_handler,
            outputs=[clear_status, chatbot]
        )

        # Quick question buttons 
        for i, btn in enumerate(quick_btns):
            btn.click(
                lambda q= quick_questions[i]:q,
                outputs=[question_input]
            )

        # Footer 
        gr.HTML(gradio_html.footer)

    return demo

def main():
    demo = ui()

    demo.launch(
        server_name="0.0.0.0", 
        server_port=7861,
        share=True, 
        debug=True,
        show_error=True,
        inbrowser=True
    )

if __name__ == "__main__":
    main()