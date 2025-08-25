import os
import shutil
import gradio as gr
from docling.document_converter import DocumentConverter
from haystack import Pipeline
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.dataclasses import Document
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack.components.writers import DocumentWriter
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from dotenv import load_dotenv

load_dotenv()

# Cấu hình
DOCUMENTS_DIR = "documents"
os.makedirs(DOCUMENTS_DIR, exist_ok=True)

# Khởi tạo các components một lần
CONVERTER = DocumentConverter()
TEXT_SPLITTER = DocumentSplitter(
    split_by="word",
    split_length=100,
    split_overlap=10
)
document_store = QdrantDocumentStore(url="http://localhost:6333", index="my_documents2")
DOCUMENT_EMBEDDER = OpenAIDocumentEmbedder(model="text-embedding-3-small", dimensions=768)
TEXT_EMBEDDER = OpenAITextEmbedder()
RETRIEVER = QdrantEmbeddingRetriever(document_store=document_store)
PROMPT_BUILDER = PromptBuilder(template="""
    Sử dụng thông tin sau để trả lời câu hỏi.
    Thông tin:
    {% for doc in documents %}
        {{ doc.content }}
    {% endfor %}
    Câu hỏi: {{ question }}
    Câu trả lời:
""")
LLM_GENERATOR = OpenAIGenerator()


indexing_pipeline = Pipeline()
indexing_pipeline.add_component("document_embedder", DOCUMENT_EMBEDDER)
indexing_pipeline.add_component("writer", DocumentWriter(document_store=document_store))
indexing_pipeline.connect("document_embedder.documents", "writer.documents")

# Pipeline truy vấn (Query Pipeline)
query_pipeline = Pipeline()
query_pipeline.add_component("text_embedder", TEXT_EMBEDDER)
query_pipeline.add_component("retriever", RETRIEVER)
query_pipeline.add_component("prompt_builder", PROMPT_BUILDER)
query_pipeline.add_component("llm", LLM_GENERATOR)
query_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
query_pipeline.connect("retriever.documents", "prompt_builder.documents")
query_pipeline.connect("prompt_builder.prompt", "llm.prompt")

def process_file_and_question(file_obj, question):
    if file_obj:
        # Xử lý file mới
        file_path = os.path.join(DOCUMENTS_DIR, os.path.basename(file_obj.name))
        shutil.copyfile(file_obj.name, file_path)

        try:
            # 1. Chuyển đổi tài liệu bằng docling
            result = CONVERTER.convert(file_path)
            doc = result.document
            
            # 2. Tạo Haystack Documents
            documents_to_embed = []
            if doc and doc.pages:
                for page_no in sorted(doc.pages.keys()):
                    meta = {
                        "source_file": os.path.basename(file_path),
                        "file_path": file_path,
                        "page_number": page_no,
                    }
                    documents_to_embed.append(Document(content=doc.export_to_markdown(page_no=page_no), meta=meta))
            elif doc:
                documents_to_embed.append(Document(content=doc.export_to_markdown(), meta={"source_file": os.path.basename(file_path)}))
            
            if not documents_to_embed:
                return "Không thể xử lý tài liệu. Vui lòng kiểm tra lại file.", None

            # 3. Chia nhỏ tài liệu bằng Haystack DocumentSplitter
            chunks = TEXT_SPLITTER.run(documents=documents_to_embed)["documents"]
            
            if chunks:
                # Chạy pipeline chỉ với embedder và writer
                indexing_pipeline.run(data={"document_embedder": {"documents": chunks}})
                return "Đã xử lý tài liệu thành công. Bây giờ bạn có thể đặt câu hỏi.", None
            else:
                return "Không thể xử lý tài liệu sau khi chia nhỏ. Vui lòng kiểm tra lại file.", None
                
        except Exception as e:
            return f"Lỗi khi xử lý tài liệu: {str(e)}", None

    # Nếu chỉ có câu hỏi
    if question:
        try:
            result = query_pipeline.run(
                data={"text_embedder": {"text": question}, "prompt_builder": {"question": question}}
            )
            final_answer = result["llm"]["replies"][0]
            retrieved_docs = result["retriever"]["documents"]
            doc_info = "\n\n--- Nguồn tài liệu ---\n" + "\n".join([f"- {doc.meta.get('source_file')} (Trang {doc.meta.get('page_number', 'N/A')})" for doc in retrieved_docs])
            return final_answer, doc_info
        except Exception as e:
            return f"Lỗi khi tìm câu trả lời: {str(e)}", None

    return "Vui lòng tải lên một file hoặc nhập câu hỏi.", None
    
with gr.Blocks(title="Document AI with Haystack") as demo:
    gr.Markdown("# Chat với Tài liệu của bạn")
    
    with gr.Row():
        file_input = gr.File(label="Tải tài liệu lên (.pdf, .docx, .txt)", file_types=[".pdf", ".docx", ".txt"])
        question_input = gr.Textbox(label="Nhập câu hỏi của bạn")
    
    submit_button = gr.Button("Gửi")
    answer_output = gr.Markdown(label="Câu trả lời")
    retrieved_docs_output = gr.Markdown(label="Nguồn tài liệu")
    
    submit_button.click(
        fn=process_file_and_question,
        inputs=[file_input, question_input],
        outputs=[answer_output, retrieved_docs_output]
    )

if __name__ == "__main__":
    demo.launch()