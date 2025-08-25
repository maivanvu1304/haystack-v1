from docling.document_converter import DocumentConverter
from haystack import Document
from haystack.components.preprocessors import DocumentSplitter
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack.components.embedders import OpenAIDocumentEmbedder
from dotenv import load_dotenv

load_dotenv()
# doc = Document(content="Moonlight shimmered softly. Wolves howled nearby. Night enveloped everything.")
source = "https://arxiv.org/pdf/2408.09869"  # document per local path or URL
converter = DocumentConverter()
result_converter = converter.convert(source)
doc = Document(content=result_converter.document.export_to_markdown(), meta={"source": source})

splitter = DocumentSplitter(split_by="sentence", split_length=100, split_overlap=20)
document_store = QdrantDocumentStore(url="http://localhost:6333", index="my_documents1", )
embedder = OpenAIDocumentEmbedder(model="text-embedding-3-small",dimensions=768)

splitter.warm_up()
# embedder.warm_up()
result = splitter.run(documents=[doc])
documents_to_embed = result["documents"]

# 2. Embed the documents
embedded_documents = embedder.run(documents=documents_to_embed)["documents"]

# 3. Write the embedded documents to the Qdrant store
document_store.write_documents(documents=embedded_documents)
print("\nCác document đã được chia nhỏ:")
for doc_chunk in result["documents"]:
    print(f"Content: '{doc_chunk.content}'")
    print("-" * 20)
print(f"Đã lưu thành công {len(embedded_documents)} tài liệu vào Qdrant.")