import os
from haystack.dataclasses import Document
from haystack import Pipeline
from haystack.components.preprocessors import DocumentSplitter
from docling.document_converter import DocumentConverter

def _extract_metadata(file_path):
    """
    Trích xuất metadata cơ bản từ đường dẫn tệp tin.
    """
    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    processed_time = str(os.path.getmtime(file_path))
    return {
        "source_file": filename,
        "file_path": file_path,
        "file_type": ext,
        "processed_time": processed_time,
    }

def _convert_and_create_documents(file_path, metadata):
    """
    Chuyển đổi tệp tin và tạo các đối tượng Document của Haystack.
    """
    try:
        converter = DocumentConverter()
        result = converter.convert(file_path)
        doc = result.document
    except Exception as e:
        raise ValueError(f"Lỗi khi tải tài liệu {metadata['source_file']}: {str(e)}")

    if not doc:
        raise ValueError(f"Tài liệu {metadata['source_file']} không có nội dung hoặc không thể đọc được")

    documents = []
    # Xử lý PDF (nếu có pages)
    if doc.pages:
        for page_no in sorted(doc.pages.keys()):
            content = doc.export_to_markdown(page_no=page_no)
            if content.strip():
                page_meta = {**metadata, "page_number": page_no}
                documents.append(Document(content=content, meta=page_meta))
    # Xử lý các loại tài liệu khác
    else:
        content = doc.export_to_markdown()
        if content.strip():
            page_meta = {**metadata, "page_number": "N/A"}
            documents.append(Document(content=content, meta=page_meta))

    if not documents:
        raise ValueError(f"Tài liệu {metadata['source_file']} không có nội dung sau khi chuyển đổi")

    return documents

def ingest_document(file_path: str):
    """
    Đọc, chuyển đổi, chia nhỏ và gán metadata cho tài liệu.
    
    Args:
        file_path (str): Đường dẫn đến tệp tin cần xử lý.
    
    Returns:
        list[Document]: Danh sách các chunks tài liệu đã được xử lý.
    
    Raises:
        FileNotFoundError: Nếu tệp không tồn tại.
        ValueError: Nếu tài liệu không thể được xử lý hoặc không có nội dung.
        Exception: Các lỗi khác không xác định.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Tệp tin không tồn tại tại đường dẫn: {file_path}")

    try:
        # Bước 1: Trích xuất metadata ban đầu
        metadata = _extract_metadata(file_path)

        # Bước 2: Chuyển đổi và tạo đối tượng documents
        documents = _convert_and_create_documents(file_path, metadata)
        
        # Bước 3: Chia nhỏ documents thành chunks
        text_splitter = DocumentSplitter(split_by="sentence", split_length=500, split_overlap=50)
        text_splitter.warm_up()
        chunks = text_splitter.run(documents)["documents"]

        # Bước 4: Thêm metadata bổ sung cho từng chunk
        if not chunks:
             raise ValueError(f"Không thể tạo chunks từ tài liệu {metadata['source_file']}")
        
        for i, chunk in enumerate(chunks):
            chunk.meta.update({
                "chunk_index": i,
                "chunk_size": len(chunk.content),
                "total_chunks": len(chunks),
            })
            
        return chunks
        
    except (ValueError, KeyError, TypeError, PermissionError) as e:
        raise e
    except Exception as e:
        raise Exception(f"Lỗi không xác định khi xử lý tài liệu {file_path}: {str(e)}")

# Ví dụ sử dụng
if __name__ == '__main__':
    try:
        # Giả định có một tệp PDF tên là 'example.pdf' trong cùng thư mục
        file_path = "documents/bao_cao_tai_chinh.pdf"
        processed_chunks = ingest_document(file_path)
        print(f"Xử lý thành công {len(processed_chunks)} chunks từ tệp {file_path}")
        for chunk in processed_chunks[:3]:
            print("---")
            print(f"Chunk Index: {chunk.meta.get('chunk_index')}")
            print(f"Page Number: {chunk.meta.get('page_number')}")
            print(f"Content:\n{chunk.content[:200]}...")
            
    except (FileNotFoundError, ValueError) as e:
        print(f"Lỗi: {e}")
    except Exception as e:
        print(f"Lỗi tổng quát: {e}")
