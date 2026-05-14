from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    history: list = 'default_factory'  # 可存储多轮对话


def qa_chain(param):
    pass


@app.post("/ask")
async def ask(request: QueryRequest):
    # 可以在这里加入对话历史拼接
    full_query = request.question
    result = qa_chain({"query": full_query})
    return {
        "answer": result['result'],
        "sources": [doc.metadata for doc in result['source_documents']]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)