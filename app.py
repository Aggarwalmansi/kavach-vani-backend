from fastapi import FastAPI
from pydantic import BaseModel
from rag_engine import handle_user_query

app = FastAPI(title="Kavach-Vani Backend")

class QueryRequest(BaseModel):
    user_query: str
    case_file: str | None = None

@app.post("/analyze")
def analyze(req: QueryRequest):
    return handle_user_query(
        user_query=req.user_query,
        case_file=req.case_file
    )
