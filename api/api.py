from typing import Annotated
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from src import Pipeline

app = FastAPI(title="Chat with your own documents")

class UserRequest(BaseModel):
    question: Annotated[str, Field(..., description="User query")]


class ResponseModel(BaseModel):
    answer: Annotated[str, Field(..., description="Application answer")]
    source: Annotated[list[str], Field(..., description="List of sources")]


LLM = Pipeline()
@app.get("/")
def home():
    return {
        "message": "Chat with your own documents"
    }

@app.get('/health')
def get_health():
    pass

@app.post("/upload")
def upload_file():
    pass

@app.post("/ask", response_model=ResponseModel)
def ask_query(input: UserRequest):
    try:
        result = LLM.invoke(input.question)
        return ResponseModel(
            answer=result.answer,
            source=result.source
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Model timed out",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error",
        )