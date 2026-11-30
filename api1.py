from typing import Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from priority_model import ensure_trained_priority_model, predict_case_priority


class CaseTextInput(BaseModel):
    case_info: str
    judgement: str | None = None


app = FastAPI(title="Court Case Priority Prediction API")


@app.on_event("startup")
def load_model_on_startup() -> None:
    """
    Train the Priority (Decision Tree) model at startup.
    """
    global PRIORITY_BUNDLE
    try:
        PRIORITY_BUNDLE = ensure_trained_priority_model()
    except Exception as exc:
        PRIORITY_BUNDLE = None
        raise RuntimeError(f"Failed to train/load priority model: {exc}") from exc


@app.get("/health")
def health_check() -> Dict[str, str]:
    priority_ready = "PRIORITY_BUNDLE" in globals() and PRIORITY_BUNDLE is not None
    status = "ok" if priority_ready else "model_not_ready"
    return {"status": status}


@app.post("/predict-priority")
def get_case_priority(body: CaseTextInput) -> Dict[str, Any]:
    if "PRIORITY_BUNDLE" not in globals() or PRIORITY_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Priority model not loaded yet.")

    try:
        result = predict_case_priority(
            PRIORITY_BUNDLE,
            case_info=body.case_info,
            judgement=body.judgement or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve

    return {
        "predicted_priority": result["predicted_priority"],
        "probabilities_percent": result["probabilities_percent"]
    }


if __name__ == "__main__":
    import uvicorn

    # Running on port 8001 to avoid conflict with the main api.py which uses 8000
    uvicorn.run("api1:app", host="0.0.0.0", port=8001, reload=True)
