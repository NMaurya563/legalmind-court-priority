from typing import Dict, List, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import ensure_trained_model, predict_win_probabilities
from courtcase_system import load_dataset, clean_dataset, build_search_index, search_similar_cases


class CaseTextInput(BaseModel):
    case_info: str
    judgement: str | None = None


class RelatedCasesInput(BaseModel):
    case_info: str
    judgement: str | None = None
    top_k: int = 5


app = FastAPI(title="Court Case Outcome Prediction API")


@app.on_event("startup")
def load_model_on_startup() -> None:
    """
    Train the strong/weak model at startup using the existing CSV
    and cleaning pipeline. Adjust sample_frac inside ensure_trained_model
    if the full CSV is too large for your machine.
    """
    global MODEL_BUNDLE, SEARCH_BUNDLE
    try:
        MODEL_BUNDLE = ensure_trained_model()

        # Build semantic retrieval index once at startup for fast related-case lookup.
        raw_df = load_dataset()
        clean_df = clean_dataset(raw_df)
        search_vectorizer, search_matrix, search_df = build_search_index(clean_df)
        SEARCH_BUNDLE = {
            "vectorizer": search_vectorizer,
            "matrix": search_matrix,
            "df": search_df,
        }
    except Exception as exc:
        # If model training fails at startup, surface a clear error.
        MODEL_BUNDLE = None
        SEARCH_BUNDLE = None
        raise RuntimeError(f"Failed to train/load model: {exc}") from exc


@app.get("/health")
def health_check() -> Dict[str, str]:
    model_ready = "MODEL_BUNDLE" in globals() and MODEL_BUNDLE is not None
    search_ready = "SEARCH_BUNDLE" in globals() and SEARCH_BUNDLE is not None
    status = "ok" if model_ready and search_ready else "model_not_ready"
    return {"status": status}


@app.post("/predict")
def predict_case_outcome(body: CaseTextInput) -> Dict[str, object]:
    if "MODEL_BUNDLE" not in globals() or MODEL_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        prob_map = predict_win_probabilities(
            MODEL_BUNDLE,
            case_info=body.case_info,
            judgement=body.judgement or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve

    # Choose the label with maximum probability as the predicted strength.
    predicted_strength = max(prob_map.items(), key=lambda kv: kv[1])[0] if prob_map else None

    return {
        "predicted_strength": predicted_strength,
        "probabilities_percent": prob_map,
        "model_test_score": MODEL_BUNDLE.get("test_score"),
    }


@app.post("/related-cases")
def get_related_cases(body: RelatedCasesInput) -> Dict[str, Any]:
    if "SEARCH_BUNDLE" not in globals() or SEARCH_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Related case index not loaded yet.")

    if body.top_k < 1 or body.top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20.")

    query_text = f"{body.case_info or ''} {body.judgement or ''}".strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="At least one of case_info or judgement must be non-empty.")

    related_df = search_similar_cases(
        query=query_text,
        vectorizer=SEARCH_BUNDLE["vectorizer"],
        doc_matrix=SEARCH_BUNDLE["matrix"],
        df=SEARCH_BUNDLE["df"],
        top_k=body.top_k,
    )

    case_items: List[Dict[str, Any]] = []
    for _, row in related_df.iterrows():
        similarity = float(row.get("similarity_score", 0.0))
        case_items.append(
            {
                "case_name": str(row.get("name", "")),
                "case_type": str(row.get("case_type", "")),
                "case_category": str(row.get("case_category", "")),
                "court": str(row.get("court", "")),
                "similarity_percent": round(similarity * 100.0, 2),
            }
        )

    return {
        "query": {
            "case_info": body.case_info,
            "judgement": body.judgement or "",
            "top_k": body.top_k,
        },
        "count": len(case_items),
        "related_cases": case_items,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)

