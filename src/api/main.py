
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sentence_transformers import SentenceTransformer

from nemoguardrails import RailsConfig, LLMRails
from src.pii_redaction.presidio_service import ClinicalPIIRedactor


# Load environment variables before initializing Guardrails
load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")

if not gemini_key:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

# NeMo's OpenAI-compatible provider reads this variable
os.environ["OPENAI_API_KEY"] = gemini_key


middleware = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Booting Enterprise AI Middlewares...")

    # 1. Load Presidio
    middleware["redactor"] = ClinicalPIIRedactor()

    # 2. Load NeMo Guardrails
    config = RailsConfig.from_path("./src/guardrails")
    middleware["rails"] = LLMRails(config)

    # 3. Load embedding model
    print("Loading BioClinical ModernBERT...")
    middleware["embedder"] = SentenceTransformer(
        "NeuML/bioclinical-modernbert-base-embeddings"
    )

    print("System Ready on port 8000.")

    yield

    middleware.clear()
    print("Shutting down API...")


app = FastAPI(
    title="Zero-Trust Clinical RAG API",
    lifespan=lifespan
)


# DATABASE CONNECTION
def get_db_engine():
    db_user = os.getenv("DB_USER")
    db_pass = os.getenv("DB_PASSWORD")
    db_host = os.getenv("DB_HOST")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME")

    if db_host:
        if not all([db_user, db_pass, db_name]):
            raise RuntimeError("Database environment variables are incomplete")

        db_url = (
            f"postgresql+psycopg://{db_user}:{db_pass}"
            f"@{db_host}:{db_port}/{db_name}"
        )
    else:
        db_url = os.getenv("POSTGRES_URL")

        if not db_url:
            raise RuntimeError("Database connection settings are missing")

    return create_engine(db_url, pool_pre_ping=True)


# REQUEST MODELS
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    patient_id: str
    messages: list[ChatMessage]


class ClinicalQuery(BaseModel):
    patient_id: str
    prompt: str


# HELPER: NE MO RESPONSE
def get_response_content(response):
    if isinstance(response, dict):
        return response.get("content", "")

    return getattr(response, "content", str(response))


# ENDPOINT 1: CLINICAL QUERY
@app.post("/api/v1/clinical-query")
async def process_clinical_query(query: ClinicalQuery):
    try:
        raw_context = f"""
        Patient record for ID: {query.patient_id}.
        Historical clinical information is available for review.
        """

        safe_context = middleware["redactor"].redact_clinical_context(
            raw_text=raw_context
        )

        augmented_prompt = (
            f"Clinical Context:\n{safe_context}\n\n"
            f"User Question: {query.prompt}"
        )

        response = await middleware["rails"].generate_async(
            messages=[
                {"role": "user", "content": augmented_prompt}
            ]
        )

        return {
            "status": "success",
            "redacted_context_used": safe_context.strip(),
            "llm_response": get_response_content(response)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ENDPOINT 2: PRODUCTION CHAT WITH PGVECTOR
@app.post("/api/v1/chat")
async def process_chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty")

    try:
        latest_question = request.messages[-1].content.strip()

        if not latest_question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        # 1. Generate query embedding
        embedder = middleware["embedder"]
        query_vector = embedder.encode(latest_question).tolist()

        # 2. Retrieve relevant patient records
        engine = get_db_engine()

        with engine.connect() as conn:
            query = text("""
                SELECT
                    drug,
                    dose_val_rx,
                    dose_unit_rx,
                    route,
                    eventtype,
                    test_name,
                    comments,
                    description
                FROM patient_encounters
                WHERE subject_id = :subject_id
                  AND clinical_embedding IS NOT NULL
                ORDER BY clinical_embedding <=> CAST(:query_embedding AS vector)
                LIMIT 5;
            """)

            rows = conn.execute(
                query,
                {
                    "subject_id": int(request.patient_id),
                    "query_embedding": str(query_vector)
                }
            ).fetchall()

        # 3. Build retrieved context
        if not rows:
            real_context = (
                f"No historical records found for patient "
                f"{request.patient_id}."
            )
        else:
            context_lines = []

            for row in rows:
                context_lines.append(
                    f"Drug: {row.drug}, "
                    f"Dose: {row.dose_val_rx} {row.dose_unit_rx}, "
                    f"Route: {row.route}, "
                    f"Event: {row.eventtype}, "
                    f"Test: {row.test_name}, "
                    f"Comments: {row.comments}, "
                    f"Description: {row.description}"
                )

            real_context = (
                f"Records for Patient ID: {request.patient_id}\n"
                + "\n".join(context_lines)
            )

        # 4. Redact retrieved clinical context
        safe_context = middleware["redactor"].redact_clinical_context(
            raw_text=real_context
        )

        # 5. Prepare conversation history
        nemo_history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages[:-1]
        ]

        nemo_history.append({
            "role": "user",
            "content": (
                f"Clinical Context:\n{safe_context}\n\n"
                f"User Question: {latest_question}"
            )
        })

        # 6. Generate response through Guardrails
        response = await middleware["rails"].generate_async(
            messages=nemo_history
        )

        return {
            "status": "success",
            "llm_response": get_response_content(response)
        }

    except HTTPException:
        raise

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid patient ID"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ENDPOINT 3: FETCH PATIENTS WITH EMBEDDINGS
@app.get("/api/v1/patients")
async def get_unique_patients():
    try:
        engine = get_db_engine()

        with engine.connect() as conn:
            query = text("""
                SELECT DISTINCT subject_id
                FROM patient_encounters
                WHERE subject_id IS NOT NULL
                  AND clinical_embedding IS NOT NULL
                ORDER BY subject_id;
            """)

            patients = [
                str(row[0])
                for row in conn.execute(query)
            ]

        return {
            "patients": patients
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
