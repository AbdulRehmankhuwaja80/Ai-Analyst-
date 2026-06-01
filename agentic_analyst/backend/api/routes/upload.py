"""
Upload routes — /api/upload
"""
import os
import shutil
import logging
import uuid

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.models.orm_models import UploadedFile, Dataset
from backend.schemas.schemas import UploadResponse
from backend.services.dataset_service import dataset_service
from backend.agents.cleaning_agent import cleaning_agent

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


@router.post("/", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(400, "Uploaded file must have a filename.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use CSV or Excel.")

    # Save file
    original_name = os.path.basename(file.filename)
    safe_stem = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_"
        for ch in os.path.splitext(original_name)[0]
    ).strip("_") or "dataset"
    dest_path = os.path.join(UPLOAD_DIR, f"{safe_stem}_{uuid.uuid4().hex[:12]}{ext}")
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Persist uploaded_files record
    db_file = UploadedFile(filename=original_name, file_path=dest_path)
    db.add(db_file)
    db.commit()
    db.refresh(db_file)

    # Load and auto-clean
    df = dataset_service._read_file(dest_path)
    cleaned_df, _ = cleaning_agent.run(df)
    dataset_service.persist(dest_path, cleaned_df)

    # Persist dataset metadata
    db_dataset = Dataset(
        dataset_name=original_name,
        file_id=db_file.id,
        rows=len(cleaned_df),
        columns=len(cleaned_df.columns),
    )
    db.add(db_dataset)
    db.commit()
    db.refresh(db_dataset)

    # Cache cleaned DataFrame
    dataset_service.cache(db_dataset.id, cleaned_df)

    return UploadResponse(
        file_id=db_file.id,
        dataset_id=db_dataset.id,
        filename=original_name,
        rows=len(cleaned_df),
        columns=len(cleaned_df.columns),
        upload_time=db_file.upload_time,
    )


@router.get("/list")
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return [
        {"id": d.id, "name": d.dataset_name, "rows": d.rows,
         "columns": d.columns, "created_at": d.created_at}
        for d in datasets
    ]


