"""Uploads: a learner adds their own PDF files to a course, lists them, reads one and deletes one.

Every endpoint needs the learner's key. An upload is reached only by its owner: with another learner's key its id
answers exactly like an id that does not exist, so nobody learns which ids are in use.
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from study_assistant.courses.models import CourseManifest
from study_assistant.embed.remote import EmbeddingServiceRequestError, EmbeddingServiceUnavailableError
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.uploads.ocr import OcrUnavailableError
from study_assistant.uploads.service import (
    CourseNotIngestedError,
    Upload,
    UploadRefusedError,
    Uploads,
    UploadTooLargeError,
)

_ERROR = {"model": ErrorEnvelope}


class UploadList(BaseModel):
    """The uploads of the learner whose key the request carries, oldest first."""

    model_config = ConfigDict(extra="forbid")
    uploads: list[Upload]


def uploads_router(
    courses: Mapping[str, CourseManifest], uploads: Uploads, current_learner: Callable[..., Awaitable[UUID]]
) -> APIRouter:
    """Build the router of the upload endpoints; ``current_learner`` gives the learner of each request."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/courses/{course_id}/uploads",
        status_code=201,
        response_model=Upload,
        responses={
            200: {"model": Upload, "description": "The learner already has this file in the course"},
            # A body that cannot be read as a multipart form at all.
            400: _ERROR,
            401: _ERROR,
            404: _ERROR,
            409: _ERROR,
            413: _ERROR,
            422: _ERROR,
            502: _ERROR,
            503: _ERROR,
        },
    )
    async def add_upload(
        course_id: str,
        file: UploadFile,
        learner_id: Annotated[UUID, Depends(current_learner)],
        request: Request,
        response: Response,
    ) -> Upload | JSONResponse:
        """Store a PDF as the learner's own material in the course and say what was stored.

        A new file is a 201. The same bytes sent again by the same learner are a 200 with the upload stored before,
        and add nothing. Pages without a text layer are read with OCR and listed as such; pages that gave no text
        even then are listed too, and the status is then "partial".

        A course this app does not serve is a 404 and a course not ingested yet a 409. A file over the size limit
        is a 413; a file that cannot be read as a PDF, is locked with a password, has too many pages or gives no
        text at all is a 422 with its own code. An OCR tool that cannot read the file is a 503 "ocr_unavailable".
        An embedding server that cannot be reached is a 503 and one that answers with an error a 502. In every such
        case nothing of the file is stored.
        """
        course = courses.get(course_id)
        if course is None:
            raise HTTPException(status_code=404, detail=f"No course '{course_id}' is served by this app")
        # One byte more than the limit is enough to know the file is too large; the rest is never read.
        data = await file.read(uploads.max_bytes + 1)
        try:
            upload, created = await uploads.add(course, learner_id, file.filename or "", data)
        except UploadTooLargeError as exc:
            return _failed(request, course_id, 413, exc.code, str(exc))
        except UploadRefusedError as exc:
            return _failed(request, course_id, 422, exc.code, str(exc))
        except CourseNotIngestedError as exc:
            return _failed(request, course_id, 409, "course_not_ingested", str(exc))
        except OcrUnavailableError as exc:
            return _failed(
                request, course_id, 503, "ocr_unavailable", f"the file's scanned pages cannot be read ({exc})"
            )
        except EmbeddingServiceUnavailableError as exc:
            message = f"the embedding server could not be reached ({exc})"
            return _failed(request, course_id, 503, "embedding_unavailable", message)
        except EmbeddingServiceRequestError as exc:
            return _failed(request, course_id, 502, "embedding_failed", str(exc))
        if not created:
            response.status_code = 200
        # The file's name and text are the learner's; the log keeps ids and counts only.
        log.info(
            "upload_done",
            course_id=course_id,
            upload_id=str(upload.upload_id),
            created=created,
            status=upload.status,
            pages=upload.page_count,
            ocr_pages=len(upload.ocr_pages),
            chunks=upload.chunks,
        )
        return upload

    @router.get("/v1/uploads", responses={401: _ERROR})
    async def list_uploads(learner_id: Annotated[UUID, Depends(current_learner)]) -> UploadList:
        """Return the learner's uploads in every course, oldest first."""
        return UploadList(uploads=await uploads.list(learner_id))

    @router.get("/v1/uploads/{upload_id}", responses={401: _ERROR, 404: _ERROR, 422: _ERROR})
    async def get_upload(upload_id: UUID, learner_id: Annotated[UUID, Depends(current_learner)]) -> Upload:
        """Return one upload of the learner; an id of another learner's upload is a 404 like an unknown id."""
        upload = await uploads.get(learner_id, upload_id)
        if upload is None:
            raise HTTPException(status_code=404, detail=f"No upload '{upload_id}'")
        return upload

    @router.delete("/v1/uploads/{upload_id}", status_code=204, responses={401: _ERROR, 404: _ERROR, 422: _ERROR})
    async def remove_upload(upload_id: UUID, learner_id: Annotated[UUID, Depends(current_learner)]) -> None:
        """Delete one upload of the learner with all its passages; no search finds them afterwards.

        An id of another learner's upload is a 404 like an unknown id, and that upload stays.
        """
        if not await uploads.remove(learner_id, upload_id):
            raise HTTPException(status_code=404, detail=f"No upload '{upload_id}'")
        log.info("upload_removed", upload_id=str(upload_id))

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a refused or failed upload and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("upload_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
