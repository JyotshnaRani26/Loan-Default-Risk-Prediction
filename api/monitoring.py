
import logging
import json
import time

from datetime import datetime, timezone
from fastapi import Request


logger = logging.getLogger("uvicorn.error")


async def monitor_requests(
    request: Request,
    call_next
):

    start = time.perf_counter()
    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        duration_ms = (
            time.perf_counter() - start
        ) * 1000

        if request.url.path == "/predict":

            event = {
                "event": "prediction_request",
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "method": request.method,
                "endpoint": request.url.path,
                "status_code": status_code,
                "duration_ms": round(
                    duration_ms, 3
                )
            }

            logger.info(
                json.dumps(event)
            )
