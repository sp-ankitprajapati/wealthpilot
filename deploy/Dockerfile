# AWS Lambda container image for the WealthPilot web demo.
FROM public.ecr.aws/lambda/python:3.12

# Lambda's file system is read-only outside /tmp; libraries that cache to $HOME use /tmp.
ENV HOME=/tmp \
    ANONYMIZED_TELEMETRY=False \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md LICENSE ${LAMBDA_TASK_ROOT}/src-build/
COPY src ${LAMBDA_TASK_ROOT}/src-build/src
RUN pip install --no-cache-dir "${LAMBDA_TASK_ROOT}/src-build[web]" \
    && rm -rf ${LAMBDA_TASK_ROOT}/src-build

CMD ["wealthpilot.lambda_handler.handler"]
