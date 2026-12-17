# Forecasting Lambda: scores yesterday's forecasts and issues the next day's.
FROM public.ecr.aws/lambda/python:3.12

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY src/windsock ${LAMBDA_TASK_ROOT}/windsock

CMD ["windsock.pipeline.handler"]
