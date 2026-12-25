"""AWS Lambda entry point: Mangum adapts Lambda function-URL events to the FastAPI app."""

from mangum import Mangum

from .api import app

handler = Mangum(app, lifespan="off")
