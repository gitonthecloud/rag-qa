from pydantic_ai import models

# To stop any test reaching a real model by accident
models.ALLOW_MODEL_REQUESTS = False