from pydantic_ai import models

# To stop any test reaching a real model by accident
models.ALLOW_MODEL_REQUESTS = False



import os

from pydantic_ai import models

# Pydantic AI needs a Google API key to run tests, create a dummy one for it
os.environ.setdefault("GOOGLE_API_KEY", "dummy-key-for-tests")

# To stop any test reaching a real model by accident
models.ALLOW_MODEL_REQUESTS = False