from fastapi.testclient import TestClient
from app.main import app

print("Starting MLPilot application...")

with TestClient(app) as client:

    print("Application started successfully!")

    response = client.get("/health")

    print("Health status:", response.status_code)
    print("Response:", response.json())

    print(
        "PostgreSQL pool closed:",
        app.state.db_pool.closed
    )

print("Application shutdown completed.")