import pytest
from fastapi.testclient import TestClient

from main import create_app


@pytest.fixture
def client(config):
    return TestClient(create_app(config))


def post(client, path, data, name="x.png", ctype="image/png"):
    return client.post(path, files={"file": (name, data, ctype)})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_object_endpoint(client, marker_png):
    r = post(client, "/estimate/object", marker_png)
    assert r.status_code == 200
    body = r.json()
    assert body["success"] and body["object_pose"]["num_detections"] == 1
    assert body["image_size"] == {"width": 640, "height": 480}


def test_human_endpoint_is_wrapped(client, marker_png):
    body = post(client, "/estimate/human", marker_png).json()
    assert body["success"] and body["human_pose"]["backend"] == "mock"


def test_unified_endpoint(client, marker_png):
    body = post(client, "/estimate/unified", marker_png).json()
    assert body["success"] and "human_pose" in body and "object_pose" in body


def test_invalid_image_is_400(client):
    assert post(client, "/estimate/unified", b"garbage").status_code == 400


def test_non_image_content_type_is_415(client):
    assert post(client, "/estimate/human", b"hi", "a.txt", "text/plain").status_code == 415


def test_oversized_upload_is_413(client):
    assert post(client, "/estimate/human", b"0" * (1024 * 1024 + 10)).status_code == 413
