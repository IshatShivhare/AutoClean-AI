import io
import json
import zipfile
from pathlib import Path

import pytest

from autoclean.config import Settings
from autoclean.llm.cleaning_advisor import AICleaningAdvice, AIMapping, AISuggestion
from autoclean.web import create_app

HEADERS = {"X-Requested-With": "AutoClean"}
ROOT = Path(__file__).resolve().parents[1]


def make_app(tmp_path, *, llm=None, **overrides):
    settings = Settings(data_dir=tmp_path / "data", secret_key="test-secret", **overrides)
    app = create_app(
        settings, llm_factory=lambda: llm, synchronous_jobs=True, start_background=False
    )
    app.config["TESTING"] = True
    return app


@pytest.fixture
def app(tmp_path):
    return make_app(tmp_path)


@pytest.fixture
def client(app):
    return app.test_client()


def upload(client, path: Path, name: str | None = None, **form):
    data = {"file": (io.BytesIO(path.read_bytes()), name or path.name)}
    data.update({k: str(v).lower() for k, v in form.items()})
    return client.post(
        "/api/projects", data=data, headers=HEADERS, content_type="multipart/form-data"
    )


def post(client, url, body=None):
    return client.post(url, json=body if body is not None else {}, headers=HEADERS)


def test_pages_render_with_security_headers(client):
    for url in ("/", "/about"):
        response = client.get(url)
        assert response.status_code == 200
        csp = response.headers["Content-Security-Policy"]
        assert "script-src 'self'" in csp and "unsafe-inline" not in csp
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert 'style="' not in response.get_data(as_text=True)
    assert client.get("/healthz").json == {"status": "ok"}
    assert client.get("/assets/report.css").status_code == 200
    assert client.get("/assets/secret.txt").status_code == 404


def test_full_journey(client, messy_csv):
    created = upload(client, messy_csv)
    assert created.status_code == 202, created.json
    project = created.json["project"]
    pid = project["id"]
    assert project["stages"]["raw"] and created.json["job"]["status"] == "done"
    assert client.get(f"/p/{pid}").status_code == 200

    preview = client.get(f"/api/projects/{pid}/preview?stage=raw&limit=5").json
    assert preview["total"] == 16 and len(preview["rows"]) == 5
    assert preview["rows"][1][2] is None  # Bob's missing age stays missing
    eda = client.get(f"/p/{pid}/fragments/eda-raw")
    assert eda.status_code == 200 and "<svg" in eda.get_data(as_text=True)

    assert post(client, f"/api/projects/{pid}/suggestions").status_code == 202
    data = client.get(f"/api/projects/{pid}/suggestions").json
    assert data["used_ai"] is False and data["suggestions"]
    steps = [
        {"operation": s["operation"], "column": s["column"], "params": s["params"]}
        for s in data["suggestions"]
    ]
    cleaned = post(client, f"/api/projects/{pid}/clean", {"steps": steps})
    assert cleaned.status_code == 202 and cleaned.json["project"]["stages"]["clean"]
    assert "<del>" in client.get(f"/p/{pid}/fragments/cleaning").get_data(as_text=True)
    csv = client.get(f"/p/{pid}/download/cleaned.csv")
    assert csv.status_code == 200 and b"Monthly_Spend" in csv.data
    assert "attachment" in csv.headers["Content-Disposition"]

    targets = client.get(f"/api/projects/{pid}/targets").json["targets"]
    assert targets
    assert post(client, f"/api/projects/{pid}/ml/plan", {"target": "Status"}).status_code == 202
    plan = client.get(f"/api/projects/{pid}/ml/plan").json["plan"]
    # The browser may only change editable choices; kinds and task come from the server.
    plan["task"] = "regression"
    customer = next(f for f in plan["features"] if f["name"] == "CustomerID")
    customer.update(kind="numeric", include=True)
    trained = post(client, f"/api/projects/{pid}/ml/train", {"plan": plan})
    assert trained.status_code == 202, trained.json
    assert trained.json["project"]["stages"]["training"]
    used = client.get(f"/api/projects/{pid}/ml/plan").json["plan"]
    assert used["task"] == "classification"
    assert next(f for f in used["features"] if f["name"] == "CustomerID")["include"] is False
    assert "Model comparison" in client.get(f"/p/{pid}/fragments/training").get_data(as_text=True)

    bundle = client.get(f"/p/{pid}/download/bundle.zip")
    with zipfile.ZipFile(io.BytesIO(bundle.data)) as archive:
        names = set(archive.namelist())
    assert {
        "report.html",
        "data/cleaned_data.csv",
        "cleaning/clean_data.py",
        "model/model.joblib",
    } <= names

    report = client.get(f"/p/{pid}/report")
    assert "unsafe-inline" in report.headers["Content-Security-Policy"]
    assert "The data after cleaning" in report.get_data(as_text=True)

    # Checking the data again only refreshes the advice; results are kept.
    rechecked = post(client, f"/api/projects/{pid}/suggestions")
    assert rechecked.json["project"]["stages"]["training"] is True

    # Re-applying cleaning clears the model results that depended on the old data.
    again = post(client, f"/api/projects/{pid}/clean", {"steps": steps[:1]})
    assert again.json["project"]["stages"]["training"] is False
    assert again.json["project"]["stages"]["ml_plan"] is False


def test_projects_are_private_to_their_session(app, messy_csv):
    owner, stranger = app.test_client(), app.test_client()
    created = upload(owner, messy_csv).json
    pid, job_id = created["project"]["id"], created["job"]["id"]
    assert stranger.get(f"/api/projects/{pid}").status_code == 404
    assert stranger.get(f"/api/jobs/{job_id}").status_code == 404
    assert stranger.get(f"/p/{pid}").status_code == 404
    assert stranger.get(f"/p/{pid}/download/report.html").status_code == 404
    assert stranger.get("/api/projects").json["projects"] == []
    assert len(owner.get("/api/projects").json["projects"]) == 1


def test_csrf_header_is_required(client, messy_csv):
    response = client.post(
        "/api/projects",
        data={"file": (io.BytesIO(messy_csv.read_bytes()), "x.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 403


def test_bad_ids_and_uploads(client, tmp_path):
    assert client.get("/p/not-a-uuid").status_code == 404
    assert client.get("/api/projects/..%5C..%5Csecret").status_code == 404
    bad = tmp_path / "notes.pdf"
    bad.write_bytes(b"%PDF")
    assert upload(client, bad).status_code == 400
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    response = upload(client, empty)
    assert response.status_code == 400 and "empty" in response.json["error"]
    assert client.get("/api/projects").json["projects"] == []


def test_upload_size_limit(tmp_path):
    client = make_app(tmp_path, max_upload_mb=1).test_client()
    big = tmp_path / "big.csv"
    big.write_bytes(b"a,b\n" + b"1,2\n" * 400_000)
    response = upload(client, big)
    assert response.status_code == 413 and "1 MB" in response.json["error"]


def test_corrupt_file_reports_a_readable_error(client, tmp_path):
    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(b"not really excel")
    created = upload(client, broken).json
    job = created["job"]
    assert job["status"] == "failed" and "could not be read" in job["error"]
    assert created["project"]["stages"]["raw"] is False


def test_json_with_several_record_lists(client, tmp_path):
    doc = {
        "users": [{"id": i, "name": f"u{i}"} for i in range(5)],
        "orders": [{"n": i} for i in range(9)],
    }
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc))
    created = upload(client, path).json
    pid = created["project"]["id"]
    assert created["project"]["stages"]["raw"] is False
    options = {c["path"] for c in created["project"]["record_paths"]}
    assert options == {"/users", "/orders"}
    assert post(client, f"/api/projects/{pid}/records", {"record_path": "/nope"}).status_code == 202
    assert client.get(f"/api/projects/{pid}").json["project"]["job"]["status"] == "failed"
    chosen = post(client, f"/api/projects/{pid}/records", {"record_path": "/users"})
    assert chosen.json["project"]["stages"]["raw"]
    assert chosen.json["project"]["raw_summary"]["rows"] == 5


def test_sample_project(client):
    response = post(client, "/api/projects/sample", {"ai_enabled": False})
    assert response.status_code == 202
    assert response.json["project"]["raw_summary"]["rows"] == 812


def test_ai_suggestions_are_used_when_available(tmp_path, messy_csv, fake_llm_factory):
    advice = AICleaningAdvice(
        summary="Country names need merging.",
        suggestions=[
            AISuggestion(
                column="Country", category="labels", issue="Country names vary", operation="map_values",
                reasoning="US and USA are the same.", mapping=[AIMapping(source="USA", target="United States")],
            )
        ],
    )  # fmt: skip
    llm = fake_llm_factory({AICleaningAdvice: advice})
    client = make_app(tmp_path, llm=llm).test_client()
    pid = upload(client, messy_csv, ai_enabled=True, share_samples=True).json["project"]["id"]
    post(client, f"/api/projects/{pid}/suggestions")
    data = client.get(f"/api/projects/{pid}/suggestions").json
    assert data["used_ai"] and data["summary"] == "Country names need merging."
    assert any(s["source"] == "ai" for s in data["suggestions"])
    assert "U.S.A" in llm.prompts[0]


def test_ai_respects_project_choice_and_rate_limit(tmp_path, messy_csv, fake_llm_factory):
    llm = fake_llm_factory({AICleaningAdvice: AICleaningAdvice(summary="ok")})
    client = make_app(tmp_path, llm=llm, ai_calls_per_hour=0).test_client()
    pid = upload(client, messy_csv, ai_enabled=True).json["project"]["id"]
    post(client, f"/api/projects/{pid}/suggestions")
    data = client.get(f"/api/projects/{pid}/suggestions").json
    assert not data["used_ai"] and "hourly AI limit" in data["notes"][0]
    off = upload(client, messy_csv, ai_enabled=False).json["project"]["id"]
    post(client, f"/api/projects/{off}/suggestions")
    assert llm.prompts == []


def test_server_wide_ai_cap(tmp_path, messy_csv, fake_llm_factory):
    llm = fake_llm_factory({AICleaningAdvice: AICleaningAdvice(summary="ok")})
    client = make_app(tmp_path, llm=llm, ai_calls_per_hour_total=0).test_client()
    pid = upload(client, messy_csv, ai_enabled=True).json["project"]["id"]
    post(client, f"/api/projects/{pid}/suggestions")
    assert "hourly AI limit" in client.get(f"/api/projects/{pid}/suggestions").json["notes"][0]
    assert llm.prompts == []


def test_session_secret_survives_a_restart(tmp_path):
    """Without AUTOCLEAN_SECRET_KEY a key is generated once and reused, so sessions persist."""
    settings = Settings(data_dir=tmp_path / "data")

    def start():
        return create_app(
            settings, llm_factory=lambda: None, synchronous_jobs=True, start_background=False
        )

    first, second = start(), start()
    assert first.config["SECRET_KEY"] == second.config["SECRET_KEY"]
    assert len(first.config["SECRET_KEY"]) >= 32


def test_delete_project(client, messy_csv, app):
    pid = upload(client, messy_csv).json["project"]["id"]
    folder = app.extensions["autoclean"].store.path(pid)
    assert folder.exists()
    assert client.delete(f"/api/projects/{pid}", headers=HEADERS).json == {"deleted": True}
    assert not folder.exists()
    assert client.get(f"/api/projects/{pid}").status_code == 404


def test_proxy_headers_are_trusted_only_when_enabled(tmp_path):
    from werkzeug.middleware.proxy_fix import ProxyFix

    assert not isinstance(make_app(tmp_path / "a").wsgi_app, ProxyFix)
    assert isinstance(make_app(tmp_path / "b", trust_proxy=True).wsgi_app, ProxyFix)
    assert Settings.from_env({"AUTOCLEAN_TRUST_PROXY": "true"}).trust_proxy is True


def test_retention_purge(app, client, messy_csv):
    store = app.extensions["autoclean"].store
    pid = upload(client, messy_csv).json["project"]["id"]
    assert store.purge_older_than(3600) == 0
    assert store.purge_older_than(-1) == 1
    assert store.get_project(pid) is None
