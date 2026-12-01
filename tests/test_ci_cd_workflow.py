"""Tests for GitHub Actions Multi-Stage CI/CD Workflows (Max 7 Jobs Total).

Verifies:
- CI workflow existence, YAML schema, and multi-stage pipeline configuration.
- Trigger conditions (push/PR/dispatch on master and main).
- Maximum 7 jobs TOTAL across the relevant workflows:
  - Exactly 6 CI jobs in ci-cd.yml
  - Exactly 1 CD job in manual-deploy.yml
  - Total across all workflows == 7.
- Strict sequential dependency graph (job-1 -> job-2 -> job-3 -> job-4 -> job-5 -> job-6).
- Least-privilege permissions model (contents: read, packages: write on publication).
- CD workflow (.github/workflows/manual-deploy.yml) configuration:
  - Manual trigger only (workflow_dispatch).
  - Explicit confirmation token gate ('CONFIRM-DEPLOY').
  - Manual approval gate via GitHub Environment.
  - Immutable image tag enforcement (sha-* or v*, rejecting 'latest').
- Docker Compose configuration syntax and integrity.
"""

import glob
import json
import os
from pathlib import Path
import stat
import subprocess
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW_PATH = PROJECT_ROOT / ".github/workflows/ci-cd.yml"
CD_WORKFLOW_PATH = PROJECT_ROOT / ".github/workflows/manual-deploy.yml"


@pytest.fixture(scope="module")
def ci_workflow_data():
    """Load and parse the multi-stage CI workflow YAML file."""
    assert CI_WORKFLOW_PATH.is_file(), f"CI workflow file not found at {CI_WORKFLOW_PATH}"
    with open(CI_WORKFLOW_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), "CI workflow YAML must parse into a dictionary"
    return data


@pytest.fixture(scope="module")
def cd_workflow_data():
    """Load and parse the CD deployment workflow YAML file."""
    assert CD_WORKFLOW_PATH.is_file(), f"CD workflow file not found at {CD_WORKFLOW_PATH}"
    with open(CD_WORKFLOW_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), "CD workflow YAML must parse into a dictionary"
    return data


def test_ci_workflow_top_level_metadata(ci_workflow_data):
    """Verify CI workflow name, least-privilege permissions, and triggers."""
    assert "name" in ci_workflow_data
    assert "CI" in ci_workflow_data["name"]

    # Verify least-privilege permissions at top level
    assert "permissions" in ci_workflow_data
    assert ci_workflow_data["permissions"].get("contents") == "read"

    # Verify triggers (in PyYAML, unquoted 'on' is parsed as boolean True)
    triggers = ci_workflow_data.get("on") or ci_workflow_data.get(True, {})
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers

    # Verify branch targeting includes master and main
    assert "master" in triggers["push"]["branches"]
    assert "master" in triggers["pull_request"]["branches"]


def test_total_github_actions_jobs_is_at_most_seven(ci_workflow_data, cd_workflow_data):
    """Strict Requirement: Total jobs across all relevant CI/CD workflows must not exceed 7."""
    workflow_files = glob.glob(str(PROJECT_ROOT / ".github" / "workflows" / "*.yml"))
    total_jobs = 0
    job_counts = {}

    for w_file in workflow_files:
        with open(w_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        jobs = data.get("jobs", {})
        count = len(jobs)
        job_counts[Path(w_file).name] = count
        total_jobs += count

    assert total_jobs <= 7, f"Total GitHub Actions jobs ({total_jobs}) exceeds maximum 7! Breakdown: {job_counts}"
    assert total_jobs == 7, f"Expected exactly 7 total jobs (6 CI + 1 CD), found {total_jobs} ({job_counts})"


def test_ci_workflow_six_jobs_and_dependency_chain(ci_workflow_data):
    """Verify exactly 6 CI pipeline jobs and their strict sequential dependency graph."""
    jobs = ci_workflow_data.get("jobs", {})
    expected_jobs = [
        "job-1-lint-and-compile",
        "job-2-unit-and-model-tests",
        "job-3-model-smoke-tests",
        "job-4-model-quality-gates",
        "job-5-api-swagger-integration",
        "job-6-docker-validation",
    ]
    assert len(jobs) == 6, f"ci-cd.yml must contain exactly 6 jobs, found {len(jobs)}: {list(jobs.keys())}"
    for j in expected_jobs:
        assert j in jobs, f"Missing CI job: {j}"

    # Verify sequential dependency graph (needs)
    assert "needs" not in jobs["job-1-lint-and-compile"]
    assert jobs["job-2-unit-and-model-tests"].get("needs") == "job-1-lint-and-compile"
    assert jobs["job-3-model-smoke-tests"].get("needs") == "job-2-unit-and-model-tests"
    assert jobs["job-4-model-quality-gates"].get("needs") == "job-3-model-smoke-tests"
    assert jobs["job-5-api-swagger-integration"].get("needs") == "job-4-model-quality-gates"
    assert jobs["job-6-docker-validation"].get("needs") == "job-5-api-swagger-integration"


def test_ci_runs_on_github_hosted_runners(ci_workflow_data):
    """Verify all CI jobs run strictly on GitHub-hosted runners (ubuntu-latest)."""
    jobs = ci_workflow_data.get("jobs", {})
    for job_id, job_config in jobs.items():
        runs_on = job_config.get("runs-on")
        assert runs_on == "ubuntu-latest", f"Job {job_id} must run on ubuntu-latest, found: {runs_on}"


def test_cd_workflow_single_job_and_safety_gates(cd_workflow_data):
    """Verify CD deployment workflow safety, self-hosted runner target, and single-job consolidation."""
    # Must only trigger on workflow_dispatch (manual)
    triggers = cd_workflow_data.get("on") or cd_workflow_data.get(True, {})
    assert "workflow_dispatch" in triggers
    assert "push" not in triggers
    assert "pull_request" not in triggers

    jobs = cd_workflow_data.get("jobs", {})
    assert len(jobs) == 1, f"manual-deploy.yml must contain exactly 1 CD job, found {len(jobs)}"
    assert "job-7-protected-cd-deployment" in jobs

    cd_job = jobs["job-7-protected-cd-deployment"]
    assert "environment" in cd_job
    assert cd_job.get("runs-on") == ["self-hosted", "linux", "cyclone-runner"]
    job_if = cd_job.get("if", "")
    assert "workflow_dispatch" in job_if
    assert "Bhavanish5041/cyclone-preparedness-assistant" in job_if

    # Verify least-privilege permissions
    perms = cd_workflow_data.get("permissions", {})
    assert perms.get("packages") == "read"
    assert perms.get("contents") == "read"

    # Verify GHCR login, W&B cache seeding, branch/commit provenance checks, and post-deploy validation
    step_names = [step.get("name", "") for step in cd_job.get("steps", [])]
    step_scripts = "\n".join(step.get("run", "") for step in cd_job.get("steps", []))
    assert any("GHCR" in name for name in step_names), "CD workflow must authenticate to GHCR"
    assert any("W&B" in name for name in step_names), "CD workflow must seed offline W&B artifact cache"
    assert "validate_deployment.py" in step_scripts, "CD workflow must run post-deploy validation"
    assert "refs/heads/master" in step_scripts, "CD workflow must restrict production deployments to master"
    assert "compare/master" in step_scripts, "CD workflow must verify target commit belongs to master"
    assert "CYCLONE_DEPLOY_STATE_DIR" in step_scripts, "CD workflow must persist deployment state outside checkout"


def test_cd_workflow_immutable_image_tag_enforcement(cd_workflow_data):
    """Verify CD workflow mandates immutable image tags and strictly forbids mutable 'latest' in production."""
    triggers = cd_workflow_data.get("on") or cd_workflow_data.get(True, {})
    inputs = triggers.get("workflow_dispatch", {}).get("inputs", {})
    assert "image_tag" in inputs, "CD workflow must define image_tag input"

    tag_input = inputs["image_tag"]
    assert tag_input.get("default") != "latest", "CD image_tag default must not be mutable 'latest'"
    assert tag_input.get("default", "").startswith("sha-"), "CD image_tag default must be an immutable sha-* tag"
    assert "forbidden" in tag_input.get("description", "").lower(), "Description must document that 'latest' is forbidden"

    cd_job = cd_workflow_data["jobs"]["job-7-protected-cd-deployment"]
    step_scripts = [step.get("run", "") for step in cd_job.get("steps", [])]
    assert any("CONFIRM-DEPLOY" in s for s in step_scripts), "Pre-deployment must check CONFIRM-DEPLOY token"
    assert any("latest" in s and ("forbidden" in s.lower() or "violation" in s.lower()) for s in step_scripts), (
        "Pre-deployment step must reject 'latest' tag for production"
    )
    assert any("sha-" in s for s in step_scripts), "Pre-deployment step must validate sha- tag format"


def test_docker_compose_config_validation():
    """Verify local docker-compose.yml and docker-compose.test.yml pass validation cleanly."""
    res = subprocess.run(
        ["docker", "compose", "config", "--quiet"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"docker compose config failed: {res.stderr}"

    res_test = subprocess.run(
        ["docker", "compose", "-f", "docker-compose.test.yml", "config", "--quiet"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert res_test.returncode == 0, f"docker-compose.test.yml config failed: {res_test.stderr}"


def test_ci_workflow_ghcr_image_publishing_configuration(ci_workflow_data):
    """Verify Job 6 normalizes image repository to lowercase and validates references before push."""
    job6 = ci_workflow_data["jobs"]["job-6-docker-validation"]
    publish_step = None
    for step in job6.get("steps", []):
        if "Publish" in step.get("name", "") and "GHCR" in step.get("name", ""):
            publish_step = step
            break

    assert publish_step is not None, "Job 6 must contain GHCR publish step"
    script = publish_step.get("run", "")

    # Requirement: Normalize to lowercase using ${GITHUB_REPOSITORY,,}
    assert "${GITHUB_REPOSITORY,,}" in script, "Script must use ${GITHUB_REPOSITORY,,} for lowercase normalization"
    assert "${GITHUB_REPOSITORY_OWNER,,}" in script, "Script must use ${GITHUB_REPOSITORY_OWNER,,} for owner normalization"

    # Requirement: Applied consistently across api, dashboard, frontend
    for svc in ["api", "dashboard", "frontend"]:
        assert svc in script, f"Service '{svc}' must be included in publishing targets"

    # Requirement: Validation before push
    assert "docker push" in script, "Script must execute docker push"
    assert "docker image inspect" in script, "Script must inspect local image prior to pushing"
    assert "[A-Z]" in script, "Script must validate repository names contain no uppercase characters"

    # Requirement: Preserve SHA tags and latest tags
    assert "sha-" in script, "Script must preserve sha-* tags"
    assert "latest" in script, "Script must preserve latest tags"

    # Requirement: Preserve deployment references
    assert "cyclone-assistant-" in script, "Script must preserve deployment references (cyclone-assistant-*)"


def test_cd_workflow_repo_owner_lowercase_normalization(cd_workflow_data):
    """Verify CD workflow normalizes repository owner to lowercase."""
    cd_job = cd_workflow_data["jobs"]["job-7-protected-cd-deployment"]
    step_scripts = [step.get("run", "") for step in cd_job.get("steps", [])]
    deploy_script = None
    for s in step_scripts:
        if "deploy_production.py" in s:
            deploy_script = s
            break

    assert deploy_script is not None, "CD workflow must invoke deploy_production.py"
    assert "${GITHUB_REPOSITORY_OWNER,,}" in deploy_script, (
        "deploy_production step must normalize repo owner using ${GITHUB_REPOSITORY_OWNER,,}"
    )


def test_ghcr_image_normalization_bash_simulation():
    """Simulate bash normalization logic with mixed-case repository and verify lowercase output."""
    bash_code = """
    set -e
    GITHUB_REPOSITORY="Bhavanish5041/Cyclone-Preparedness-Assistant"
    GITHUB_REPOSITORY_OWNER="Bhavanish5041"
    SHORT_SHA="abcd123"

    REPO="${GITHUB_REPOSITORY,,}"
    OWNER="${GITHUB_REPOSITORY_OWNER,,}"

    for SVC in api dashboard frontend; do
      IMAGE_REPOS=(
        "ghcr.io/$REPO/$SVC"
        "ghcr.io/$OWNER/cyclone-assistant-$SVC"
      )
      for IMAGE_BASE in "${IMAGE_REPOS[@]}"; do
        if echo "$IMAGE_BASE" | grep -q '[A-Z]'; then
          echo "FAIL_UPPERCASE: $IMAGE_BASE"
          exit 1
        fi
        for TAG in "sha-$SHORT_SHA" "latest"; do
          FULL_IMAGE="$IMAGE_BASE:$TAG"
          if ! echo "$FULL_IMAGE" | grep -E -q '^ghcr\\.io/[a-z0-9._/-]+:[a-zA-Z0-9._-]+$'; then
            echo "FAIL_FORMAT: $FULL_IMAGE"
            exit 1
          fi
          echo "VALID: $FULL_IMAGE"
        done
      done
    done
    """
    res = subprocess.run(["bash", "-c", bash_code], capture_output=True, text=True)
    assert res.returncode == 0, f"Bash simulation failed: {res.stderr}"
    lines = res.stdout.strip().splitlines()
    # 3 services * 2 repo paths * 2 tags = 12 verified tags
    assert len(lines) == 12, f"Expected 12 validated tags, got {len(lines)}"
    for line in lines:
        assert line.startswith("VALID: ghcr.io/")
        # Verify the entire repository path before the tag colon is lowercase
        repo_part = line.split(":")[1].replace("//", "")
        assert repo_part == repo_part.lower(), f"Repository part {repo_part} is not lowercase"


def _find_cd_step(cd_workflow_data, *, name_substring: str | None = None, uses_prefix: str | None = None):
    """Return (index, step_dict) for the matching step in job-7-protected-cd-deployment."""
    steps = cd_workflow_data["jobs"]["job-7-protected-cd-deployment"].get("steps", [])
    for idx, step in enumerate(steps):
        if name_substring and name_substring in step.get("name", ""):
            return idx, step
        if uses_prefix and step.get("uses", "").startswith(uses_prefix):
            return idx, step
    return None, None


def test_cd_workflow_git_lfs_hydration_and_verification_order(cd_workflow_data):
    """Verify CD workflow hydrates Git LFS objects and verifies no pointers remain before registry validation."""
    checkout_idx, checkout_step = _find_cd_step(cd_workflow_data, uses_prefix="actions/checkout@")
    assert checkout_step is not None, "CD workflow must check out target commit"
    assert checkout_step.get("with", {}).get("lfs") is True, "CD checkout must enable lfs: true"

    hydrate_idx, hydrate_step = _find_cd_step(cd_workflow_data, name_substring="Hydrate Git LFS")
    assert hydrate_step is not None, "CD workflow must include an explicit Git LFS hydration step"
    assert "git lfs checkout" in hydrate_step.get("run", ""), "LFS hydration step must run 'git lfs checkout'"

    verify_idx, verify_step = _find_cd_step(cd_workflow_data, name_substring="Verify Git LFS")
    assert verify_step is not None, "CD workflow must include a Git LFS pointer verification step"
    assert "git lfs ls-files -l" in verify_step.get("run", ""), (
        "LFS verification step must inspect 'git lfs ls-files -l'"
    )

    registry_idx, registry_step = _find_cd_step(
        cd_workflow_data, name_substring="Verify Model Registry and Artifact Integrity"
    )
    assert registry_step is not None, "CD workflow must validate model registry artifacts"

    gates_idx, gates_step = _find_cd_step(cd_workflow_data, name_substring="Run Model Quality Gates")
    assert gates_step is not None, "CD workflow must run model quality gates"

    assert checkout_idx < hydrate_idx < verify_idx < registry_idx < gates_idx, (
        f"Expected step order checkout ({checkout_idx}) < hydrate ({hydrate_idx}) "
        f"< verify_lfs ({verify_idx}) < registry_validate ({registry_idx}) < quality_gates ({gates_idx})"
    )


def _run_lfs_verify_step_with_mock_git(
    tmp_path: Path, verify_script: str, ls_files_output: str
) -> subprocess.CompletedProcess:
    """Execute the workflow's LFS verification script against a stubbed git binary in tmp_path."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    mock_git = bin_dir / "git"
    mock_git.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "lfs" ] && [ "$2" = "ls-files" ] && [ "$3" = "-l" ]; then\n'
        f"  cat <<'MOCK_EOF'\n{ls_files_output}\nMOCK_EOF\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    mock_git.chmod(mock_git.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    return subprocess.run(["bash", "-c", verify_script], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_cd_workflow_git_lfs_verification_fails_on_unhydrated_pointers(cd_workflow_data, tmp_path):
    """Verify the CD workflow's LFS verification script fails when pointers remain and passes when hydrated."""
    _, verify_step = _find_cd_step(cd_workflow_data, name_substring="Verify Git LFS")
    assert verify_step is not None
    verify_script = verify_step["run"]

    oid = "4a522f955969b333ac75fe534bb16c7ef56962cb9121ea51515322f92de03c5b"
    rel_path = "data/processed/coastal_vulnerability_archetypes.parquet"
    target_file = tmp_path / rel_path
    target_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Pointer status '-' reported by git lfs ls-files -l -> must fail
    target_file.write_bytes(b"PAR1realparquetbytes")
    res_pointer_flag = _run_lfs_verify_step_with_mock_git(tmp_path, verify_script, f"{oid} - {rel_path}")
    assert res_pointer_flag.returncode != 0, "Verification must fail when git lfs ls-files reports '-'"
    assert "UNHYDRATED_POINTER" in res_pointer_flag.stderr

    # 2. On-disk pointer file despite '*' status -> must still fail
    target_file.write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize 1076485\n",
        encoding="utf-8",
    )
    res_pointer_disk = _run_lfs_verify_step_with_mock_git(tmp_path, verify_script, f"{oid} * {rel_path}")
    assert res_pointer_disk.returncode != 0, "Verification must fail when pointer header remains on disk"
    assert "ON_DISK_LFS_POINTER" in res_pointer_disk.stderr

    # 3. Empty git lfs ls-files -l output -> must fail rather than silently skipping
    res_empty = _run_lfs_verify_step_with_mock_git(tmp_path, verify_script, "")
    assert res_empty.returncode != 0, "Verification must not silently pass on empty LFS file list"

    # 4. Hydrated '*' status and non-pointer file on disk -> must pass
    target_file.write_bytes(b"PAR1realparquetbytes")
    res_valid = _run_lfs_verify_step_with_mock_git(tmp_path, verify_script, f"{oid} * {rel_path}")
    assert res_valid.returncode == 0, f"Expected verification to pass when hydrated: {res_valid.stderr}"


def test_cd_workflow_external_smoke_test_guards_and_contracts(cd_workflow_data):
    """Verify external smoke tests are excluded from simulation and validate all required read-only endpoints."""
    _, smoke_step = _find_cd_step(cd_workflow_data, name_substring="Execute Post-Deployment Smoke Tests")
    assert smoke_step is not None, "CD workflow must define Execute Post-Deployment Smoke Tests step"

    condition = smoke_step.get("if", "")
    assert "steps.resolve_target.outputs.target_environment != 'simulation'" in condition, (
        "External smoke tests must be explicitly excluded during simulation"
    )
    assert "steps.resolve_target.outputs.public_tunnel_url != ''" in condition, (
        "External smoke tests must require a non-empty resolved public_tunnel_url"
    )
    assert "steps.resolve_target.outputs.enable_smoke_tests == 'true'" in condition, (
        "External smoke tests must require resolved enable_smoke_tests == 'true'"
    )

    step_env = smoke_step.get("env", {})
    assert step_env.get("TARGET_TUNNEL_URL") == "${{ steps.resolve_target.outputs.public_tunnel_url }}"

    script = smoke_step.get("run", "")
    assert "rstrip(\"/\")" in script, "Smoke test script must normalize trailing '/' from URL"
    assert "urlparse" in script and '"https"' in script, "Smoke test script must enforce HTTPS URLs"
    assert 'method="GET"' in script, "Smoke tests must explicitly issue read-only GET requests"
    assert "json.loads" in script, "Smoke tests must parse and validate JSON responses"

    for forbidden in ["/api/models/predict", "/api/assistant/chat", "POST", "PUT", "DELETE", "PATCH"]:
        assert forbidden not in script, f"Smoke tests must remain read-only and never use '{forbidden}'"

    required_endpoints = [
        '"/"',
        '"/health"',
        '"/ready"',
        '"/api/health"',
        '"/api/dashboard/overview"',
        '"/api/districts"',
        '"/openapi.json"',
    ]
    for ep in required_endpoints:
        assert ep in script, f"Smoke test script must cover required endpoint {ep}"


def _run_smoke_script_with_mock_urllib(
    tmp_path: Path,
    smoke_script: str,
    target_url: str,
    responses_by_path: dict | None = None,
) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """Execute the workflow smoke-test script with a local sitecustomize urllib stub."""
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir(exist_ok=True)
    log_file = tmp_path / "requests.json"
    fixtures_file = tmp_path / "fixtures.json"
    fixtures_file.write_text(json.dumps(responses_by_path or {}), encoding="utf-8")

    (stub_dir / "sitecustomize.py").write_text(
        "import json, os, urllib.parse, urllib.request\n"
        "from pathlib import Path\n"
        "_FIXTURES = json.loads(Path(os.environ['SMOKE_FIXTURES']).read_text())\n"
        "_LOG = Path(os.environ['SMOKE_LOG'])\n"
        "_CALLS = []\n"
        "class _FakeResp:\n"
        "    def __init__(self, status, body, ctype):\n"
        "        self.status = status\n"
        "        self._body = body.encode('utf-8')\n"
        "        self.headers = {'Content-Type': ctype}\n"
        "    def read(self):\n"
        "        return self._body\n"
        "    def __enter__(self):\n"
        "        return self\n"
        "    def __exit__(self, *args):\n"
        "        return False\n"
        "def _fake_urlopen(req, timeout=20):\n"
        "    url = req.full_url\n"
        "    parsed = urllib.parse.urlparse(url)\n"
        "    _CALLS.append({'url': url, 'method': req.get_method(), 'timeout': timeout, 'path': parsed.path})\n"
        "    _LOG.write_text(json.dumps(_CALLS))\n"
        "    entry = _FIXTURES.get(parsed.path, {'status': 404, 'body': '{}', 'ctype': 'application/json'})\n"
        "    return _FakeResp(entry['status'], entry['body'], entry['ctype'])\n"
        "urllib.request.urlopen = _fake_urlopen\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["TARGET_TUNNEL_URL"] = target_url
    env["PYTHONPATH"] = f"{stub_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["SMOKE_FIXTURES"] = str(fixtures_file)
    env["SMOKE_LOG"] = str(log_file)
    proc = subprocess.run(["bash", "-c", smoke_script], cwd=tmp_path, env=env, capture_output=True, text=True)
    calls = json.loads(log_file.read_text(encoding="utf-8")) if log_file.is_file() else []
    return proc, calls


def _valid_smoke_fixtures() -> dict:
    return {
        "/": {
            "status": 200,
            "ctype": "text/html; charset=utf-8",
            "body": (
                "<!doctype html><html><head><title>CYCLONE INTEL</title></head>"
                '<body><div id="root"></div></body></html>'
            ),
        },
        "/health": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"status": "healthy", "dataset_loaded": True, "model_loaded": True, "total_units": 1879}),
        },
        "/ready": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"ready": True, "dataset_loaded": True, "model_loaded": True, "version": "2.0.0"}),
        },
        "/api/health": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"status": "healthy", "dataset_loaded": True, "model_loaded": True, "total_units": 1879}),
        },
        "/api/dashboard/overview": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"total_units": 1879, "districts": [{"district_name": "Udupi"}], "priority_band_counts": {}}),
        },
        "/api/districts": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"total_districts": 3, "districts": [{}, {}, {}]}),
        },
        "/openapi.json": {
            "status": 200,
            "ctype": "application/json",
            "body": json.dumps({"openapi": "3.1.0", "info": {"title": "Cyclone API"}, "paths": {"/health": {}}}),
        },
    }


def test_cd_workflow_external_smoke_test_url_validation_and_contract_checks(cd_workflow_data, tmp_path):
    """Verify URL normalization, HTTPS enforcement, read-only GETs, and JSON/HTML response validation."""
    _, smoke_step = _find_cd_step(cd_workflow_data, name_substring="Execute Post-Deployment Smoke Tests")
    assert smoke_step is not None
    smoke_script = smoke_step["run"]

    # 1. Non-HTTPS and malformed URLs must fail before issuing any HTTP request
    for bad_url in ["http://example.trycloudflare.com", "not-a-url", "https://", "https://user:pass@example.com"]:
        proc, calls = _run_smoke_script_with_mock_urllib(tmp_path, smoke_script, bad_url, _valid_smoke_fixtures())
        assert proc.returncode != 0, f"Expected non-HTTPS/invalid URL '{bad_url}' to fail"
        assert "Invalid public_tunnel_url" in proc.stderr
        assert calls == [], f"No HTTP requests should be sent for invalid URL '{bad_url}'"

    # 2. Trailing '/' is stripped and all 7 endpoints pass with valid payloads
    fixtures = _valid_smoke_fixtures()
    proc_ok, calls_ok = _run_smoke_script_with_mock_urllib(
        tmp_path, smoke_script, "https://sample.trycloudflare.com///", fixtures
    )
    assert proc_ok.returncode == 0, f"Expected valid smoke run to pass: {proc_ok.stderr}"
    assert [c["url"] for c in calls_ok] == [
        "https://sample.trycloudflare.com/",
        "https://sample.trycloudflare.com/health",
        "https://sample.trycloudflare.com/ready",
        "https://sample.trycloudflare.com/api/health",
        "https://sample.trycloudflare.com/api/dashboard/overview",
        "https://sample.trycloudflare.com/api/districts",
        "https://sample.trycloudflare.com/openapi.json",
    ]
    assert all(c["method"] == "GET" for c in calls_ok)

    # 3. Unready /ready payload must fail even when HTTP 200 is returned
    bad_ready = _valid_smoke_fixtures()
    bad_ready["/ready"]["body"] = json.dumps({"ready": False, "dataset_loaded": True, "model_loaded": False})
    proc_ready_fail, _ = _run_smoke_script_with_mock_urllib(
        tmp_path, smoke_script, "https://sample.trycloudflare.com", bad_ready
    )
    assert proc_ready_fail.returncode != 0
    assert "FAIL: GET /ready" in proc_ready_fail.stderr

    # 4. Non-JSON or broken frontend / OpenAPI responses must fail
    bad_json = _valid_smoke_fixtures()
    bad_json["/openapi.json"]["body"] = "not-json"
    bad_json["/"]["body"] = "plain error text"
    bad_json["/"]["ctype"] = "text/plain"
    proc_bad_body, _ = _run_smoke_script_with_mock_urllib(
        tmp_path, smoke_script, "https://sample.trycloudflare.com", bad_json
    )
    assert proc_bad_body.returncode != 0
    assert "FAIL: GET / " in proc_bad_body.stderr
    assert "FAIL: GET /openapi.json" in proc_bad_body.stderr


def test_ci_workflow_image_publish_hardening(ci_workflow_data):
    """Verify CI Job 6 GHCR publish step enforces strict shell error handling and immutable SHA tags."""
    job6 = ci_workflow_data["jobs"]["job-6-docker-validation"]
    publish_step = None
    for step in job6.get("steps", []):
        if "Publish" in step.get("name", "") and "GHCR" in step.get("name", ""):
            publish_step = step
            break

    assert publish_step is not None
    script = publish_step.get("run", "")
    assert "set -euo pipefail" in script, "Job 6 publish step must enforce set -euo pipefail"
    assert 'for TAG in "sha-$SHORT_SHA" "latest"; do' in script


def test_cd_workflow_automatic_workflow_run_trigger_and_gates(ci_workflow_data, cd_workflow_data):
    """Verify CD workflow safely supports gated workflow_run alongside manual workflow_dispatch."""
    triggers = cd_workflow_data.get("on") or cd_workflow_data.get(True, {})
    assert "workflow_dispatch" in triggers
    assert "workflow_run" in triggers
    assert "push" not in triggers
    assert "pull_request" not in triggers

    wf_run = triggers["workflow_run"]
    assert wf_run.get("workflows") == [ci_workflow_data["name"]]
    assert wf_run.get("types") == ["completed"]
    assert wf_run.get("branches") == ["master"]

    concurrency = cd_workflow_data.get("concurrency", {})
    assert concurrency.get("group") == "cyclone-deployment-lock"
    assert concurrency.get("cancel-in-progress") is False

    cd_job = cd_workflow_data["jobs"]["job-7-protected-cd-deployment"]
    job_if = cd_job.get("if", "")
    for required_guard in [
        "Bhavanish5041/cyclone-preparedness-assistant",
        "github.event_name == 'workflow_dispatch'",
        "github.event_name == 'workflow_run'",
        "vars.AUTO_CD_ENABLED == 'true'",
        "github.event.workflow_run.conclusion == 'success'",
        "github.event.workflow_run.event == 'push'",
        "github.event.workflow_run.head_branch == 'master'",
        "github.event.workflow_run.head_repository.full_name == 'Bhavanish5041/cyclone-preparedness-assistant'",
    ]:
        assert required_guard in job_if, f"Job condition missing guard: {required_guard}"

    env_name = cd_job.get("environment", {}).get("name", "")
    assert "vars.AUTO_CD_ENVIRONMENT || 'staging'" in env_name
    assert "github.event.inputs.target_environment" in env_name


def test_cd_workflow_dual_mode_input_resolution_and_downstream_wiring(cd_workflow_data):
    """Verify resolve_target handles dual modes safely and all downstream steps use resolved outputs."""
    cd_job = cd_workflow_data["jobs"]["job-7-protected-cd-deployment"]
    steps = cd_job.get("steps", [])
    resolve_idx, resolve_step = _find_cd_step(cd_workflow_data, name_substring="Validate Safety Gates")
    assert resolve_step is not None
    assert resolve_step.get("id") == "resolve_target"

    resolve_env = resolve_step.get("env", {})
    assert resolve_env.get("WF_RUN_HEAD_SHA") == "${{ github.event.workflow_run.head_sha }}"
    assert resolve_env.get("AUTO_CD_ENABLED") == "${{ vars.AUTO_CD_ENABLED }}"
    assert resolve_env.get("AUTO_CD_ENVIRONMENT") == "${{ vars.AUTO_CD_ENVIRONMENT }}"
    assert resolve_env.get("AUTO_CD_SERVICES") == "${{ vars.AUTO_CD_SERVICES }}"

    script = resolve_step.get("run", "")
    for required_fragment in [
        'IMAGE_TAG="sha-${RESOLVED_SHA:0:7}"',
        'RESOLVED_SERVICES="${RESOLVED_SERVICES:-api,dashboard}"',
        'RESOLVED_ENABLE_SMOKE="false"',
        'if [ "$COMPARE_STATUS" != "identical" ]; then',
        "target_environment=$TARGET_ENV",
        "target_commit=$RESOLVED_SHA",
        "image_tag=$IMAGE_TAG",
        "services=$RESOLVED_SERVICES",
        "enable_smoke_tests=$RESOLVED_ENABLE_SMOKE",
        "public_tunnel_url=$RESOLVED_TUNNEL_URL",
    ]:
        assert required_fragment in script, f"resolve_target missing expected logic: {required_fragment}"

    # Ensure downstream steps never read github.event.inputs directly
    for step in steps[resolve_idx + 1:]:
        step_blob = yaml.safe_dump(step)
        assert "github.event.inputs" not in step_blob, (
            f"Downstream step '{step.get('name')}' must consume steps.resolve_target.outputs, not github.event.inputs"
        )

    _, ghcr_step = _find_cd_step(cd_workflow_data, name_substring="Log in to GitHub Container Registry")
    assert "steps.resolve_target.outputs.target_environment != 'simulation'" in ghcr_step.get("if", "")

    _, deploy_step = _find_cd_step(cd_workflow_data, name_substring="Execute Controlled Deployment")
    deploy_run = deploy_step.get("run", "")
    assert "steps.resolve_target.outputs.image_tag" in deploy_run
    assert "steps.resolve_target.outputs.target_commit" in deploy_run
    assert "steps.resolve_target.outputs.services" in deploy_run
    assert "steps.resolve_target.outputs.target_environment" in deploy_run

    _, local_val_step = _find_cd_step(cd_workflow_data, name_substring="Execute Local Post-Deployment Validation")
    assert "steps.resolve_target.outputs.target_environment != 'simulation'" in local_val_step.get("if", "")


def _run_resolve_target_simulation(
    tmp_path: Path,
    resolve_script: str,
    env_overrides: dict[str, str],
    compare_status: str = "identical",
) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    """Run the resolve_target bash script against a stubbed curl binary in tmp_path."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    mock_curl = bin_dir / "curl"
    mock_curl.write_text(
        "#!/usr/bin/env bash\n"
        'args="$*"\n'
        'if [[ "$args" == *"-w %{http_code}"* ]]; then\n'
        '  printf "200"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$args" == *"/compare/master..."* ]]; then\n'
        f'  printf \'{{"status": "{compare_status}"}}\'\n'
        "  exit 0\n"
        "fi\n"
        'printf \'{{"sha": "%s"}}\' "${MOCK_RESOLVED_SHA:-}"\n',
        encoding="utf-8",
    )
    mock_curl.chmod(mock_curl.stat().st_mode | stat.S_IXUSR)

    gh_output = tmp_path / "github_output.txt"
    gh_output.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["GITHUB_OUTPUT"] = str(gh_output)
    base_env = {
        "GH_TOKEN": "dummy",
        "REPO_NAME": "Bhavanish5041/cyclone-preparedness-assistant",
        "GIT_REF": "refs/heads/master",
        "TRIGGER_SHA": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "INPUT_TARGET_ENV": "",
        "INPUT_IMAGE_TAG": "",
        "INPUT_COMMIT_SHA": "",
        "INPUT_SERVICES": "",
        "INPUT_CONFIRM": "",
        "INPUT_TUNNEL_URL": "",
        "INPUT_ENABLE_SMOKE": "",
        "AUTO_CD_ENABLED": "false",
        "AUTO_CD_ENVIRONMENT": "",
        "AUTO_CD_SERVICES": "",
        "AUTO_CD_ENABLE_SMOKE_TESTS": "",
        "AUTO_CD_PUBLIC_TUNNEL_URL": "",
        "WF_RUN_CONCLUSION": "",
        "WF_RUN_EVENT": "",
        "WF_RUN_HEAD_BRANCH": "",
        "WF_RUN_HEAD_REPO": "",
        "WF_RUN_HEAD_SHA": "",
    }
    base_env.update(env_overrides)
    env.update(base_env)

    proc = subprocess.run(["bash", "-c", resolve_script], cwd=tmp_path, env=env, capture_output=True, text=True)
    outputs = {}
    for line in gh_output.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            outputs[k] = v
    return proc, outputs


def test_cd_workflow_resolve_target_bash_simulation(cd_workflow_data, tmp_path):
    """Simulate manual and automatic resolve_target paths to verify safety rejections and outputs."""
    _, resolve_step = _find_cd_step(cd_workflow_data, name_substring="Validate Safety Gates")
    script = resolve_step["run"]
    head_sha = "1234567890abcdef1234567890abcdef12345678"
    other_sha = "ffffffffffffffffffffffffffffffffffffffff"

    valid_auto = {
        "EVENT_NAME": "workflow_run",
        "AUTO_CD_ENABLED": "true",
        "WF_RUN_CONCLUSION": "success",
        "WF_RUN_EVENT": "push",
        "WF_RUN_HEAD_BRANCH": "master",
        "WF_RUN_HEAD_REPO": "Bhavanish5041/cyclone-preparedness-assistant",
        "WF_RUN_HEAD_SHA": head_sha,
        "TRIGGER_SHA": other_sha,
    }

    # 1. Valid automatic workflow_run uses head_sha (not TRIGGER_SHA) and defaults safely
    proc_ok, out_ok = _run_resolve_target_simulation(tmp_path, script, valid_auto, compare_status="identical")
    assert proc_ok.returncode == 0, f"Automatic mode failed unexpectedly: {proc_ok.stdout}\n{proc_ok.stderr}"
    assert out_ok == {
        "target_environment": "staging",
        "target_commit": head_sha,
        "image_tag": "sha-1234567",
        "services": "api,dashboard",
        "enable_smoke_tests": "false",
        "public_tunnel_url": "",
    }

    # 2. Automatic mode rejects disabled kill-switch, non-success, PRs, wrong branch, fork, and simulation env
    for bad_patch in [
        {"AUTO_CD_ENABLED": "false"},
        {"WF_RUN_CONCLUSION": "failure"},
        {"WF_RUN_EVENT": "pull_request"},
        {"WF_RUN_HEAD_BRANCH": "feature-x"},
        {"WF_RUN_HEAD_REPO": "someone-else/cyclone-preparedness-assistant"},
        {"AUTO_CD_ENVIRONMENT": "simulation"},
    ]:
        bad_env = dict(valid_auto, **bad_patch)
        proc_bad, _ = _run_resolve_target_simulation(tmp_path, script, bad_env, compare_status="identical")
        assert proc_bad.returncode != 0, f"Expected automatic mode rejection for {bad_patch}"

    # 3. Stale/out-of-order CI commit (compare/master == behind) is rejected in automatic mode
    proc_stale, _ = _run_resolve_target_simulation(tmp_path, script, valid_auto, compare_status="behind")
    assert proc_stale.returncode != 0
    assert "out-of-order" in proc_stale.stdout.lower()

    # 4. Manual workflow_dispatch still enforces CONFIRM-DEPLOY and permits simulation + behind master rollback
    manual_no_confirm = {
        "EVENT_NAME": "workflow_dispatch",
        "INPUT_TARGET_ENV": "simulation",
        "INPUT_IMAGE_TAG": f"sha-{head_sha[:7]}",
        "INPUT_COMMIT_SHA": head_sha,
        "INPUT_SERVICES": "auto",
        "INPUT_CONFIRM": "NOPE",
        "INPUT_ENABLE_SMOKE": "true",
    }
    proc_no_conf, _ = _run_resolve_target_simulation(tmp_path, script, manual_no_confirm)
    assert proc_no_conf.returncode != 0

    manual_ok = dict(manual_no_confirm, INPUT_CONFIRM="CONFIRM-DEPLOY")
    proc_man_ok, out_man = _run_resolve_target_simulation(tmp_path, script, manual_ok)
    assert proc_man_ok.returncode == 0, f"Manual simulation failed: {proc_man_ok.stdout}"
    assert out_man["target_environment"] == "simulation"
    assert out_man["image_tag"] == f"sha-{head_sha[:7]}"

    manual_rollback = dict(manual_ok, INPUT_TARGET_ENV="production", INPUT_SERVICES="api,dashboard")
    proc_rb, out_rb = _run_resolve_target_simulation(tmp_path, script, manual_rollback, compare_status="behind")
    assert proc_rb.returncode == 0
    assert out_rb["target_environment"] == "production"
