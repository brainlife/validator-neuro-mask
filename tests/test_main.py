import base64
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import nibabel as nib
import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_validator(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    singularity = bin_dir / "singularity"
    singularity.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$*" >> container-commands.txt\n'
        'if [ "${FAIL_PREVIEW:-}" = 1 ]; then exit 125; fi\n'
        'shift 3\n'
        'exec "$TEST_PYTHON" "${@:2}"\n'
    )
    singularity.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TEST_PYTHON", sys.executable)

    def run(mask):
        (tmp_path / "config.json").write_text(json.dumps({"mask": str(mask)}))
        result = subprocess.run(["bash", str(ROOT / "main")], cwd=tmp_path, capture_output=True, text=True)
        product = json.loads((tmp_path / "product.json").read_text())
        return result, product

    return run


def save_mask(tmp_path, data, filename="mask with spaces.nii.gz"):
    path = tmp_path / filename
    nib.save(nib.Nifti1Image(data, np.diag([1, 2, 3, 1])), path)
    return path


def test_main_preserves_mask_bytes_and_emits_displayable_preview(tmp_path, run_validator):
    data = np.zeros((14, 18, 22), dtype=np.uint8)
    data[1:3, 4:7, 16:20] = 1
    mask = save_mask(tmp_path, data)
    result, product = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == mask.read_bytes()
    assert product["errors"] == []
    assert product["secondary"] is False
    assert product["brainlife"]
    preview = product["brainlife"][0]
    assert preview["type"] == "image/png"
    assert preview["name"]
    assert preview["desc"]
    assert not preview.get("_follow")
    image = Image.open(io.BytesIO(base64.b64decode(preview["base64"])))
    assert image.format == "PNG"
    assert max(image.size) <= 1600
    assert np.asarray(image).max() > 0
    assert not (tmp_path / "secondary").exists()
    commands = (tmp_path / "container-commands.txt").read_text()
    assert "dipy@sha256:c8995b74bc8d5389f770a31f39ab38815063e83940ac6f2390856601c950e143" in commands


def test_extensionless_upload_uses_preserved_nifti_filename(tmp_path, run_validator):
    mask = save_mask(tmp_path, np.ones((5, 6, 7), dtype=np.uint8))
    uploaded = tmp_path / "uploaded-object"
    mask.rename(uploaded)
    result, product = run_validator(uploaded)
    assert result.returncode == 0, result.stderr
    assert product["brainlife"]
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == uploaded.read_bytes()


def test_container_failure_keeps_original_output_and_reports_warning(tmp_path, monkeypatch, run_validator):
    monkeypatch.setenv("FAIL_PREVIEW", "1")
    mask = save_mask(tmp_path, np.ones((5, 6, 7), dtype=np.uint8))
    result, product = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == mask.read_bytes()
    assert product["errors"] == []
    assert product["secondary"] is False
    assert any("preview generation could not run" in warning for warning in product["warnings"])


def test_unavailable_container_and_host_python_keep_warning_and_mask(tmp_path, monkeypatch, run_validator):
    monkeypatch.setenv("FAIL_PREVIEW", "1")
    python = tmp_path / "bin/python3"
    python.write_text("#!/bin/sh\nexit 127\n")
    python.chmod(0o755)
    mask = save_mask(tmp_path, np.ones((5, 6, 7), dtype=np.uint8))
    result, product = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert product["warnings"] and "secondary" not in product
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == mask.read_bytes()


def test_corrupt_volume_does_not_turn_optional_rendering_into_copy_failure(tmp_path, run_validator):
    mask = tmp_path / "corrupt.nii.gz"
    mask.write_bytes(b"not a nifti")
    result, product = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == mask.read_bytes()
    assert product["errors"] == []
    assert product["warnings"]
    assert not product.get("brainlife")


def test_missing_mask_still_fails_before_preview(tmp_path, run_validator):
    result, product = run_validator(tmp_path / "absent.nii.gz")
    assert result.returncode != 0
    assert "secondary" not in product
    assert not (tmp_path / "container-commands.txt").exists()


def test_repeated_task_run_replaces_preview_without_changing_data(tmp_path, run_validator):
    mask = save_mask(tmp_path, np.ones((5, 6, 7), dtype=np.uint8))
    _, first = run_validator(mask)
    result, second = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert second == first
    assert (tmp_path / "output/mask.nii.gz").read_bytes() == mask.read_bytes()


@pytest.mark.parametrize("path_type", ["directory", "files", "file", "broken_link"])
def test_existing_secondary_path_on_rerun_keeps_archive_available(tmp_path, run_validator, path_type):
    mask = save_mask(tmp_path, np.ones((5, 6, 7), dtype=np.uint8))
    _, first = run_validator(mask)
    assert first["secondary"] is False
    secondary = tmp_path / "secondary"
    if path_type in ("directory", "files"):
        secondary.mkdir()
        if path_type == "files":
            (secondary / "preview.png").write_bytes(b"existing preview")
    elif path_type == "file":
        secondary.touch()
    else:
        secondary.symlink_to("missing")

    result, second = run_validator(mask)
    assert result.returncode == 0, result.stderr
    assert "secondary" not in second
    assert second["brainlife"] == first["brainlife"]
    assert os.path.lexists(secondary)


def test_inconclusive_lookup_discards_stale_declaration(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    product = tmp_path / "product.json"
    config.write_text("{}")
    product.write_text('{"errors": [], "warnings": [], "secondary": false}')
    update_product = runpy.run_path(str(ROOT / "preview.py"))["update_product"]

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "lstat", denied)
    update_product(config, product, runtime_failed=True)
    assert "secondary" not in json.loads(product.read_text())
