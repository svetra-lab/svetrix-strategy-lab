import pytest

from svetrix_lab.formats import FormatError, load_experiment_config, load_hypothesis


def test_valid_hypothesis_loads(workspace):
    h = load_hypothesis(workspace / "H-001.yaml")
    assert h.id == "H-001" and h.min_sample == 8 and h.file_hash.startswith("sha256:")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("id: H-001", "id: X-1"),
        ("min_sample: 8", "min_sample: 0"),
        ("min_sample: 8", "min_sample: true"),
        ("expected_sign: none", "expected_sign: up"),
        ("metric: mean", "metric: ''"),
    ],
)
def test_invalid_hypothesis_is_rejected(workspace, old, new):
    p = workspace / "H-001.yaml"
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(FormatError):
        load_hypothesis(p)


def test_hypothesis_with_unknown_key_is_rejected(workspace):
    p = workspace / "H-001.yaml"
    p.write_text(p.read_text() + "extra: 1\n")
    with pytest.raises(FormatError, match="unknown"):
        load_hypothesis(p)


def test_missing_key_is_rejected(workspace):
    p = workspace / "H-001.yaml"
    p.write_text(p.read_text().replace("test: t\n", ""))
    with pytest.raises(FormatError, match="missing"):
        load_hypothesis(p)


def test_config_loads(workspace):
    c = load_experiment_config(workspace / "E-001.yaml")
    assert c.experiment == "trivial_mean" and c.seed == 7 and c.params == {"bootstrap": 50}


def test_config_rejects_code_tags(workspace):
    p = workspace / "E-001.yaml"
    p.write_text("hypothesis_id: !!python/object/apply:os.system ['echo pwned']\n")
    with pytest.raises(FormatError):
        load_experiment_config(p)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("seed: 7", "seed: 'x'"),
        ("seed: 7", "seed: true"),
        ("params:\n  bootstrap: 50", "params: 3"),
    ],
)
def test_invalid_config_is_rejected(workspace, old, new):
    p = workspace / "E-001.yaml"
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(FormatError):
        load_experiment_config(p)
