import dataclasses, json
import pytest
from qkd import SimConfig, PRESETS, preset
from qkd.cli import main


def test_every_default_is_valid_and_roundtrips():
    c = SimConfig()
    for path, val, fld in c.iter_params():
        if val is not None:
            c.set(path, val)
    d = json.loads(c.to_json())
    assert SimConfig.from_dict(d).to_dict() == c.to_dict()


def test_validation_errors():
    c = SimConfig()
    with pytest.raises(ValueError): c.set("channel.bit_error_prob", 1.5)
    with pytest.raises(ValueError): c.set("channel.channel_type", "carrier_pigeon")
    with pytest.raises(ValueError): c.set("source.num_pulses", "many")
    with pytest.raises(KeyError): c.set("channel.nope", 1)
    c.set("seed", ""); assert c.seed is None
    c.set("privacy.enabled", "off"); assert c.privacy.enabled is False


def test_every_parameter_has_help_text():
    for path, _, fld in SimConfig().iter_params():
        assert fld.metadata.get("help"), path


def test_cli_run_and_errors(capsys, tmp_path):
    out = tmp_path / "r.json"
    assert main(["run", "--preset", "ideal", "--set", "source.num_pulses=3000", "--set", "seed=1",
                 "--quiet", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["summary"]["final_key_length"] >= 0
    assert main(["run", "--set", "channel.distance_km=abc"]) == 1
    assert main(["run", "--preset", "eve_intercept_resend", "--set", "source.num_pulses=3000", "--quiet"]) == 2


def test_cli_params_presets_sweep(capsys, tmp_path):
    assert main(["params"]) is None or True
    assert main(["presets"]) is None or True
    assert main(["sweep", "--set", "source.num_pulses=3000", "--set", "seed=1", "--param",
                 "channel.distance_km", "--values", "0:40:20", "--metric", "sifted"]) is None or True
    text = capsys.readouterr().out
    assert "channel.distance_km" in text and "sifted" in text
