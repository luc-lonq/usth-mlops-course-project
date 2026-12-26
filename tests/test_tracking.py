import hashlib

from newsclf.tracking import data_hash, flatten


def test_flatten_nested_dict():
    assert flatten({"seed": 42, "model": {"C": 2}}) == {"seed": 42, "model.C": 2}


def test_data_hash_reads_dvc_pointer(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("a,b\n1,2\n")
    assert data_hash(str(csv)) == hashlib.md5(csv.read_bytes()).hexdigest()

    md5 = "3e8c637707b189585990a3487f59c6ea"
    (tmp_path / "x.csv.dvc").write_text(f"outs:\n- md5: {md5}\n  path: x.csv\n")
    assert data_hash(str(csv)) == md5
