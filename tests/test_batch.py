from reconstruction.batch import fingerprint,shard
def test_fingerprint():
    assert fingerprint(8,"a")!=fingerprint(8,"b")
def test_recovery(tmp_path):
    a=shard(tmp_path,8,"test")
    assert a["status"]=="COMPLETED" and not a["cached"]
    b=shard(tmp_path,8,"test")
    assert b["cached"]
    (tmp_path/a["key"]/"report.json").write_text("corrupt")
    c=shard(tmp_path,8,"test")
    assert c["status"]=="COMPLETED" and not c["cached"]
