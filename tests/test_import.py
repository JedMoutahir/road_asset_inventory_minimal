
def test_import():
    from raip.run import main as _main
    assert callable(_main)
