def test_entry_points_import_without_torch():
    # torch is an optional extra; the CLI must import in CI without it
    from arabic_english_nlp import run

    assert callable(run.main)
