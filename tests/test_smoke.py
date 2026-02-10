def test_readme_exists():
    import os
    assert os.path.exists('README.md')

def test_data_docs_exists():
    import os
    assert os.path.exists('data/docs/example.txt')
