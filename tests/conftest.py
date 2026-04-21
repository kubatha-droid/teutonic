def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: tests requiring network access (S3 shard downloads)",
    )
