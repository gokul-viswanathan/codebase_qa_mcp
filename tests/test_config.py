"""Tests for config module."""

import os
from pathlib import Path

import pytest

from codebase_qa_mcp import config


class TestConfigConstants:
    """Test configuration constants."""

    def test_chunk_size_is_positive(self):
        assert config.CHUNK_SIZE > 0
        assert isinstance(config.CHUNK_SIZE, int)

    def test_chunk_overlap_less_than_chunk_size(self):
        assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
        assert isinstance(config.CHUNK_OVERLAP, int)

    def test_embedding_model_is_string(self):
        assert isinstance(config.EMBEDDING_MODEL, str)
        assert config.EMBEDDING_MODEL == "all-MiniLM-L6-v2"

    def test_top_k_default(self):
        assert config.TOP_K == 5
        assert isinstance(config.TOP_K, int)

    def test_grep_timeout_seconds(self):
        assert config.GREP_TIMEOUT_SECONDS > 0

    def test_max_grep_results(self):
        assert config.MAX_GREP_RESULTS > 0

    def test_max_diff_results(self):
        assert config.MAX_DIFF_RESULTS > 0


class TestSupportedExtensions:
    """Test supported file extensions."""

    def test_supported_extensions_is_set(self):
        assert isinstance(config.SUPPORTED_EXTENSIONS, set)
        assert len(config.SUPPORTED_EXTENSIONS) > 0

    def test_python_extension(self):
        assert ".py" in config.SUPPORTED_EXTENSIONS

    def test_javascript_extensions(self):
        assert ".js" in config.SUPPORTED_EXTENSIONS
        assert ".jsx" in config.SUPPORTED_EXTENSIONS

    def test_typescript_extensions(self):
        assert ".ts" in config.SUPPORTED_EXTENSIONS
        assert ".tsx" in config.SUPPORTED_EXTENSIONS

    def test_go_extension(self):
        assert ".go" in config.SUPPORTED_EXTENSIONS

    def test_rust_extension(self):
        assert ".rs" in config.SUPPORTED_EXTENSIONS

    def test_java_extension(self):
        assert ".java" in config.SUPPORTED_EXTENSIONS

    def test_markdown_extension(self):
        assert ".md" in config.SUPPORTED_EXTENSIONS

    def test_yaml_extensions(self):
        assert ".yaml" in config.SUPPORTED_EXTENSIONS
        assert ".yml" in config.SUPPORTED_EXTENSIONS

    def test_json_extension(self):
        assert ".json" in config.SUPPORTED_EXTENSIONS

    def test_shell_extensions(self):
        assert ".sh" in config.SUPPORTED_EXTENSIONS
        assert ".bash" in config.SUPPORTED_EXTENSIONS

    def test_dockerfile(self):
        assert ".dockerfile" in config.SUPPORTED_EXTENSIONS


class TestIgnoredDirs:
    """Test ignored directories configuration."""

    def test_ignored_dirs_is_set(self):
        assert isinstance(config.IGNORED_DIRS, set)
        assert len(config.IGNORED_DIRS) > 0

    def test_git_dir_ignored(self):
        assert ".git" in config.IGNORED_DIRS

    def test_node_modules_ignored(self):
        assert "node_modules" in config.IGNORED_DIRS

    def test_venv_dirs_ignored(self):
        assert ".venv" in config.IGNORED_DIRS
        assert "venv" in config.IGNORED_DIRS

    def test_pycache_ignored(self):
        assert "__pycache__" in config.IGNORED_DIRS

    def test_build_dirs_ignored(self):
        assert "build" in config.IGNORED_DIRS
        assert "dist" in config.IGNORED_DIRS


class TestChromaDBPath:
    """Test ChromaDB path configuration."""

    def test_chroma_db_path_default(self, monkeypatch):
        monkeypatch.delenv("CODEBASE_QA_CHROMA_PATH", raising=False)
        path = config.CHROMA_DB_PATH
        assert isinstance(path, str)
        assert ".local/share/codebase-qa-mcp/chroma_db" in path

    def test_chroma_db_path_from_env(self, monkeypatch):
        monkeypatch.setenv("CODEBASE_QA_CHROMA_PATH", "/custom/path/chroma")
        from importlib import reload

        reload(config)
        assert config.CHROMA_DB_PATH == "/custom/path/chroma"
        monkeypatch.delenv("CODEBASE_QA_CHROMA_PATH", raising=False)
        reload(config)
