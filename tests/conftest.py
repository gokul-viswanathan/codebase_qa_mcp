"""Shared test fixtures and configuration."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Generator

import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory that is cleaned up after the test."""
    tmpdir = Path(tempfile.mkdtemp())
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def sample_repo(temp_dir: Path) -> Path:
    """Create a minimal git repository with sample code files."""
    repo_path = temp_dir / "sample_repo"
    repo_path.mkdir()

    (repo_path / "main.py").write_text(
        '''"""Main application module."""

def authenticate_user(username: str, password: str) -> bool:
    """Authenticate a user with username and password."""
    if not username or not password:
        return False
    return True


def get_user_data(user_id: int) -> dict:
    """Fetch user data from the database."""
    return {"id": user_id, "name": "Test User", "email": "test@example.com"}


class DatabaseConnection:
    """Database connection handler."""
    
    def __init__(self, host: str = "localhost", port: int = 5432):
        self.host = host
        self.port = port
        self.connected = False
    
    def connect(self) -> bool:
        """Establish database connection."""
        self.connected = True
        return True
    
    def disconnect(self) -> None:
        """Close database connection."""
        self.connected = False
'''
    )

    (repo_path / "app.js").write_text(
        """// Application entry point
const express = require('express');
const app = express();

function validateToken(token) {
    if (!token || token.length < 10) {
        return false;
    }
    return true;
}

app.get('/api/users/:id', (req, res) => {
    res.json({ id: req.params.id, name: 'Test User' });
});

module.exports = { validateToken, app };
"""
    )

    (repo_path / "README.md").write_text(
        """# Sample Repository

This is a test repository for unit testing.

## Features

- Authentication module
- Database connection handling
- REST API endpoints
"""
    )

    (repo_path / "config.yaml").write_text(
        """database:
  host: localhost
  port: 5432
  name: test_db

app:
  port: 3000
  debug: true
"""
    )

    subprocess.run(["git", "init"], cwd=repo_path, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo_path, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "Initial commit"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )

    return repo_path


@pytest.fixture
def empty_repo(temp_dir: Path) -> Path:
    """Create an empty git repository with no source files."""
    repo_path = temp_dir / "empty_repo"
    repo_path.mkdir()

    subprocess.run(["git", "init"], cwd=repo_path, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "Initial commit", "--allow-empty"],
        cwd=repo_path,
        capture_output=True,
        check=True,
    )

    return repo_path


@pytest.fixture
def non_git_dir(temp_dir: Path) -> Path:
    """Create a directory that is not a git repository."""
    dir_path = temp_dir / "not_git"
    dir_path.mkdir()
    (dir_path / "file.txt").write_text("Just a text file")
    return dir_path


@pytest.fixture
def sample_repo_with_uncommitted(sample_repo: Path) -> Path:
    """Create a sample repo with uncommitted changes."""
    main_py = sample_repo / "main.py"
    content = main_py.read_text()
    main_py.write_text(content + "\n# Uncommitted change\n")

    (sample_repo / "new_file.py").write_text(
        '''"""New file with uncommitted changes."""

def new_function():
    """A new function."""
    pass
'''
    )

    return sample_repo


@pytest.fixture
def mock_file_dict() -> dict:
    """Sample file dictionary for chunk_file testing."""
    return {
        "path": "test.py",
        "content": '''"""Test module."""

def hello():
    """Print hello."""
    print("Hello, World!")

class MyClass:
    """A test class."""
    
    def method_one(self):
        """First method."""
        pass
    
    def method_two(self):
        """Second method."""
        pass
''',
        "language": "python",
    }


@pytest.fixture
def temp_chroma_db(temp_dir: Path, monkeypatch) -> Path:
    """Create a temporary ChromaDB directory and patch the config."""
    chroma_path = temp_dir / "chroma_db"
    monkeypatch.setenv("CODEBASE_QA_CHROMA_PATH", str(chroma_path))
    return chroma_path
