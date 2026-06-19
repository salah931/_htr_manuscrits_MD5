"""Test smoke : le package et la configuration s'importent correctement."""

from htr import __version__, config


def test_package_version():
    assert isinstance(__version__, str)


def test_project_root_exists():
    """La racine déduite par config.py doit pointer sur le dossier du projet."""
    assert config.PROJECT_ROOT.exists()
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()


def test_seed_is_int():
    assert isinstance(config.SEED, int)
