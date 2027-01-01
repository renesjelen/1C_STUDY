"""Локальная студия настройки и запуска дообучения."""

__all__ = ["create_app"]


def create_app():
    from qwen_1c.studio.app import create_app as _create

    return _create()
