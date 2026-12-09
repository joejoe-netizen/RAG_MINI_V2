"""Fixtures comunes. Ningun test necesita Ollama ni red."""

from __future__ import annotations

from pathlib import Path

import subprocess

import pytest

from rag import voz as modulo_voz
from rag.config import Config
from rag.ollama_cliente import ClienteOllama
from tests.simulador import OllamaFalso


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Configuracion por defecto con todas las rutas en una carpeta temporal."""
    return Config(carpeta=tmp_path, documentos=tmp_path / "documentos")


@pytest.fixture
def ollama() -> OllamaFalso:
    return OllamaFalso()


@pytest.fixture
def cliente(config: Config, ollama: OllamaFalso) -> ClienteOllama:
    return ClienteOllama(config, transporte=ollama)


@pytest.fixture(autouse=True)
def sin_audio_real(monkeypatch):
    """
    Ningun test puede iniciar aplay ni cargar una voz real, aunque RAG_VOZ=1
    o el modelo exista en la maquina. Se bloquean los dos puntos de entrada y
    tambien cualquier Popen de aplay por otro camino.
    """
    popen_original = subprocess.Popen

    def popen_vigilado(argumentos, *a, **k):
        programa = argumentos[0] if isinstance(argumentos, (list, tuple)) else str(argumentos)
        if str(programa).rsplit("/", 1)[-1] == "aplay":
            raise AssertionError("los tests no deben iniciar aplay")
        return popen_original(argumentos, *a, **k)

    def prohibido(*_a, **_k):
        raise AssertionError("los tests no deben iniciar aplay ni cargar una voz real")

    monkeypatch.setattr(subprocess, "Popen", popen_vigilado)
    monkeypatch.setattr(modulo_voz, "_lanzar_aplay", prohibido)
    monkeypatch.setattr(modulo_voz.MotorPiper, "cargar", classmethod(prohibido))
