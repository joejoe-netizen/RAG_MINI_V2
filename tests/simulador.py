"""
simulador.py
Transporte HTTP falso que imita a Ollama, para que los tests no necesiten red.

Se inyecta en ClienteOllama en lugar del modulo requests. Registra cada
peticion para que los tests puedan inspeccionar el cuerpo enviado.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional


class RespuestaFalsa:
    def __init__(self, codigo: int = 200, cuerpo: Any = None,
                 lineas: Optional[List[Dict]] = None) -> None:
        self.status_code = codigo
        self._cuerpo = cuerpo
        self._lineas = lineas or []
        self.cerrada = False

    def json(self) -> Any:
        if isinstance(self._cuerpo, Exception):
            raise self._cuerpo
        return self._cuerpo

    def iter_lines(self):
        for dato in self._lineas:
            yield json.dumps(dato).encode("utf-8") if isinstance(dato, dict) else dato

    def close(self) -> None:
        self.cerrada = True


class OllamaFalso:
    """
    Imita los endpoints usados: /api/tags, /api/show, /api/chat y /api/embed.

    - 'modelos': nombres que devuelve /api/tags.
    - 'capacidades': lo que declara /api/show.
    - 'respuesta_chat': funcion (cuerpo) -> texto para /api/chat.
    - 'vector': funcion (texto) -> lista de floats para /api/embed.
    """

    def __init__(self, modelos: Optional[List[str]] = None,
                 capacidades: Optional[List[str]] = None,
                 respuesta_chat: Optional[Callable[[Dict], str]] = None,
                 vector: Optional[Callable[[str], List[float]]] = None,
                 prompt_tokens: Optional[Callable[[Dict], int]] = None) -> None:
        self.modelos = modelos if modelos is not None else ["qwen3.5:4b-q8_0", "bge-m3:latest"]
        self.capacidades = capacidades if capacidades is not None else ["completion", "thinking"]
        self.respuesta_chat = respuesta_chat or (lambda cuerpo: "respuesta de prueba")
        self.vector = vector or (lambda texto: [1.0, float(len(texto) % 7), 0.5])
        self.prompt_tokens = prompt_tokens or (
            lambda cuerpo: sum(len(m["content"]) for m in cuerpo["messages"]) // 4
            + 8 * len(cuerpo["messages"]))
        self.peticiones: List[Dict] = []
        self.caido = False

    def get(self, url: str, timeout: Any = None, **kwargs: Any) -> RespuestaFalsa:
        self.peticiones.append({"metodo": "GET", "url": url})
        if self.caido:
            raise ConnectionError("ollama caido")
        if url.endswith("/api/tags"):
            return RespuestaFalsa(200, {"models": [{"name": m} for m in self.modelos]})
        return RespuestaFalsa(404, {})

    def post(self, url: str, json: Any = None, timeout: Any = None,
             stream: bool = False, **kwargs: Any) -> RespuestaFalsa:
        self.peticiones.append({"metodo": "POST", "url": url, "json": json, "stream": stream})
        if self.caido:
            raise ConnectionError("ollama caido")
        if url.endswith("/api/show"):
            return RespuestaFalsa(200, {"capabilities": self.capacidades})
        if url.endswith("/api/embed"):
            return RespuestaFalsa(200, {"embeddings": [self.vector(t) for t in json["input"]]})
        if url.endswith("/api/chat"):
            texto = self.respuesta_chat(json)
            tokens = self.prompt_tokens(json)
            if stream:
                trozos = [texto[i:i + 5] for i in range(0, len(texto), 5)]
                lineas = [{"message": {"content": t}, "done": False} for t in trozos]
                lineas.append({"message": {"content": ""}, "done": True,
                               "done_reason": "stop", "prompt_eval_count": tokens,
                               "eval_count": len(trozos)})
                return RespuestaFalsa(200, lineas=lineas)
            return RespuestaFalsa(200, {"message": {"content": texto}, "done": True,
                                        "done_reason": "stop",
                                        "prompt_eval_count": tokens, "eval_count": 3})
        return RespuestaFalsa(404, {})

    def cuerpos_chat(self) -> List[Dict]:
        return [p["json"] for p in self.peticiones
                if p["metodo"] == "POST" and p["url"].endswith("/api/chat")]
