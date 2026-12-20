"""HTTP-клиент API сервиса inverum. Им пользуются интерфейс /ui и команды ``inverum api …``.

Зависит только от httpx: интерфейс и сервис могут работать в разных процессах и на разных машинах.
"""

from __future__ import annotations

from typing import Any

import httpx

LONG = 600  # индексация и оценка идут минуты


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # HTTP-код; None — сервис недоступен


class ApiClient:
    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(LONG, connect=5), transport=transport)
        self.base_url = base_url

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise ApiError(f"сервис {self.base_url} недоступен: {type(e).__name__}") from None
        data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        if response.status_code >= 400:
            detail = data.get("error_message") or data.get("detail") if isinstance(data, dict) else None
            code = response.status_code
            raise ApiError(f"HTTP {code}: {detail}" if detail else f"HTTP {code}", code)
        return data

    # ---------- контракт ----------

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def ready(self) -> dict[str, Any]:
        return self._call("GET", "/ready")

    def index(self, data_dir: str | None = None) -> dict[str, Any]:
        return self._call("POST", "/index", json={"data_dir": data_dir or None})

    def ask(
        self, question: str, external: bool = False, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "question": question,
            "mode": "local_plus_external" if external else "local_only",
            "top_k": top_k,
        }
        if filters:
            body["filters"] = filters
        return self._call("POST", "/ask", json=body)

    def search(self, query: str, k: int = 5, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._call("POST", "/search", json={"query": query, "k": k, **({"filters": filters} if filters else {})})

    # ---------- администрирование ----------

    def index_info(self) -> dict[str, Any]:
        return self._call("GET", "/admin/index")

    def folders(self, path: str | None = None, count: bool = True) -> dict[str, Any]:
        """Подпапки на машине сервиса; без ``path`` — текущая папка документов; ``count=False`` — без подсчёта."""
        params: dict[str, Any] = {"path": path} if path else {}
        if not count:
            params["count"] = "false"
        return self._call("GET", "/admin/folders", params=params or None)

    def triage(self, data_dir: str | None = None) -> dict[str, Any]:
        """Отбор документов папки без индексации: итог и группы на разбор."""
        return self._call("POST", "/admin/triage", json={"data_dir": data_dir or None})

    def config(self) -> dict[str, Any]:
        return self._call("GET", "/admin/config")

    def configure(self, values: dict[str, Any]) -> dict[str, Any]:
        return self._call("PUT", "/admin/config", json={"values": values})

    def reset_config(self) -> dict[str, Any]:
        return self._call("DELETE", "/admin/config")

    def start_eval(
        self, answers: bool, label: str | None, self_check: bool = True, retrieval: bool = True
    ) -> dict[str, Any]:
        """Запуск оценки в фоне; ApiError со status 409 — оценка уже идёт."""
        body = {"self_check": self_check, "retrieval": retrieval, "answers": answers, "label": label or None}
        return self._call("POST", "/admin/eval", json=body)

    def check_llm(self) -> dict[str, Any]:
        """Короткий настоящий запрос к LLM с текущими настройками: ok, время ответа или причина сбоя."""
        return self._call("POST", "/admin/llm/check")

    def eval_status(self) -> dict[str, Any]:
        return self._call("GET", "/admin/eval")

    def trace(self, trace_id: str) -> dict[str, Any]:
        return self._call("GET", f"/admin/trace/{trace_id.strip()}")
