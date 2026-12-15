from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Optional

from .config import settings
from .upstream import UpstreamClient

logger = logging.getLogger("atomic.catalog")

# Campos preservados do /v1/models do provider ao persistir o catálogo.
# pricing/context_length ficam guardados desde já para os critérios de
# seleção futuros (hoje a seleção é só aleatória entre modelos free).
_PRESERVED_FIELDS = (
    "id",
    "object",
    "owned_by",
    "provider",
    "display_name",
    "name",
    "created",
    "context_length",
    "pricing",
)


def is_free_model(model_id: Any) -> bool:
    """Critério v1 de "free": o id contém "free". Pricing NÃO serve como
    critério único — no provider real a maioria dos modelos com "free" no
    id tem pricing simbólico (>0) e só uma minoria está zerada."""
    return isinstance(model_id, str) and "free" in model_id.lower()


def normalize_models(raw: Any) -> list[dict[str, Any]]:
    """Normaliza a lista crua do /v1/models: só dicts com id string não
    vazio, deduplicados por id, mantendo os metadados conhecidos e uma flag
    `free` calculada do id."""
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not isinstance(raw, list):
        return normalized
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id.strip() or model_id in seen:
            continue
        seen.add(model_id)
        item = {key: entry[key] for key in _PRESERVED_FIELDS if key in entry}
        item["id"] = model_id
        item["free"] = is_free_model(model_id)
        normalized.append(item)
    return normalized


class ModelCatalog:
    """Catálogo de modelos do provider: baixa GET /v1/models, persiste em
    JSON local (MODELS_CATALOG_PATH) e sorteia modelos do pool habilitado
    para as folhas do pipeline decompose quando
    RANDOM_FREE_SUBTASK_MODELS está ligado.

    Em memória depois da primeira leitura — pick_free_model() não faz I/O
    por folha. Falha de rede/corrupção nunca derruba o proxy: vale o que
    já estiver em disco/memória, e sem nada o caller usa o UPSTREAM_MODEL.

    Cooldown em memória (reinicia com o processo): modelo sorteado que
    falhou numa folha (erro/timeout/stream vazio) fica inelegível para o
    sorteio por MODEL_COOLDOWN_SECONDS (default 600s). Sucesso posterior
    do mesmo modelo limpa a entrada. Não afeta modelo já vinculado ao
    NodeState de uma folha em curso — só o sorteio de folhas
    novas/fallbacks.

    Pool de sorteio (painel /admin): por padrão qualquer modelo do
    catálogo pode ser sorteado (sem regra de "free" no id — a flag
    RANDOM_FREE_SUBTASK_MODELS é só o nome legado do recurso); o usuário
    desliga modelos em MODEL_SELECTION_PATH ({"disabled": [...]}) e eles
    saem do pool até serem religados.
    """

    def __init__(
        self, path: Optional[str | Path] = None, selection_path: Optional[str | Path] = None
    ) -> None:
        self._path = Path(path or settings.models_catalog_path)
        self._selection_path = Path(selection_path or settings.model_selection_path)
        self._models: list[dict[str, Any]] = []
        self._fetched_at: Optional[float] = None
        self._loaded = False
        self._cooldown_until: dict[str, float] = {}
        self._disabled: set[str] = set()
        self._selection_loaded = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def models(self) -> list[dict[str, Any]]:
        return list(self._models)

    @property
    def fetched_at(self) -> Optional[float]:
        return self._fetched_at

    @property
    def free_model_ids(self) -> list[str]:
        return [m["id"] for m in self._models if m.get("free")]

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load_from_disk()

    # ------------------------------------------------------------------
    # Pool de sorteio (modelos desligados no painel /admin)
    # ------------------------------------------------------------------

    @property
    def selection_path(self) -> Path:
        return self._selection_path

    def _ensure_selection_loaded(self) -> None:
        if self._selection_loaded:
            return
        self._selection_loaded = True
        try:
            payload = json.loads(self._selection_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "model_selection: erro ao ler %s usando pool padrão", self._selection_path, exc_info=True
            )
            return
        disabled = payload.get("disabled") if isinstance(payload, dict) else None
        if isinstance(disabled, list):
            self._disabled = {m for m in disabled if isinstance(m, str)}

    def _save_selection(self) -> None:
        payload = {"disabled": sorted(self._disabled)}
        try:
            tmp_path = self._selection_path.with_suffix(self._selection_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp_path.replace(self._selection_path)
        except OSError:
            logger.warning("model_selection: erro ao gravar %s", self._selection_path, exc_info=True)

    @property
    def disabled_model_ids(self) -> list[str]:
        self._ensure_selection_loaded()
        return sorted(self._disabled)

    def is_selectable(self, model_id: str) -> bool:
        """No pool de sorteio? (padrão: todo modelo do catálogo; desligado
        no painel sai)."""
        self._ensure_selection_loaded()
        return model_id not in self._disabled

    def set_selectable(self, model_id: str, selectable: bool) -> bool:
        """Liga/desliga um modelo do catálogo no pool de sorteio e persiste.
        Levanta KeyError se o modelo não está no catálogo."""
        self.ensure_loaded()
        if model_id not in {m["id"] for m in self._models}:
            raise KeyError(model_id)
        self._ensure_selection_loaded()
        if selectable:
            self._disabled.discard(model_id)
        else:
            self._disabled.add(model_id)
        self._save_selection()
        return self.is_selectable(model_id)

    def selectable_model_ids(self) -> list[str]:
        self.ensure_loaded()
        self._ensure_selection_loaded()
        return [m["id"] for m in self._models if m["id"] not in self._disabled]

    def is_stale(self, ttl_seconds: Optional[float] = None) -> bool:
        ttl = settings.models_catalog_ttl_seconds if ttl_seconds is None else ttl_seconds
        if self._fetched_at is None:
            return True
        return (time.time() - self._fetched_at) > ttl

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def load_from_disk(self) -> bool:
        self._loaded = True
        try:
            raw_text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return False
        except OSError:
            logger.warning("models_catalog: erro ao ler %s", self._path, exc_info=True)
            return False
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            logger.warning("models_catalog: JSON inválido em %s, ignorando", self._path)
            return False
        entries = payload.get("models") if isinstance(payload, dict) else payload
        fetched_at = payload.get("fetched_at") if isinstance(payload, dict) else None
        self._models = normalize_models(entries)
        self._fetched_at = float(fetched_at) if isinstance(fetched_at, (int, float)) else None
        return bool(self._models)

    def save_to_disk(
        self, models: list[dict[str, Any]], fetched_at: Optional[float] = None
    ) -> list[dict[str, Any]]:
        normalized = normalize_models(models)
        self._models = normalized
        self._fetched_at = time.time() if fetched_at is None else fetched_at
        self._loaded = True
        payload = {"fetched_at": self._fetched_at, "models": normalized}
        try:
            tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            tmp_path.replace(self._path)
        except OSError:
            logger.warning("models_catalog: erro ao gravar %s", self._path, exc_info=True)
        return normalized

    def replace(
        self, models: list[dict[str, Any]], fetched_at: Optional[float] = None
    ) -> list[dict[str, Any]]:
        """Substitui o catálogo em memória sem tocar o disco (testes)."""
        self._models = normalize_models(models)
        self._fetched_at = time.time() if fetched_at is None else fetched_at
        self._loaded = True
        return self._models

    # ------------------------------------------------------------------
    # Refresh a partir do provider
    # ------------------------------------------------------------------

    async def refresh(
        self, client: UpstreamClient, *, force: bool = False
    ) -> list[dict[str, Any]]:
        if not self._loaded:
            self.load_from_disk()
        if self._models and not force and not self.is_stale():
            return self._models
        try:
            raw = await client.list_models()
        except Exception:  # noqa: BLE001 - catálogo nunca derruba o proxy
            logger.warning("models_catalog: refresh falhou, mantendo cache atual", exc_info=True)
            return self._models
        if not raw:
            logger.warning("models_catalog: upstream devolveu lista vazia, mantendo cache atual")
            return self._models
        saved = self.save_to_disk(raw)
        logger.info(
            "models_catalog refreshed path=%s total=%d free=%d",
            self._path, len(saved), len(self.free_model_ids),
        )
        return saved

    # ------------------------------------------------------------------
    # Seleção (v1: aleatória entre free; critérios entram aqui depois)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Cooldown de modelos que falharam
    # ------------------------------------------------------------------

    def record_failure(
        self,
        model_id: Optional[str],
        *,
        seconds: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        """Põe o modelo em cooldown: inelegível para pick_free_model até
        expirar (default: settings.model_cooldown_seconds). 0 desliga."""
        if not model_id:
            return
        secs = settings.model_cooldown_seconds if seconds is None else seconds
        if secs <= 0:
            return
        expiry = (time.time() if now is None else now) + secs
        self._cooldown_until[model_id] = expiry
        logger.info("model_cooldown model=%s seconds=%.0f", model_id, secs)

    def record_success(self, model_id: Optional[str]) -> None:
        """Sucesso limpa o cooldown (o modelo voltou a responder)."""
        if model_id:
            self._cooldown_until.pop(model_id, None)

    def is_cooling_down(self, model_id: str, *, now: Optional[float] = None) -> bool:
        expiry = self._cooldown_until.get(model_id)
        if expiry is None:
            return False
        if expiry <= (time.time() if now is None else now):
            del self._cooldown_until[model_id]  # expirado: limpa preguiçosamente
            return False
        return True

    def cooling_model_ids(self, *, now: Optional[float] = None) -> list[str]:
        return [mid for mid in list(self._cooldown_until) if self.is_cooling_down(mid, now=now)]

    def cooldown_remaining(self, model_id: str, *, now: Optional[float] = None) -> float:
        expiry = self._cooldown_until.get(model_id)
        if expiry is None:
            return 0.0
        remaining = expiry - (time.time() if now is None else now)
        if remaining <= 0:
            del self._cooldown_until[model_id]
            return 0.0
        return remaining

    def clear_cooldown(self, model_id: Optional[str] = None) -> int:
        """Limpa o cooldown de um modelo (ou de todos). Retorna quantos
        foram limpos (botão do painel)."""
        if model_id:
            return 1 if self._cooldown_until.pop(model_id, None) is not None else 0
        cleared = len(self._cooldown_until)
        self._cooldown_until.clear()
        return cleared

    def pick_free_model(
        self, rng: Optional[random.Random] = None, *, now: Optional[float] = None
    ) -> Optional[str]:
        """Sorteia um modelo do pool habilitado (qualquer modelo do
        catálogo que não esteja desligado no painel), excluindo quem
        está em cooldown. Nome legado da época em que o pool era só
        modelos "free" pelo id. None se o pool elegível esvaziar."""
        ids = [
            mid
            for mid in self.selectable_model_ids()
            if not self.is_cooling_down(mid, now=now)
        ]
        if not ids:
            return None
        return (rng or random).choice(ids)


# Singleton do processo (startup/endpoint de refresh e o engine leem daqui).
model_catalog = ModelCatalog()
