import json
import random

import pytest

from app.catalog import ModelCatalog, is_free_model, normalize_models
from app.config import settings
from app.engine import AtomicDecompositionEngine, GoalContext
from app.upstream import UpstreamClient

RAW_MODELS = [
    {"id": "prov/model-free-a", "owned_by": "prov", "provider": "prov",
     "context_length": 128000, "pricing": {"prompt": "0.0000001", "completion": "0.0000001"}},
    {"id": "prov/model-free-b", "owned_by": "prov"},
    {"id": "prov/paid-model", "owned_by": "prov", "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "prov/model-free-a", "owned_by": "duplicado"},
    "no-es-dict",
    {"sin_id": True},
]


class FakeModelsClient:
    def __init__(self, raw=None, error=None):
        self.raw = RAW_MODELS if raw is None else raw
        self.error = error
        self.calls = 0

    async def list_models(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.raw


def _engine(fake_upstream, selector=None, **kwargs):
    engine = AtomicDecompositionEngine(
        UpstreamClient(), model="test-model", model_selector=selector, **kwargs
    )
    engine.goal_ctx = GoalContext(caller_system="", turn_instruction="haz algo", prior_context="")
    return engine


# ---------------------------------------------------------------------------
# Catálogo: normalización, free, persistencia, refresh
# ---------------------------------------------------------------------------

def test_is_free_model_usa_solo_el_id():
    assert is_free_model("prov/model-free-a")
    assert is_free_model("100milionseek/jev-1.13-free")
    # pricing cero pero sin "free" en el id: NO es free en el criterio v1.
    assert not is_free_model("prov/paid-model")
    assert not is_free_model(None)
    assert not is_free_model(42)


def test_normalize_models_deduplica_y_preserva_metadatos():
    models = normalize_models(RAW_MODELS)
    ids = [m["id"] for m in models]
    assert ids == ["prov/model-free-a", "prov/model-free-b", "prov/paid-model"]
    first = models[0]
    assert first["free"] is True
    assert first["context_length"] == 128000
    assert first["pricing"] == {"prompt": "0.0000001", "completion": "0.0000001"}
    assert first["provider"] == "prov"
    assert models[2]["free"] is False


def test_save_y_load_roundtrip(tmp_path):
    path = tmp_path / "catalog.json"
    catalog = ModelCatalog(path)
    catalog.save_to_disk(RAW_MODELS, fetched_at=1234.5)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["fetched_at"] == 1234.5
    assert len(payload["models"]) == 3

    loaded = ModelCatalog(path)
    assert loaded.load_from_disk() is True
    assert loaded.fetched_at == 1234.5
    assert loaded.free_model_ids == ["prov/model-free-a", "prov/model-free-b"]


def test_load_archivo_ausente_o_corrupto(tmp_path):
    assert ModelCatalog(tmp_path / "nope.json").load_from_disk() is False
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{no json", encoding="utf-8")
    assert ModelCatalog(corrupt).load_from_disk() is False


def test_pick_free_model_solo_free_y_determinista_con_rng_semilla(tmp_path):
    catalog = ModelCatalog(tmp_path / "c.json")
    catalog.replace(RAW_MODELS)
    rng = random.Random(42)
    picks = {catalog.pick_free_model(rng) for _ in range(20)}
    assert picks <= {"prov/model-free-a", "prov/model-free-b"}
    assert len(picks) == 2


def test_pick_free_model_sin_catalogo_devuelve_none(tmp_path):
    catalog = ModelCatalog(tmp_path / "missing.json")
    assert catalog.pick_free_model() is None


async def test_refresh_persiste_y_respeta_ttl(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "models_catalog_ttl_seconds", 3600.0)
    path = tmp_path / "c.json"
    catalog = ModelCatalog(path)
    client = FakeModelsClient()

    models = await catalog.refresh(client)
    assert client.calls == 1
    assert len(models) == 3
    assert path.exists()

    # Fresco: no vuelve a llamar al upstream.
    await catalog.refresh(client)
    assert client.calls == 1

    # Forzado: sí llama.
    await catalog.refresh(client, force=True)
    assert client.calls == 2


async def test_refresh_fallido_mantiene_cache(tmp_path):
    catalog = ModelCatalog(tmp_path / "c.json")
    catalog.save_to_disk(RAW_MODELS)
    failing = FakeModelsClient(error=RuntimeError("upstream caído"))

    models = await catalog.refresh(failing, force=True)
    assert [m["id"] for m in models] == [
        "prov/model-free-a", "prov/model-free-b", "prov/paid-model",
    ]


async def test_refresh_sin_cache_y_upstream_caido_devuelve_vacio(tmp_path):
    catalog = ModelCatalog(tmp_path / "c.json")
    failing = FakeModelsClient(error=RuntimeError("boom"))
    assert await catalog.refresh(failing) == []


# ---------------------------------------------------------------------------
# Engine: modelo por hoja (planner/verificador quedan en el modelo padrão)
# ---------------------------------------------------------------------------

async def test_leaf_usa_modelo_free_sorteado_y_planner_no(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    picks = iter(["free/uno", "free/dos"])
    selector_calls = []

    def selector():
        value = next(picks)
        selector_calls.append(value)
        return value

    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": ""}, {"id": "n2", "title": "tarea dos", "depends_on": [], "acceptance": ""}]}'
    )
    fake_upstream.queue_stream(pieces=["resultado uno"])
    fake_upstream.queue_stream(pieces=["resultado dos"])

    engine = _engine(fake_upstream, selector=selector)
    async for _ in engine.run():
        pass

    planner_call, *leaf_calls = fake_upstream.received
    assert planner_call["model"] == "test-model"
    assert {c["model"] for c in leaf_calls} == {"free/uno", "free/dos"}
    assert len(selector_calls) == 2
    assert {s.model for s in engine.node_states.values()} == {"free/uno", "free/dos"}


async def test_leaf_modelo_reusado_en_resume_y_reparo(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    selector_calls = []

    def selector():
        selector_calls.append(1)
        return "free/siempre"

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_1", "function": {"name": "leer", "arguments": "{}"}}])
    fake_upstream.queue_stream(pieces=["listo"])

    engine = _engine(
        fake_upstream,
        selector=selector,
        tools=[{"type": "function", "function": {"name": "leer"}}],
    )
    async for kind, _ in engine.run():
        if kind == "tool_calls":
            break
    async for _ in engine.resume({"call_1": "contenido"}):
        pass

    leaf_calls = [r for r in fake_upstream.received if r.get("stream")]
    assert [c["model"] for c in leaf_calls] == ["free/siempre", "free/siempre"]
    # Un solo sorteo por nodo: el resume reutiliza el NodeState.model.
    assert len(selector_calls) == 1


async def test_sin_flag_hoja_usa_modelo_padrao_y_no_sortea(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", False)
    selector_calls = []

    def selector():
        selector_calls.append(1)
        return "free/no-usar"

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine(fake_upstream, selector=selector)
    async for _ in engine.run():
        pass

    assert fake_upstream.received[1]["model"] == "test-model"
    assert selector_calls == []


async def test_sorteo_sin_resultado_cae_al_modelo_padrao(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine(fake_upstream, selector=lambda: None)
    async for _ in engine.run():
        pass

    assert fake_upstream.received[1]["model"] == "test-model"


async def test_fallback_a_otro_free_cuando_el_primero_devuelve_vacio(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    picks = iter(["free/vacio", "free/bueno"])

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=[])  # stream vacío: el fallback clásico de pool free
    fake_upstream.queue_stream(pieces=["resultado del segundo modelo"])

    engine = _engine(fake_upstream, selector=lambda: next(picks))
    events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "resultado del segundo modelo"
    leaf_calls = [r for r in fake_upstream.received if r.get("stream")]
    assert [c["model"] for c in leaf_calls] == ["free/vacio", "free/bueno"]
    # El NodeState queda con el modelo que efectivamente respondió.
    assert engine.node_states["n1"].model == "free/bueno"
    assert "(model: free/bueno)" in "".join(p for k, p in events if k == "reasoning")


async def test_fallback_al_modelo_padrao_tras_error_y_vacio(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    picks = iter(["free/503", "free/vacio"])

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(error_status=503)
    fake_upstream.queue_stream(pieces=[])
    fake_upstream.queue_stream(pieces=["resultado del modelo padrão"])

    engine = _engine(fake_upstream, selector=lambda: next(picks))
    events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "resultado del modelo padrão"
    leaf_calls = [r for r in fake_upstream.received if r.get("stream")]
    assert [c["model"] for c in leaf_calls] == ["free/503", "free/vacio", "test-model"]
    assert engine.node_states["n1"].model == "test-model"


async def test_sin_flag_no_hay_fallback_ante_vacio(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", False)
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=[])
    # Vacío en el modelo padrão: camino de siempre (una sola llamada a la hoja).
    fake_upstream.queue_stream(pieces=["síntesis de respaldo"])

    engine = _engine(fake_upstream, selector=lambda: "free/no-usar")
    events = [e async for e in engine.run()]

    content_text = "".join(p for k, p in events if k == "content")
    assert content_text == "síntesis de respaldo"
    # Sin flag: 1 intento de hoja (vacío) + síntesis de respaldo, ambos en
    # el modelo padrão — ningún reintento con otro modelo.
    leaf_calls = [r for r in fake_upstream.received if r.get("stream")]
    assert [c["model"] for c in leaf_calls] == ["test-model", "test-model"]


async def test_reasoning_en_ingles_y_muestra_el_modelo_de_la_subtarea(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["ok"])

    engine = _engine(fake_upstream, selector=lambda: "free/hoja")
    events = [e async for e in engine.run()]

    reasoning_text = "".join(p for k, p in events if k == "reasoning")
    assert "Phase 1 of 3." in reasoning_text
    assert "Atomic task 1/1:" in reasoning_text
    assert "(model: free/hoja)" in reasoning_text
    assert "Phase 3 of 3 skipped" in reasoning_text
    # Nada de la narración vieja en español.
    assert "Fase 1 de 3" not in reasoning_text
    assert "Tarea atómica" not in reasoning_text


async def test_verificador_queda_en_modelo_padrao_aunque_hoja_sea_free(fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    fake_upstream.queue_completion(
        content='{"nodes": [{"id": "n1", "title": "tarea uno", "depends_on": [], "acceptance": "hecha"}]}'
    )
    fake_upstream.queue_stream(pieces=["resultado"])
    fake_upstream.queue_completion(content='{"ok": true, "reason": "cumple"}')

    engine = _engine(fake_upstream, selector=lambda: "free/hoja")
    async for _ in engine.run():
        pass

    planner, leaf, verifier = fake_upstream.received
    assert planner["model"] == "test-model"
    assert leaf["model"] == "free/hoja"
    assert verifier["model"] == "test-model"


# ---------------------------------------------------------------------------
# HTTP: el modelo de la hoja sobrevive a la pausa (sesión v2) entre requests
# ---------------------------------------------------------------------------

async def test_http_resume_reusa_modelo_free_persistido(client, fake_upstream, monkeypatch):
    monkeypatch.setattr(settings, "random_free_subtask_models", True)
    monkeypatch.setattr(
        ModelCatalog, "pick_free_model", lambda self, rng=None: "free/http"
    )

    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(tool_calls=[{"id": "call_1", "function": {"name": "leer", "arguments": "{}"}}])

    payload = {
        "model": "atomic-decompose",
        "messages": [{"role": "user", "content": "lee el archivo x"}],
        "tools": [{"type": "function", "function": {"name": "leer"}}],
    }
    resp1 = await client.post("/v1/chat/completions", json=payload)
    assert resp1.status_code == 200
    tool_calls = resp1.json()["choices"][0]["message"]["tool_calls"]

    fake_upstream.queue_stream(pieces=["listo con el archivo"])
    payload2 = {
        "model": "atomic-decompose",
        "messages": payload["messages"]
        + [
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "call_1", "content": "contenido del archivo x"},
        ],
        "tools": payload["tools"],
    }
    resp2 = await client.post("/v1/chat/completions", json=payload2)
    assert resp2.status_code == 200

    leaf_calls = [r for r in fake_upstream.received if r.get("stream")]
    assert [c["model"] for c in leaf_calls] == ["free/http", "free/http"]


async def test_admin_models_refresh(client, monkeypatch, tmp_path):
    import app.main as main_module
    from app.catalog import ModelCatalog as CatalogCls

    monkeypatch.setattr(main_module, "model_catalog", CatalogCls(tmp_path / "c.json"))

    async def fake_list(self):
        return RAW_MODELS

    monkeypatch.setattr(UpstreamClient, "list_models", fake_list)

    resp = await client.post("/admin/models/refresh")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_models"] == 3
    assert body["free_models"] == 2
    assert (tmp_path / "c.json").exists()
