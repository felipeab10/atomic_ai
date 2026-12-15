import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    upstream_base_url: str = "https://api.deepseek.com"
    upstream_api_key: str = ""
    upstream_model: str = "deepseek-v4-flash"

    max_tool_rounds_per_phase: int = 25

    # Fase 1 (descomposición) solo clasifica: su salida es un JSON minúsculo
    # ({"atomic": bool, "subtasks": [...]}), así que se le impone un techo de
    # tokens de generación para que un modelo de razonamiento no gaste
    # segundos "pensando" sin límite antes de responder. Ajustable vía .env
    # (DECOMPOSITION_MAX_TOKENS). reasoning_effort queda vacío por defecto
    # (= no se envía): no todos los proveedores aceptan ese parámetro.
    # 2048 (era 512): el reasoning_content cuenta en el mismo completion cap
    # — con contexto grande (prompt ~13k tokens) el planner gastaba los 512
    # pensando y se cortaba (finish_reason=length, JSON vacío/truncado ->
    # fallback a un solo nodo; visto en logs reales, 2026-12-15).
    decomposition_max_tokens: int = 2048
    decomposition_reasoning_effort: str = ""

    # La Fase 1 solo clasifica (no ejecuta): por defecto NO recibe el
    # caller_system completo del cliente (en OpenCode son ~23,5k caracteres,
    # el 84% del system enviado en esta fase). Las fases de ejecución y
    # síntesis sí lo siguen recibiendo vía _compose_system. Religable vía
    # .env (DECOMPOSITION_INCLUDE_CALLER_SYSTEM=true). El log de la Fase 1
    # sigue reportando caller_system_chars para medir lo omitido.
    decomposition_include_caller_system: bool = False

    # Etapa 2 (pipeline decompose): el planner emite UN DAG plano de nodos
    # atómicos (sin recursión de árbol). max_dag_nodes acota el tamaño del
    # DAG (el JSON del planner compite contra decomposition_max_tokens).
    max_dag_nodes: int = 8

    # Tope de hojas ejecutándose en paralelo dentro de un mismo nivel del
    # DAG (ver _execute_leaf_batch, también con tools desde la etapa 3):
    # sin esto, un nivel ancho dispararía todas las llamadas a la vez
    # contra el upstream.
    max_leaf_concurrency: int = 4

    # Etapa 4 (pipeline decompose): cada nodo con criterio de aceptación se
    # verifica contra ese criterio tras ejecutarse; si no cumple, se repara
    # SOLO ese nodo con el motivo del verificador, hasta max_node_repairs
    # veces. VERIFY_NODES=false desactiva el verificador por completo.
    verify_nodes: bool = True
    max_node_repairs: int = 1
    # 512 (era 256): con 256 el veredicto se truncaba cuando el modelo se
    # extendía en el reason — JSON incompleto -> verify=error y la
    # verificación no ocurría (visto en logs reales, 2026-12-15).
    verifier_max_tokens: int = 512

    # Catálogo de modelos do provider (GET /v1/models do upstream) persistido
    # em JSON local. Com random_free_subtask_models=true (off por padrão),
    # cada folha do pipeline decompose sorteia UM modelo "free" do catálogo
    # (id contendo "free") e o guarda no seu NodeState — resume/reparo do
    # mesmo nó reusam o mesmo modelo. Planner, verificador, síntese e modo
    # direct seguem sempre no upstream_model. Sem catálogo (ou sem modelo
    # free), a folha cai de volta para o upstream_model.
    random_free_subtask_models: bool = False
    # Intentos extra por hoja cuando el modelo sorteado falla (error/timeout
    # o stream vacío): primero otro modelo free al azar, al final el
    # upstream_model. 0 = sin fallback (el error/empty sigue el camino de
    # siempre: error al cliente o síntesis fallback).
    random_free_fallback_attempts: int = 2
    # Cooldown (segundos) de un modelo free que falló en una hoja (error/
    # timeout o stream vacío): pick_free_model lo excluye del sorteo hasta
    # que expire. En memoria (se reinicia con el proceso). 0 = sin cooldown.
    model_cooldown_seconds: float = 600.0
    models_catalog_path: str = "models_catalog.json"
    # Pool de sorteio gerenciável pelo painel web (/admin): JSON com
    # {"disabled": [...]} — modelos desligados fora do sorteio das folhas.
    # Sem regra de "free": por padrão TODOS os modelos do catálogo estão
    # no pool; o painel desliga os que não devem ser sorteados. Persistido
    # separado do catálogo para um refresh não apagar as escolhas.
    model_selection_path: str = "model_selection.json"
    models_catalog_ttl_seconds: float = 86400.0

    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8000

    request_timeout_seconds: float = 120.0
    # Techo de duración TOTAL (wall-clock) de una llamada al upstream, stream
    # o no: el timeout de httpx es por lectura, así que un stream que gotea
    # lento (chunk cada <120s pero 10+ min en total, visto en logs reales
    # 2026-12-15: hoja trabada en muse-ember sin completar nunca) jamás lo
    # dispara. Al superarlo se corta con UpstreamError -> la hoja entra en
    # cooldown y cae al fallback de modelo. 0 = sin techo total.
    stream_total_timeout_seconds: float = 300.0

    session_ttl_seconds: float = 1800.0
    max_sessions: int = 200

    expose_reasoning_content: bool = True

    def resolved_api_key(self) -> str:
        return self.upstream_api_key or os.environ.get("DEEPSEEK_API_KEY", "")


settings = Settings()
