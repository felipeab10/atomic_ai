from __future__ import annotations

import re
import unicodedata
from typing import Literal, Optional

from .content import split_content
from .schemas import ChatMessage

# Modelos virtuales que el cliente (p. ej. el picker del provider
# "atomicproxy" en OpenCode) puede elegir. OJO: son modelos de *pipeline*,
# no de inferencia — el modelo real que se manda al upstream siempre es
# settings.upstream_model (.env). El campo "model" de la respuesta sigue
# siendo el upstream real, igual que hasta ahora.
DIRECT_MODEL = "atomic-direct"
AUTO_MODEL = "atomic-auto"
DECOMPOSE_MODEL = "atomic-decompose"
VIRTUAL_MODELS = (DIRECT_MODEL, AUTO_MODEL, DECOMPOSE_MODEL)

Mode = Literal["direct", "decompose"]


def _normalize_model_id(model: Optional[str]) -> str:
    """`atomic-direct` tal cual, o el último segmento si el cliente mandó
    algo como `atomicproxy/atomic-direct`. Devuelve "" si no hay modelo."""
    if not model:
        return ""
    return model.strip().lower().rsplit("/", 1)[-1]


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


_CODING_HINTS = re.compile(
    r"\b(corrij|corrig|implement|refator|refactor|depur|debug|diagnost|compil|"
    r"arquiv|archivo|fun[cç][aã]o|funcion|clase|modulo|m[oó]dulo|bug|"
    r"c[oó]dig|codigo|teste|testa|ejecut|execute|rodar|rode|"
    r"fix|build|criar|cria|edit|edita|escrev|escrib|program)",
    re.IGNORECASE,
)

_ENUMERATED_ITEM = re.compile(r"^\s*(?:\d+\s*[.)]\s+|[-*•]\s+)\S", re.MULTILINE)


def _last_user_text(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return split_content(message.content)[0]
    return ""


def _normalize_text(text: str) -> str:
    """Minúsculas y espacios colapsados, para comparar frases largas del
    prompt sin importar saltos de línea ni formato."""
    return " ".join(text.lower().split())


# Firmas del pedido de compaction de OpenCode (verificado en el binario
# instalado v2.4.2, `SessionCompaction`): la compactación llega como última
# mensaje de usuario con una de estas frases de apertura, seguida del
# template de resumen estructurado (## Objective / ## Requirements / ...).
# El nudge es el reintento cuando la respuesta anterior no rellenó el
# template. Las variantes legacy cubren el formato anterior ("anchored
# summary" / prompt corto "Summarize the conversation for another agent..."
# con el template en el system prompt del agente de compaction).
_COMPACTION_USER_PHRASES = (
    "you must summarize the conversation above into a structured summary",
    "update the existing checkpoint in the conversation above into one consolidated summary",
    "the previous response did not fill in the required summary template",
    "create a new anchored summary from the conversation history",
    "update the anchored summary below using the conversation history above",
    "summarize the conversation for another agent continuing this work",
)
_COMPACTION_SYSTEM_PHRASES = (
    "you are a helpful ai assistant tasked with summarizing conversations",
    "you are summarizing a conversation for continuation by another agent",
)


def is_compaction_request(messages: list[ChatMessage]) -> bool:
    """True si el último mensaje de usuario es el pedido de compaction de
    OpenCode. Solo se mira el ÚLTIMO mensaje de usuario: un prompt de
    referencia pegado antes en la conversación no cuenta. La detección por
    template exige la conjunción de dos frases de cierre para no disparar
    ante un "resuma esto" común."""
    if not messages:
        return False
    last_user = _normalize_text(_last_user_text(messages))
    if any(phrase in last_user for phrase in _COMPACTION_USER_PHRASES):
        return True
    if (
        "return only the structured summary" in last_user
        and "do not continue the task or call tools" in last_user
    ):
        return True
    # Versiones legacy: el template vivía en el system prompt del agente de
    # compaction, que solo se manda en esa request.
    system_text = _normalize_text(
        "\n".join(split_content(m.content)[0] for m in messages if m.role == "system")
    )
    return any(phrase in system_text for phrase in _COMPACTION_SYSTEM_PHRASES)


def count_enumerated_deliverables(text: str) -> int:
    """Ítems en lista (numerada o con viñetas) del texto del turno. Es la
    señal barata de 'multi-entrega conocida de antemano' que el router usa
    — sin llamar a ningún LLM."""
    return len(_ENUMERATED_ITEM.findall(text))


def looks_like_coding(text: str) -> bool:
    return bool(_CODING_HINTS.search(_strip_accents(text)))


def resolve_mode(
    requested_model: Optional[str],
    messages: list[ChatMessage],
    *,
    has_tools: bool,
) -> tuple[Mode, str]:
    """Decide el pipeline de UN request: "direct" (pass-through al upstream,
    el agente del cliente conserva su loop) o "decompose" (el pipeline de
    descomposición de siempre). Devuelve (mode, reason) para el log.

    Reglas, en orden:
    0. Pedido de compaction de OpenCode (último mensaje de usuario con la
       firma de `SessionCompaction`, ver is_compaction_request): direct
       siempre, incluso con atomic-decompose explícito. La compactación
       espera UNA respuesta de texto con el resumen; descomponerla hace
       que las hojas contesten con tool_calls y OpenCode lo reporta como
       "Compaction produced no summary" (visto en logs reales, 2026-12-15).
    1. Modelos virtuales explícitos mandan: atomic-direct / atomic-decompose.
    2. atomic-auto, turno que termina en resultados de tool: direct por
       defecto (el loop tool del cliente sigue abierto); el caller (main)
       puede promover a decompose si hay una sesión pausada que reanudar.
    3. atomic-auto con >=3 entregas enumeradas y NO de código: decompose.
    4. atomic-auto en cualquier otro caso: direct (en la duda, direct: el
       agente ya planifica; descomponer a ciegas cuesta latencia/tokens).
    5. Cualquier otro model id (o ninguno): decompose — compatibilidad con
       los clientes configurados antes de los modos virtuales (p. ej. el
       provider atomicproxy que manda el id viejo de DeepSeek), que hoy
       esperan el pipeline completo.
    """
    if is_compaction_request(messages):
        return "direct", "compaction_request"

    model_id = _normalize_model_id(requested_model)

    if model_id == DIRECT_MODEL:
        return "direct", "explicit_direct"
    if model_id == DECOMPOSE_MODEL:
        return "decompose", "explicit_decompose"

    if model_id == AUTO_MODEL:
        if messages and messages[-1].role == "tool":
            return "direct", "tool_result"
        text = _last_user_text(messages)
        if count_enumerated_deliverables(text) >= 3 and not looks_like_coding(text):
            return "decompose", "auto_multi_deliverable"
        return "direct", "auto_default"

    return "decompose", "legacy_model"
