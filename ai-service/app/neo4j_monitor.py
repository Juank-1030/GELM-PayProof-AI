"""
Módulo 6: Monitoreo y Auditoría en Grafo con Neo4j (AuraDB + Respaldo Local / Cypher).

Registra en Neo4j cada evaluación ejecutada por los modelos de IA del Core Bancario:
    (:Usuario)-[:SOLICITA]->(:Operacion {sha256_hash, ...})
    (:Operacion)-[:EVALUADA_POR]->(:ModeloIA {nombre, probabilidad, decision})
    (:Operacion)-[:SUSTENTADA_EN {similitud_coseno}]->(:ReglaNormativa {id, politica})
    (:Operacion)-[:REQUIERE_AUTORIDAD]->(:RolSecureDB {nivel_riesgo, rol_aprobacion, alerta_seguridad})

Las credenciales (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`) se leen exclusivamente
desde variables de entorno o Secretos de Google Colab — nunca se almacenan en el código.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AuditEvent:
    """Evento auditable de una operación bancaria evaluada por IA."""

    operation_id: str
    user_id: str
    user_role: str
    operation_type: str
    description: str
    model_name: str
    decision: str
    confidence: float
    risk_level: str
    approval_role: str
    alert_security: str
    rag_rules: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sha256_hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps(
            {
                "operation_id": self.operation_id,
                "user_id": self.user_id,
                "user_role": self.user_role,
                "operation_type": self.operation_type,
                "description": self.description,
                "model_name": self.model_name,
                "decision": self.decision,
                "confidence": round(float(self.confidence), 5),
                "risk_level": self.risk_level,
                "approval_role": self.approval_role,
                "alert_security": self.alert_security,
                "timestamp": self.timestamp,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_neo4j_credentials() -> tuple[str | None, str | None, str | None]:
    """
    Lee credenciales Neo4j de forma segura:
    1. Primero intenta Google Colab Secrets (`google.colab.userdata`).
    2. Si no está en Colab, usa variables de entorno (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`).
    """
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")

    if not (uri and user and password):
        try:
            from google.colab import userdata  # type: ignore

            uri = uri or userdata.get("NEO4J_URI")
            user = user or userdata.get("NEO4J_USERNAME")
            password = password or userdata.get("NEO4J_PASSWORD")
        except Exception:
            pass

    return uri, user, password


class Neo4jMonitoringClient:
    """
    Cliente de monitoreo en grafo con soporte dual:
      - Conexión en vivo a Neo4j AuraDB (cuando existen credenciales válidas).
      - Grafo espejo en memoria (`networkx`) + generación de sentencias Cypher reproducibles.
    """

    CYPHER_LOG_OPERATION = """
    MERGE (u:Usuario {id: $user_id})
      SET u.rol = $user_role
    MERGE (op:Operacion {id: $operation_id})
      SET op.tipo = $operation_type,
          op.descripcion = $description,
          op.timestamp = $timestamp,
          op.sha256_hash = $sha256_hash,
          op.alerta_seguridad = $alert_security
    MERGE (m:ModeloIA {nombre: $model_name})
    MERGE (r:RolSecureDB {nivel_riesgo: $risk_level, rol_aprobacion: $approval_role})
    MERGE (u)-[:SOLICITA]->(op)
    MERGE (op)-[:EVALUADA_POR {decision: $decision, confianza: $confidence}]->(m)
    MERGE (op)-[:REQUIERE_AUTORIDAD {alerta_seguridad: $alert_security}]->(r)
    WITH op
    UNWIND $rag_rules AS rule
      MERGE (reg:ReglaNormativa {id: rule.rule_id})
        SET reg.politica = rule.policy_file
      MERGE (op)-[:SUSTENTADA_EN {similitud_coseno: rule.cosine_similarity}]->(reg)
    RETURN op.id AS operation_id, op.sha256_hash AS hash
    """

    def __init__(
        self,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        auto_connect: bool = True,
    ) -> None:
        if auto_connect and not (uri and username and password):
            env_uri, env_user, env_pass = load_neo4j_credentials()
            uri = uri or env_uri
            username = username or env_user
            password = password or env_pass

        self.uri = uri
        self.username = username
        self.password = password
        self.driver: Any = None
        self.connected = False
        self.events: list[AuditEvent] = []
        self.cypher_log: list[str] = []

        if auto_connect and self.uri and self.username and self.password:
            self.connect()

    def connect(self) -> bool:
        """Establece conexión con Neo4j AuraDB verificando conectividad."""
        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            self.driver.verify_connectivity()
            self.connected = True
            return True
        except Exception as exc:
            self.connected = False
            self.driver = None
            print(f"[Neo4jMonitor] Modo respaldo local activado (sin conexión directa: {exc})")
            return False

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
            self.driver = None
            self.connected = False

    def log_event(self, event: AuditEvent) -> dict[str, Any]:
        """Registra un evento en Neo4j (si está conectado) y en el espejo local con hash SHA-256."""
        if not event.sha256_hash:
            event.sha256_hash = event.compute_hash()

        self.events.append(event)
        cypher_stmt = self._build_readable_cypher(event)
        self.cypher_log.append(cypher_stmt)

        persisted_in_neo4j = False
        if self.connected and self.driver is not None:
            params = {
                "user_id": event.user_id,
                "user_role": event.user_role,
                "operation_id": event.operation_id,
                "operation_type": event.operation_type,
                "description": event.description,
                "timestamp": event.timestamp,
                "sha256_hash": event.sha256_hash,
                "model_name": event.model_name,
                "decision": event.decision,
                "confidence": float(event.confidence),
                "risk_level": event.risk_level,
                "approval_role": event.approval_role,
                "alert_security": event.alert_security,
                "rag_rules": event.rag_rules,
            }
            with self.driver.session() as session:
                session.run(self.CYPHER_LOG_OPERATION, **params).consume()
                persisted_in_neo4j = True

        return {
            "operation_id": event.operation_id,
            "sha256_hash": event.sha256_hash,
            "persisted_in_neo4j": persisted_in_neo4j,
            "risk_level": event.risk_level,
            "alert_security": event.alert_security,
        }

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Retorna métricas agregadas de monitoreo (desde Neo4j si está conectado o del espejo)."""
        if self.connected and self.driver is not None:
            query = """
            MATCH (op:Operacion)-[:REQUIERE_AUTORIDAD]->(r:RolSecureDB)
            RETURN r.nivel_riesgo AS risk_level,
                   count(op) AS total,
                   sum(CASE WHEN op.alerta_seguridad = 'si' THEN 1 ELSE 0 END) AS security_alerts
            ORDER BY risk_level
            """
            with self.driver.session() as session:
                rows = [dict(rec) for rec in session.run(query)]
            return {
                "source": "neo4j_live",
                "total_logged_session": len(self.events),
                "by_risk_level": rows,
            }

        counts: dict[str, dict[str, int]] = {}
        for ev in self.events:
            bucket = counts.setdefault(ev.risk_level, {"total": 0, "security_alerts": 0})
            bucket["total"] += 1
            if ev.alert_security == "si":
                bucket["security_alerts"] += 1
        return {
            "source": "local_mirror",
            "total_logged_session": len(self.events),
            "by_risk_level": [
                {"risk_level": k, "total": v["total"], "security_alerts": v["security_alerts"]}
                for k, v in sorted(counts.items())
            ],
        }

    def query_audit_insights(self) -> dict[str, Any]:
        """
        GraphRAG bidireccional sobre Neo4j AuraDB (o espejo local):
        consulta usuarios con más operaciones/bloqueos, reglas RAG más activadas,
        distribución de riesgo y alertas recientes para fundamentar respuestas del LLM.
        """
        if self.connected and self.driver is not None:
            q_users = """
            MATCH (u:Usuario)-[:SOLICITA]->(op:Operacion)-[:REQUIERE_AUTORIDAD]->(r:RolSecureDB)
            RETURN u.id AS usuario, u.rol AS rol, count(op) AS operaciones,
                   sum(CASE WHEN op.alerta_seguridad = 'si' OR r.nivel_riesgo = 'prohibido' THEN 1 ELSE 0 END) AS alertas_bloqueos
            ORDER BY operaciones DESC LIMIT 10
            """
            q_rules = """
            MATCH (op:Operacion)-[s:SUSTENTADA_EN]->(reg:ReglaNormativa)
            RETURN reg.id AS regla, reg.politica AS politica, count(op) AS activaciones,
                   round(avg(s.similitud_coseno), 4) AS similitud_media
            ORDER BY activaciones DESC LIMIT 8
            """
            q_recent = """
            MATCH (u:Usuario)-[:SOLICITA]->(op:Operacion)-[:REQUIERE_AUTORIDAD]->(r:RolSecureDB)
            RETURN op.id AS operacion_id, u.id AS usuario, r.nivel_riesgo AS riesgo,
                   op.alerta_seguridad AS alerta, op.descripcion AS descripcion, op.timestamp AS fecha
            ORDER BY op.timestamp DESC LIMIT 10
            """
            with self.driver.session() as session:
                top_users = [dict(rec) for rec in session.run(q_users)]
                top_rules = [dict(rec) for rec in session.run(q_rules)]
                recent_ops = [dict(rec) for rec in session.run(q_recent)]
            source = "neo4j_live"
        else:
            from collections import Counter

            u_ops: Counter[tuple[str, str]] = Counter()
            u_alerts: Counter[tuple[str, str]] = Counter()
            r_cnt: Counter[tuple[str, str]] = Counter()
            r_sim_sum: dict[tuple[str, str], float] = {}
            for ev in self.events:
                uk = (ev.user_id, ev.user_role)
                u_ops[uk] += 1
                if ev.alert_security == "si" or ev.risk_level == "prohibido":
                    u_alerts[uk] += 1
                for rule in ev.rag_rules:
                    rk = (str(rule.get("rule_id", "")), str(rule.get("policy_file", "")))
                    r_cnt[rk] += 1
                    r_sim_sum[rk] = r_sim_sum.get(rk, 0.0) + float(rule.get("cosine_similarity", 0.0))

            top_users = [
                {"usuario": u, "rol": rol, "operaciones": cnt, "alertas_bloqueos": u_alerts[(u, rol)]}
                for (u, rol), cnt in u_ops.most_common(10)
            ]
            top_rules = [
                {
                    "regla": rid,
                    "politica": pfile,
                    "activaciones": cnt,
                    "similitud_media": round(r_sim_sum[(rid, pfile)] / max(1, cnt), 4),
                }
                for (rid, pfile), cnt in r_cnt.most_common(8)
            ]
            recent_ops = [
                {
                    "operacion_id": ev.operation_id,
                    "usuario": ev.user_id,
                    "riesgo": ev.risk_level,
                    "alerta": ev.alert_security,
                    "descripcion": ev.description[:90],
                    "fecha": ev.timestamp,
                }
                for ev in reversed(self.events[-10:])
            ]
            source = "local_mirror"

        summary_users = "; ".join(
            f"{u['usuario']} ({u.get('rol', '')}): {u['operaciones']} ops, {u['alertas_bloqueos']} alertas/bloqueos"
            for u in top_users[:5]
        ) or "Sin usuarios registrados aún"
        summary_rules = "; ".join(
            f"{r['regla']} ({r['activaciones']}x, cos={r['similitud_media']})"
            for r in top_rules[:5]
        ) or "Sin reglas activadas aún"

        llm_ctx = (
            f"CONSULTA GRAPHRAG EN NEO4J (fuente={source}):\n"
            f"- Usuarios más activos: {summary_users}.\n"
            f"- Reglas normativas más activadas: {summary_rules}.\n"
            f"- Operaciones recientes consultadas: {len(recent_ops)}."
        )
        return {
            "source": source,
            "top_users": top_users,
            "top_rules": top_rules,
            "recent_operations": recent_ops,
            "llm_context": llm_ctx,
        }

    def export_cypher(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n\n".join(self.cypher_log) + "\n", encoding="utf-8")
        return out

    def plot_monitoring_graph(self, output_image_path: str | Path) -> Path:
        """Renderiza visualmente el grafo de monitoreo en Colab/PNG usando NetworkX + Matplotlib."""
        import matplotlib.pyplot as plt
        import networkx as nx

        G = nx.DiGraph()
        node_colors: dict[str, str] = {}

        for ev in self.events:
            u_node = f"Usuario:\n{ev.user_id}"
            op_node = f"Op:\n{ev.operation_id}"
            m_node = f"IA:\n{ev.model_name}"
            r_node = f"SecureDB:\n{ev.risk_level}\n({ev.approval_role})"

            G.add_edge(u_node, op_node, label="SOLICITA")
            G.add_edge(op_node, m_node, label=f"{ev.decision} ({ev.confidence:.2f})")
            G.add_edge(op_node, r_node, label="REQUIERE")

            node_colors[u_node] = "#38bdf8"
            node_colors[op_node] = "#ef4444" if ev.alert_security == "si" else "#a78bfa"
            node_colors[m_node] = "#34d399"
            node_colors[r_node] = "#f87171" if ev.risk_level in ("4_critico", "prohibido") else "#fbbf24"

            for rule in ev.rag_rules[:2]:
                reg_node = f"RAG:\n{rule['rule_id']}"
                G.add_edge(op_node, reg_node, label=f"cos={rule['cosine_similarity']:.2f}")
                node_colors[reg_node] = "#cbd5e1"

        fig, ax = plt.subplots(figsize=(12, 7))
        pos = nx.spring_layout(G, seed=42, k=1.4)
        colors = [node_colors.get(n, "#e2e8f0") for n in G.nodes()]

        nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=2200, alpha=0.95, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=7.5, font_weight="bold", ax=ax)
        nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", arrowsize=14, edge_color="#475569", ax=ax)
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, ax=ax)

        ax.set_title("Monitoreo en Grafo Neo4j — Auditoría de Decisiones IA, RAG y Gobernanza SecureDB")
        ax.axis("off")

        out = Path(output_image_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    @staticmethod
    def _esc(val: str) -> str:
        return val.replace("'", "\\'")

    def _build_readable_cypher(self, ev: AuditEvent) -> str:
        lines = [
            f"// Operacion {ev.operation_id} | SHA-256: {ev.sha256_hash}",
            f"MERGE (u:Usuario {{id: '{self._esc(ev.user_id)}'}}) SET u.rol = '{self._esc(ev.user_role)}'",
            f"MERGE (op:Operacion {{id: '{self._esc(ev.operation_id)}'}}) SET op.tipo = '{self._esc(ev.operation_type)}', "
            f"op.sha256_hash = '{ev.sha256_hash}', op.alerta_seguridad = '{ev.alert_security}'",
            f"MERGE (m:ModeloIA {{nombre: '{self._esc(ev.model_name)}'}})",
            f"MERGE (r:RolSecureDB {{nivel_riesgo: '{ev.risk_level}', rol_aprobacion: '{ev.approval_role}'}})",
            f"MERGE (u)-[:SOLICITA]->(op)",
            f"MERGE (op)-[:EVALUADA_POR {{decision: '{self._esc(ev.decision)}', confianza: {ev.confidence:.4f}}}]->(m)",
            f"MERGE (op)-[:REQUIERE_AUTORIDAD {{alerta_seguridad: '{ev.alert_security}'}}]->(r)",
        ]
        for idx, rule in enumerate(ev.rag_rules):
            alias = f"reg{idx}"
            lines.append(
                f"MERGE ({alias}:ReglaNormativa {{id: '{self._esc(rule['rule_id'])}'}}) "
                f"SET {alias}.politica = '{self._esc(rule['policy_file'])}'"
            )
            lines.append(
                f"MERGE (op)-[:SUSTENTADA_EN {{similitud_coseno: {float(rule['cosine_similarity']):.4f}}}]->({alias})"
            )
        lines[-1] += ";"
        return "\n".join(lines)
