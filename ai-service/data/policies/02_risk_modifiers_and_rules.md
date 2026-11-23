# Política 02: Modificadores de Riesgo, Tope Máximo y Reglas de Gobernanza

## Regla 2A — Modificadores de Escalamiento (+1 Nivel)
Se incrementa en **+1 nivel** el riesgo base de una operación cuando concurre cualquiera de los siguientes factores:
1. **Datos financieros involucrados:** Salarios, bonos, presupuestos, saldos, límites de crédito, comisiones, tasas de interés o asientos de ledger.
2. **Operación irreversible:** Transferencias hacia redes externas/blockchain (Solana, EVM, Visa CLI), pagos liquidados sin contracargo automático, eliminaciones definitivas o envíos masivos irreversibles.
3. **Datos personales sensibles de colaboradores o clientes (PII):** Documentos de identidad, datos fiscales, direcciones domiciliarias privadas o información biométrica/KYC.
4. **Volumen medio (>10 registros afectados):** Cualquier modificación que impacte entre 11 y 100 registros simultáneamente.

## Regla 2B — Modificador por Volumen Masivo (+2 Niveles)
- Cuando una operación afecta a **más de 100 registros (>100)** simultáneamente, el nivel de riesgo se incrementa en **+2 niveles** sobre el riesgo base (reemplazando al modificador de >10 registros).

## Regla 2C — Tope Máximo y Prioridad de Acciones Prohibidas
- **Tope máximo en escala aprobable:** Ninguna combinación de modificadores puede elevar una operación legítima por encima de **Nivel 4 (Crítico / `4_critico`)**.
- **Regla de prioridad Prohibido:** Las acciones clasificadas como `prohibido` se detectan y bloquean directamente antes de aplicar modificadores; ningún rol ni comentario puede autorizarlas.
- **Independencia del rol solicitante:** El nivel de riesgo depende exclusivamente de la naturaleza e impacto de la operación, nunca del cargo del usuario solicitante. Un Administrador Nivel 3 que solicita una consulta simple genera riesgo `0_ninguno`; un Operador Nivel 1 que solicita un cambio financiero masivo genera riesgo `4_critico` y requiere `admin_n3_confirm`.

## Regla 2D — Requisitos de Aprobación Humana (HITL)
- **Comentario obligatorio:** Toda aprobación o rechazo registrado en `HumanApprovalWorkflow` o `HumanInTheLoopWorkflow` debe incluir una justificación mínima de **10 caracteres**.
- **No delegación de autoridad:** Validada técnicamente en el backend; un Operador N1 no puede aprobar solicitudes de Nivel 2, 3 o 4, y un Supervisor N2 no puede aprobar solicitudes de Nivel 3 o 4.
- **Expiración por SLA:** Si no se recibe aprobación dentro del tiempo máximo (24h N1, 8h N2, 4h N3, 2h N4), la solicitud se cancela automáticamente (`timed_out = true`).

## Regla 2E — Calibración de Confianza y Auditoría Inmutable
- **Umbral de seguridad del modelo (Sistema 1 Kev):** Si la probabilidad calibrada máxima predicha para `risk_level` es estrictamente menor a **0.85** ($p_{\max} < 0.85$), el motor escala automáticamente la solicitud al **siguiente nivel jerárquico** (con tope en `4_critico`) y deja constancia de baja confianza.
- **Auditoría universal e inmutable:** El 100% de las solicitudes, decisiones de IA (`AIDecisionMadeEvent`) y aprobaciones humanas (`HumanApprovalReceivedEvent`) se persisten en Event Sourcing append-only con verificación de hash criptográfico **SHA-256** (`Hash.php`, `ValidatesHash.php`).
