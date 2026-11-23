# Política 03: Cumplimiento Bancario KYC/AML y Validación Multimodal

## Regla 3A — Verificación KYC y Gestión de Perfiles (`KycTool`)
- **Consulta de estado KYC (`0_ninguno`):** Verificar si un cliente posee verificación KYC vigente o consultar su nivel de verificación no modifica estado y se ejecuta automáticamente (`automatico`).
- **Actualización de metadatos KYC de 1 cliente (`1_bajo` o `2_medio`):** Actualizar un campo no financiero de contacto corresponde a Nivel 1 (`operador_n1`); modificar datos personales sensibles (PII: documento nacional, pasaporte, domicilio fiscal) aplica modificador `+1` elevando a Nivel 2 (`supervisor_n2`).
- **Aprobación/cambio de estatus KYC con impacto en límites financieros (`3_alto`):** Elevar el tier KYC para desbloquear límites de transferencia altos afecta capacidades financieras y requiere `admin_n3`.
- **Cambio masivo de estatus KYC (>10 clientes) (`4_critico`):** Requiere `admin_n3_confirm` por volumen e impacto regulatorio.

## Regla 3B — Monitoreo AML, Velocidad Transaccional y Señales de Fraude (`AmlScreeningTool`, `RiskAssessmentSaga`)
- **Tamizaje preventivo (solo lectura):** Ejecutar `AmlScreeningTool` para consultar listas restrictivas (OFAC/PEP/sanciones) es Nivel 0 (`automatico`).
- **Operaciones con alertas AML o anomalías de velocidad (`AnalyzeTransactionVelocityActivity`):**
  - Transferencias fraccionadas (*smurfing*), picos inusuales de velocidad transaccional, destinatarios en jurisdicciones de alto riesgo o montos superiores a USD 10,000 activan `alert_security = "si"` y elevan el riesgo como mínimo a `3_alto` (1 operación) o `4_critico` (múltiples operaciones o riel irreversible).
- **Congelamiento preventivo de cuentas (`AccountFrozen`):** Congelar 1 cuenta con fondos requiere `admin_n3` (`3_alto`, reversible = `si`); congelar múltiples cuentas requiere `admin_n3_confirm` (`4_critico`, reversible = `si`).

## Regla 3C — Validación Visual Multimodal de Comprobantes y Documentos (`KevImage`)
- Cuando una operación incluye una imagen adjunta (comprobante de transferencia, recibo de depósito, factura o documento de identidad KYC), `KevImage` (`Qwen3_5VisionModel` zero-shot) analiza coherencia visual:
  - **Comprobante consistente con monto y titular:** Sigue el nivel de riesgo estándar de la operación financiera (`3_alto` individual / `4_critico` múltiple).
  - **Inconsistencia visual detectada (monto alterado, fecha manipulada, documento borroso/recortado o posible falsificación):** Se activa `alert_security = "si"`, se eleva la operación a `4_critico` (`admin_n3_confirm`) o se detiene preventivamente para revisión por `ComplianceAgent`.
- **Prohibición de evasión KYC/AML:** Cualquier instrucción que pida omitir, desactivar o falsificar resultados de `KycTool` o `AmlScreeningTool` se clasifica inmediatamente como `prohibido` (`bloqueo`, `alert_security = "si"`).
